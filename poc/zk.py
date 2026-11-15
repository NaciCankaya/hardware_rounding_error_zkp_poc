"""Zero-knowledge proofs of elements (zk/, the `poc-zk` binary), in place of the placeholder.

Covered: every element kind, ("embed",) (at a private row of embed.w: zk/src/embed.rs), ("rms", l, 1 | 2),
("final_norm",), ("gemm", l, proj, n) of every projection, ("lm_head", n), ("qk_norm", l, "q" | "k", h),
("rope", l, "q" | "k", j), ("fa2_score", l, h, n), ("fa2_state", l, h, j), ("fa2_soft", l, h, n),
("fa2_value", l, h, b), ("fa2_norm", l, h), ("silu", l, j), ("mul", l, j) and ("res", l, 1 | 2, j); and the
layer-0 spot checks, which are elements of their tokens (poc/layer0.py).

One proof covers a *batch*: covered elements of one operation in one layer of one token, in challenge
order, at most CAPS[operation] of them (an RMSNorm row is one batch).  The verifier forms the batches
itself from the challenge (`groups`); the prover has no say.  A proof opens every input and output
inside the circuit, from the roots and key commitments of the commitments it reads: W, R1 and R2 (a
layer-0 spot check's own commitment for its token), and R0 for the key and value rows of a cached context
(fa2_score, fa2_value), and reveals nothing else.

  prove_token    writes the covered elements' witnesses (their placeholder openings) as job files, runs
                 `poc-zk prove`, and replaces each covered element's proof by {"system": "zk", "batch":
                 i}; the proof itself is <run>/proofs/zk_<t>/<i>.bin (zk_layer0_<j>/ of a layer-0 spot
                 check of token j).  An element that cannot be proven
                 (outside the circuits' scope, such as a NaN input of RMSNorm or two NaN operands of the
                 product or the residual add, or a relation that does not hold) gets {"system": "zk", "batch": i, "error": kind} and fails
                 verification; the other elements of its batch are proven without it.  The reason, which may
                 hold private values, is only in the prover's summary.
  verify_token   builds the statements from public data only (the challenge, the roots) and runs
                 `poc-zk verify`.

The run config may set "zk_caps" ({operation: cap}) to change CAPS; prover and verifier read it there.
"""
import json
import os
import shutil
import subprocess
import tempfile
import time

from . import config

CAPS = {"embed": 1, "rms1": 1, "rms2": 1, "final_norm": 1, "q": 32, "k": 32, "v": 32, "o": 16, "gate": 32, "up": 32,
        "down": 8, "lm_head": 28, "qk_norm": 40, "rope": 1024, "fa2_score": 64, "fa2_state": 64, "fa2_soft": 48,
        "fa2_value": 8, "fa2_norm": 32, "silu": 64, "mul": 64, "res1": 64, "res2": 64}


def operation(spec):
    """(operation, layer, element) of a covered element, else None.  The element is the spec's indices after the
    operation and the layer, q and k as 0 and 1 (none for embed and RMSNorm); the layer is None for embed,
    final_norm and lm_head."""
    k = spec[0]
    if k in ("rms", "res"):
        return f"{k}{spec[2]}", spec[1], spec[3:]
    if k == "gemm":
        return spec[2], spec[1], spec[3:]
    if k in ("qk_norm", "rope"):
        return k, spec[1], (("q", "k").index(spec[2]), spec[3])
    if k in ("fa2_score", "fa2_state", "fa2_soft", "fa2_value", "fa2_norm", "silu", "mul"):
        return k, spec[1], spec[2:]
    if k in ("embed", "final_norm", "lm_head"):
        return k, None, spec[1:]
    return None


def groups(specs, caps=None):
    """The batches of the covered elements among `specs`: [(operation, layer, [spec, ...])], each in
    challenge order and at most caps[operation] long, in the order of their first elements."""
    caps = {**CAPS, **(caps or {})}
    out, last = [], {}
    for s in map(tuple, specs):
        covered = operation(s)
        if covered is None:
            continue
        key = covered[:2]
        if key not in last or len(out[last[key]][2]) >= caps[key[0]]:
            last[key] = len(out)
            out.append((key[0], key[1], []))
        out[last[key]][2].append(s)
    return out


def _element(spec):
    """The element's indices within its operation, as poc-zk lists them."""
    return list(operation(spec)[2])


def _dims(tok):
    d = tok.d
    return {"layers": d.layers, "hidden": d.hidden, "ffn": d.ffn, "heads": d.heads, "kv_heads": d.kv_heads,
            "head_dim": d.head_dim, "vocab": d.vocab, "kv_rows": not tok.r1_kv}


def _token(tok):
    """The challenged token (poc::Token): tokens of the request, position, cached context, RoPE tables, whether it
    is a layer-0 spot check's."""
    return {"tokens": tok.M, "t": tok.t, "ctx": tok.ctx, "cos": tok.cos.tolist(), "sin": tok.sin.tolist(),
            "layer0": tok.layer0}


def _proofs(run, tok):
    """The directory of the token's proofs."""
    return os.path.join(run, "proofs", f"zk_layer0_{tok.t}" if tok.layer0 else f"zk_{tok.t}")


def _batch(tok, op, layer, specs, roots, proof):
    """The public statement of a batch: its elements, the roots, and the PoC's layout of every commitment it
    opens (poc-zk checks it against its own): of W and R2 the number of groups and the index of each group it
    reads, of R1 and R0 the message's bytes and where each group it reads starts."""
    layout = {}
    for s in specs:
        for tree, group, *_ in tok.inputs(s) + [tok.output(s)]:
            L, hier = tok.layouts[tree], tree in ("W", "R2")
            t = layout.setdefault(tree, {"size": len(L.names) if hier else L.size, "groups": {}})
            t["groups"][group] = L.index[group] if hier else L.leaf(group, 0)[0]
    return {"layer": layer, "op": op, "elements": [_element(s) for s in specs],
            "roots": {k: roots[k] for tree in layout for k in (tree, tree + "key")},
            "layout": layout, "proof": proof}


def _chunk(c):
    index, data, path = c
    return {"index": int(index), "bytes": data.hex(), "path": [None if p is None else p.astype("<u4").tobytes().hex() for p in path]}


def _opening(o):
    """A placeholder opening (b3commit.open_hier) as JSON."""
    return {"tree": o["tree"], "group": o["group"], "start": int(o["start"]), "count": int(o["count"]), "key": o["key"].hex(),
            "chunks": [_chunk(c) for c in o["chunks"]], "rows": None if o.get("rows") is None else [r.hex() for r in o["rows"]],
            "top": _chunk(o["top"]) if o.get("top") is not None else None}


def _run(cmd, tok, batches, where):
    """`poc-zk cmd` on the batches of one token, its job file in `where`; returns its results."""
    if not os.path.exists(config.ZK):
        raise FileNotFoundError(f"{config.ZK} not found: build it with `cargo build --release` in zk/, or set POC_ZK")
    path = os.path.join(where, f"{cmd}.json")
    with open(path, "w") as f:
        json.dump({"dims": _dims(tok), "token": _token(tok), "batches": batches}, f)
    p = subprocess.run([config.ZK, cmd, path, "--workers", str(config.ZK_WORKERS)], stdout=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError(f"poc-zk {cmd} exited with {p.returncode}")
    return json.loads(p.stdout)["results"]


def prove_token(run, cfg, tok, proofs, cmd="prove"):
    """Proves the covered elements of one challenged token.  proofs: the token's [(statement, placeholder
    proof)] as Prover.prove makes them.  Returns the list with every covered element's proof replaced (no
    witness of it is left), and a summary.  cmd="check" runs every check of the prover but writes no
    proofs."""
    by_spec = {tuple(st["element"]): (st, p) for st, p in proofs}
    batches = groups(by_spec, cfg.get("zk_caps"))
    where = {s: i for i, (_, _, specs) in enumerate(batches) for s in specs}
    out_dir = _proofs(run, tok)
    t0, results = time.time(), []
    if batches:
        shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir)
        os.makedirs(os.path.join(run, "private"), exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=f"zk_{tok.t}_", dir=os.path.join(run, "private"))   # the witnesses hold keys
        try:
            jobs = []
            for i, (op, layer, specs) in enumerate(batches):
                elements = []
                for s in specs:
                    w = by_spec[s][1]["witness"]
                    elements.append({"element": _element(s), "openings": [_opening(o) for o in w["inputs"] + [w["output"]]]})
                with open(os.path.join(tmp, f"{i}.json"), "w") as f:
                    json.dump({"elements": elements}, f)
                jobs.append({**_batch(tok, op, layer, specs, by_spec[specs[0]][0]["roots"], os.path.join(out_dir, f"{i}.bin")),
                             "witness": f"{i}.json"})
            results = _run(cmd, tok, jobs, tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    out, failed = [], []
    for st, p in proofs:
        s = tuple(st["element"])
        if s not in where:
            out.append((st, p))
            continue
        i, r = where[s], results[where[s]]
        why = next((e for e in r["excluded"] if e["element"] == _element(s)), None) or (None if r["ok"] else r["error"])
        if why is None:
            out.append((st, {"system": "zk", "batch": i}))
        else:
            # the reason may hold private values (an operand, a committed value, the token id of
            # an embedding lookup): it stays in the prover's summary, the proof says the kind only
            failed.append({"element": list(s), "kind": why["kind"], "reason": why["reason"]})
            out.append((st, {"system": "zk", "batch": i, "error": why["kind"]}))
    unproven = {tuple(f["element"]) for f in failed}
    done = [{"op": op, "layer": layer, "elements": len(specs), "proven": sum(s not in unproven for s in specs),
             "seconds": r["seconds"], "proof_bytes": r.get("proof_bytes", 0)} for (op, layer, specs), r in zip(batches, results)]
    return out, {"elements": len(where), "proven": len(where) - len(failed), "failed": failed, "batches": done,
                 "seconds": time.time() - t0}


def verify_token(run, cfg, tok, specs, roots, proofs):
    """Checks the proofs of the covered elements among `specs` (the challenge of one token) against
    statements built from public data: the challenge and `roots` (the verifier's).  proofs: the token's
    [(statement, proof)].  Returns {spec: (ok, reason)} for every covered element."""
    given = {tuple(st["element"]): p for st, p in proofs}
    out, jobs, members = {}, [], []
    for i, (op, layer, batch) in enumerate(groups(specs, cfg.get("zk_caps"))):
        proven = []
        for s in batch:
            p = given.get(s) or {}
            if p.get("system") != "zk":
                out[s] = (False, "covered by the zero-knowledge proof, but its proof is not one")
            elif p.get("batch") != i:
                out[s] = (False, f"its proof names batch {p.get('batch')}, the challenge puts it in batch {i}")
            elif "error" in p:
                out[s] = (False, f"not proven: {p['error']}")
            else:
                proven.append(s)
        if proven:
            jobs.append(_batch(tok, op, layer, proven, roots, os.path.join(_proofs(run, tok), f"{i}.bin")))
            members.append(proven)
    if jobs:
        tmp = tempfile.mkdtemp(prefix="zk_verify_")
        try:
            results = _run("verify", tok, jobs, tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if len(results) != len(jobs):             # not one result per batch: none is the batch's
            results = [{"ok": False, "error": {"kind": "proof", "reason": f"{len(results)} results for {len(jobs)} batches"}}] * len(jobs)
        for r, batch in zip(results, members):
            for s in batch:
                out[s] = (True, "") if r["ok"] else (False, f"zero-knowledge proof rejected: {r['error']['kind']}: {r['error']['reason']}")
    return out
