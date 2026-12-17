"""Zero-knowledge proofs of sampled elements (zk/, the `poc-zk` binary), in place of the placeholder.

Covered, of the MLP: ("rms", l, 2), ("gemm", l, "gate" | "up" | "down", n), ("silu", l, j), ("mul", l, j)
and ("res", l, 2, j), the last layer's into R1's `hidden`.  Of the attention block: ("rms", l, 1),
("gemm", l, "q" | "k" | "o", n), ("qk_norm", l, "q" | "k", head), ("res", l, 1, j), ("rope", l, "q", j),
("fa2_state", l, head, tile), ("fa2_soft", l, head, key), ("fa2_norm", l, head), ("gemm", l, "v", n),
("rope", l, "k", j), ("fa2_score", l, head, key) and ("fa2_value", l, head, block), which open the key and
value rows in R1 and, for cached positions, R0 (in R2 without them in round one: `r1_kv`).  Around the
layers: ("embed",), the lookup at a private row of embed.w (zk/src/embed.rs), ("final_norm",) and
("lm_head", n); they take the layer whose elements they follow (0 for embed, the last for the others).  And
the elements of the layer-0 spot checks (poc/layer0.py), whose token's "R2" is the check's own commitment.
No element of a prefill token keeps the placeholder (poc/placeholder.py), the plaintext reference of the
relations.

A column of a generated batch (poc/decode_column.py) is proven as a token is, with what its batch's shape
gives (`Column.zk_column`, the job's "column": the forward's rows, R1's token ids, whether the LM head
runs, FlashAttention's split-KV schedule) and the GEMMs' split-K ("splits" of a batch, from the measured
table).  In a decode step with split-KV, ("fa2_state" | "fa2_soft" | "fa2_value", l, head, i) are on
128-key tiles within their split, ("fa2_end" | "fa2_lse", l, head, s) are one operation that writes both of
split s's outputs (o and its log-sum-exp; its batch holds the split once, and its witness opens both:
`extra_outputs`), and ("fa2_weights", l, head) and ("fa2_combine", l, head) are the combine's two.  Where
the LM head runs, ("argmax",) proves that round one's next token id (position i + 1 of R1's token ids) is the
first index of the maximum of the column's logits (zk/src/argmax.rs; the last layer's, one per batch).  RMSNorm
and QK-norm over fewer than 16 tensor rows (the forward's rows, times the heads for QK-norm: a decode step of a
small batch) take PyTorch's tree for that many rows (zk/src/rmsnorm_tree.rs), which poc-zk derives from the
column's rows.  No element of a decode column keeps the placeholder either (`uncovered`).

A *batch* is one statement: covered elements of one operation in one layer of one token (and, for
FlashAttention's per-head tensors, one head), in challenge order, at most CAPS[operation] of them (an
RMSNorm row or a QK-norm head row is one batch).  Batches share proofs: poc-zk puts the batches of a
token into *bundles*, in the order of their layers, each up to BUNDLE["rows"] BLAKE3 compressions and
BUNDLE["parts"] batches (zk/src/job.rs, `plan`), and one proof covers a bundle.  The verifier forms
the batches (`groups`) and the bundles itself from the challenge; the prover has no say.  A proof
opens every input and output inside the circuit, from the roots and key commitments of W, R2 and,
where read, R1 and R0, and reveals nothing else.

  prove_token    writes the covered elements' witnesses (their placeholder openings) as job files, runs
                 `poc-zk prove`, and replaces each covered element's proof by {"system": "zk", "batch":
                 i}; the proof of its bundle is <run>/proofs/zk_<t>/<j>.bin, j the bundle's first
                 batch (zk_layer0_<t>/ for the layer-0 spot check of token t).  An element that cannot be
                 proven (outside the circuits' scope, such as a NaN input of RMSNorm or two NaN operands of the
                 product or the residual add, or a relation that does not hold) gets {"system": "zk", "batch":
                 i, "error": kind} and fails verification; the other elements of its batch are proven without it.
                 The reason, which may hold private values (an operand, a committed value, the token id of an
                 embedding lookup), is only in the prover's summary.
  verify_token   builds the statements from public data only (the challenge, the roots) and runs
                 `poc-zk verify`.

The run config may set "zk_caps" ({operation: cap}) to change CAPS and "zk_bundle" ({"rows", "parts"})
to change BUNDLE; prover and verifier read them there.  {"rows": 0, "parts": 1} is one proof per batch.
"""
import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

from . import config

CAPS = {"rms": 1, "gate": 32, "up": 32, "down": 8, "silu": 64, "mul": 64, "res": 64,
        "rms1": 1, "q": 32, "k": 32, "v": 32, "o": 16, "qnorm": 1, "knorm": 1, "res1": 64, "score": 64,
        "qrope": 64, "krope": 64, "state": 32, "soft": 48, "norm": 16, "value": 8,
        "embed": 1, "final_norm": 1, "lm_head": 28,
        "end": 8, "weights": 32, "combine": 4, "argmax": 1, "tokens": 1}

# The most a bundle holds, as zk/src/job.rs has it (`BUNDLE`): compressions of its openings, batches.
BUNDLE = {"rows": 4096, "parts": 32}


def uncovered(tok, spec):
    """Why an element has no circuit, or None.  Such an element would keep the placeholder, and the verdict counts
    it apart (`by_system`).  Every element of a prefill token and of a decode column has one: the next token's
    argmax (zk/src/argmax.rs) and RMSNorm or QK-norm over fewer than 16 rows (zk/src/rmsnorm_tree.rs) too."""
    return None


def operation(tok, spec):
    """(operation, layer) of a covered element, or (operation, layer, head) if the operation is on one
    head's tensors; else None.  Elements with the same one share batches."""
    k, last = spec[0], tok.d.layers - 1
    if uncovered(tok, spec):
        return None
    if k in ("fa2_end", "fa2_lse"):                              # a split-KV column's: one statement, both outputs
        return "end", spec[1], spec[2]
    if k == "fa2_weights":
        return "weights", spec[1]
    if k == "fa2_combine":
        return "combine", spec[1]
    if k == "embed":
        return "embed", 0
    if k == "tokens":                                          # the binding of the ids to the client's T (poc/tokens.py)
        return "tokens", 0
    if k in ("final_norm", "lm_head", "argmax"):                # the next token: the last layer's, as the LM head
        return k, last
    if k == "gemm" and spec[2] == "v":                        # the key and value rows: R1's (R0's), or R2's
        return "v", spec[1]
    if k == "fa2_score":
        return "score", spec[1], spec[2]
    if k == "rope" and spec[2] == "k":
        return "krope", spec[1]
    if k == "fa2_value":
        return "value", spec[1], spec[2]
    if k == "rope" and spec[2] == "q":
        return "qrope", spec[1]
    if k == "fa2_state":
        return "state", spec[1], spec[2]
    if k == "fa2_soft":
        return "soft", spec[1], spec[2]
    if k == "fa2_norm":
        return "norm", spec[1]
    if k == "rms":
        return ("rms1" if spec[2] == 1 else "rms"), spec[1]
    if k == "gemm" and spec[2] in ("gate", "up", "down", "q", "k", "o"):
        return spec[2], spec[1]
    if k in ("silu", "mul"):
        return k, spec[1]
    if k == "qk_norm":
        return spec[2] + "norm", spec[1]
    if k == "res" and spec[2] == 1:
        return "res1", spec[1]
    if k == "res" and spec[2] == 2:
        return "res", spec[1]
    return None


def groups(tok, specs, caps=None):
    """The batches of the covered elements among `specs`: [(operation, layer, [spec, ...])], each in
    challenge order and at most caps[operation] long, in the order of their first elements."""
    caps = {**CAPS, **(caps or {})}
    out, last = [], {}
    for s in map(tuple, specs):
        key = operation(tok, s)
        if key is None:
            continue
        if key not in last or len(out[last[key]][2]) >= caps[key[0]]:
            last[key] = len(out)
            out.append((key[0], key[1], []))
        out[last[key]][2].append(s)
    return out


def _index(spec):
    """The element's index within its operation (none for a row: RMSNorm, the embedding lookup, the final norm; and
    for the next token)."""
    return None if spec[0] in ("rms", "embed", "final_norm", "argmax", "tokens") else spec[-1]


def _elements(specs):
    """The elements of a batch's specs, each once: a split's end and its log-sum-exp are one element."""
    return list(dict.fromkeys(e for e in map(_index, specs) if e is not None))


def extra_outputs(tok, spec):
    """Outputs the element's statement writes besides its own (tok.output): a split's end writes its o and its
    log-sum-exp together (zk/src/splitkv.rs, SplitEndAir), so the witness of either opens both."""
    if spec[0] not in ("fa2_end", "fa2_lse"):
        return []
    return [tok.output(("fa2_lse" if spec[0] == "fa2_end" else "fa2_end",) + tuple(spec[1:]))]


def _dims(tok):
    d = tok.d
    return {"layers": d.layers, "hidden": d.hidden, "ffn": d.ffn, "heads": d.heads, "kv_heads": d.kv_heads,
            "head_dim": d.head_dim, "vocab": d.vocab, "kv_rows": not tok.r1_kv, "tied": d.tied}


def _proofs(run, tok):
    """The directory of the token's proofs: of its layer-0 spot check, or of its challenged elements (a decode
    column's: zk_<sequence>_<position>)."""
    name = getattr(tok, "proof_name", None) or (f"zk_layer0_{tok.t}" if tok.layer0 else f"zk_{tok.t}")
    return os.path.abspath(os.path.join(run, "proofs", name))


def _batch(tok, op, layer, specs, roots, proof):
    """The public statement of a batch: its elements, the roots, and the PoC's layout of every tensor it reads
    (poc-zk checks it against its own)."""
    index, flat = {"R2": {}, "W": {}}, {}
    for s in specs:
        outs = [(o[0], o[1], o[2], 1) for o in [tok.output(s)] + extra_outputs(tok, s)]
        for tree, group, start, count in tok.inputs(s) + outs:
            if tree in index:
                index[tree][group] = tok.layouts[tree].index[group]
            else:                                             # R1, R0: one message; where its leaves are
                f = flat.setdefault(tree, {"bytes": tok.layouts[tree].size, "leaves": []})
                f["leaves"] += [[group, i, tok.layouts[tree].leaf(group, i)[0]] for i in range(start, start + count)]
    used = tuple(k for k in ("W", "Wkey", "R2", "R2key") if k in roots) + tuple(k for t in flat for k in (t, t + "key"))
    tables = {"cos": [int(x) for x in tok.cos], "sin": [int(x) for x in tok.sin]} if op in ("qrope", "krope") else None
    job = {"layer": layer, "op": op, "head": specs[0][2] if op in ("score", "state", "soft", "value", "end") else None, "rope": tables,
           "elements": _elements(specs),
           "roots": {k: roots[k] for k in used},
           "layout": {"r2_groups": len(tok.layouts["R2"].names), "w_groups": len(tok.layouts["W"].names), "index": index,
                      "flat": flat},
           "proof": proof}
    splits = getattr(tok, "splits", {}).get(op, 1)               # a decode column's GEMM: cuBLAS's split-K, by the table
    if splits > 1:
        job["splits"] = splits
    return job


def _chunk(c):
    index, data, path = c
    return {"index": int(index), "bytes": data.hex(), "path": [None if p is None else p.astype("<u4").tobytes().hex() for p in path]}


def _opening(o):
    """A placeholder opening (b3commit.open_hier) as JSON."""
    return {"tree": o["tree"], "group": o["group"], "start": int(o["start"]), "count": int(o["count"]), "key": o["key"].hex(),
            "chunks": [_chunk(c) for c in o["chunks"]], "rows": None if o.get("rows") is None else [r.hex() for r in o["rows"]],
            "top": _chunk(o["top"]) if o.get("top") is not None else None}


def _run(cmd, tok, batches, where, bundle=None):
    """`poc-zk cmd` on the batches of one token, its job file in `where`; returns its results, one per
    batch.  bundle: the caps of a bundle, if not BUNDLE."""
    if not os.path.exists(config.ZK):
        raise FileNotFoundError(f"{config.ZK} not found: build it with `cargo build --release` in zk/, or set POC_ZK")
    path = os.path.join(where, f"{cmd}.json")
    with open(path, "w") as f:
        scale = int(np.float32(tok.c).view(np.uint32))                                      # the softmax's c, an FP32 pattern
        job = {"dims": _dims(tok), "tokens": tok.M, "token": tok.t, "ctx": tok.ctx, "layer0": tok.layer0, "scale": scale,
               "bundle": {**BUNDLE, **(bundle or {})}, "batches": batches}
        if hasattr(tok, "zk_column"):                                                     # a decode column
            job["column"] = tok.zk_column()
        json.dump(job, f)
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
    batches = groups(tok, by_spec, cfg.get("zk_caps"))
    where = {s: i for i, (_, _, specs) in enumerate(batches) for s in specs}
    out_dir = _proofs(run, tok)                         # absolute: poc-zk reads a relative path from the job file's folder
    t0, results = time.time(), []
    if batches:
        shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir)
        os.makedirs(os.path.join(run, "private"), exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=f"zk_{tok.t}_", dir=os.path.join(run, "private"))   # the witnesses hold keys
        try:
            jobs = []
            for i, (op, layer, specs) in enumerate(batches):
                elements, seen = [], set()
                for s in specs:
                    if _index(s) in seen:                       # the same element (a split's end and its lse)
                        continue
                    seen.add(_index(s))
                    w = by_spec[s][1]["witness"]
                    openings = w["inputs"] + [w["output"]] + w.get("extra", [])
                    elements.append({"element": _index(s), "openings": [_opening(o) for o in openings]})
                with open(os.path.join(tmp, f"{i}.json"), "w") as f:
                    json.dump({"elements": elements}, f)
                jobs.append({**_batch(tok, op, layer, specs, by_spec[specs[0]][0]["roots"], os.path.join(out_dir, f"{i}.bin")),
                             "witness": f"{i}.json"})
            results = _run(cmd, tok, jobs, tmp, cfg.get("zk_bundle"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    out, failed = [], []
    for st, p in proofs:
        s = tuple(st["element"])
        if s not in where:
            out.append((st, p))
            continue
        i, r = where[s], results[where[s]]
        why = next((e for e in r["excluded"] if e["element"] == _index(s)), None) or (None if r["ok"] else r["error"])
        if why is None:
            out.append((st, {"system": "zk", "batch": i}))
        else:
            # the reason may hold private values: it stays in the prover's summary
            failed.append({"element": list(s), "kind": why["kind"], "reason": why["reason"]})
            out.append((st, {"system": "zk", "batch": i, "error": why["kind"]}))
    unproven = {tuple(f["element"]) for f in failed}
    # a bundle's time and proof size are with its first proven batch
    done = [{"op": op, "layer": layer, "elements": len(specs), "proven": sum(s not in unproven for s in specs),
             "bundle": r.get("bundle"), "seconds": r["seconds"], "proof_bytes": r.get("proof_bytes", 0)}
            for (op, layer, specs), r in zip(batches, results)]
    return out, {"elements": len(where), "proven": len(where) - len(failed), "failed": failed, "batches": done,
                 "proofs": sum(b["proof_bytes"] > 0 for b in done), "seconds": time.time() - t0}


def verify_token(run, cfg, tok, specs, roots, proofs):
    """Checks the proofs of the covered elements among `specs` (the challenge of one token) against
    statements built from public data: the challenge and `roots` (the verifier's).  proofs: the token's
    [(statement, proof)].  Returns {spec: (ok, reason)} for every covered element."""
    given = {tuple(st["element"]): p for st, p in proofs}
    out, jobs, members = {}, [], []
    for i, (op, layer, batch) in enumerate(groups(tok, specs, cfg.get("zk_caps"))):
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
        # every batch of the challenge takes its place in the bundles, with the elements the prover
        # proved; the layout is that of all its challenged elements
        job = _batch(tok, op, layer, batch, roots, os.path.join(_proofs(run, tok), f"{i}.bin"))
        job["challenge"] = job["elements"]
        job["elements"] = _elements(proven)
        job["absent"] = not proven
        jobs.append(job)
        members.append(proven)
    if any(members):
        tmp = tempfile.mkdtemp(prefix="zk_verify_")
        try:
            results = _run("verify", tok, jobs, tmp, cfg.get("zk_bundle"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        for r, batch in zip(results, members):
            for s in batch:
                out[s] = (True, "") if r["ok"] else (False, f"zero-knowledge proof rejected: {r['error']['kind']}: {r['error']['reason']}")
    return out
