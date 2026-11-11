"""Write a standalone package of test vectors for building the zero-knowledge proof: sampled elements
of real runs, each with its public statement, its opened commitments (the proof's private witness),
the decoded values, and the verdict the proof system must reach.  See PACKAGE_README below.

    python scripts/export_vectors.py OUT_DIR

Sources (runs must have been proven and verified; this script reads their proofs and recomputes
every verdict with the placeholder verifier):
    export/work/honest_500     runs/notebook re-sampled: >= 25 elements of every kind, 3 layer-0 checks
    runs/notebook_cheat         one gemm output with a flipped bit (consistent downstream)
    runs/notebook_prefix_layer0 hidden prefix, caught by layer-0 checks
    runs/notebook_kv_shared     hidden prefix, caught at the replaced token's embedding lookup
    runs/scale_ctx20k_2k        a request reading an earlier request's KV cache (R0 openings)
plus tampered copies of honest openings (vectors/tamper).
"""
import json
import os
import pickle
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poc import config, layer0 as L0, placeholder, protocol as P, slices as S  # noqa: E402
from poc.emu import Emulator  # noqa: E402

DTYPE = {S.U2.str: "bf16", S.F4.str: "f32", S.U4.str: "u32"}
SOFT_NAME = "soft"          # 6-byte record: p (BF16 bits, uint16) then l (float32), little-endian, packed


def dname(dt):
    return SOFT_NAME if dt == S.SOFT else DTYPE[np.dtype(dt).str]


class Blob:
    def __init__(self, path):
        self.f, self.n = open(path, "wb"), 0

    def put(self, b):
        b = bytes(b)
        off = self.n
        self.f.write(b)
        self.n += len(b)
        return [off, len(b)]

    def close(self):
        self.f.close()


def hexpath(path):
    return [None if p is None else np.asarray(p, "<u4").tobytes().hex() for p in path]


def opening_json(o, tok, ob):
    """One opening, with what a verifier needs to check it without this code."""
    tree, group, start, count = o["tree"], o["group"], o["start"], o["count"]
    lay = tok.layouts[tree]
    end = min(start + count, lay.n(group))
    d = {"tree": tree, "group": group, "start": start, "count": count, "end": end, "key": o["key"].hex(),
         "chunks": [{"index": c, "bytes": ob.put(b), "path": hexpath(p)} for c, b, p in o["chunks"]]}
    if "top" in o:
        d.update(shape="hierarchical", row_mode=lay.row_mode(group), leaf_bytes=lay.leaf_bytes(group),
                 group_message_len=lay.msg_len(group), group_index=lay.index[group], top_len=lay.top_len,
                 rows=[ob.put(r) for r in o["rows"]] if o["rows"] else None)
        c, b, p = o["top"]
        d["top"] = {"index": c, "bytes": ob.put(b), "path": hexpath(p)}
    else:
        d.update(shape="flat", message_len=lay.size, leaves=[list(lay.leaf(group, i)) for i in range(start, end)])
    return d


def values_json(arr, dt, size, vb):
    a = np.ascontiguousarray(arr, dtype=dt).reshape(-1)
    return {"dtype": dname(dt), "shape": [a.size // size, size] if dt != S.SOFT else [a.size], "values": vb.put(a.tobytes())}


def element_record(run_name, cfg, statement, proof, tok, E, ob, vb):
    w, spec = proof["witness"], tuple(statement["element"])
    aux = w.get("aux")
    out = tok.output(spec)
    in_refs = tok.inputs(spec, aux)
    refs = in_refs + [(out[0], out[1], out[2], 1)]
    ok, reason = placeholder.verify(statement, proof, tok, E)
    opened = w["inputs"] + [w["output"]]
    rec = {"set": run_name, "kind": spec[0], "element": list(spec), "token": statement["token"],
           "M": cfg["seq_len"], "context": cfg.get("context_len", 0), "roots": statement["roots"],
           "aux": aux, "expected": "accept" if ok else "reject", "reason": reason,
           "openings": [opening_json(o, tok, ob) for o in opened]}
    if spec[0] == "rope":
        rec["rope_row"] = statement["token"] - cfg.get("context_len", 0)
    okv, why, vals = placeholder.open_values(refs, opened, tok, statement["roots"])
    if okv:
        rec["inputs"] = []
        for (tree, group, start, count), v in zip(in_refs, vals[:-1]):
            n, dt, size = tok.groups[tree][group]
            rec["inputs"].append({"tree": tree, "group": group, "start": start, "count": count, **values_json(v, dt, size, vb)})
        n, dt, size = tok.groups[out[0]][out[1]]
        got = vals[-1].reshape(-1)[out[3]:out[3] + out[4]]
        rec["output"] = {"tree": out[0], "group": out[1], "leaf": out[2], "offset": out[3], "n_values": out[4],
                         "dtype": dname(dt), "committed": vb.put(np.ascontiguousarray(got).tobytes())}
        try:
            rec["output"]["relation"] = vb.put(np.ascontiguousarray(tok.compute(E, spec, vals[:-1], aux), dtype=dt).tobytes())
        except AssertionError as e:
            rec["output"]["relation"], rec["output"]["relation_error"] = None, str(e)
    else:
        rec["inputs"] = rec["output"] = None
    return rec


def layer0_record(run_name, cfg, statement, proof, tok0, E, rope, ob, vb):
    w, j, d = proof["witness"], statement["token"], tok0.d
    tid = int(w["token_id"])
    ok, reason = placeholder.verify_layer0(statement, proof, tok0, E, rope["cos"][j], rope["sin"][j])
    in_refs, out_refs = L0.input_refs(d, j, tid), L0.output_refs(d, j)
    opened = w["inputs"] + w["outputs"]
    rec = {"set": run_name, "kind": "layer0", "element": ["layer0", j], "token": j, "M": cfg["seq_len"], "context": 0,
           "roots": statement["roots"], "aux": {"token_id": tid}, "expected": "accept" if ok else "reject",
           "reason": reason, "rope_row": j, "openings": [opening_json(o, tok0, ob) for o in opened]}
    okv, why, vals = placeholder.open_values(in_refs + out_refs, opened, tok0, statement["roots"])
    if okv:
        rec["inputs"] = [{"tree": r[0], "group": r[1], "start": r[2], "count": r[3],
                          **values_json(v, tok0.groups[r[0]][r[1]][1], tok0.groups[r[0]][r[1]][2], vb)}
                         for r, v in zip(in_refs, vals[:len(in_refs)])]
        k, v = L0.compute(E, d, tok0.M, tid, vals[:len(in_refs)], rope["cos"][j], rope["sin"][j])
        got = np.stack([x.reshape(-1) for x in vals[len(in_refs):]])
        rec["output"] = {"refs": [list(r) for r in out_refs], "dtype": "bf16", "shape": list(got.shape),
                         "committed": vb.put(np.ascontiguousarray(got, np.uint16).tobytes()),
                         "relation": vb.put(np.ascontiguousarray(np.concatenate([k, v]), np.uint16).tobytes())}
    else:
        rec["inputs"] = rec["output"] = None
    return rec


def _token(run, cfg, t):
    rope = np.load(os.path.join(run, "public", "rope.npz"))
    C = cfg.get("context_len", 0)
    return S.Token(S.Dims(), cfg["seq_len"], t, rope["cos"][t - C], rope["sin"][t - C], cfg.get("r1_kv", True), C)


def export_run(run, name, out, E, pick=None, layer0_pick=None):
    """pick(record-less filter): (statement, ok) -> keep?  None keeps everything."""
    cfg = P.load(run, "config.json")
    d = os.path.join(out, "vectors", name)
    os.makedirs(d, exist_ok=True)
    ob, vb = Blob(os.path.join(d, "openings.bin")), Blob(os.path.join(d, "values.bin"))
    n = {"accept": 0, "reject": 0}
    with open(os.path.join(d, "elements.jsonl"), "w") as f:
        for t in P.load(run, "challenge2.json")["elements"]:
            tok = _token(run, cfg, int(t))
            proofs = pickle.load(open(os.path.join(run, "proofs", f"token_{t}.pkl"), "rb"))
            for statement, proof in proofs:
                if pick and not pick(tok, statement, proof, E):
                    continue
                rec = element_record(name, cfg, statement, proof, tok, E, ob, vb)
                n[rec["expected"]] += 1
                f.write(json.dumps(rec) + "\n")
        l0 = os.path.join(run, "proofs", "layer0.pkl")
        if os.path.exists(l0):
            rope = np.load(os.path.join(run, "public", "rope.npz"))
            tok0 = _token(run, cfg, 0)
            for statement, proof in pickle.load(open(l0, "rb")):
                if layer0_pick and not layer0_pick(tok0, statement, proof, E, rope):
                    continue
                rec = layer0_record(name, cfg, statement, proof, tok0, E, rope, ob, vb)
                n[rec["expected"]] += 1
                f.write(json.dumps(rec) + "\n")
    ob.close()
    vb.close()
    pub = os.path.join(out, "runs", name, "public")
    os.makedirs(pub, exist_ok=True)
    for fn in os.listdir(os.path.join(run, "public")):
        shutil.copy(os.path.join(run, "public", fn), pub)
    print(f"{name}: {n['accept']} accept, {n['reject']} reject")
    return n


def _fails(tok, statement, proof, E):
    return not placeholder.verify(statement, proof, tok, E)[0]


def failing_plus(per_kind):
    """Every failing element, plus the first `per_kind` passing ones of each kind."""
    seen = {}

    def pick(tok, statement, proof, E):
        if _fails(tok, statement, proof, E):
            return True
        k = statement["element"][0]
        seen[k] = seen.get(k, 0) + 1
        return seen[k] <= per_kind
    return pick


def layer0_failing_plus(n_pass):
    """Every failing layer-0 check, plus the first n_pass passing ones."""
    seen = [0]

    def pick(tok0, statement, proof, E, rope):
        j = statement["token"]
        if not placeholder.verify_layer0(statement, proof, tok0, E, rope["cos"][j], rope["sin"][j])[0]:
            return True
        seen[0] += 1
        return seen[0] <= n_pass
    return pick


def reads_r0(per_kind):
    """Elements that open the earlier request's commitment R0, up to per_kind of each kind."""
    seen = {}

    def pick(tok, statement, proof, E):
        w = proof["witness"]
        if not any(o["tree"] == "R0" for o in w["inputs"] + [w["output"]]):
            return False
        k = statement["element"][0]
        seen[k] = seen.get(k, 0) + 1
        return seen[k] <= per_kind
    return pick


def tamper_set(run, out, E):
    """Honest openings with one thing changed; every one must be rejected."""
    cfg = P.load(run, "config.json")
    d = os.path.join(out, "vectors", "tamper")
    os.makedirs(d, exist_ok=True)
    ob, vb = Blob(os.path.join(d, "openings.bin")), Blob(os.path.join(d, "values.bin"))
    flip = lambda b, i=0: b[:i] + bytes([b[i] ^ 1]) + b[i + 1:]
    kinds_done, n = set(), 0
    with open(os.path.join(d, "elements.jsonl"), "w") as f:
        for t in P.load(run, "challenge2.json")["elements"]:
            tok = _token(run, cfg, int(t))
            for statement, proof in pickle.load(open(os.path.join(run, "proofs", f"token_{t}.pkl"), "rb")):
                kind = statement["element"][0]
                if kind in kinds_done:
                    continue
                kinds_done.add(kind)
                w = proof["witness"]
                cases = []
                for i, o in enumerate(w["inputs"] + [w["output"]]):
                    where = f"opening {i} ({o['tree']}:{o['group']})"
                    c, b, p = o["chunks"][0]
                    cases.append((f"one bit of a chunk, {where}", i, dict(o, chunks=[(c, flip(b), p)] + o["chunks"][1:])))
                    k = next((x for x in range(len(p)) if p[x] is not None), None)
                    if k is not None:
                        p2 = list(p)
                        p2[k] = np.asarray(p2[k], np.uint32).copy()
                        p2[k][0] ^= 1
                        cases.append((f"one bit of a path sibling, {where}", i, dict(o, chunks=[(c, b, p2)] + o["chunks"][1:])))
                    cases.append((f"a different key, {where}", i, dict(o, key=bytes(32))))
                    if o.get("rows"):
                        cases.append((f"one bit of a weight row, {where}", i, dict(o, rows=[flip(o["rows"][0])] + o["rows"][1:])))
                    if o.get("top"):
                        tc, tb, tp = o["top"]
                        cases.append((f"one bit of the tensor-digest chunk, {where}", i, dict(o, top=(tc, flip(tb), tp))))
                for what, i, o2 in cases:
                    opened = w["inputs"] + [w["output"]]
                    opened[i] = o2
                    w2 = {**w, "inputs": opened[:-1], "output": opened[-1]}
                    proof2 = {**proof, "witness": w2}
                    ok, reason = placeholder.verify(statement, proof2, tok, E)
                    assert not ok, (kind, what)
                    rec = {"set": "tamper", "kind": kind, "element": statement["element"], "token": statement["token"],
                           "M": cfg["seq_len"], "context": 0, "roots": statement["roots"], "aux": w.get("aux"),
                           "expected": "reject", "reason": reason, "tamper": what,
                           "openings": [opening_json(o, tok, ob) for o in opened], "inputs": None, "output": None}
                    f.write(json.dumps(rec) + "\n")
                    n += 1
    ob.close()
    vb.close()
    print(f"tamper: {n} reject")
    return n


PACKAGE_README = os.path.join(ROOT, "scripts", "vectors_README.md")


def main():
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    E = Emulator()
    r = lambda name: os.path.join(ROOT, "runs", name)
    work = os.path.join(ROOT, "export", "work", "honest_500")
    counts = {
        "honest_500": export_run(work, "honest_500", out, E),
        "cheat_gemm_bitflip": export_run(r("notebook_cheat"), "cheat_gemm_bitflip", out, E, failing_plus(3)),
        "hidden_prefix_layer0": export_run(r("notebook_prefix_layer0"), "hidden_prefix_layer0", out, E, failing_plus(3),
                                           layer0_failing_plus(2)),
        "hidden_prefix_kv_shared": export_run(r("notebook_kv_shared"), "hidden_prefix_kv_shared", out, E, failing_plus(3)),
        "cached_context_r0": export_run(r("scale_ctx20k_2k"), "cached_context_r0", out, E, reads_r0(40)),
    }
    counts["tamper"] = {"accept": 0, "reject": tamper_set(work, out, E)}
    # public weights commitment, tables, code
    os.makedirs(os.path.join(out, "weights"), exist_ok=True)
    shutil.copy(os.path.join(ROOT, "runs", "weights_qwen3_4b", "root.json"), os.path.join(out, "weights", "root.json"))
    tdir = os.path.join(out, "tables", "H100")
    os.makedirs(tdir, exist_ok=True)
    for line in open(os.path.join(config.DATA, "h100_tables.sha256")):
        if line.strip() and not line.startswith("#"):
            name = line.split()[1]
            dst = os.path.join(tdir, name)
            if not os.path.exists(dst):
                shutil.copy(os.path.join(config.TABLES, "H100", name), dst)
    code = os.path.join(out, "code")
    if os.path.exists(code):
        shutil.rmtree(code)
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.split()
    for fn in files:
        if fn.startswith("runs/") or fn == "poc.ipynb":
            continue
        os.makedirs(os.path.dirname(os.path.join(code, fn)) or code, exist_ok=True)
        shutil.copy(os.path.join(ROOT, fn), os.path.join(code, fn))
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    with open(os.path.join(code, "SNAPSHOT.txt"), "w") as f:
        f.write(f"Snapshot of https://github.com/NaciCankaya/hardware_rounding_error_zkp_poc, based on commit {head}"
                + (" plus the uncommitted changes below.\n\n" + dirty + "\n" if dirty else ".\n"))
    for src, dst in ((work, "honest_500"), (os.path.join(ROOT, "runs", "weights_qwen3_4b"), "weights_qwen3_4b")):
        target = os.path.join(code, "runs", dst)
        shutil.copytree(src, target, ignore=shutil.ignore_patterns("logs", "proofs"))
    table = "| set | accept | reject |\n|---|---|---|\n" + "".join(
        f"| `{k}` | {v['accept']:,} | {v['reject']:,} |\n" for k, v in counts.items())
    open(os.path.join(out, "README.md"), "w").write(open(PACKAGE_README).read().replace("<!-- COUNTS -->", table.rstrip()))
    with open(os.path.join(out, "vectors", "summary.json"), "w") as f:
        json.dump(counts, f, indent=1)
    files = sorted(os.path.relpath(os.path.join(dp, fn), out) for dp, _, fns in os.walk(out) for fn in fns
                   if fn != "SHA256SUMS" and "__pycache__" not in dp)
    sums = subprocess.run(["sha256sum", *files], cwd=out, capture_output=True, text=True, check=True).stdout
    open(os.path.join(out, "SHA256SUMS"), "w").write(sums)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
