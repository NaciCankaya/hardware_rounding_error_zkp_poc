"""Check a test-vector package (scripts/export_vectors.py) with this repository's placeholder verifier,
using nothing but the package: rebuild every opening from the package files, check that the
statement names the published commitments, verify it, and compare the verdict and the decoded
values with the ones the package states.

    POC_TABLES=PACKAGE/tables python PACKAGE/code/scripts/check_vectors.py PACKAGE [SET ...]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poc import layer0 as L0, placeholder, slices as S  # noqa: E402
from poc.emu import Emulator  # noqa: E402


def _rd(f, ref):
    f.seek(ref[0])
    return f.read(ref[1])


def _path(p):
    return [None if x is None else np.frombuffer(bytes.fromhex(x), "<u4") for x in p]


def opening(d, ob):
    o = {"tree": d["tree"], "group": d["group"], "start": d["start"], "count": d["count"], "key": bytes.fromhex(d["key"]),
         "chunks": [(c["index"], _rd(ob, c["bytes"]), _path(c["path"])) for c in d["chunks"]]}
    if d["shape"] == "hierarchical":
        o["rows"] = [_rd(ob, r) for r in d["rows"]] if d["rows"] else None
        t = d["top"]
        o["top"] = (t["index"], _rd(ob, t["bytes"]), _path(t["path"]))
    return o


def published_roots(pkg, run_name, token):
    pub = os.path.join(pkg, "runs", run_name, "public")
    r1 = json.load(open(os.path.join(pub, "round1.json")))
    r2 = json.load(open(os.path.join(pub, "round2.json")))["tokens"]
    w = json.load(open(os.path.join(pkg, "weights", "root.json")))
    roots = {"W": w["root"], "Wkey": w["key_commitment"], "R1": r1["root"], "R1key": r1["key_commitment"]}
    if "r0_root" in r1:
        roots.update(R0=r1["r0_root"], R0key=r1["r0_key_commitment"])
    if str(token) in r2:
        roots.update(R2=r2[str(token)]["root"], R2key=r2[str(token)]["key_commitment"])
    return roots


def check_set(pkg, name, E):
    d = os.path.join(pkg, "vectors", name)
    run_name = "honest_500" if name == "tamper" else name
    pub = os.path.join(pkg, "runs", run_name, "public")
    cfg = json.load(open(os.path.join(pub, "config.json")))
    rope = np.load(os.path.join(pub, "rope.npz"))
    C = cfg.get("context_len", 0)
    ob, vb = open(os.path.join(d, "openings.bin"), "rb"), open(os.path.join(d, "values.bin"), "rb")
    n = bad = 0
    for line in open(os.path.join(d, "elements.jsonl")):
        rec = json.loads(line)
        n += 1
        t, kind = rec["token"], rec["kind"]
        opened = [opening(o, ob) for o in rec["openings"]]
        want = published_roots(pkg, run_name, t)
        if kind == "layer0":
            want = {k: want[k] for k in ("W", "Wkey", "R1", "R1key")}
        problems = []
        if rec["roots"] != want:
            problems.append("statement roots differ from the published commitments")
        if kind == "layer0":
            tok = S.Token(S.Dims(), cfg["seq_len"], 0, rope["cos"][0], rope["sin"][0])
            tid = rec["aux"]["token_id"]
            n_in = len(L0.input_refs(tok.d, t, tid))
            statement = {"check": "layer0", "token": t, "M": cfg["seq_len"], "roots": rec["roots"]}
            proof = {"system": "placeholder-plaintext", "witness": {"inputs": opened[:n_in], "outputs": opened[n_in:], "token_id": tid}}
            ok, reason = placeholder.verify_layer0(statement, proof, tok, E, rope["cos"][t], rope["sin"][t])
            refs = L0.input_refs(tok.d, t, tid) + L0.output_refs(tok.d, t)
            n_values = n_in
        else:
            tok = S.Token(S.Dims(), cfg["seq_len"], t, rope["cos"][t - C], rope["sin"][t - C], cfg.get("r1_kv", True), C)
            spec = tuple(rec["element"])
            statement = {"token": t, "M": cfg["seq_len"], "element": rec["element"], "roots": rec["roots"]}
            proof = {"system": "placeholder-plaintext",
                     "witness": {"inputs": opened[:-1], "output": opened[-1], "aux": rec["aux"]}}
            ok, reason = placeholder.verify(statement, proof, tok, E)
            out = tok.output(spec)
            refs = tok.inputs(spec, rec["aux"]) + [(out[0], out[1], out[2], 1)]
            n_values = len(refs) - 1
        if ("accept" if ok else "reject") != rec["expected"]:
            problems.append(f"verdict {'accept' if ok else 'reject'} ({reason}), package says {rec['expected']}")
        if rec.get("inputs") is not None:
            okv, why, vals = placeholder.open_values(refs, opened, tok, rec["roots"])
            if not okv:
                problems.append(f"openings do not decode: {why}")
            else:
                for i, (v, iv) in enumerate(zip(vals[:n_values], rec["inputs"])):
                    if np.ascontiguousarray(v).tobytes() != _rd(vb, iv["values"]):
                        problems.append(f"input {i} values differ from the openings")
        if problems:
            bad += 1
            if bad <= 10:
                print(f"  {name} token {t} {rec['element']}: " + "; ".join(problems))
    print(f"{name:<24} {n:>6} vectors, {bad} problems")
    return bad


def main():
    pkg = os.path.abspath(sys.argv[1])
    sets = sys.argv[2:] or sorted(x for x in os.listdir(os.path.join(pkg, "vectors"))
                                  if os.path.isdir(os.path.join(pkg, "vectors", x)))
    E = Emulator()
    bad = sum(check_set(pkg, s, E) for s in sets)
    print("package OK" if not bad else f"{bad} vectors with problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
