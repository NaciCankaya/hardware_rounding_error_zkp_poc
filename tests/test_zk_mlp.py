"""Zero-knowledge proofs of the MLP elements (poc/zk.py, zk/) on the test-vector package
(scripts/export_vectors.py; POC_VECTORS: the extracted package directory).  The covered elements of a set are batched
per token as the protocol batches them, proven by zk.prove_token from witnesses rebuilt from the package's openings
(the shape Prover.prove makes), and verified by zk.verify_token from public data; verdicts must be the package's.
No GPU, no model checkpoint, no emulator.

  - honest_500: every covered element is checked as the prover checks it (`poc-zk check`) and the elements outside the
    circuits' scope are reported; the first batch of every operation per token is proven and verified (POC_ZK_FULL=1:
    every batch)
  - cheat_gemm_bitflip: the flipped gate output gets no accepted proof, the other elements do
  - tamper: no tampered opening of a covered element gets an accepted proof
  - the verifier rejects a wrong root, a regrouped batch, a proof replayed for other elements, a plaintext proof
  - batches share proofs in bundles: fewer proofs than batches, and a proof is rejected for other bundles, for a
    bundle without one of its batches, and in place of another bundle's
  - protocol.verify on a run directory of zero-knowledge proofs (no placeholder element in it: the emulator is
    stubbed, and so is the RoPE table check, which needs torch)

Also: poc-zk's layouts of R2 and W are the PoC's, with and without the key and value rows in R2 (needs only the
binary).  Needs zk/target/release/poc-zk (or POC_ZK); skipped without it or without the package.

    POC_VECTORS=build/vectors/zk_poc_vectors_Qwen3-4B_H100 python -m pytest -s tests/test_zk_mlp.py
"""
import collections
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poc import config, placeholder, protocol, zk  # noqa: E402
from poc import slices as S  # noqa: E402

PKG = config.VECTORS
ALONE = {"rows": 0, "parts": 1}        # zk_bundle: one proof per batch
FULL = bool(os.environ.get("POC_ZK_FULL"))
needs_zk = pytest.mark.skipif(not os.path.exists(config.ZK), reason="needs the poc-zk binary (zk/)")
needs_vectors = pytest.mark.skipif(not (PKG and os.path.isdir(os.path.join(PKG, "vectors")) and os.path.exists(config.ZK)),
                                   reason="needs the test-vector package (POC_VECTORS) and the poc-zk binary (zk/)")


def _rd(f, ref):
    f.seek(ref[0])
    return f.read(ref[1])


def _path(p):
    return [None if x is None else np.frombuffer(bytes.fromhex(x), "<u4") for x in p]


def _opening(d, ob):
    """An opening of the package as b3commit.open_hier makes it (scripts/check_vectors.py)."""
    o = {"tree": d["tree"], "group": d["group"], "start": d["start"], "count": d["count"], "key": bytes.fromhex(d["key"]),
         "chunks": [(c["index"], _rd(ob, c["bytes"]), _path(c["path"])) for c in d["chunks"]]}
    if d["shape"] == "hierarchical":
        o["rows"] = [_rd(ob, r) for r in d["rows"]] if d["rows"] else None
        t = d["top"]
        o["top"] = (t["index"], _rd(ob, t["bytes"]), _path(t["path"]))
    return o


def _nans(values):
    """The number of NaN patterns among BF16 values."""
    v = np.asarray(values, np.uint16)
    return int(np.count_nonzero(((v & 0x7F80) == 0x7F80) & ((v & 0x7F) != 0)))


class Set:
    """One set of the package: its covered elements per token, each with its statement and the placeholder's proof
    (the witness zk.prove_token takes), as Prover.prove makes them."""

    def __init__(self, name):
        self.name, run = name, "honest_500" if name == "tamper" else name
        pub = os.path.join(PKG, "runs", run, "public")
        self.pub = pub
        self.cfg = json.load(open(os.path.join(pub, "config.json")))
        self.rope = np.load(os.path.join(pub, "rope.npz"))
        r2 = json.load(open(os.path.join(pub, "round2.json")))["tokens"]
        w = json.load(open(os.path.join(PKG, "weights", "root.json")))
        r1 = json.load(open(os.path.join(pub, "round1.json")))
        r0 = {"R0": r1["r0_root"], "R0key": r1["r0_key_commitment"]} if "r0_root" in r1 else {}
        self.roots = {int(t): {"W": w["root"], "Wkey": w["key_commitment"], "R1": r1["root"], "R1key": r1["key_commitment"], **r0,
                               "R2": r2[t]["root"], "R2key": r2[t]["key_commitment"]} for t in r2}
        self.toks, self.tokens = {}, collections.defaultdict(list)
        d = os.path.join(PKG, "vectors", name)
        ob, vb = open(os.path.join(d, "openings.bin"), "rb"), open(os.path.join(d, "values.bin"), "rb")
        for line in open(os.path.join(d, "elements.jsonl")):
            rec = json.loads(line)
            if rec["kind"] == "layer0" or zk.operation(self.tok(rec["token"]), tuple(rec["element"])) is None:
                continue
            opened = [_opening(o, ob) for o in rec["openings"]]
            statement = {"token": rec["token"], "M": self.cfg["seq_len"], "element": rec["element"], "roots": rec["roots"]}
            proof = placeholder.prove(statement, {"inputs": opened[:-1], "output": opened[-1], "aux": rec["aux"]})
            rec["input_values"] = [np.frombuffer(_rd(vb, i["values"]), "<u2") for i in rec["inputs"] or []]
            self.tokens[rec["token"]].append((statement, proof, rec))

    def tok(self, t):
        if t not in self.toks:
            C = self.cfg.get("context_len", 0)
            self.toks[t] = S.Token(S.Dims(), self.cfg["seq_len"], t, self.rope["cos"][t - C], self.rope["sin"][t - C],
                                   self.cfg.get("r1_kv", True), C)
        return self.toks[t]

    def prove(self, run, t, items, cfg=None, cmd="prove"):
        """zk.prove_token on these elements of token t; returns its proofs and summary."""
        return zk.prove_token(run, cfg or self.cfg, self.tok(t), [(st, p) for st, p, _ in items], cmd)

    def verify(self, run, t, proofs, cfg=None, roots=None):
        """zk.verify_token with the published roots; {spec: (ok, reason)}."""
        return zk.verify_token(run, cfg or self.cfg, self.tok(t), [st["element"] for st, _ in proofs], roots or self.roots[t], proofs)


def _first_batches(s, t, items, every=FULL):
    """The elements of the first batch of every operation (every batch with `every`), in challenge order."""
    keep, seen = set(), set()
    for op, _, specs in zk.groups(s.tok(t), [st["element"] for st, _, _ in items], s.cfg.get("zk_caps")):
        if every or op not in seen:
            seen.add(op)
            keep.update(specs)
    return [it for it in items if tuple(it[0]["element"]) in keep]


@needs_zk
@pytest.mark.parametrize("r1_kv", [True, False])
def test_layouts(r1_kv, tmp_path):
    """poc-zk accepts the PoC's layouts of R2 and W (with and without the key and value rows in R2), and rejects
    another index: its formulas are the PoC's."""
    d = S.Dims()
    zero = np.zeros(d.head_dim, np.uint16)
    roots = {k: "00" * 32 for k in ("W", "Wkey", "R2", "R2key", "R1", "R1key")}
    for t in (0, 77, 499):
        tok = S.Token(d, 500, t, zero, zero, r1_kv)
        specs = [("rms", l, 2) for l in (0, 35)] + [("gemm", l, p, 5) for l in (0, 35) for p in ("gate", "up", "down")]
        specs += [(k, l, 9) for l in (0, 35) for k in ("silu", "mul")] + [("res", l, 2, 9) for l in (0, 34)]
        specs += [("rms", l, 1) for l in (0, 35)] + [("gemm", l, p, 5) for l in (0, 35) for p in ("q", "k", "o")]
        specs += [("qk_norm", l, w, 7) for l in (0, 35) for w in ("q", "k")] + [("res", l, 1, 9) for l in (0, 1, 35)]
        specs += [("gemm", l, "v", n) for l in (0, 35) for n in (5, 1023)] + [("fa2_score", l, h, n) for l in (0, 35) for h in (0, 31) for n in sorted({0, t})]
        specs += [("rope", l, w, j) for l in (0, 35) for w, j in (("q", 3), ("q", 67), ("q", 4095), ("k", 5), ("k", 1023))]
        specs += [("fa2_state", l, h, j) for l in (0, 35) for h in (0, 31) for j in sorted({0, t // 64})]
        specs += [("fa2_soft", l, h, n) for l in (0, 35) for h in (0, 31) for n in sorted({0, t})]
        specs += [("fa2_norm", l, h) for l in (0, 35) for h in (0, 31)]
        specs += [("fa2_value", l, h, b) for l in (0, 35) for h in (0, 31) for b in sorted({0, t // 16})]
        batches = [{**zk._batch(tok, op, layer, ss, roots, "none.bin"), "witness": "none.json"} for op, layer, ss in zk.groups(tok, specs)]
        bad = json.loads(json.dumps(batches))
        for b in bad:
            g = next(iter(b["layout"]["index"]["R2"]))
            b["layout"]["index"]["R2"][g] += 1
        # R1's leaves two bytes further, and R1 of another length
        flat = [b for b in json.loads(json.dumps(batches)) if b["layout"]["flat"]]
        assert bool(flat) == r1_kv
        for b in flat[::2]:
            b["layout"]["flat"]["R1"]["leaves"][-1][2] += 2
        for b in flat[1::2]:
            b["layout"]["flat"]["R1"]["bytes"] += 1024
        bad += flat
        res = zk._run("check", tok, batches + bad, str(tmp_path))
        kinds = [r["error"]["kind"] for r in res]
        assert kinds == ["opening"] * len(batches) + ["statement"] * len(bad), [r["error"] for r in res]


@pytest.fixture(scope="module")
def honest():
    return Set("honest_500")


@pytest.fixture(scope="module")
def out_of_scope(honest, tmp_path_factory):
    """`poc-zk check` on every covered element of honest_500: {(token, spec): failure} of those outside the
    circuits' scope."""
    run, found, n, kinds = str(tmp_path_factory.mktemp("check")), {}, 0, collections.Counter()
    for t, items in honest.tokens.items():
        _, summary = honest.prove(run, t, items, cmd="check")
        n += summary["elements"]
        for f in summary["failed"]:
            kinds[f["kind"]] += 1
            found[t, tuple(f["element"])] = f
    recs = {(t, tuple(st["element"])): rec for t, items in honest.tokens.items() for st, _, rec in items}
    print(f"\nhonest_500: {n} covered elements, {len(found)} outside the circuits' scope")
    by_op = collections.Counter(zk.operation(honest.tok(t), s)[0] for t, s in found)
    print("  by operation: " + ", ".join(f"{k} {v}" for k, v in sorted(by_op.items())))
    for (t, s), f in sorted(found.items(), key=str):
        rec = recs[t, s]
        where = []
        for i, v in zip(rec["inputs"], rec["input_values"]):
            if _nans(v):
                where.append(f"{i['tree']}:{i['group']} {_nans(v)} of {v.size} values NaN")
        print(f"  token {t} {list(s)}: {f['reason']}" + (f" [{'; '.join(where)}]" if where else ""))
    assert set(kinds) <= {"out_of_scope"}, f"honest elements failing the prover's checks: {kinds}"
    return found


@needs_vectors
def test_honest_scope(out_of_scope):
    """Reports (above) the honest elements outside the circuits' scope; none fails otherwise."""
    assert isinstance(out_of_scope, dict)


@needs_vectors
def test_honest(honest, out_of_scope, tmp_path):
    run, rows = str(tmp_path), []
    for t, items in honest.tokens.items():
        items = _first_batches(honest, t, items)
        proofs, summary = honest.prove(run, t, items)
        assert all("witness" not in p for st, p in proofs), "a covered element's witness is left in the proofs"
        assert not any(n.startswith("zk_") for n in os.listdir(os.path.join(run, "private"))), "job files left behind"
        t0 = time.time()
        res = honest.verify(run, t, proofs)
        dt = time.time() - t0
        for st, _, rec in items:
            s = tuple(st["element"])
            want = rec["expected"] == "accept" and (t, s) not in out_of_scope
            assert res[s][0] == want, (s, res[s])
        # one proof per bundle: its time and size are with its first proven batch
        bundles = collections.defaultdict(list)
        for b in summary["batches"]:
            if b["proven"]:
                bundles[b["bundle"]].append(b)
        assert summary["proofs"] == len(bundles) == len(os.listdir(os.path.join(run, "proofs", f"zk_{t}")))
        for bs in bundles.values():
            rows.append((t, len(bs), sum(b["proven"] for b in bs), sum(b["seconds"] for b in bs), sum(b["proof_bytes"] for b in bs),
                         dt / len(bundles)))
        shutil.rmtree(os.path.join(run, "proofs", f"zk_{t}"))     # 11 MB and more per bundle
    print(f"\n{'token':<6} {'proofs':>7} {'batches':>8} {'elements':>9} {'prove s/proof (median, range)':>30} {'verify s/proof':>15} {'proof MB':>9}")
    for t in sorted({x[0] for x in rows}):
        r = [x for x in rows if x[0] == t]
        secs = [x[3] for x in r]
        print(f"{t:<6} {len(r):>7} {sum(x[1] for x in r):>8} {sum(x[2] for x in r):>9} "
              f"{f'{np.median(secs):.1f} ({min(secs):.1f}-{max(secs):.1f})':>30} "
              f"{np.mean([x[5] for x in r]):>15.2f} {np.mean([x[4] for x in r]) / 1e6:>9.1f}")


@needs_vectors
def test_relative_run_path(honest, tmp_path, monkeypatch):
    """A relative run path, as in `python -m poc.cli prove runs/x`: the verifier finds the proofs the prover wrote."""
    monkeypatch.chdir(tmp_path)
    t = sorted(honest.tokens)[0]
    items = [it for it in honest.tokens[t] if it[0]["element"][0] == "silu"][:2]
    proofs, summary = honest.prove("run", t, items)
    assert summary["proven"] == len(items) and summary["proofs"] == len(os.listdir(os.path.join("run", "proofs", f"zk_{t}"))) >= 1
    assert all(ok for ok, _ in honest.verify("run", t, proofs).values())


@needs_vectors
def test_cheat_gemm_bitflip(tmp_path):
    s, run = Set("cheat_gemm_bitflip"), str(tmp_path)
    flipped = ("gemm", 5, "gate", 1234)
    seen = False
    for t, items in s.tokens.items():
        proofs, _ = s.prove(run, t, items)
        res = s.verify(run, t, proofs)
        for st, _, rec in items:
            spec = tuple(st["element"])
            assert res[spec][0] == (rec["expected"] == "accept"), (spec, res[spec])
            seen |= spec == flipped
            if spec == flipped:
                print(f"\n{list(spec)}: {res[spec][1]}")
    assert seen


@needs_vectors
@pytest.mark.parametrize("name", ["hidden_prefix_layer0", "hidden_prefix_kv_shared", "cached_context_r0"])
def test_other_sets(name, tmp_path):
    """Every covered element of the package's other sets: accepted exactly where the package says so."""
    s, run, n = Set(name), str(tmp_path), collections.Counter()
    for t, items in s.tokens.items():
        proofs, _ = s.prove(run, t, items)
        res = s.verify(run, t, proofs)
        for st, _, rec in items:
            spec = tuple(st["element"])
            assert res[spec][0] == (rec["expected"] == "accept"), (spec, res[spec], rec.get("reason"))
            n[zk.operation(s.tok(t), spec)[0], rec["expected"]] += 1
    print(f"\n{name}: {dict(n)}")
    assert n


@needs_vectors
def test_tamper(tmp_path):
    s, run = Set("tamper"), str(tmp_path)
    kinds = collections.Counter()
    for t, items in s.tokens.items():
        for item in items:
            proofs, summary = s.prove(run, t, [item])
            ok, reason = s.verify(run, t, proofs)[tuple(item[0]["element"])]
            assert not ok, (item[0]["element"], item[2]["reason"])
            kinds[reason.split(":")[1].strip() if reason.startswith("not proven") else "rejected"] += 1
    print(f"\ntamper: {sum(kinds.values())} covered vectors, none accepted: {dict(kinds)}")


@needs_vectors
def test_verifier_rejects(honest, tmp_path):
    """Proofs of honest elements, checked against statements they are not for; one proof per batch."""
    run = str(tmp_path)
    alone = {**honest.cfg, "zk_bundle": ALONE}
    t, other = sorted(honest.tokens)
    items = [it for it in honest.tokens[t] if zk.operation(honest.tok(t), tuple(it[0]["element"]))[0] in ("silu", "res")]
    g = zk.groups(honest.tok(t), [it[0]["element"] for it in items])
    first = [ss for op, _, ss in g if op == "silu"][:2] + [ss for op, _, ss in g if op == "res"][:1]
    items = [it for it in items if any(tuple(it[0]["element"]) in ss for ss in first)]
    proofs, _ = honest.prove(run, t, items, cfg=alone)
    specs = [tuple(st["element"]) for st, _ in proofs]
    assert all(ok for ok, _ in honest.verify(run, t, proofs, cfg=alone).values())

    # the other token's R2 root
    assert not any(ok for ok, _ in honest.verify(run, t, proofs, cfg=alone, roots=honest.roots[other]).values())

    # the verifier's batches are not the prover's: one layer's gate elements, proven in batches of 4
    layers = collections.Counter(st["element"][1] for st, _, _ in honest.tokens[t] if st["element"][2] == "gate")
    gate = [it for it in honest.tokens[t] if it[0]["element"][:3] == ["gemm", layers.most_common(1)[0][0], "gate"]]
    small = {"gate": 4}
    proofs2, _ = honest.prove(os.path.join(run, "small"), t, gate, cfg={**alone, "zk_caps": small})
    res = honest.verify(os.path.join(run, "small"), t, proofs2, cfg=alone)
    gspecs = [tuple(st["element"]) for st, _ in proofs2]
    prover, verifier = zk.groups(honest.tok(t), gspecs, small), zk.groups(honest.tok(t), gspecs)
    pi = {s: i for i, (_, _, ss) in enumerate(prover) for s in ss}
    vi = {s: i for i, (_, _, ss) in enumerate(verifier) for s in ss}
    # accepted: the elements the verifier keeps in its batch are the prover's batch of that index
    same = {s for s in gspecs if pi[s] == vi[s] and prover[pi[s]][2] == [x for x in verifier[vi[s]][2] if pi[x] == vi[x]]}
    assert len(prover) > len(verifier) and any(not ok for ok, _ in res.values())
    assert all(res[s][0] == (s in same) for s in gspecs), res
    # with bundles, the prover's batches of 4 share proofs, and the verifier's one batch is none of them
    proofs3, summary = honest.prove(os.path.join(run, "small_bundles"), t, gate, cfg={**honest.cfg, "zk_caps": small})
    assert summary["proofs"] < len(prover)
    assert not any(ok for ok, _ in honest.verify(os.path.join(run, "small_bundles"), t, proofs3).values())

    # a proof replayed for the elements of another batch of the same operation
    batches = zk.groups(honest.tok(t), specs)
    a, b = [i for i, (op, _, _) in enumerate(batches) if op == "silu"][:2]
    d = os.path.join(run, "proofs", f"zk_{t}")
    shutil.copy(os.path.join(d, f"{a}.bin"), os.path.join(d, f"{b}.bin"))
    res = honest.verify(run, t, proofs, cfg=alone)
    assert not any(res[s][0] for s in batches[b][2]) and all(res[s][0] for s in batches[a][2])

    # the placeholder's plaintext proof for a covered element, and a proof that names another batch
    plain = [(st, p if tuple(st["element"]) != batches[a][2][0] else items[specs.index(batches[a][2][0])][1]) for st, p in proofs]
    res = honest.verify(run, t, plain, cfg=alone)
    assert "not one" in res[batches[a][2][0]][1] and not any(res[s][0] for s in batches[a][2])
    moved = [(st, {**p, "batch": b} if tuple(st["element"]) == batches[a][2][0] else p) for st, p in proofs]
    res = honest.verify(run, t, moved, cfg=alone)
    assert "names batch" in res[batches[a][2][0]][1]


@needs_vectors
def test_bundles(honest, out_of_scope, tmp_path):
    """Batches share proofs: fewer proofs than batches, accepted as formed from the challenge, and rejected for
    other bundles, without one of a bundle's batches, and in place of another bundle's."""
    run = str(tmp_path)
    t = sorted(honest.tokens)[0]
    tok = honest.tok(t)
    # a few layers' covered elements: every operation the token has there, several bundles
    layers = sorted({st["element"][1] for st, _, _ in honest.tokens[t]})[:3]
    items = [it for it in honest.tokens[t] if it[0]["element"][1] in layers and zk.operation(tok, tuple(it[0]["element"]))
             and (t, tuple(it[0]["element"])) not in out_of_scope]
    caps = {**honest.cfg, "zk_bundle": {"rows": 1024, "parts": 6}}
    proofs, summary = honest.prove(run, t, items, cfg=caps)
    batches = zk.groups(tok, [st["element"] for st, _ in proofs])
    d = os.path.join(run, "proofs", f"zk_{t}")
    files = sorted(os.listdir(d), key=lambda f: int(f.split(".")[0]))
    firsts = sorted({b["bundle"] for b in summary["batches"]})
    assert files == [f"{i}.bin" for i in firsts] and 1 < len(files) < len(batches), (files, len(batches))
    print(f"\ntoken {t}, layers {layers}: {len(items)} elements in {len(batches)} batches, {len(files)} proofs, "
          f"{sum(os.path.getsize(os.path.join(d, f)) for f in files) / 1e6:.0f} MB")
    assert all(ok for ok, _ in honest.verify(run, t, proofs, cfg=caps).values())

    # other bundles than the prover's.  One proof per batch: a proof is accepted only for a bundle of one batch,
    # which is the same bundle.  The default caps: larger bundles
    member = collections.defaultdict(list)
    for i, b in enumerate(summary["batches"]):
        member[b["bundle"]].append(i)
    single = {s for k in firsts if len(member[k]) == 1 for s in batches[k][2]}
    res = honest.verify(run, t, proofs, cfg={**honest.cfg, "zk_bundle": ALONE})
    assert all(res[s][0] == (s in single) for s in res) and len(single) < len(res)
    assert not all(ok for ok, _ in honest.verify(run, t, proofs).values())

    # a prover that says it could not prove a batch which is in the proof: the bundle is not the verifier's
    first = next(k for k in firsts if len(member[k]) > 1)
    dropped = set(batches[member[first][-1]][2])
    hidden = [(st, {**p, "error": "relation: withheld"} if tuple(st["element"]) in dropped else p) for st, p in proofs]
    res = honest.verify(run, t, hidden, cfg=caps)
    inside = {s for i in member[first] for s in batches[i][2]}
    assert not any(res[s][0] for s in inside) and all(res[s][0] for s in res if s not in inside)

    # a bundle's proof in place of another's
    a, b = (os.path.join(d, f"{k}.bin") for k in firsts[:2])
    shutil.copy(a, b)
    res = honest.verify(run, t, proofs, cfg=caps)
    second = {s for i in member[firsts[1]] for s in batches[i][2]}
    assert not any(res[s][0] for s in second) and all(res[s][0] for s in res if s not in second)


@needs_vectors
def test_protocol_verify(honest, out_of_scope, tmp_path, monkeypatch):
    """protocol.verify on a run of proven MLP elements: every one checked by poc-zk, none by the placeholder."""
    run = str(tmp_path)
    os.makedirs(os.path.join(run, "public"))
    cfg = {**honest.cfg, "weights_dir": os.path.join(PKG, "weights")}
    json.dump(cfg, open(os.path.join(run, "public", "config.json"), "w"))
    for f in ("round1.json", "round2.json", "challenge1.json", "rope.npz"):
        shutil.copy(os.path.join(honest.pub, f), os.path.join(run, "public", f))
    elements = {}
    for t, items in honest.tokens.items():
        items = [it for it in _first_batches(honest, t, items, every=False) if zk.operation(honest.tok(t), tuple(it[0]["element"]))[0] in ("silu", "mul", "rms")]
        items = [it for it in items if (t, tuple(it[0]["element"])) not in out_of_scope]
        proofs, _ = honest.prove(run, t, items)
        elements[str(t)] = [st["element"] for st, _ in proofs]
        pickle.dump(proofs, open(os.path.join(run, "proofs", f"token_{t}.pkl"), "wb"))
    json.dump({"elements": elements, "layer0_tokens": []}, open(os.path.join(run, "public", "challenge2.json"), "w"))
    monkeypatch.setattr("poc.emu.Emulator", lambda *a, **k: None)          # no placeholder element to check
    monkeypatch.setattr("poc.rope.check", lambda *a, **k: (True, 0, 0))     # needs torch; not part of the hooks
    v = protocol.verify(run)
    n = sum(map(len, elements.values()))
    assert v["accepted"] and v["by_system"] == {"zk": n, "placeholder": 0}, v

    # a covered element with the placeholder's plaintext proof
    t = next(iter(honest.tokens))
    proofs = pickle.load(open(os.path.join(run, "proofs", f"token_{t}.pkl"), "rb"))
    item = next(it for it in honest.tokens[t] if it[0]["element"] == proofs[0][0]["element"])
    proofs[0] = (proofs[0][0], item[1])
    pickle.dump(proofs, open(os.path.join(run, "proofs", f"token_{t}.pkl"), "wb"))
    v = protocol.verify(run)
    assert not v["accepted"] and any("not one" in f["reason"] for f in v["failures"]), v
