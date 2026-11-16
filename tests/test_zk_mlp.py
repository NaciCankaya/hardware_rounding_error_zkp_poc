"""Zero-knowledge proofs of the elements (poc/zk.py, zk/) on the test-vector package
(scripts/export_vectors.py; POC_VECTORS: the extracted package directory).  The covered elements of a set are batched
per token as the protocol batches them, proven by zk.prove_token from witnesses rebuilt from the package's openings
(the shape Prover.prove makes), and verified by zk.verify_token from public data; verdicts must be the package's.
No GPU, no model checkpoint; the emulator (on the package's tables) only where a test computes values itself: the
layer-0 spot checks' commitments and the random data of test_offsets.

  - honest_500: every covered element is checked as the prover checks it (`poc-zk check`) and the elements outside the
    circuits' scope are reported; the first batch of every operation per token is proven and verified (POC_ZK_FULL=1:
    every batch)
  - cheat_gemm_bitflip: the flipped gate output gets no accepted proof, the other elements do
  - hidden_prefix_kv_shared, hidden_prefix_layer0, cached_context_r0: accepted exactly where the package says so; the
    hidden-prefix prover's embedding lookup of token 20 gets no accepted proof, and a proof that fails says the kind of
    its failure only
  - layer-0 spot checks (honest_500, hidden_prefix_layer0): every element of every check, as Prover.layer0 proves them
    (the package's openings of W and R1, a commitment of layer 0's values in between): a check holds iff the package
    says so; one check's first batches proven and verified (POC_ZK_FULL=1: every check's every batch); a check with
    a changed value of its commitment fails
  - tamper: no tampered opening of a covered element gets an accepted proof
  - the verifier rejects a wrong root, a regrouped batch, a proof replayed for other elements, a plaintext proof
  - batches share proofs in bundles: fewer proofs than batches, and a proof is rejected for other bundles, for a
    bundle without one of its batches, and in place of another bundle's
  - protocol.verify on a run directory of zero-knowledge proofs (no placeholder element in it: the emulator is
    stubbed, and so is the RoPE table check, which needs torch); and with the elements around the layers and a
    layer-0 spot check
  - poc-zk reads every value where the PoC writes it: random data at small dims, committed and opened with the PoC's
    own code, its covered elements' outputs computed with Token.compute on the package's emulator tables; proven and
    verified with the key and value rows in R1 and for a layer-0 spot check

Also: poc-zk's layouts of R2, W and R1 are the PoC's, with and without the key and value rows in R2, and of a
layer-0 spot check's commitment (needs only the binary).  Needs zk/target/release/poc-zk (or POC_ZK); skipped without
it or without the package.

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
from poc import b3commit as BC, config, layer0 as L0, placeholder, protocol, zk  # noqa: E402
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
    (the witness zk.prove_token takes), as Prover.prove makes them; and the records of its layer-0 spot checks."""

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
        self.toks, self.tokens, self.layer0 = {}, collections.defaultdict(list), []
        self.dir = d = os.path.join(PKG, "vectors", name)
        ob, vb = open(os.path.join(d, "openings.bin"), "rb"), open(os.path.join(d, "values.bin"), "rb")
        for line in open(os.path.join(d, "elements.jsonl")):
            rec = json.loads(line)
            if rec["kind"] == "layer0":
                self.layer0.append(rec)
                continue
            if zk.operation(self.tok(rec["token"]), tuple(rec["element"])) is None:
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


def _first_batches(s, t, items, every=FULL, tok=None):
    """The elements of the first batch of every operation (every batch with `every`), in challenge order."""
    keep, seen = set(), set()
    for op, _, specs in zk.groups(tok or s.tok(t), [st["element"] for st, _, _ in items], s.cfg.get("zk_caps")):
        if every or op not in seen:
            seen.add(op)
            keep.update(specs)
    return [it for it in items if tuple(it[0]["element"]) in keep]


def _rows(o, start, count):
    """The opening of rows start .. start + count of a matrix of W from an opening of more of them (b3commit.open_hier's
    shape)."""
    lo, hi = 32 * start // BC.CH, (32 * (start + count) - 1) // BC.CH
    return {**o, "start": start, "count": count, "rows": o["rows"][start - o["start"]:start - o["start"] + count],
            "chunks": [c for c in o["chunks"] if lo <= c[0] <= hi]}


class Check:
    """A layer-0 spot check of the package, as Prover.layer0 makes it: its elements (layer0.specs), each with its
    statement and the placeholder's proof, opened from the package's openings of W and R1 and from a commitment of what
    layer 0 computes in between (layer0.interior on the package's emulator tables), under a test key.  `change`: a
    change to those values before they are committed."""

    def __init__(self, s, rec, E, change=None):
        d, M, j = S.Dims(), s.cfg["seq_len"], rec["token"]
        ob, vb = open(os.path.join(s.dir, "openings.bin"), "rb"), open(os.path.join(s.dir, "values.bin"), "rb")
        opened = {(o["tree"], o["group"]): _opening(o, ob) for o in rec["openings"]}
        w = {i["group"]: np.frombuffer(_rd(vb, i["values"]), "<u2").reshape(i["shape"]) for i in rec["inputs"] if i["tree"] == "W"}
        values = L0.interior(E, d, M, w.__getitem__)
        if change:
            change(values)
        key, layout = bytes([7]) * 32, BC.groups_layout("L0", d)
        tree = BC.HierTree(layout, values.__getitem__, key)
        self.roots = {**rec["roots"], "R2": tree.root, "R2key": BC.key_commitment(key)}
        self.tok = S.Token(d, M, j, s.rope["cos"][rec["rope_row"]], s.rope["sin"][rec["rope_row"]], layer0=True)

        def open_(name, group, start, count):
            if name == "R2":
                return BC.open_hier(tree, values.__getitem__, key, layout, name, group, start, count)
            o = opened[name, group]
            return o if (o["start"], o["count"]) == (start, count) else _rows(o, start, count)

        self.items = []
        for spec in L0.specs(d):
            aux = rec["aux"] if spec[0] == "embed" else None
            out = self.tok.output(spec)
            statement = {"token": j, "M": M, "element": list(spec), "roots": self.roots}
            witness = {"inputs": [open_(*r) for r in self.tok.inputs(spec, aux)], "output": open_(*out[:3], 1), "aux": aux}
            self.items.append((statement, placeholder.prove(statement, witness), None))


@needs_zk
@pytest.mark.parametrize("r1_kv", [True, False])
def test_layouts(r1_kv, tmp_path):
    """poc-zk accepts the PoC's layouts of R2 and W (with and without the key and value rows in R2; a layer-0 spot
    check's commitment in R2's place), and of R1 where it reads it, and rejects another index or offset: its formulas
    are the PoC's."""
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
        # around the layers: the embedding lookup (R1's token id), the last layer's residual add (into R1's hidden
        # state), the final norm (of it), the LM head
        specs += [("embed",), ("res", 35, 2, 9), ("res", 35, 2, 2559), ("final_norm",), ("lm_head", 5), ("lm_head", 151935)]
        tokens = [(tok, specs)]
        if r1_kv:                   # a layer-0 spot check of token t: an element of each operation
            spot = [("embed",), ("rms", 0, 1), ("gemm", 0, "k", 5), ("gemm", 0, "v", 1023), ("qk_norm", 0, "k", 7), ("rope", 0, "k", 1023)]
            tokens.append((S.Token(d, 500, t, zero, zero, layer0=True), spot))
        for tk, ss in tokens:
            batches = [{**zk._batch(tk, op, layer, b, roots, "none.bin"), "witness": "none.json"} for op, layer, b in zk.groups(tk, ss)]
            bad = json.loads(json.dumps(batches))
            for b in bad:
                g = next(iter(b["layout"]["index"]["R2"]))
                b["layout"]["index"]["R2"][g] += 1
            # R1's leaves two bytes further, and R1 of another length (the token ids and the hidden states are read
            # with the key and value rows in R2 too)
            flat = [b for b in json.loads(json.dumps(batches)) if b["layout"]["flat"]]
            assert flat
            for b in flat[::2]:
                b["layout"]["flat"]["R1"]["leaves"][-1][2] += 2
            for b in flat[1::2]:
                b["layout"]["flat"]["R1"]["bytes"] += 1024
            bad += flat
            res = zk._run("check", tk, batches + bad, str(tmp_path))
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
    """Every covered element of the package's other sets: accepted exactly where the package says so.  The
    hidden-prefix prover's embedding lookup of the replaced token 20 gets no accepted proof (its committed embedding is
    the hidden text's), every other element does; the proof of an element that is not proven says the kind of its
    failure only, not the reason (which names the private token id)."""
    s, run, n, rejected = Set(name), str(tmp_path), collections.Counter(), []
    for t, items in s.tokens.items():
        proofs, summary = s.prove(run, t, items)
        errors = {tuple(st["element"]): p["error"] for st, p in proofs if "error" in p}
        assert errors == {tuple(f["element"]): f["kind"] for f in summary["failed"]}, (errors, summary["failed"])
        res = s.verify(run, t, proofs)
        for st, _, rec in items:
            spec = tuple(st["element"])
            assert res[spec][0] == (rec["expected"] == "accept"), (spec, res[spec], rec.get("reason"))
            n[zk.operation(s.tok(t), spec)[0], rec["expected"]] += 1
            if not res[spec][0]:
                rejected.append((t, spec))
                print(f"\ntoken {t} {list(spec)}: {res[spec][1]}")
    print(f"\n{name}: {dict(n)}")
    assert n
    assert rejected == ([(20, ("embed",))] if name == "hidden_prefix_kv_shared" else []), rejected


@pytest.fixture(scope="module")
def emulator():
    from poc.emu import Emulator
    return Emulator(cache_dir=os.path.join(PKG, "tables"))


@needs_vectors
def test_layer0(honest, emulator, tmp_path):
    """The layer-0 spot checks of honest_500 and hidden_prefix_layer0: `poc-zk check` on every element of every check;
    a check holds iff all its elements do, the package's verdict.  The hidden-prefix prover's checks of replaced tokens
    fail in the elements whose outputs are R1's rows (the value projection, the keys' RoPE), every other element holding.
    One check of each set has its first batch of every operation proven and verified (POC_ZK_FULL=1: every check, every
    batch).  A check whose commitment holds another k_proj value fails in the elements that write and read it."""
    run = str(tmp_path)
    for s in (honest, Set("hidden_prefix_layer0")):
        for i, rec in enumerate(s.layer0):
            c = Check(s, rec, emulator)
            _, summary = zk.prove_token(run, s.cfg, c.tok, [it[:2] for it in c.items], cmd="check")
            failed = {tuple(f["element"]): f for f in summary["failed"]}
            ops = collections.Counter(zk.operation(c.tok, e)[0] for e in failed)
            print(f"\n{s.name}: check of token {c.tok.t}: {len(c.items)} elements, {summary['seconds']:.0f} s, failing {dict(ops)}")
            assert (not failed) == (rec["expected"] == "accept") and {f["kind"] for f in failed.values()} <= {"relation"}
            assert set(ops) <= {"v", "krope"}, ops
            if FULL or i == 0:
                items = c.items if FULL else _first_batches(s, c.tok.t, c.items, tok=c.tok)
                proofs, summary = zk.prove_token(run, s.cfg, c.tok, [it[:2] for it in items])
                res = zk.verify_token(run, s.cfg, c.tok, [st["element"] for st, _ in proofs], c.roots, proofs)
                assert all(res[tuple(st["element"])][0] == (tuple(st["element"]) not in failed) for st, _ in proofs), res
                print(f"  {len(items)} elements in {len(summary['batches'])} batches, {summary['proofs']} proofs, "
                      f"{summary['seconds']:.0f} s to prove")
                shutil.rmtree(zk._proofs(run, c.tok))
    # another value in the check's commitment, committed as such
    c = Check(honest, honest.layer0[0], emulator, change=lambda v: v["L0/k_proj"].__setitem__(300, v["L0/k_proj"][300] ^ 0x40))
    _, summary = zk.prove_token(run, honest.cfg, c.tok, [it[:2] for it in c.items], cmd="check")
    assert sorted(f["element"] for f in summary["failed"]) == [["gemm", 0, "k", 300], ["qk_norm", 0, "k", 2]], summary["failed"]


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
    layers = collections.Counter(st["element"][1] for st, _, _ in honest.tokens[t] if st["element"][:1] == ["gemm"] and st["element"][2] == "gate")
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
    # a few layers' covered elements (the embedding lookup's layer is 0): every operation the token has there,
    # several bundles
    layer = lambda it: zk.operation(tok, tuple(it[0]["element"]))[1]
    layers = sorted({layer(it) for it in honest.tokens[t]})[:3]
    items = [it for it in honest.tokens[t] if layer(it) in layers and zk.operation(tok, tuple(it[0]["element"]))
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


@needs_vectors
def test_protocol_verify_layer0(honest, out_of_scope, emulator, tmp_path, monkeypatch):
    """protocol.verify on a run of elements proven in zero knowledge, the elements around the layers among them, and a
    layer-0 spot check: accepted when every element of the check is proven (POC_ZK_FULL=1), rejected when its proofs
    are only the first batches'; a check under other roots rejected."""
    run = str(tmp_path)
    os.makedirs(os.path.join(run, "public"))
    cfg = {**honest.cfg, "weights_dir": os.path.join(PKG, "weights")}
    json.dump(cfg, open(os.path.join(run, "public", "config.json"), "w"))
    for f in ("round1.json", "round2.json", "challenge1.json", "rope.npz"):
        shutil.copy(os.path.join(honest.pub, f), os.path.join(run, "public", f))
    elements = {}
    for t, items in honest.tokens.items():
        ops = ("embed", "rms", "final_norm", "lm_head", "silu", "v")
        items = [it for it in _first_batches(honest, t, items, every=False) if zk.operation(honest.tok(t), tuple(it[0]["element"]))[0] in ops]
        items = [it for it in items if (t, tuple(it[0]["element"])) not in out_of_scope]
        proofs, _ = honest.prove(run, t, items)
        elements[str(t)] = [st["element"] for st, _ in proofs]
        pickle.dump(proofs, open(os.path.join(run, "proofs", f"token_{t}.pkl"), "wb"))
    c = Check(honest, honest.layer0[0], emulator)
    items = c.items if FULL else _first_batches(honest, c.tok.t, c.items, every=False, tok=c.tok)
    proofs, _ = zk.prove_token(run, honest.cfg, c.tok, [it[:2] for it in items])
    check = {"check": "layer0", "token": c.tok.t, "M": honest.cfg["seq_len"], "roots": c.roots}
    pickle.dump([(check, proofs)], open(os.path.join(run, "proofs", "layer0.pkl"), "wb"))
    json.dump({"elements": elements, "layer0_tokens": [c.tok.t]}, open(os.path.join(run, "public", "challenge2.json"), "w"))
    monkeypatch.setattr("poc.rope.check", lambda *a, **k: (True, 0, 0))     # needs torch; not part of the hooks
    v = protocol.verify(run)
    n = sum(map(len, elements.values()))
    print(f"\nprotocol.verify: {n} elements and a layer-0 check of {len(c.items)} in {v['verify_seconds']:.1f} s")
    assert v["by_system"] == {"zk": n, "placeholder": 0} and {"embed", "final_norm", "lm_head"} <= set(v["by_kind"]), v
    if FULL:
        assert v["accepted"] and v["proofs_checked"] == n and v["layer0_checks"] == [1, 0], v
    else:
        assert v["n_failures"] == 1 and v["layer0_checks"] == [1, 1] and "elements not proven" in v["failures"][0]["reason"], v
        print(f"\n{v['failures'][0]['reason']}")

    # the check under another R1 root
    pickle.dump([({**check, "roots": {**c.roots, "R1": "00" * 32}}, proofs)], open(os.path.join(run, "proofs", "layer0.pkl"), "wb"))
    v = protocol.verify(run)
    assert any(f["reason"] == "statement names different commitment roots" for f in v["failures"]), v


# ---------------------------------------------------------------- where the PoC writes, poc-zk reads

OFFSET_DIMS = S.Dims(layers=2, hidden=256, ffn=512, heads=4, kv_heads=2, head_dim=128, vocab=300)


def _offset_specs(tok):
    """Elements of every kind, in an order in which each reads what the ones before it wrote: the embedding lookup,
    RMSNorm of the embedding, the projections, QK-norm and RoPE of their outputs, the scores (of a cached position and
    of t), every tile's state, lane 0's first keys and the first value blocks in FlashAttention's order, the final
    division, the residual adds, the last layer's into R1's hidden state, final_norm of it, the LM head.  A layer-0
    spot check's token: the check's elements."""
    if tok.layer0:
        return L0.specs(tok.d)
    d, t, m = tok.d, tok.t, tok.m
    tiles = list(reversed(range(S.n_tiles(m))))
    order = [b for j in tiles for b in range(4 * j, min(4 * j + 4, S.n_blocks(m)))]
    keys = [n for j in tiles for n in (S.TILE * j + c for c in S.lane_cols(0)) if n < m][:5]
    return ([("embed",), ("rms", 0, 1), ("gemm", 0, "v", 200), ("gemm", 0, "k", 5), ("qk_norm", 0, "k", 0), ("rope", 0, "k", 3),
             ("gemm", 0, "q", 130), ("qk_norm", 0, "q", 1), ("rope", 0, "q", 131)]
            + [("fa2_score", 0, 1, n) for n in (2, t)] + [("fa2_state", 0, 1, j) for j in tiles]
            + [("fa2_soft", 0, 1, n) for n in keys] + [("fa2_value", 0, 1, b) for b in order[:3]] + [("fa2_norm", 0, 1)]
            + [("res", 0, 1, 9), ("silu", 0, 9), ("mul", 0, 9), ("rms", 1, 2), ("gemm", 1, "o", 4), ("gemm", 1, "down", 3),
               ("res", 1, 2, 9), ("final_norm",), ("lm_head", d.vocab - 1)])


@needs_vectors
@pytest.mark.parametrize("variant", ["r1_kv", "kv_rows", "cached", "layer0"])
def test_offsets(variant, tmp_path):
    """poc-zk reads every value where the PoC writes it, not only each group at its place: random data at small dims
    (OFFSET_DIMS) committed with the PoC's own code (b3commit, r1), every covered element's output set to its relation
    (Token.compute on the package's emulator tables), each element opened as Prover.prove opens it.  The placeholder
    accepts every element, and so must `poc-zk check`: an opening error or a failing relation there is a value that
    poc-zk reads elsewhere than the PoC writes it.  Variants: the key and value rows in R1, in R2, a cached context in
    R0, and a layer-0 spot check, whose commitment holds what layer0.interior computes.  But for the cached context,
    every element is also proven and verified."""
    from poc import blake3 as B3, r1 as R1
    from poc.emu import Emulator
    d, rng = OFFSET_DIMS, np.random.default_rng(7)
    M, t, ctx, kv = {"r1_kv": (20, 17, 0, True), "kv_rows": (20, 17, 0, False), "cached": (16, 200, 192, True),
                     "layer0": (20, 17, 0, True)}[variant]
    tame = lambda *shape: ((rng.integers(0, 2, shape) << 15) | (rng.integers(118, 131, shape) << 7) | rng.integers(0, 128, shape)).astype(np.uint16)
    cos, sin = (tame(d.head_dim) & 0xBFFF for _ in range(2))
    tok = S.Token(d, M, t, cos, sin, kv, ctx, layer0=variant == "layer0")
    E = Emulator(cache_dir=os.path.join(PKG, "tables"))

    # random data: W and R2 by group, R1 and R0 as their arrays (positions 0 .. ctx + M)
    W = {g: tame(n, size) for g, (n, _, size) in tok.groups["W"].items()}
    R2 = {}
    for g, (n, dt, size) in tok.groups["R2"].items():
        if dt is S.SOFT:
            R2[g] = np.zeros(n, S.SOFT)
            R2[g]["p"], R2[g]["l"] = tame(n) & 0x7FFF, rng.uniform(0.5, 2, n)
        else:
            R2[g] = rng.uniform(-4, 4, (n, size)).astype(np.float32) if dt == S.F4 else tame(n, size)
    rows = {"tokens": rng.integers(0, d.vocab, ctx + M).astype(np.uint32), "hidden": tame(ctx + M, d.hidden),
            "k": tame(d.layers, ctx + M, d.kv_heads, d.head_dim), "v": tame(d.layers, ctx + M, d.kv_heads, d.head_dim)}
    span = {"R0": (0, ctx), "R1": (ctx, M)}

    def message(tree):
        a, n = span[tree]
        r = {"tokens": rows["tokens"][a:a + n], "hidden": rows["hidden"][a:a + n], "k": rows["k"], "v": rows["v"]}
        return R1.message(r, d, n, kv or tree == "R0", a)

    get = {"W": W.__getitem__, "R2": R2.__getitem__}

    def read(tree, group, start, count):
        """Leaves [start, start + count) of a group as the PoC's layouts place them (padding dropped)."""
        n, dt, size = tok.groups[tree][group]
        end, L = min(start + count, n), tok.layouts[tree]
        if tree in get:
            raw = L.values(group, get[tree], start, end)
        else:
            msg = message(tree)
            raw = np.concatenate([msg[o:o + s] for o, s in (L.leaf(group, i) for i in range(start, end))])
        return raw.reshape(-1).view(dt) if dt is S.SOFT else raw.reshape(-1).view(dt).reshape(-1, size)

    def write(spec, values):
        tree, group, leaf, off, n = tok.output(spec)
        if tree == "R2" and R2[group].dtype is S.SOFT:      # a soft record per leaf
            R2[group][leaf:leaf + n] = values
        elif tree == "R2":
            R2[group][leaf, off:off + n] = values
        elif group == "hidden":
            rows["hidden"][span[tree][0] + leaf, off:off + n] = values
        else:
            kind, l, g = group.split("/")
            rows[kind][int(l), span[tree][0] + leaf, int(g), off:off + n] = values

    specs = _offset_specs(tok)
    aux = {"token_id": int(rows["tokens"][t])}             # the embedding lookup's
    for s in specs:
        a = aux if s == ("embed",) else None
        write(s, tok.compute(E, s, [read(*r) for r in tok.inputs(s, a)], a))
    if tok.layer0:
        values = L0.interior(E, d, M, lambda g: W[g][aux["token_id"]] if g == "embed.w" else W[g])
        assert all(np.array_equal(values[g].reshape(-1), R2[g].reshape(-1)) for g in tok.groups["R2"])

    # the commitments and their openings, as the prover makes them
    keys = {tree: bytes([i + 1]) * 32 for i, tree in enumerate(("W", "R1", "R0", "R2"))}
    trees = {"W": BC.HierTree(tok.layouts["W"], get["W"], keys["W"]), "R2": BC.HierTree(tok.layouts["R2"], get["R2"], keys["R2"])}
    msgs = {tree: message(tree) for tree in ("R1", "R0") if tree in tok.layouts}
    trees.update({tree: B3.Tree(msg, keys[tree]) for tree, msg in msgs.items()})
    reader = {**get, **{tree: (lambda lo, hi, m=msg: m[lo:hi]) for tree, msg in msgs.items()}}
    roots = {k: v for tree, tr in trees.items() for k, v in ((tree, tr.root), (tree + "key", BC.key_commitment(keys[tree])))}

    def open_(ref):
        tree, group, start, count = ref
        fn = BC.open_hier if tree in ("W", "R2") else BC.open_leaves
        return fn(trees[tree], reader[tree], keys[tree], tok.layouts[tree], tree, group, start, count)

    proofs = []
    for s in specs:
        out = tok.output(s)
        statement = {"token": t, "M": M, "element": list(s), "roots": roots}
        a = aux if s == ("embed",) else None
        witness = {"inputs": [open_(r) for r in tok.inputs(s, a)], "output": open_((out[0], out[1], out[2], 1)), "aux": a}
        proofs.append((statement, placeholder.prove(statement, witness)))
        assert placeholder.verify(statement, proofs[-1][1], tok, E) == (True, ""), s
    covered = [s for s in specs if zk.operation(tok, s)]
    assert covered == specs
    _, summary = zk.prove_token(str(tmp_path), {}, tok, proofs, cmd="check")
    assert summary["elements"] == len(covered) and summary["failed"] == [], summary["failed"]
    opened = collections.Counter(r[0] for s in covered for r in tok.inputs(s) + [tok.output(s)[:3]])
    print(f"\n{variant}: {len(covered)} elements of {len({zk.operation(tok, s)[0] for s in covered})} operations, values of {dict(opened)}")
    if variant in ("r1_kv", "kv_rows", "layer0"):
        run = str(tmp_path / "run")
        proven, summary = zk.prove_token(run, {}, tok, proofs)
        res = zk.verify_token(run, {}, tok, [st["element"] for st, _ in proven], roots, proven)
        assert summary["failed"] == [] and len(res) == len(covered) and all(ok for ok, _ in res.values()), res
        print(f"  proven in {summary['proofs']} proofs of {len(summary['batches'])} batches, {summary['seconds']:.0f} s, and verified")
