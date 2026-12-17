"""The two-round protocol for a generated batch: the decode counterpart of poc/protocol.py.

A request is a batch of B prompts, left-padded, through HF transformers' greedy `generate` for N new tokens each.
The batch's shape (its prompts' lengths and N) is public: it decides the forwards' row counts, cuBLAS's split-K and
FlashAttention's splits (decode_column.Shape.forward), which the verifier derives.  A *column* is one position of one
sequence that a forward computes; the verifier samples columns, then elements of each.

  prover    serve       GPU   generate; commit R1 per sequence (token ids, last-layer hidden states, key/value
                              rows), hashed on the GPU. CUDA events time the hash kernels. No profiler or retries.
  prover    benchmark   GPU   (optional, separate) generate with and without round one, timed
  verifier  challenge1        pick columns, uniformly among all positions of all sequences
  prover    replay      GPU   rerun the generate, keep the challenged columns' interior rows; profile it: the
                              kernels must be those the shape implies (kernel dispatch is reproducible from the
                              shapes, libraries and GPU model), else the prover stops
  prover    commit2           rebuild the challenged sequences' R1 (must give round one's roots); FlashAttention's
                              interiors through the emulator; commit R2 per challenged column
  verifier  challenge2        pick elements per column (poc/sampling.py, by work, the prefill demo's budget): the LM
                              head's outputs and the next token's argmax are elements like any other
  prover    prove             zero-knowledge proofs of the sampled elements (poc/zk.py), as for a prefill token, the
                              next token's argmax and RMSNorm and QK-norm over fewer than 16 rows included; an
                              element without a circuit (zk.uncovered: none left) would keep the placeholder
  verifier  verify            the request's shape inside the modelled domain (`unsupported`), every proof against the
                              public roots and statements built from the shape, RoPE tables against its own; the
                              verdict counts the elements per proof system (by_system).  It reads no kernel report:
                              the prover's would be its own claim, and the circuits bind the arithmetic

Keys: "R1/<b>" for sequence b's round one, "R2/<b>/<i>" for column (b, i).  run_dir/public is the verifier's,
run_dir/private the prover's.
"""
import json
import os
import pickle
import time

import numpy as np

from . import b3commit as BC
from . import blake3 as B3
from . import config
from . import decode as DC
from . import layer0 as L0
from . import decode_column as DCOL
from . import placeholder, sampling, zk
from . import r1 as R1
from . import rope as RP
from . import slices as S
from .protocol import (FA2Rows, _bind_tokens, _dump, _key, _p, _verify_binding, _weights_pub, benchmark_matches,
                       challenge_randomness, challenges_fresh, client_check, commit, element_witness, load, r2_getter,
                       require_weights)
from . import tokens as TK

DEFAULTS = {
    "model": "Qwen/Qwen3-4B",
    "gpu_profile": "H100",
    "text_file": "data/moby_dick.txt",
    "text_offset": 20000,
    "prompt_tokens": [520, 962, 1379, 1851],   # one prompt per sequence: consecutive passages of the text
    "new_tokens": 24,
    "weights_dir": "runs/weights_qwen3_4b",
    "n_columns": 4,             # columns challenged in round one
    "phi": 0.001,
    "bound": None,
    "confidence": None,
    "weighting": "work",
    "phi_bits": 0.033,
    "evasion": 0.2,
    "min_per_kind": 0,
    "verifier_seed": None,      # demo aid: draw the challenges from this seed (predictable), not fresh randomness
    "layer0_checks": 0,         # verifier: layer-0 spot checks on positions drawn from every sequence (poc/layer0.py)
    "force_columns": [],        # test aid: [[b, i], ...] always challenged
    "force_elements": [],       # test aid: element specs sampled in every challenged column
    "benchmark_rounds": 9,      # benchmark (its own phase, not on the request): rounds of each timed variant
    "cheat": None,              # dishonest prover: {"sequence": b, "step": j, "token": id} emits token id as generated
                                # token j of sequence b (0: the prefill's) instead of the argmax, then generates on
}


def is_decode(run):
    """Whether the run in this directory is a generated batch's (its config has new_tokens)."""
    path = os.path.join(run, "public", "config.json")
    return os.path.exists(path) and "new_tokens" in json.load(open(path))


def unsupported(cfg):
    """Why a request's public shape is outside what the emulator and the circuits model, or [] if it is inside.  The
    verifier's check of the kernels: they follow from the shape (Shape.forward), so a shape inside the domain fixes
    them, and the replay is the prover's own check that the GPU ran them."""
    why = []
    if cfg["model"] != "Qwen/Qwen3-4B" or cfg["gpu_profile"] != "H100":
        why.append(f"the decode protocol models Qwen/Qwen3-4B on the H100 NVL only, not {cfg['model']} on {cfg['gpu_profile']}")
    lens, new = cfg["prompt_tokens"], cfg["new_tokens"]
    if not 1 <= len(lens) <= 256:
        why.append(f"{len(lens)} sequences: the split-K table covers batches of 1 to 256")
    if new < 2:
        why.append(f"{new} new tokens: at least 2 (the last generated token is committed, not computed by a forward)")
    if min(lens, default=0) < 1:
        why.append("an empty prompt")
    return why


def init(run, **overrides):
    cfg = {**DEFAULTS, **overrides}
    why = unsupported(cfg)
    if why:
        raise ValueError("unsupported request: " + "; ".join(why))
    _dump(run, "config.json", cfg)
    key_path = _p(run, "private", "prover_key.bin")
    if not os.path.exists(key_path):
        with open(key_path, "wb") as f:
            f.write(os.urandom(32))
    return cfg


def shape(cfg):
    return DCOL.Shape(tuple(int(n) for n in cfg["prompt_tokens"]), int(cfg["new_tokens"]))


def _batch(cfg, tok):
    from . import decode_gpu as G
    return G.batch(tok, G.prompts(tok, config.path(cfg["text_file"]), cfg["text_offset"], cfg["prompt_tokens"]))


def _r1key(run, b):
    return BC.key(_key(run), f"R1/{b}")


def _r2key(run, b, i):
    return BC.key(_key(run), f"R2/{b}/{i}")


def _column(run, cfg, b, i, rope=None, layer0=False):
    rope = rope if rope is not None else np.load(os.path.join(run, "public", "rope.npz"))
    return DCOL.Column(S.Dims(), shape(cfg), b, i, rope["cos"][i], rope["sin"][i], layer0=layer0)


def _l0key(run, b, i):
    return BC.key(_key(run), f"L0/{b}/{i}")


def _columns(run):
    return [tuple(c) for c in load(run, "challenge1.json")["columns"]]


def _layer0_columns(run):
    return [tuple(c) for c in load(run, "challenge1.json").get("layer0_columns", [])]


def _r1_sequences(run):
    """The sequences whose round-one data the prover rebuilds: every one, for the binding of its token ids to the
    client's T (poc/tokens.py), which the challenged columns and the layer-0 checks then also read."""
    return list(range(shape(load(run, "config.json")).B))


# ============================================================
# Prover phases
# ============================================================
def serve(run, loaded=None):
    """GPU.  The generate a client would get, plus each sequence's round-one commitment."""
    from . import decode_gpu as G
    cfg = load(run, "config.json")
    weights = _weights_pub(cfg)
    tok, model = loaded or G.load(cfg["model"])
    ids, mask = _batch(cfg, tok)
    sh = shape(cfg)
    assert mask.sum(1).tolist() == list(sh.lens)
    keys = [_r1key(run, b) for b in range(sh.B)]
    rec = G.serve(model, ids, mask, sh.new, keys, tok.pad_token_id, cfg.get("cheat"))
    if any(s["kernel_error_flag"] for s in rec["sequences"]):
        raise RuntimeError("decode round-one hash kernel reported an error")
    served = [s.pop("tokens") for s in rec["sequences"]]
    with open(_p(run, "private", "served.json"), "w") as f:           # what the clients get
        json.dump({"tokens": served}, f)
    for b, (s, t) in enumerate(zip(rec["sequences"], _bind_tokens(run, served))):
        s["key_commitment"] = BC.key_commitment(keys[b])
        s["tokens"] = t                                                # T: the client's commitment of the ids
    import torch
    rec.update(shape={"lens": list(sh.lens), "new": sh.new}, gpu=torch.cuda.get_device_name(0), weights=weights,
               hash_gpu_bytes_per_second=rec["data_bytes"] / max(rec["hash_seconds"], 1e-9))
    return _dump(run, "round1.json", rec)


def benchmark(run, loaded=None):
    """GPU, separate from serving.  Times generate with and without round one (interleaved rounds, medians) and the
    hashes alone, on the run's own batch; checks that every round gives the served roots."""
    from . import decode_gpu as G
    cfg = load(run, "config.json")
    tok, model = loaded or G.load(cfg["model"])
    ids, mask = _batch(cfg, tok)
    sh = shape(cfg)
    keys = [_r1key(run, b) for b in range(sh.B)]
    t = G.time_round1(model, ids, mask, sh.new, keys, tok.pad_token_id,
                      n=cfg.get("benchmark_rounds", DEFAULTS["benchmark_rounds"]), cheat=cfg.get("cheat"))
    t["same_roots_as_served"] = benchmark_matches(t, load(run, "round1.json"))
    return _dump(run, "benchmark.json", t)


def replay(run, loaded=None):
    """GPU.  Rerun the same generate and keep the challenged columns' interior rows."""
    from . import decode_gpu as G
    cfg = load(run, "config.json")
    tok, model = loaded or G.load(cfg["model"])
    ids, mask = _batch(cfg, tok)
    cols = _columns(run)
    t0 = time.time()
    rows, r1, rope, seqs, kern = G.replay(model, ids, mask, cfg["new_tokens"], cols, tok.pad_token_id, cfg.get("cheat"),
                                          sequences=_r1_sequences(run))
    served = json.load(open(os.path.join(run, "private", "served.json")))["tokens"]
    sh = shape(cfg)
    same = all(list(seqs[b, sh.P - sh.lens[b]:]) == served[b] for b in range(sh.B))
    differ = kernels_differ(cfg, kern)
    with open(_p(run, "private", "replay_kernels.json"), "w") as f:
        json.dump({"forwards": kern, "differ_from_schedule": differ}, f)
    if differ:                                         # the emulator's model would not be the GPU's: nothing to prove
        raise RuntimeError(f"the GPU ran other kernels than the batch's shape implies: {differ[:3]}")
    with open(_p(run, "private", "rows.pkl"), "wb") as f:
        pickle.dump(rows, f)
    for b, a in r1.items():
        np.savez(_p(run, "private", f"r1_{b}.npz"), **a)
    np.savez(_p(run, "public", "rope.npz"), **rope)                  # cos/sin are public inputs
    return {"replay_seconds": time.time() - t0, "columns": cols, "same_tokens_as_served": same,
            "kernels_as_schedule_implies": not differ}


def fa2_rows(E, col, rows, r1, keep=64, strict=True):
    """FlashAttention's interiors of one column (protocol.FA2Rows): the standard kernel's (slices.fa2_row) or the
    split-KV kernel's (decode_column.split_row_interiors)."""
    d = col.d

    def compute(l, h):
        g = h // (d.heads // d.kv_heads)
        q, k, v = rows["q_rope"][l][h], r1["k"][l, :col.m, g], r1["v"][l, :col.m, g]
        if col.sp is None:
            return S.fa2_row(E, q, k, v, col.c)
        return DCOL.split_row_interiors(E, q, k, v, col.c, col.scale, col.sp)
    return FA2Rows(compute, lambda l, h: rows["fa2_out"][l][h], keep, strict,
                   retain=("o", "lse", "weight") if col.sp is not None else ())


def commit2(run):
    """CPU.  Rebuild each challenged sequence's R1 (must reproduce its round-one root), FlashAttention's interiors
    with the emulator (outputs must be the GPU's), commit R2 per column."""
    from .emu import Emulator
    cfg, key = load(run, "config.json"), _key(run)
    r1pub, cols = load(run, "round1.json"), _columns(run)
    rows_all = pickle.load(open(os.path.join(run, "private", "rows.pkl"), "rb"))
    rope = np.load(os.path.join(run, "public", "rope.npz"))
    E, d, out, seqs = Emulator(cfg["gpu_profile"]), S.Dims(), {}, {}
    for b in _r1_sequences(run):
        r1 = dict(np.load(os.path.join(run, "private", f"r1_{b}.npz")))
        M = shape(cfg).positions(b)
        t0 = time.time()
        tree = B3.Tree(R1.message(r1, d, M, True, 0, M + 1), _r1key(run, b), BC.KEEP_FROM)
        with open(_p(run, "private", f"r1_tree_{b}.pkl"), "wb") as f:
            pickle.dump(tree, f)
        seqs[str(b)] = {"replay_reproduces_root": tree.root == r1pub["sequences"][b]["root"],
                        "rebuild_seconds_cpu": time.time() - t0}
    for b, i in cols:
        col = _column(run, cfg, b, i, rope)
        r1 = dict(np.load(os.path.join(run, "private", f"r1_{b}.npz")))
        rows = rows_all[(b, i)]
        fa2 = fa2_rows(E, col, rows, r1, strict=False)
        t0 = time.time()
        tree, st = commit(_r2key(run, b, i), col.layouts["R2"], r2_getter(rows, fa2, col.d))
        with open(_p(run, "private", f"r2_tree_{b}_{i}.pkl"), "wb") as f:
            pickle.dump(tree, f)
        st.update(column=col.describe(), commit_seconds=time.time() - t0, fa2_rows_computed=fa2.recomputed,
                  fa2_heads_differing_from_hardware=fa2.differing)
        out[f"{b}/{i}"] = st
    kp = os.path.join(run, "private", "replay_kernels.json")       # the replay's own check (replay)
    kern_ok = not json.load(open(kp))["differ_from_schedule"] if os.path.exists(kp) else None
    return _dump(run, "round2.json", {"sequences": seqs, "columns": out, "replay_kernels_as_schedule_implies": kern_ok})


class Prover:
    """Opens committed leaves and produces one proof per sampled element."""

    def __init__(self, run):
        from .emu import Emulator
        from .weights import Checkpoint
        self.run, self.cfg = run, load(run, "config.json")
        self.d, self.E = S.Dims(), Emulator(self.cfg["gpu_profile"])
        self.rows = pickle.load(open(os.path.join(run, "private", "rows.pkl"), "rb"))
        self.rope = np.load(os.path.join(run, "public", "rope.npz"))
        self.ck = Checkpoint(self.cfg["model"])
        wd = require_weights(self.cfg)
        self.wpub = json.load(open(os.path.join(wd, "root.json")))
        self.wtree = pickle.load(open(os.path.join(wd, "tree.pkl"), "rb"))
        self.wkey = BC.key(open(os.path.join(wd, "weights_key.bin"), "rb").read(), "W")
        assert self.wtree.root == self.wpub["root"]
        self.r1pub, self.r2pub = load(run, "round1.json"), load(run, "round2.json")["columns"]
        self.seq = None

    def sequence(self, b):
        if self.seq != b:
            self.r1 = dict(np.load(os.path.join(self.run, "private", f"r1_{b}.npz")))
            M = shape(self.cfg).positions(b)
            msg = R1.message(self.r1, self.d, M, True, 0, M + 1)
            self.r1read = lambda lo, hi: msg[lo:hi]
            self.r1tree = pickle.load(open(os.path.join(self.run, "private", f"r1_tree_{b}.pkl"), "rb"))
            self.seq = b

    def layer0(self, b, j):
        """The elements of the layer-0 spot check of position j of sequence b (poc/layer0.py), with the check's
        commitment of what they compute in between in R2's place: [(statement, proof)] as `prove` makes them."""
        self.sequence(b)
        self.col = col = _column(self.run, self.cfg, b, j, self.rope, layer0=True)
        tid = int(self.r1["tokens"][j])
        gemv = lambda E, x, w: DC.gemm(E, x, w, col.splits["k"])
        values = L0.interior(self.E, self.d, col.rows, lambda g: self.ck.group(g)[tid] if g == "embed.w" else self.ck.group(g), gemv)
        self.r2read, self.keys = values.__getitem__, {"W": self.wkey, "R1": _r1key(self.run, b), "R2": _l0key(self.run, b, j)}
        self.r2tree, _ = commit(self.keys["R2"], col.layouts["R2"], self.r2read)
        r1s = self.r1pub["sequences"][b]
        self.roots = {"W": self.wpub["root"], "Wkey": self.wpub["key_commitment"], "R1": r1s["root"],
                      "R1key": r1s["key_commitment"], "R2": self.r2tree.root, "R2key": BC.key_commitment(self.keys["R2"])}
        assert self.r1tree.root == self.roots["R1"]
        return [self.prove(s) for s in L0.specs(self.d)]

    def binding(self, b):
        """The binding of sequence b's token ids to its client's T (poc/tokens.py): (statement object, [(statement,
        proof)])."""
        self.sequence(b)
        self.col = _column(self.run, self.cfg, b, 0, self.rope)
        self.keys = {"W": self.wkey, "R1": _r1key(self.run, b)}
        bind = TK.Binding(self.col, f"zk_tokens_{b}")
        client = json.load(open(os.path.join(self.run, "private", "client.json")))["sequences"][b]
        r1s = self.r1pub["sequences"][b]
        statement = {"check": "tokens", "sequence": b, "element": list(TK.Binding.SPEC),
                     "roots": {"W": self.wpub["root"], "Wkey": self.wpub["key_commitment"], "R1": r1s["root"],
                               "R1key": r1s["key_commitment"], "T": r1s["tokens"]["root"], "Tkey": r1s["tokens"]["key_commitment"]}}
        witness = bind.witness(self.open, self.r1["tokens"].tolist(), bytes.fromhex(client["token_key"]))
        return bind, [(statement, placeholder.prove(statement, witness))]

    def column(self, b, i):
        self.sequence(b)
        self.col = _column(self.run, self.cfg, b, i, self.rope)
        rows = self.rows[(b, i)]
        self.fa2 = fa2_rows(self.E, self.col, rows, self.r1)
        self.r2read = r2_getter(rows, self.fa2, self.d)
        self.r2tree = pickle.load(open(os.path.join(self.run, "private", f"r2_tree_{b}_{i}.pkl"), "rb"))
        r1s, r2s = self.r1pub["sequences"][b], self.r2pub[f"{b}/{i}"]
        self.roots = {"W": self.wpub["root"], "Wkey": self.wpub["key_commitment"], "R1": r1s["root"],
                      "R1key": r1s["key_commitment"], "R2": r2s["root"], "R2key": r2s["key_commitment"]}
        self.keys = {"W": self.wkey, "R1": _r1key(self.run, b), "R2": _r2key(self.run, b, i)}
        assert self.r1tree.root == self.roots["R1"] and self.r2tree.root == self.roots["R2"]
        return self.col

    def open(self, ref):
        tree, group, start, count = ref
        lay = self.col.layouts[tree]
        if tree == "W":
            return BC.open_hier(self.wtree, self.ck.group, self.keys["W"], lay, "W", group, start, count)
        if tree == "R2":
            return BC.open_hier(self.r2tree, self.r2read, self.keys["R2"], lay, "R2", group, start, count)
        return BC.open_leaves(self.r1tree, self.r1read, self.keys["R1"], lay, "R1", group, start, count)

    def prove(self, spec):
        """The element's statement and its placeholder proof, whose witness poc/zk.py proves from (and drops)."""
        spec = tuple(spec)
        col = self.col
        aux = {"token_id": int(self.r1["tokens"][col.i])} if spec[0] == "embed" else None
        witness = element_witness(col, spec, aux, self.open)
        # a split's end writes its o and its log-sum-exp in one statement: the witness opens both
        witness["extra"] = [self.open((o[0], o[1], o[2], 1)) for o in zk.extra_outputs(col, spec)]
        statement = {"column": [col.b, col.i], "element": list(spec), "roots": dict(self.roots)}
        return statement, placeholder.prove(statement, witness)


def prove(run):
    P, t0, n, zs = Prover(run), time.time(), 0, {}
    for key, specs in load(run, "challenge2.json")["elements"].items():
        b, i = map(int, key.split("/"))
        P.column(b, i)
        proofs = [P.prove(s) for s in specs]
        proofs, zs[key] = zk.prove_token(run, P.cfg, P.col, proofs)
        n += len(proofs)
        with open(_p(run, "proofs", f"column_{b}_{i}.pkl"), "wb") as f:
            pickle.dump(proofs, f)
    l0 = _layer0_columns(run)
    checks = []
    for b, j in l0:
        elements = P.layer0(b, j)                        # sets P.col: the check's column
        proofs, zs[f"layer0_{b}/{j}"] = zk.prove_token(run, P.cfg, P.col, elements)
        checks.append(({"check": "layer0", "column": [int(b), int(j)], "roots": proofs[0][0]["roots"]}, proofs))
    if l0:
        with open(_p(run, "proofs", "layer0.pkl"), "wb") as f:
            pickle.dump(checks, f)
    for b in range(shape(P.cfg).B):                    # every sequence's token ids, bound to its client's T
        bind, proofs = P.binding(b)
        proofs, zs[f"tokens_{b}"] = zk.prove_token(run, P.cfg, bind, proofs)
        with open(_p(run, "proofs", f"tokens_{b}.pkl"), "wb") as f:
            pickle.dump(proofs, f)
    return {"proofs": n, "layer0_proofs": len(l0), "prove_seconds": time.time() - t0, "zk": zs}


# ============================================================
# Verifier phases
# ============================================================
def challenge1(run):
    cfg = load(run, "config.json")
    sh = shape(cfg)
    entropy, randomness = challenge_randomness(run, cfg, "round1.json")
    rng = np.random.default_rng([entropy, 1])
    forced = [tuple(int(x) for x in c) for c in cfg["force_columns"]]
    pool = [(b, i) for b in range(sh.B) for i in range(sh.positions(b)) if (b, i) not in forced]
    pick = rng.choice(len(pool), size=max(0, cfg["n_columns"] - len(forced)), replace=False)
    cols = sorted(forced + [pool[k] for k in pick])
    # layer-0 spot checks: positions of every sequence, not only the challenged columns; drawn here so that the replay
    # keeps their sequences' round-one data (R1 is fixed at round one, the check's own commitment comes after this)
    l0 = []
    if cfg.get("layer0_checks"):
        everywhere = [(b, j) for b in range(sh.B) for j in range(sh.positions(b))]
        rng0 = np.random.default_rng([entropy, 3])
        l0 = [list(everywhere[k]) for k in sorted(rng0.choice(len(everywhere), size=min(cfg["layer0_checks"], len(everywhere)),
                                                               replace=False))]
    return _dump(run, "challenge1.json", {"columns": [list(c) for c in cols], "population": len(pool) + len(forced),
                                          "layer0_columns": l0, "randomness": randomness})


def challenge2(run):
    cfg = load(run, "config.json")
    entropy, randomness = challenge_randomness(run, cfg, "round2.json")
    rng = np.random.default_rng([entropy, 2])
    elements, plans = {}, {}
    for b, i in _columns(run):
        col = _column(run, cfg, b, i)
        pl = sampling.plan(col, cfg["phi"], cfg["weighting"], cfg.get("phi_bits"), cfg.get("bound"), cfg.get("confidence"))
        specs = sampling.draw(col, pl, rng, cfg["min_per_kind"])
        specs = list(dict.fromkeys([tuple(s) for s in cfg["force_elements"]] + [tuple(s) for s in specs]))
        elements[f"{b}/{i}"] = [list(s) for s in specs]
        plans[f"{b}/{i}"] = {k: pl[k] for k in ("lam", "phi", "weighting", "total_work", "elements", "expected_elements",
                                                 "proven_work_fraction")}
        plans[f"{b}/{i}"].update(sampled=len(specs), column=col.describe())
        if cfg["weighting"] in ("work", "combined"):      # what the column's sample bounds, given it is challenged
            plans[f"{b}/{i}"]["skippable_work_if_column_challenged"] = sampling.skipped_work_bound(pl, cfg["evasion"])
    c1 = load(run, "challenge1.json")                    # across the batch (sampling.request_record)
    request = sampling.request_record(c1["population"], cfg["n_columns"], len(cfg["force_columns"]), cfg["evasion"])
    return _dump(run, "challenge2.json", {"elements": elements, "plans": plans, "request": request, "randomness": randomness})


def kernels_differ(cfg, forwards):
    """The kernels the replay ran, per forward, against the shape's schedule (Shape.forward): FlashAttention's splits
    and whether cuBLAS split any GEMM's K.  Returns the forwards that differ."""
    sh, sk = shape(cfg), DC.SplitK()
    bad = []
    for f, k in forwards.items():
        f = int(f)
        fs = sh.forward(f, S.Dims(), sk)
        split = [x for x in k["flash"] if x.startswith("flash::flash_fwd_splitkv_kernel")]
        got_ns = int(split[0].split("(")[1].split(",")[1]) if split else 1
        got_splitk = any("splitK" in g for g in k["gemm"])
        want_splitk = any(s > 1 for s in fs["split_k"].values())
        if got_ns != fs["fa2_splits"] or got_splitk != want_splitk:
            bad.append({"forward": f, "fa2_splits": [got_ns, fs["fa2_splits"]], "split_k": [got_splitk, want_splitk]})
    return bad


def verify(run):
    from .emu import Emulator
    cfg = load(run, "config.json")
    t0 = time.time()
    E = Emulator(cfg["gpu_profile"])
    r1pub, r2pub = load(run, "round1.json"), load(run, "round2.json")["columns"]
    wpub = json.load(open(os.path.join(config.path(cfg["weights_dir"]), "root.json")))
    failures = []
    if r1pub.get("weights") != {"root": wpub["root"], "key_commitment": wpub["key_commitment"]}:
        failures.append({"reason": "the weights commitment differs from the one in force at round one"})
    if r1pub["shape"] != {"lens": list(shape(cfg).lens), "new": shape(cfg).new}:
        failures.append({"reason": "round one's batch shape is not the request's"})
    rope = np.load(os.path.join(run, "public", "rope.npz"))
    rope_ok, rope_bad, rope_amb = RP.check(rope["cos"], rope["sin"])
    if not rope_ok:
        failures.append({"reason": f"RoPE tables are not those of positions 0..{len(rope['cos']) - 1} ({rope_bad} entries differ)"})
    why = unsupported(cfg)
    for reason in why:
        failures.append({"reason": "unsupported request: " + reason})
    # every covered element is the zero-knowledge proof's; the others (zk.uncovered) the placeholder's
    by_kind, by_system, placeholder_kinds, n = {}, {"zk": 0, "placeholder": 0}, {}, 0
    for key, specs in load(run, "challenge2.json")["elements"].items():
        b, i = map(int, key.split("/"))
        col = _column(run, cfg, b, i, rope)
        r1s, r2s = r1pub["sequences"][b], r2pub[key]
        want = {"W": wpub["root"], "Wkey": wpub["key_commitment"], "R1": r1s["root"], "R1key": r1s["key_commitment"],
                "R2": r2s["root"], "R2key": r2s["key_commitment"]}
        with open(os.path.join(run, "proofs", f"column_{b}_{i}.pkl"), "rb") as f:
            proofs = pickle.load(f)
        if [tuple(st["element"]) for st, _ in proofs] != [tuple(s) for s in specs]:
            failures.append({"column": [b, i], "reason": "proofs do not cover the challenged elements"})
            continue
        checked = zk.verify_token(run, cfg, col, specs, want, proofs)
        for statement, proof in proofs:
            n += 1
            kind, spec = statement["element"][0], tuple(statement["element"])
            if statement["roots"] != want or statement["column"] != [b, i]:
                ok, reason = False, "statement names different commitment roots or another column"
            elif spec in checked:
                ok, reason = checked[spec]
            elif proof.get("system") != "placeholder-plaintext":
                ok, reason = False, "no circuit covers the element, and its proof is not the placeholder's"
            else:
                ok, reason = placeholder.verify(statement, proof, col, E)
            if spec in checked:
                by_system["zk"] += 1
            else:
                by_system["placeholder"] += 1
                placeholder_kinds[kind] = placeholder_kinds.get(kind, 0) + 1
            c = by_kind.setdefault(kind, [0, 0])
            c[0] += 1
            c[1] += int(not ok)
            if not ok:
                failures.append({"column": [b, i], "element": statement["element"], "reason": reason})
    l0_columns, l0 = [list(c) for c in _layer0_columns(run)], [0, 0]
    if l0_columns:
        with open(os.path.join(run, "proofs", "layer0.pkl"), "rb") as f:
            l0_proofs = pickle.load(f)
        if [st["column"] for st, _ in l0_proofs] != l0_columns:
            failures.append({"reason": "layer-0 proofs do not cover the challenged positions"})
        specs = L0.specs(S.Dims())
        for statement, proofs in l0_proofs:
            (b, j), got = statement["column"], statement["roots"]      # R2: the check's commitment, the prover's
            r1s = r1pub["sequences"][b]
            want = {"W": wpub["root"], "Wkey": wpub["key_commitment"], "R1": r1s["root"], "R1key": r1s["key_commitment"]}
            if set(got) != {*want, "R2", "R2key"} or any(got[k] != want[k] for k in want):
                ok, reason = False, "statement names different commitment roots"
            else:
                checked = zk.verify_token(run, cfg, _column(run, cfg, b, j, rope, layer0=True), specs, got, proofs)
                bad = [(s, why) for s, (good, why) in checked.items() if not good]
                if set(checked) != set(map(tuple, specs)):          # every element of the check, and no other
                    ok, reason = False, "the zero-knowledge proofs do not check the check's elements"
                else:
                    ok = not bad
                    reason = f"{len(bad)} of {len(specs)} elements not proven, the first {list(bad[0][0])}: {bad[0][1]}" if bad else ""
            l0[0] += 1
            l0[1] += int(not ok)
            if not ok:
                failures.append({"column": [b, j], "element": ["layer0", b, j], "reason": reason})
    bound = []
    for b, r1s in enumerate(r1pub["sequences"]):
        roots = {"W": wpub["root"], "Wkey": wpub["key_commitment"], "R1": r1s["root"], "R1key": r1s["key_commitment"]}
        ok, reason = _verify_binding(run, cfg, _column(run, cfg, b, 0, rope), f"zk_tokens_{b}", f"tokens_{b}.pkl", roots, r1s.get("tokens"))
        bound.append(ok)
        if not ok:
            failures.append({"sequence": b, "reason": "the token ids are not bound to the client's commitment: " + reason})
    return _dump(run, "verdict.json", {"accepted": not failures, "proofs_checked": n, "by_kind": by_kind, "by_system": by_system,
                                       "tokens_bound": bound,
                                       "layer0_checks": l0, "layer0_columns": l0_columns,
                                       "placeholder_by_kind": placeholder_kinds, "challenges_fresh": challenges_fresh(run),
                                       "rope_tables_ok": rope_ok, "rope_ambiguous_entries": rope_amb,
                                       "shape_supported": not why,
                                       "failures": failures[:50], "n_failures": len(failures),
                                       "verify_seconds": time.time() - t0})


PHASES = {"serve": serve, "benchmark": benchmark, "challenge1": challenge1, "replay": replay, "commit2": commit2,
          "challenge2": challenge2, "prove": prove, "verify": verify, "client": client_check}

if __name__ == "__main__":
    import sys
    run = sys.argv[2]
    print(json.dumps(PHASES[sys.argv[1]](run), indent=1, default=str)[:4000])
