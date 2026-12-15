"""The two-round protocol.  Each phase is a function on a run directory, so it can be called from the
notebook, from the command line, or from a Slurm job:

  prover    serve       GPU   prefill; commit R1 (hidden state + key/value rows of every token)
  verifier  challenge1        pick tokens
  prover    replay      GPU   rerun the prefill, keep the challenged tokens' interior rows
  prover    commit2           FA2 interiors through the emulator; commit R2 per challenged token

Every commitment (W, R1, R0, R2) is one keyed BLAKE3 hash of one message (poc/b3commit.py).
  verifier  challenge2        pick elements (and layer-0 spot checks)
  prover    prove             zero-knowledge proofs of the sampled elements and the spot checks' (poc/zk.py)
  verifier  verify            check every proof against the public roots

run_dir/public is what the verifier sees; run_dir/private is the prover's.
"""
import dataclasses
import json
import math
import os
import pickle
import secrets
import time

import numpy as np

from . import b3commit as BC
from . import config
from . import blake3 as B3
from . import layer0 as L0
from . import r1 as R1
from . import rope as RP
from . import placeholder, sampling, zk
from . import slices as S
from . import tokens as TK

DEFAULTS = {
    "model": "Qwen/Qwen3-4B",
    "gpu_profile": "H100",
    "seq_len": 500,
    "text_file": "data/moby_dick.txt",            # paths in a config are relative to the repository root
    "text_offset": 26774,
    "weights_dir": "runs/weights_qwen3_4b",
    "n_tokens": 2,              # tokens challenged in round one
    "phi": 0.001,               # fraction of a challenged token's work that gets proven
    "bound": None,              # work weighting, with "confidence": instead of phi, sample so that faking this share of
    "confidence": None,         # a challenged token's work is caught with this probability (lam = ln(1/(1-c)) / (bound W))
    "weighting": "work",        # work | bits | uniform | combined (max of the work and the bits rule)
    "phi_bits": 0.033,          # combined weighting: fraction of a challenged token's output bits sampled (3.3% ~ plain bits weighting at phi 0.1%)
    "r1_kv": True,              # False: protocol variant without key/value rows in round one (they move to R2)
    "context_len": 0,           # > 0: the request continues an earlier one whose KV cache (this many tokens of the
                                # same text, committed by that request's round one, "R0") it reads
    "evasion": 0.2,             # cheater's allowed chance of going undetected, for the reported bound
    "min_per_kind": 0,          # test aid: also sample this many elements of every kind
    "verifier_seed": None,      # demo aid: draw the challenges from this seed (predictable), not fresh randomness
    "force_tokens": [],         # test aid: always challenge these tokens
    "force_elements": [],       # test aid: always sample these element specs (in every challenged token)
    "cheat": None,              # dishonest prover: {"layer", "module", "token", "index", "bit"}
    "cheat_prefix": None,       # dishonest prover: {"text": ..., "mode": "shared" | "per_challenge"}: computes with
                                # the first tokens replaced by this hidden text, while committing the declared token
                                # ids.  per_challenge (needs r1_kv False): each challenged token is shown its own
                                # history, the declared text's run for prefix positions, the hidden run otherwise
    "layer0_checks": 0,         # verifier: layer-0 spot checks on tokens drawn from the whole sequence (poc/layer0.py)
}
# Settings with no default, for either protocol: poc/zk.py reads them when a run sets them.
OPTIONAL = {"zk_caps", "zk_bundle"}
MIN_SEQ = 385                   # below this FA2 uses split-KV kernels on H100 (32 heads), outside the emulator


# ============================================================
# Files
# ============================================================
def _p(run, *parts):
    path = os.path.join(run, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _dump(run, name, obj):
    if name in ("config.json", "round1.json"):
        try:
            os.remove(_p(run, "public", "benchmark.json"))
        except FileNotFoundError:
            pass
    with open(_p(run, "public", name), "w") as f:
        json.dump(obj, f, indent=1)
    return obj


def load(run, name):
    with open(os.path.join(run, "public", name)) as f:
        return json.load(f)


PINNED = "challenges from a pinned verifier_seed: predictable to the prover, for a reproducible demonstration only"


def challenge_randomness(run, cfg, answers):
    """The verifier's randomness for one challenge, drawn when the challenge is: after `answers` (the prover's
    commitment it answers, a public file) exists.  By default 128 fresh bits from the OS.  A run that sets
    `verifier_seed` draws every challenge from that seed instead: reproducible, and predictable to a prover who reads
    the config before committing, so a pinned seed is for demonstrations only (PINNED, in every challenge file and the
    verdict).  Returns the entropy and the record of it the challenge file keeps."""
    if not os.path.exists(_p(run, "public", answers)):
        raise RuntimeError(f"a challenge answers {answers}, which does not exist yet")
    seed = cfg.get("verifier_seed")
    if seed is None:
        e = secrets.randbits(128)
        return e, {"fresh": True, "entropy": f"{e:032x}"}
    return int(seed), {"fresh": False, "pinned_seed": int(seed), "note": PINNED}


def challenges_fresh(run):
    """Whether both challenges of a run came from fresh verifier randomness (runs before it was recorded: no)."""
    return all(load(run, c).get("randomness", {}).get("fresh", False) for c in ("challenge1.json", "challenge2.json"))


def init(run, **overrides):
    cfg = {**DEFAULTS, **overrides}
    if cfg["model"] != DEFAULTS["model"] and not cfg.get("dims"):   # shapes from the model's own config.json
        from . import weights
        cfg["dims"] = dataclasses.asdict(weights.model_dims(cfg["model"]))
    assert cfg["seq_len"] >= MIN_SEQ, f"seq_len must be >= {MIN_SEQ} on H100 (FA2 split-KV below that)"
    assert cfg["context_len"] % S.BLOCK == 0, f"context_len must be a multiple of {S.BLOCK}"
    assert not cfg["context_len"] or (cfg["r1_kv"] and not cfg["cheat"] and not cfg["cheat_prefix"]
                                      and not cfg["layer0_checks"]), "context_len: honest prover with KV in R1 only"
    assert not cfg["layer0_checks"] or cfg["r1_kv"], "layer0_checks: the key/value rows in round one (r1_kv) only"
    _dump(run, "config.json", cfg)
    key_path = _p(run, "private", "prover_key.bin")
    if not os.path.exists(key_path):
        with open(key_path, "wb") as f:
            f.write(os.urandom(32))
    return cfg


def _ids(cfg, tok):
    """(declared token ids, token ids actually computed, hidden prefix length); the two differ only for
    the hidden-prefix prover."""
    from . import gpu
    ids = gpu.tokenize(tok, config.path(cfg["text_file"]), cfg["text_offset"], cfg["seq_len"])
    cp = cfg.get("cheat_prefix")
    if not cp:
        return ids, ids, 0
    import torch
    hidden = tok(cp["text"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(ids.device)
    assert hidden.shape[1] < ids.shape[1]
    return ids, torch.cat([hidden, ids[:, hidden.shape[1]:]], 1), hidden.shape[1]


def _bind_tokens(run, sequences):
    """Round one's T of each sequence (poc/tokens.py): its public record, and the client's receipt (private/client.json:
    the token ids each client sent and received, and the key of its T)."""
    keys = [TK.fresh_key() for _ in sequences]
    with open(_p(run, "private", "client.json"), "w") as f:
        json.dump({"sequences": [{"tokens": [int(t) for t in ids], "token_key": k.hex()} for ids, k in zip(sequences, keys)]}, f)
    return [TK.commit(ids, k)[1] for ids, k in zip(sequences, keys)]


def client_check(run):
    """Each client's check of round one's T against the token ids it sent and received and the key it got: [ok]."""
    pub = load(run, "round1.json")
    records = [s["tokens"] for s in pub["sequences"]] if "sequences" in pub else [pub["tokens"]]
    with open(os.path.join(run, "private", "client.json")) as f:
        mine = json.load(f)["sequences"]
    return [TK.client_check(c["tokens"], c["token_key"], r) for c, r in zip(mine, records)] if len(mine) == len(records) else [False]


def _per_challenge(cfg):
    cp = cfg.get("cheat_prefix") or {}
    if cp.get("mode") == "per_challenge":
        assert not cfg.get("r1_kv", True), "per-challenge histories need the variant without KV rows in round one"
        return True
    return False


def _key(run):
    with open(os.path.join(run, "private", "prover_key.bin"), "rb") as f:
        return f.read()


def _dims(cfg):
    """The model's shapes: the run's own (`init` puts them in its config for any model but the default),
    else Qwen3-4B's."""
    return S.Dims(**cfg["dims"]) if cfg.get("dims") else S.Dims()


# ============================================================
# Commitments
# ============================================================
def commit(k, layout, get, keep_from=BC.KEEP_FROM):
    """Hierarchical keyed BLAKE3 commitment of the groups' values (get(name) -> array): one hash per
    group, one over the group digests.  Returns (tree, stats)."""
    t0 = time.time()
    tree = BC.HierTree(layout, get, k, keep_from)
    return tree, {"root": tree.root, "key_commitment": BC.key_commitment(k), "groups": len(layout.groups),
                  "leaves": sum(n for n, _, _ in layout.groups.values()), "chunks": tree.n_chunks(),
                  "data_bytes": layout.data_bytes, "tree_bytes_kept": tree.stored_bytes(),
                  "hash_seconds_python": time.time() - t0}


def r2_getter(rows, fa2, d, hist=None, t=None):
    """rows: this token's interior rows (name -> [L, ...]); fa2: its FA2 interiors (kind -> [L, heads, ...]);
    hist: the key/value rows it reads ({"k", "v"}: [L, M, kvh, D]), committed in R2 only without KV in R1."""
    def get(name):
        if name[:2] in ("k/", "v/"):
            kind, l, g = name.split("/")
            return hist[kind][int(l), :t + 1, int(g)]
        if name in ("embed", "final_norm"):
            return rows[name][None]
        if name == "logits":
            return rows[name]
        l, rest = name[1:].split("/", 1)
        l = int(l)
        if rest.startswith("fa2/"):
            _, h, kind = rest.split("/")
            return fa2.value(l, int(h), kind) if callable(fa2) else fa2[kind][l, int(h)]
        a = rows[rest][l]
        return a[None] if rest in ("rms1", "rms2") else a.reshape(-1) if rest == "q_rope" else a
    return get


class FA2Rows:
    """The prover's FA2 interiors of one challenged token (or decode column), recomputed with the emulator per
    (layer, head) when an opening needs them (they are not stored).  Sampled elements come in layer/head order, so a
    small cache serves the consecutive openings of one head.  compute(l, h): the interiors, with "out"; expected(l, h):
    the GPU's output of that head row.  strict: a differing output raises (the prover), else it is counted (commit2).
    retain: interior kinds kept for every head row once computed (small ones read after the cache has moved on: the
    split-KV outputs, whose R2 groups follow all others), so no head row is computed twice."""

    def __init__(self, compute, expected, keep=64, strict=True, retain=()):
        self.compute, self.expected, self.keep, self.strict, self.cache = compute, expected, keep, strict, {}
        self.retain, self.kept = tuple(retain), {}
        self.recomputed = self.differing = 0

    def value(self, l, h, kind):
        """One interior kind of head row (l, h)."""
        if (l, h) not in self.cache and kind in self.retain and (l, h) in self.kept:
            return self.kept[(l, h)][kind]
        return self(l, h)[kind]

    @classmethod
    def prefill(cls, E, d, t, rows, hist, keep=64):
        m = t + 1

        def compute(l, h):
            g = h // (d.heads // d.kv_heads)
            return S.fa2_row(E, rows["q_rope"][l, h], hist["k"][l, :m, g], hist["v"][l, :m, g], d.scale_log2)
        return cls(compute, lambda l, h: rows["fa2_out"][l, h], keep)

    def __call__(self, l, h):
        if (l, h) not in self.cache:
            if len(self.cache) >= self.keep:
                self.cache.pop(next(iter(self.cache)))
            r = self.compute(l, h)
            if not np.array_equal(r["out"], self.expected(l, h)):
                assert not self.strict, (l, h)
                self.differing += 1
            self.cache[(l, h)] = r
            if self.retain:
                self.kept[(l, h)] = {k: r[k] for k in self.retain if k in r}
            self.recomputed += 1
        return self.cache[(l, h)]


def fa2_interiors(E, d, t, rows, r1):
    """Replay FA2 for one token with the emulator, one row per (layer, head).  Returns the interior
    arrays and how many head outputs differ from the hardware's (must be 0)."""
    m, c = t + 1, d.scale_log2
    out = {"score": np.zeros((d.layers, d.heads, m), S.F4), "soft": np.zeros((d.layers, d.heads, m), S.SOFT),
           "state": np.zeros((d.layers, d.heads, S.n_tiles(m), 2), S.F4),
           "acc": np.zeros((d.layers, d.heads, S.n_blocks(m), d.head_dim), S.F4)}
    bad = 0
    for l in range(d.layers):
        for h in range(d.heads):
            g = h // (d.heads // d.kv_heads)
            r = S.fa2_row(E, rows["q_rope"][l, h], r1["k"][l, :m, g], r1["v"][l, :m, g], c)
            for kind in out:
                out[kind][l, h] = r[kind]
            bad += int(not np.array_equal(r["out"], rows["fa2_out"][l, h]))
    return out, bad


# ============================================================
# Prover phases
# ============================================================
def commit_weights(cfg):
    """Once per model: the public weights root."""
    from . import weights
    d = config.path(cfg["weights_dir"])
    os.makedirs(d, exist_ok=True)
    key_path = os.path.join(d, "weights_key.bin")
    if not os.path.exists(key_path):
        with open(key_path, "wb") as f:
            f.write(os.urandom(32))
    stats = weights.commit(cfg["model"], _dims(cfg), open(key_path, "rb").read(), os.path.join(d, "tree.pkl"))
    with open(os.path.join(d, "root.json"), "w") as f:
        json.dump(stats, f, indent=1)
    return stats


def serve(run, loaded=None):
    """GPU.  The prefill a client would get, plus the round-one commitment."""
    from . import gpu
    cfg = load(run, "config.json")
    weights = _weights_pub(cfg)
    tok, model = loaded or gpu.load(cfg["model"])
    if cfg.get("context_len"):
        return _serve_ctx(run, cfg, tok, model, weights)
    ids, used, P = _ids(cfg, tok)
    key = R1.key(_key(run))
    patch = None
    if _per_challenge(cfg):                               # commit the declared text's states for the prefix positions
        hA = gpu.last_hidden(model, ids)
        patch = lambda h: __import__("torch").cat([hA[:P], h[P:]])
    hs = gpu.cheat_hooks(model, cfg["cheat"])             # the dishonest prover's flipped bit, if any
    try:
        stats = gpu.serve_round1(model, used, key, commit_ids=ids, kv=cfg.get("r1_kv", True), hidden_patch=patch)
    finally:
        for h in hs:
            h.remove()
    stats.update(key_commitment=R1.key_commitment(key), chunks=stats["data_bytes"] // R1.CH,
                 gpu=__import__("torch").cuda.get_device_name(0), M=cfg["seq_len"], first_tokens=tok.decode(ids[0, :16]),
                 weights=weights, tokens=_bind_tokens(run, [ids[0].tolist()])[0])
    return _dump(run, "round1.json", stats)


def benchmark(run, loaded=None):
    """GPU, separate from serving.  Times the prefill with and without round one (gpu.time_round1: interleaved rounds,
    medians) and the hash alone, on the run's own request; for a request continuing an earlier one, both requests."""
    from . import gpu
    cfg = load(run, "config.json")
    tok, model = loaded or gpu.load(cfg["model"])
    if cfg.get("context_len"):
        C = cfg["context_len"]
        ctx_ids, ids = _ctx_ids(cfg, tok)
        prior = gpu.time_round1(model, ctx_ids, R1.key(_key(run), "R0"), keep_cache=True)
        past = gpu.prefill_cache(model, ctx_ids)
        out = {**gpu.time_round1(model, ids, R1.key(_key(run)), past=past, kv_from=C), "prior_request": prior}
    else:
        ids, used, P = _ids(cfg, tok)
        patch = None
        if _per_challenge(cfg):
            hA = gpu.last_hidden(model, ids)
            patch = lambda h: __import__("torch").cat([hA[:P], h[P:]])
        hs = gpu.cheat_hooks(model, cfg["cheat"])
        try:
            out = gpu.time_round1(model, used, R1.key(_key(run)), commit_ids=ids, kv=cfg.get("r1_kv", True), hidden_patch=patch)
        finally:
            for h in hs:
                h.remove()
    out["same_root_as_served"] = benchmark_matches(out, load(run, "round1.json"))
    return _dump(run, "benchmark.json", out)


def benchmark_matches(t, r):
    """Compare measured roots with this request, including every sequence or the prior context."""
    if "sequences" in r:
        return t.get("roots") == [s["root"] for s in r["sequences"]]
    return t.get("root") == r["root"] and t.get("prior_request", {}).get("root") == r.get("r0_root")


def current_benchmark(run, r=None):
    try:
        t = load(run, "benchmark.json")
    except FileNotFoundError:
        return None
    r = r or load(run, "round1.json")
    return t if benchmark_matches(t, r) else None


def gpu_hash_rate(run):
    """The GPU BLAKE3 rate for estimates: the benchmark's median (warm) if the run has one, else the served commitment's
    single launch (which includes the launch's first-call costs)."""
    r = load(run, "round1.json")
    return (current_benchmark(run, r) or r)["hash_gpu_bytes_per_second"]


def require_weights(cfg):
    """The weights directory, if the prover's own commitment is there: its tree and key, not only the public root.  A
    clone of the repository has only the root; the tree and key stay on the machine that made them."""
    d = config.path(cfg["weights_dir"])
    missing = [f for f in ("root.json", "tree.pkl", "weights_key.bin") if not os.path.exists(os.path.join(d, f))]
    if missing:
        raise FileNotFoundError(
            f"{d}: no {', '.join(missing)}. The prover's weights tree and key stay on the machine that made them (a "
            f"clone has only the public root): commit the weights on this machine first (python -m poc.cli "
            f"commit-weights RUN), which makes a new key and so a new root, or point weights_dir at a new directory")
    return d


def _weights_pub(cfg):
    """The weights commitment (root, key commitment) in force when round one is committed: the prover's own (checked
    before serving, so a request is never committed to weights it cannot open)."""
    w = json.load(open(os.path.join(require_weights(cfg), "root.json")))
    return {"root": w["root"], "key_commitment": w["key_commitment"]}


def _ctx_ids(cfg, tok):
    """(context ids [1, C], this request's ids [1, N]): one text, the first C tokens served earlier."""
    from . import gpu
    C, N = cfg["context_len"], cfg["seq_len"]
    ids = gpu.tokenize(tok, config.path(cfg["text_file"]), cfg["text_offset"], C + N)
    return ids[:, :C], ids[:, C:]


def _serve_ctx(run, cfg, tok, model, weights):
    """The earlier request (C tokens, its own round one R0), then this request: N new tokens reading the
    earlier request's KV cache, committing only their own rows (R1)."""
    from . import gpu
    import torch
    C = cfg["context_len"]
    ctx_ids, ids = _ctx_ids(cfg, tok)
    k0, k1 = R1.key(_key(run), "R0"), R1.key(_key(run))
    cache = {}
    prior = gpu.serve_round1(model, ctx_ids, k0, keep_cache=cache)      # the earlier request, keeping its cache
    prior.update(key_commitment=R1.key_commitment(k0), chunks=prior["data_bytes"] // R1.CH, M=C)
    stats = gpu.serve_round1(model, ids, k1, past=cache["past"], kv_from=C)   # reading the cache that request left
    stats.update(key_commitment=R1.key_commitment(k1), chunks=stats["data_bytes"] // R1.CH,
                 gpu=torch.cuda.get_device_name(0), M=cfg["seq_len"], context=C, prior_request=prior,
                 r0_root=prior["root"], r0_key_commitment=prior["key_commitment"],
                 first_tokens=tok.decode(ids[0, :16]), weights=weights, tokens=_bind_tokens(run, [ids[0].tolist()])[0])
    return _dump(run, "round1.json", stats)


def _replay_ctx(run, cfg, tok, model, tokens):
    from . import gpu
    C = cfg["context_len"]
    ctx_ids, ids = _ctx_ids(cfg, tok)
    t0 = time.time()
    r0, _, _ = gpu.run(model, ctx_ids)                    # the earlier request's round-one data
    past = gpu.prefill_cache(model, ctx_ids)
    r1, rope, rows = gpu.run(model, ids, rows=[t - C for t in tokens], past=past)   # k/v: all C + N positions
    # this request's kernels (the earlier request's own prefill is its own proof's business)
    _check_kernels(run, gpu.kernels(model, ids, past))
    rope["offset"] = np.array(C)
    np.savez(_p(run, "private", "r0.npz"), **r0)
    np.savez(_p(run, "private", "r1.npz"), **r1)
    np.savez(_p(run, "private", "rows.npz"), **rows)
    np.savez(_p(run, "public", "rope.npz"), **rope)
    return {"replay_seconds": time.time() - t0, "tokens": tokens}


def _check_kernels(run, kern):
    """The prover's own check, on the replay, that the GPU ran kernels inside the emulator's model (kernel dispatch is
    a function of the shapes, libraries and GPU model, so the replay runs the served request's).  The verifier needs
    no report: seq_len >= MIN_SEQ puts the request inside, and the circuits bind the arithmetic."""
    with open(_p(run, "private", "replay_kernels.json"), "w") as f:
        json.dump(kern, f)
    if not kern["in_emulator_domain"]:
        raise RuntimeError(f"the GPU ran kernels outside the emulator's model: {kern}")


def replay(run, loaded=None):
    """GPU.  Rerun the same prefill and keep the challenged tokens' interior rows; check the kernels it ran."""
    from . import gpu
    cfg = load(run, "config.json")
    tokens = load(run, "challenge1.json")["tokens"]
    tok, model = loaded or gpu.load(cfg["model"])
    if cfg.get("context_len"):
        return _replay_ctx(run, cfg, tok, model, tokens)
    ids, used, P = _ids(cfg, tok)
    t0 = time.time()
    r1, rope, rows = gpu.run(model, used, rows=tokens, cheat=cfg["cheat"])
    r1["tokens"] = ids[0].cpu().numpy().astype(np.uint32)   # the declared ids (what round one committed)
    if _per_challenge(cfg):
        # Each challenged token gets its own history: the declared text's run if it lies in the prefix,
        # the hidden run otherwise.  Round one held the declared run's states for the prefix positions.
        r1A, _, rowsA = gpu.run(model, ids, rows=tokens)
        r1["hidden"][:P] = r1A["hidden"][:P]
        pick = [t < P for t in tokens]
        for name in rows:
            for i in range(len(tokens)):
                if pick[i]:
                    rows[name][i] = rowsA[name][i]
        rows["hist_k"] = np.stack([(r1A if pick[i] else r1)["k"] for i in range(len(tokens))])
        rows["hist_v"] = np.stack([(r1A if pick[i] else r1)["v"] for i in range(len(tokens))])
    _check_kernels(run, gpu.kernels(model, used))
    np.savez(_p(run, "private", "r1.npz"), **r1)
    np.savez(_p(run, "private", "rows.npz"), **rows)
    np.savez(_p(run, "public", "rope.npz"), **rope)        # cos/sin are public inputs
    return {"replay_seconds": time.time() - t0, "tokens": tokens}


def commit2(run):
    """CPU.  Rebuild R1 (must reproduce the committed root), replay FA2 with the emulator, commit R2."""
    from .emu import Emulator
    cfg, d, key = load(run, "config.json"), _dims(load(run, "config.json")), _key(run)
    tokens = load(run, "challenge1.json")["tokens"]
    r1 = dict(np.load(os.path.join(run, "private", "r1.npz")))
    rows = dict(np.load(os.path.join(run, "private", "rows.npz")))
    t0 = time.time()
    kv, C = cfg.get("r1_kv", True), cfg.get("context_len", 0)
    tree1 = B3.Tree(R1.message(r1, d, cfg["seq_len"], kv, C), R1.key(key), BC.KEEP_FROM)   # CPU rebuild of the GPU's tree
    s1 = {"root": tree1.root, "rebuild_seconds": time.time() - t0}
    with open(_p(run, "private", "r1_tree.pkl"), "wb") as f:
        pickle.dump(tree1, f)
    extra = {}
    if C:
        r0 = dict(np.load(os.path.join(run, "private", "r0.npz")))
        tree0 = B3.Tree(R1.message(r0, d, C), R1.key(key, "R0"), BC.KEEP_FROM)
        with open(_p(run, "private", "r0_tree.pkl"), "wb") as f:
            pickle.dump(tree0, f)
        extra = {"replay_reproduces_r0_root": tree0.root == load(run, "round1.json")["r0_root"],
                 "cache_equals_earlier_requests_rows": bool(np.array_equal(r0["k"], r1["k"][:, :C])
                                                            and np.array_equal(r0["v"], r1["v"][:, :C]))}
        del r0
    E, out = Emulator(cfg["gpu_profile"]), {}
    rate = gpu_hash_rate(run)                                          # this run's GPU BLAKE3 rate
    for i, t in enumerate(tokens):
        rows_t = {k: v[i] for k, v in rows.items()}
        hist = {"k": rows_t.pop("hist_k"), "v": rows_t.pop("hist_v")} if "hist_k" in rows_t else r1
        t0 = time.time()
        fa2, bad = fa2_interiors(E, d, t, rows_t, hist)
        t_fa2 = time.time() - t0
        stale = _p(run, "private", f"fa2_{t}.npz")             # interiors are no longer stored (FA2Rows recomputes)
        if os.path.exists(stale):
            os.remove(stale)
        tree2, s2 = commit(BC.key(key, f"R2/{t}"), BC.groups_layout("R2", d, t, not kv), r2_getter(rows_t, fa2, d, hist, t))
        with open(_p(run, "private", f"r2_tree_{t}.pkl"), "wb") as f:
            pickle.dump(tree2, f)
        fa2_bytes = sum(v.nbytes for v in fa2.values())
        s2.update(fa2_replay_seconds=t_fa2, fa2_heads_differing_from_hardware=bad, fa2_interior_bytes=fa2_bytes,
                  hash_seconds_gpu_estimate=s2["data_bytes"] / rate)
        out[str(t)] = s2
    kp = os.path.join(run, "private", "replay_kernels.json")        # the replay's own check (_check_kernels)
    kern_ok = json.load(open(kp))["in_emulator_domain"] if os.path.exists(kp) else None
    return _dump(run, "round2.json", {"replay_kernels_in_emulator_domain": kern_ok,
                                      "replay_reproduces_round1_root": s1["root"] == load(run, "round1.json")["root"],
                                      "r1_rebuild_seconds_cpu": s1["rebuild_seconds"], **extra,
                                      "tokens": out, "gpu_blake3_bytes_per_second": rate})


class Prover:
    """Opens committed leaves and produces one proof per sampled element."""

    def __init__(self, run):
        from .weights import Checkpoint
        self.run, self.cfg = run, load(run, "config.json")
        self.d, self.key = _dims(self.cfg), _key(run)
        self.r1 = dict(np.load(os.path.join(run, "private", "r1.npz")))
        self.rows = dict(np.load(os.path.join(run, "private", "rows.npz")))
        self.tokens = load(run, "challenge1.json")["tokens"]
        from .emu import Emulator
        self.E = Emulator(self.cfg["gpu_profile"])
        self.rope = dict(np.load(os.path.join(run, "public", "rope.npz")))
        self.ck = Checkpoint(self.cfg["model"])
        wd = require_weights(self.cfg)
        wpub = json.load(open(os.path.join(wd, "root.json")))
        self.trees = {"W": pickle.load(open(os.path.join(wd, "tree.pkl"), "rb")),
                      "R1": pickle.load(open(os.path.join(run, "private", "r1_tree.pkl"), "rb"))}
        r1pub = load(run, "round1.json")
        self.roots = {"W": wpub["root"], "Wkey": wpub["key_commitment"], "R1": r1pub["root"], "R1key": r1pub["key_commitment"]}
        self.kv, self.ctx = self.cfg.get("r1_kv", True), self.cfg.get("context_len", 0)
        self.keys = {"W": BC.key(open(os.path.join(wd, "weights_key.bin"), "rb").read(), "W"), "R1": R1.key(self.key)}
        r1msg = R1.message(self.r1, self.d, self.cfg["seq_len"], self.kv, self.ctx)
        self.read = {"W": self.ck.group, "R1": lambda lo, hi: r1msg[lo:hi]}     # W, R2: group getters; R1, R0: bytes
        if self.ctx:
            r0msg = R1.message(dict(np.load(os.path.join(run, "private", "r0.npz"))), self.d, self.ctx)
            self.keys["R0"], self.read["R0"] = R1.key(self.key, "R0"), (lambda lo, hi: r0msg[lo:hi])
            self.trees["R0"] = pickle.load(open(os.path.join(run, "private", "r0_tree.pkl"), "rb"))
            self.roots.update(R0=r1pub["r0_root"], R0key=r1pub["r0_key_commitment"])
        for tree, root in [("W", "W"), ("R1", "R1")] + ([("R0", "R0")] if self.ctx else []):
            assert self.trees[tree].root == self.roots[root], tree

    def token(self, t):
        i = self.tokens.index(t)
        j = t - self.ctx                                   # row of the RoPE tables (they start at the context end)
        self.tok = S.Token(self.d, self.cfg["seq_len"], t, self.rope["cos"][j], self.rope["sin"][j], self.kv, self.ctx)
        rows_t = {k: v[i] for k, v in self.rows.items()}
        hist = {"k": rows_t.pop("hist_k"), "v": rows_t.pop("hist_v")} if "hist_k" in rows_t else self.r1
        self.fa2 = FA2Rows.prefill(self.E, self.d, t, rows_t, hist)
        self.read["R2"] = r2_getter(rows_t, self.fa2, self.d, hist, t)
        self.keys["R2"] = BC.key(self.key, f"R2/{t}")
        self.trees["R2"] = pickle.load(open(os.path.join(self.run, "private", f"r2_tree_{t}.pkl"), "rb"))
        r2pub = load(self.run, "round2.json")["tokens"][str(t)]
        self.roots.update(R2=r2pub["root"], R2key=r2pub["key_commitment"])
        assert self.trees["R2"].root == self.roots["R2"]
        return self.tok

    def open(self, ref):
        tree, group, start, count = ref
        fn = BC.open_hier if tree in ("W", "R2") else BC.open_leaves
        return fn(self.trees[tree], self.read[tree], self.keys[tree], self.tok.layouts[tree], tree, group, start, count)

    def layer0(self, j):
        """The elements of the layer-0 spot check of token j (poc/layer0.py), with the check's commitment of what they
        compute in between in R2's place: [(statement, proof)] as `prove` makes them."""
        M = self.cfg["seq_len"]
        assert self.kv and not self.ctx, "layer-0 spot checks need the key/value rows in round one"
        self.tok = S.Token(self.d, M, j, self.rope["cos"][j], self.rope["sin"][j], layer0=True)
        tid = int(self.r1["tokens"][j])
        values = L0.interior(self.E, self.d, M, lambda g: self.ck.group(g)[tid] if g == "embed.w" else self.ck.group(g))
        self.read["R2"], self.keys["R2"] = values.__getitem__, BC.key(self.key, f"L0/{j}")
        self.trees["R2"], _ = commit(self.keys["R2"], self.tok.layouts["R2"], self.read["R2"])
        self.roots.update(R2=self.trees["R2"].root, R2key=BC.key_commitment(self.keys["R2"]))
        return [self.prove(s) for s in L0.specs(self.d)]

    def binding(self):
        """The binding of the request's token ids to the client's T (poc/tokens.py): [(statement, proof)]."""
        M, C = self.cfg["seq_len"], self.ctx
        self.tok = S.Token(self.d, M, C, self.rope["cos"][0], self.rope["sin"][0], self.kv, C)
        b = TK.Binding(self.tok, "zk_tokens")
        client = json.load(open(os.path.join(self.run, "private", "client.json")))["sequences"][0]
        t = load(self.run, "round1.json")["tokens"]
        statement = {"check": "tokens", "element": list(TK.Binding.SPEC),
                     "roots": {**{k: self.roots[k] for k in ("W", "Wkey", "R1", "R1key")}, "T": t["root"], "Tkey": t["key_commitment"]}}
        witness = b.witness(self.open, self.r1["tokens"].tolist(), bytes.fromhex(client["token_key"]))
        return b, [(statement, placeholder.prove(statement, witness))]

    def prove(self, spec):
        spec = tuple(spec)
        aux = {"token_id": int(self.r1["tokens"][self.tok.t - self.tok.ctx])} if spec[0] == "embed" else None
        witness = element_witness(self.tok, spec, aux, self.open)
        statement = {"token": self.tok.t, "M": self.cfg["seq_len"], "element": list(spec), "roots": dict(self.roots)}
        return statement, placeholder.prove(statement, witness)


def element_witness(tok, spec, aux, open_ref):
    """The openings of an element's inputs and output (open_ref(tree, group, start, count) -> opening), and aux."""
    out = tok.output(spec)
    return {"inputs": [open_ref(r) for r in tok.inputs(spec, aux)], "output": open_ref((out[0], out[1], out[2], 1)),
            "aux": aux}


L0_ROOTS = ("W", "Wkey", "R1", "R1key")


def prove(run):
    P, t0, n, rec, zs = Prover(run), time.time(), 0, 0, {}
    for t, specs in load(run, "challenge2.json")["elements"].items():
        P.token(int(t))
        proofs = [P.prove(s) for s in specs]
        proofs, zs[t] = zk.prove_token(run, P.cfg, P.tok, proofs)
        n += len(proofs)
        rec += P.fa2.recomputed
        with open(_p(run, "proofs", f"token_{t}.pkl"), "wb") as f:
            pickle.dump(proofs, f)
    l0 = load(run, "challenge2.json").get("layer0_tokens", [])
    checks = []
    for j in l0:
        elements = P.layer0(j)
        proofs, zs[f"layer0_{j}"] = zk.prove_token(run, P.cfg, P.tok, elements)
        checks.append(({"check": "layer0", "token": j, "M": P.cfg["seq_len"], "roots": proofs[0][0]["roots"]}, proofs))
    if l0:
        with open(_p(run, "proofs", "layer0.pkl"), "wb") as f:
            pickle.dump(checks, f)
    b, binding = P.binding()
    binding, zs["tokens"] = zk.prove_token(run, P.cfg, b, binding)
    with open(_p(run, "proofs", "tokens.pkl"), "wb") as f:
        pickle.dump(binding, f)
    return {"proofs": n, "layer0_proofs": len(l0), "fa2_rows_recomputed": rec, "prove_seconds": time.time() - t0, "zk": zs}


# ============================================================
# Verifier phases
# ============================================================
def challenge1(run):
    cfg = load(run, "config.json")
    entropy, randomness = challenge_randomness(run, cfg, "round1.json")
    rng = np.random.default_rng([entropy, 1])
    forced = [int(t) for t in cfg["force_tokens"]]
    C = cfg.get("context_len", 0)
    pool = [t for t in range(C, C + cfg["seq_len"]) if t not in forced]
    extra = rng.choice(pool, size=max(0, cfg["n_tokens"] - len(forced)), replace=False).tolist()
    return _dump(run, "challenge1.json", {"tokens": sorted(forced + [int(t) for t in extra]), "randomness": randomness})


def _token(run, cfg, t):
    rope = np.load(os.path.join(run, "public", "rope.npz"))
    C = cfg.get("context_len", 0)
    return S.Token(_dims(cfg), cfg["seq_len"], t, rope["cos"][t - C], rope["sin"][t - C], cfg.get("r1_kv", True), C)


def challenge2(run):
    cfg = load(run, "config.json")
    entropy, randomness = challenge_randomness(run, cfg, "round2.json")
    rng = np.random.default_rng([entropy, 2])
    elements, plans = {}, {}
    for t in load(run, "challenge1.json")["tokens"]:
        tok = _token(run, cfg, t)
        pl = sampling.plan(tok, cfg["phi"], cfg["weighting"], cfg.get("phi_bits"), cfg.get("bound"), cfg.get("confidence"))
        specs = sampling.draw(tok, pl, rng, cfg["min_per_kind"])
        specs = list(dict.fromkeys([tuple(s) for s in cfg["force_elements"]] + specs))
        elements[str(t)] = [list(s) for s in specs]
        plans[str(t)] = {k: pl[k] for k in ("lam", "lam_bits", "phi", "phi_bits", "weighting", "total_work", "elements",
                                            "expected_elements", "proven_work_fraction", "sampled_bits_fraction",
                                            "work_weighted_mean_element")}
        plans[str(t)]["sampled"] = len(specs)
        # what a challenged token's sample bounds (conditional on the token being challenged)
        if cfg["weighting"] in ("bits", "combined"):
            plans[str(t)]["falsifiable_bits_if_token_challenged"] = sampling.falsified_bits_bound(pl, cfg["evasion"])
        if cfg["weighting"] in ("work", "combined"):
            plans[str(t)]["skippable_work_if_token_challenged"] = sampling.skipped_work_bound(pl, cfg["evasion"])
    l0 = []
    if cfg.get("layer0_checks"):
        rng0 = np.random.default_rng([entropy, 3])
        l0 = sorted(int(j) for j in rng0.choice(cfg["seq_len"], size=min(cfg["layer0_checks"], cfg["seq_len"]), replace=False))
    # across the request: a lie in fewer positions than this evades more often than `evasion`, however large it is in
    # each (sampling.request_record)
    request = sampling.request_record(cfg["seq_len"], cfg["n_tokens"], len(cfg["force_tokens"]), cfg["evasion"])
    return _dump(run, "challenge2.json", {"elements": elements, "plans": plans, "request": request, "layer0_tokens": l0,
                                          "randomness": randomness})


def _verify_binding(run, cfg, base, name, pkl, roots, t):
    """(ok, reason) of the proof that R1's token ids are T's (poc/tokens.py); base: a token or column of the sequence,
    roots: W's and the sequence's R1, t: round one's record of its T."""
    if t is None:
        return False, "round one publishes no commitment of the token ids"
    want = {**{k: roots[k] for k in ("W", "Wkey", "R1", "R1key")}, "T": t["root"], "Tkey": t["key_commitment"]}
    try:
        with open(os.path.join(run, "proofs", pkl), "rb") as f:
            proofs = pickle.load(f)
    except FileNotFoundError:
        return False, "no proof"
    if [st["roots"] for st, _ in proofs] != [want]:
        return False, "the statement names other roots"
    checked = zk.verify_token(run, cfg, TK.Binding(base, name), [TK.Binding.SPEC], want, proofs)
    return checked.get(TK.Binding.SPEC, (False, "not checked"))


def verify(run):
    cfg = load(run, "config.json")
    t0 = time.time()
    r1pub = load(run, "round1.json")
    wpub = json.load(open(os.path.join(config.path(cfg["weights_dir"]), "root.json")))
    roots = {"W": wpub["root"], "Wkey": wpub["key_commitment"], "R1": r1pub["root"], "R1key": r1pub["key_commitment"]}
    w_at_r1 = r1pub.get("weights")                       # recorded at round one (runs served before this: absent)
    failures = []
    if w_at_r1 is not None and w_at_r1 != {"root": roots["W"], "key_commitment": roots["Wkey"]}:
        failures.append({"reason": "the weights commitment differs from the one in force at round one"})
    if cfg.get("context_len"):
        roots.update(R0=r1pub["r0_root"], R0key=r1pub["r0_key_commitment"])
    r2 = load(run, "round2.json")["tokens"]
    by_kind, by_system, n = {}, {"zk": 0, "placeholder": 0}, 0     # every element is the zero-knowledge proof's
    rope = np.load(os.path.join(run, "public", "rope.npz"))
    rope_ok, rope_bad, rope_amb = RP.check(rope["cos"], rope["sin"], offset=cfg.get("context_len", 0))   # its own tables
    if not rope_ok:
        failures.append({"reason": f"RoPE tables are not those of positions 0..M-1 ({rope_bad} entries differ)"})
    for t, specs in load(run, "challenge2.json")["elements"].items():
        tok = _token(run, cfg, int(t))
        want = {**roots, "R2": r2[t]["root"], "R2key": r2[t]["key_commitment"]}
        with open(os.path.join(run, "proofs", f"token_{t}.pkl"), "rb") as f:
            proofs = pickle.load(f)
        if [tuple(st["element"]) for st, _ in proofs] != [tuple(s) for s in specs]:
            failures.append({"token": int(t), "reason": "proofs do not cover the challenged elements"})
            continue
        checked = zk.verify_token(run, cfg, tok, specs, want, proofs)
        for statement, proof in proofs:
            n += 1
            kind, spec = statement["element"][0], tuple(statement["element"])
            ok, reason = (False, "statement names different commitment roots") if statement["roots"] != want \
                else checked.get(spec, (False, "not checked by a zero-knowledge proof"))
            by_system["zk"] += int(spec in checked)
            c = by_kind.setdefault(kind, [0, 0])
            c[0] += 1
            c[1] += int(not ok)
            if not ok:
                failures.append({"token": int(t), "element": statement["element"], "reason": reason})
    l0_tokens = load(run, "challenge2.json").get("layer0_tokens", [])
    l0 = [0, 0]
    if l0_tokens:
        with open(os.path.join(run, "proofs", "layer0.pkl"), "rb") as f:
            l0_proofs = pickle.load(f)
        if [st["token"] for st, _ in l0_proofs] != l0_tokens:
            failures.append({"reason": "layer-0 proofs do not cover the challenged tokens"})
        specs = L0.specs(_dims(cfg))
        for statement, proofs in l0_proofs:
            j, want = statement["token"], statement["roots"]       # R2: the check's commitment, the prover's
            tok = S.Token(_dims(cfg), cfg["seq_len"], j, rope["cos"][j], rope["sin"][j], layer0=True)
            if set(want) != {*L0_ROOTS, "R2", "R2key"} or any(want[k] != roots[k] for k in L0_ROOTS):
                ok, reason = False, "statement names different commitment roots"
            else:
                checked = zk.verify_token(run, cfg, tok, specs, want, proofs)
                bad = [(s, why) for s, (good, why) in checked.items() if not good]
                if set(checked) != set(map(tuple, specs)):          # every element of the check, and no other
                    ok, reason = False, "the zero-knowledge proofs do not check the check's elements"
                else:
                    ok = not bad
                    reason = f"{len(bad)} of {len(specs)} elements not proven, the first {list(bad[0][0])}: {bad[0][1]}" if bad else ""
            l0[0] += 1
            l0[1] += int(not ok)
            if not ok:
                failures.append({"token": j, "element": ["layer0", j], "reason": reason})
    bound = _verify_binding(run, cfg, S.Token(_dims(cfg), cfg["seq_len"], cfg.get("context_len", 0), rope["cos"][0],
                                              rope["sin"][0], cfg.get("r1_kv", True), cfg.get("context_len", 0)),
                            "zk_tokens", "tokens.pkl", roots, r1pub.get("tokens"))
    if not bound[0]:
        failures.append({"reason": "the token ids are not bound to the client's commitment: " + bound[1]})
    return _dump(run, "verdict.json", {"accepted": not failures, "proofs_checked": n, "by_kind": by_kind, "by_system": by_system,
                                       "tokens_bound": bound[0],
                                       "weights_root_recorded_at_round_one": w_at_r1 is not None,
                                       "challenges_fresh": challenges_fresh(run),
                                       "layer0_checks": l0, "layer0_tokens": l0_tokens,
                                       "rope_tables_ok": rope_ok, "rope_ambiguous_entries": rope_amb,
                                       "failures": failures[:50], "n_failures": len(failures),
                                       "verify_seconds": time.time() - t0})
