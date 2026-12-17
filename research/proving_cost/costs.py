"""The proving-cost model: BLAKE3 compressions of the openings a challenged token's proofs need, and their CPU time.

    compressions of a batch = A[op] + B[op] x elements                       (fitted on Qwen3-4B, fit_qwen3_4b.py)
    CPU time                = K x compressions                               (K measured: plot_costs.py)

A proof's work is dominated by its openings' BLAKE3 compressions (the BLAKE3 AIR's quotient and the commitments of its
trace), so a batch's cost is affine in its number of elements.  Other models: A and B rescaled by the row length K
that goes into an element (`costs`, `gemm`), the rule this research checks against real Qwen3-32B proofs.

Element counts per operation for a sampling plan come from the PoC itself (poc/slices.py families, poc/sampling.py
probabilities, poc/zk.py batching), or from a model description (`expected` over (key, count, work, A, B, cap)).
"""
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))          # the repository root: poc/
from poc import zk  # noqa: E402

_fit = json.load(open(os.path.join(HERE, "data", "fit_qwen3_4b.json")))
A, B = _fit["A"], _fit["B"]                                          # compressions per batch, per element
CAPS = zk.CAPS                                                       # elements per batch (the PoC's batching)

K4 = {"q": 2560, "k": 2560, "v": 2560, "gate": 2560, "up": 2560, "o": 4096, "down": 9728, "lm_head": 2560}
GEMMS = ("q", "k", "v", "gate", "up", "o", "down")
SLOPE, ICPT = np.polyfit([K4[o] for o in GEMMS], [B[o] for o in GEMMS], 1)   # GEMM element: ~31 + K / 31 compressions
QWEN_BYTES = 4.02e9 * 2                                              # Qwen3-4B's BF16 weights
H_PER_MAC, F_PER_MAC = 9168 / 32, 386 / 16          # trace columns per BF16 MAC: BLAKE3 opening, block FMA (zk/)
R_FP8 = (H_PER_MAC / 2 + F_PER_MAC) / (H_PER_MAC + F_PER_MAC)       # FP8 weights: half the hashing, the same FMA
REPLAY_S_PER_UNIT = 205.0 / (32 * 36 * 32000 * 256)  # FA2 replay before proving, CPU-s per head x layer x key x
                                                     # (qk + v dims): Qwen3-4B at 32,000 tokens, 205 s per token
HASH_S = 0.25                                        # round-two hashing per challenged token, CPU-s


def costs(d):
    """op -> (A, B) for the PoC's dims d (poc/slices.py Dims), rescaled from Qwen3-4B: GEMM element B = ICPT +
    SLOPE x K + path (path: log2(weight bytes / Qwen3-4B's) more Merkle-path compressions per weight opening),
    A per batch x K / K_4B; RMSNorm rows B x hidden / 2,560; every other kind as Qwen3-4B.  Batches: the PoC's caps."""
    k = {"q": d.hidden, "k": d.hidden, "v": d.hidden, "gate": d.hidden, "up": d.hidden, "o": d.q_dim,
         "down": d.ffn, "lm_head": d.hidden}
    params = d.layers * (2 * d.hidden * d.q_dim + 2 * d.hidden * d.kv_dim + 3 * d.hidden * d.ffn) \
        + d.vocab * d.hidden * (1 if d.tied else 2)
    path = math.log2(2 * params / QWEN_BYTES)
    out = {}
    for op in A:
        if op in k:
            out[op] = (A[op] * k[op] / K4[op], ICPT + SLOPE * k[op] + path)
        elif op in ("rms1", "rms", "final_norm"):
            out[op] = (A[op], B[op] * d.hidden / 2560)
        else:
            out[op] = (A[op], B[op])
    return out, path


def expected_compressions(tok, pl, C):
    """Expected compressions of one challenged token (poc/slices.py Token) under a sampling plan (poc/sampling.py),
    op costs C (costs()).  Returns {op: [elements, compressions]}."""
    n, empty = collections.defaultdict(float), collections.defaultdict(float)
    for (prefix, count, _, _), q in zip(pl["families"], pl["p"]):
        key = zk.operation(tok, tok.spec(prefix, 0, count))
        if key is None:
            continue
        n[key] += count * q
        empty[key] += count * math.log1p(-min(q, 1 - 1e-12))
    by = collections.defaultdict(lambda: [0.0, 0.0])
    for key, k in n.items():
        a, b = C[key[0]]
        by[key[0]][0] += k
        # expected batches ~ max(P(N > 0), E[N] / cap): a lower bound on E[ceil(N / cap)], as the coefficients were
        # fitted (README: the cost model)
        by[key[0]][1] += a * max(1 - math.exp(empty[key]), k / CAPS[key[0]]) + b * k
    return by


def replay_s(heads, layers, keys, qk_dim, v_dim):
    """FA2 replay of one challenged token on the emulator before proving, single-threaded CPU-s, plus hashing."""
    return REPLAY_S_PER_UNIT * heads * layers * keys * (qk_dim + v_dim) + HASH_S


# ---- models the PoC does not run (deepseek_v3_model.py): families as (key, count, work, A, B, cap)
def gemm(ref, K, fp8, path):
    """(A, B, cap) of a GEMM element with row length K, scaled from the Qwen3-4B operation `ref`; FP8 weights halve
    the hashing part (R_FP8); the cap keeps a batch's openings about as large as Qwen3-4B's."""
    r = R_FP8 if fp8 else 1.0
    kref = K4[ref]
    return A[ref] * K / kref * r, ICPT + SLOPE * K * r + path, max(1, round(CAPS[ref] * kref / K))


def expected(fam, lam):
    """Expected (elements, compressions) of one challenged token, by element kind, for p = min(1, lam x work)."""
    n, empty, info = collections.defaultdict(float), collections.defaultdict(float), {}
    for key, count, work, a, b, cap in fam:
        p = min(1.0, lam * work)
        n[key] += count * p
        empty[key] += count * math.log1p(-min(p, 1 - 1e-12))
        info[key] = (a, b, cap)
    by = collections.defaultdict(lambda: [0.0, 0.0])
    for key, k in n.items():
        a, b, cap = info[key]
        by[key[0]][0] += k
        by[key[0]][1] += a * max(1 - math.exp(empty[key]), k / cap) + b * k     # batches: as expected_compressions
    return by


def work_of(fam):
    return sum(c * w for _, c, w, *_ in fam)
