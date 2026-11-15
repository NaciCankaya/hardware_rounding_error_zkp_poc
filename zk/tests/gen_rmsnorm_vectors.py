"""Edge-case vectors for RMSNorm and MUFU.RSQ (tests/rmsnorm.rs): rows of H = 2560 BF16 inputs and
weights over the whole range but NaN, with the reference's intermediate values and outputs, and
MUFU.RSQ over its whole exponent range.

    POC_TABLES=build/vectors/zk_poc_vectors_Qwen3-4B_H100/tables \\
        build/venv/bin/python zk/tests/gen_rmsnorm_vectors.py [OUT]     # from the repository root

Writes OUT (default zk/tests/rmsnorm_vectors.json). The reference is poc/slices.py's rmsnorm, called
as the PoC calls it (eps = Dims.eps, n_outputs = the tokens, 500), with poc/emu.py's
Emulator.tree_sum (PyTorch's reduction tree, ../../emulator, unmodified) and MUFUEmulator.rsq on the
H100's tables (POC_TABLES, checked against data/h100_tables.sha256). The Emulator is built without
its tensor-core emulator and EX2 table, which RMSNorm does not use. Needs numpy.

Each row's intermediates (the squares, their sum, var, v, r and the normalised values before the
weight) are rmsnorm's steps, recomputed here one by one with the same calls; its outputs must be
rmsnorm's. Labels name the cases a row takes, and every required case must be taken. Rows name
their weight vector by its index in `weights`. Patterns are hex strings, 4 digits per BF16 value
and 8 per FP32 value.

`rsq`: v and MUFUEmulator.rsq(v) for v of every biased exponent 1..254 (mantissas 0, 1, all ones,
the edges of the ROM's segments, random) and +inf. For +inf it returns +0: 1/sqrt(inf) = 0 in
float64, and biased 255 is odd, so the correction is corr_even[0], which is 0.

`qk`: QK-norm's head rows (QK_H = 128 values), as Token.compute calls rmsnorm for them: n_outputs
the tokens times the heads of q (32) or k (8). With at least 16 rows PyTorch's reduce_kernel has
the same block shape (32 threads, compute_block_shape) and vectorised loads for 128 values as for
2560, so each of the 128 accumulators adds one square. Each row with which (0: q, 1: k) and the
weight vector of its which, its intermediates and its outputs; these rows are generated after the
others, which stay as they were.

Checked here on every row: v is a positive normal number or +inf (never 0, subnormal or NaN), and
a row with an infinite x has v = +inf and r = +0.
"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from poc import config  # noqa: E402
from poc.bf16 import F32, bf16_to_f32, f32_to_bf16  # noqa: E402
from poc.emu import Emulator  # noqa: E402  (puts ../emulator on the path)
from poc.slices import Dims, rmsnorm  # noqa: E402
from emulate_pytorch_reduce import compute_block_shape, should_vectorize  # noqa: E402
from mufu_emulator import MUFUEmulator  # noqa: E402

H, TOKENS, SEED = 2560, 500, 20261113
QK_H, QK_HEADS = Dims().head_dim, (Dims().heads, Dims().kv_heads)
EPS = Dims().eps
INF32 = 0x7F800000
rng = np.random.default_rng(SEED)
np.seterr(all="ignore")


def emulator():
    """poc/emu.py's Emulator with the MUFU.RSQ tables only (tree_sum and mufu.rsq)."""
    d = os.path.join(config.TABLES, "H100")
    want = {}
    for line in open(os.path.join(ROOT, "data", "h100_tables.sha256")):
        if not line.startswith("#"):
            digest, name = line.split()[:2]
            want[name] = digest
    m = MUFUEmulator.__new__(MUFUEmulator)
    m.gpu_name = "H100"
    for attr, name in (("corr_even", "mufu_rsq_even.npy"), ("corr_odd", "mufu_rsq_odd.npy")):
        table = np.load(os.path.join(d, name))
        assert hashlib.sha256(table.tobytes()).hexdigest() == want[name], f"{d}/{name} is not the H100's table"
        setattr(m, attr, table)
    E = Emulator.__new__(Emulator)
    E.mufu, E.gpu = m, "H100"
    return E


# ---------------------------------------------------------------- patterns

def bits32(x):
    return np.asarray(x, np.float32).view(np.uint32).astype(np.int64)


def is_nan16(p):
    p = np.asarray(p, np.int64)
    return ((p >> 7) & 0xFF == 0xFF) & (p & 0x7F != 0)


def rand_bf16(n, biased, signed=True):
    """n BF16 patterns with biased exponents drawn from `biased`, random mantissas (and signs)."""
    e = rng.choice(np.asarray(list(biased), np.int64), n)
    m = rng.integers(0, 128, n)
    s = rng.integers(0, 2, n) if signed else np.zeros(n, np.int64)
    p = (s << 15) | (e << 7) | m
    p[e == 255] &= 0xFF80                       # ±inf, never NaN
    return p.astype(np.uint16)


def rand_full(n):
    """n uniform BF16 patterns that are not NaN."""
    p = rng.integers(0, 1 << 16, 2 * n)
    return p[~is_nan16(p)][:n].astype(np.uint16)


# ---------------------------------------------------------------- the reference

def steps(E, x, w, n_outputs=TOKENS):
    """rmsnorm(E, x, w, eps, n_outputs) step by step: its intermediates and outputs (patterns)."""
    xf = bf16_to_f32(x)
    squares = (xf * xf).astype(F32)
    total = E.tree_sum(squares, n_outputs)
    var = F32(total * F32(1.0 / xf.size))
    v = F32(var + F32(EPS))
    r = E.mufu.rsq(np.array([v], F32))[0]
    n32 = (xf * r).astype(F32)
    normed = f32_to_bf16(n32)
    y = rmsnorm(E, x, w, EPS, n_outputs)
    assert (y == f32_to_bf16((bf16_to_f32(normed) * bf16_to_f32(w)).astype(F32))).all(), "the steps are not rmsnorm's"
    return {"squares": bits32(squares), "total": int(bits32(total)), "var": int(bits32(var)), "v": int(bits32(v)),
            "r": int(bits32(r)), "n32": bits32(n32), "normed": normed.astype(np.int64), "y": y.astype(np.int64)}


def r_of(E, x):
    return steps(E, x, np.zeros(H, np.uint16))["r"]


# ---------------------------------------------------------------- labels

def labels(x, w, s):
    """The cases a row takes."""
    x, w = x.astype(np.int64), w.astype(np.int64)
    out = set()
    add = lambda name, cond: out.add(name) if np.any(cond) else None
    xm, wm, sq = x & 0x7FFF, w & 0x7FFF, s["squares"]
    exact_sq = bf16_to_f32(x).astype(np.float64) ** 2
    add("x subnormal", (xm >> 7 == 0) & (xm != 0))
    add("x ±inf", xm == 0x7F80)
    add("x finite >= 2^64", (xm >= 0x5F80) & (xm < 0x7F80))
    add("square subnormal", (sq > 0) & (sq < 0x800000))
    add("square rounded at 2^-149", (sq < 0x800000) & (sq.astype(np.uint32).view(np.float32).astype(np.float64) != exact_sq))
    add("square tie at 2^-149", (sq < 0x800000) & ((exact_sq * 2.0 ** 149) % 1 == 0.5))
    add("square underflow to 0", (sq == 0) & (xm != 0))
    add("square overflow", (sq == INF32) & (xm != 0x7F80))
    total, var, v, r = s["total"], s["var"], s["v"], s["r"]
    add("sum +0", total == 0)
    add("sum subnormal", 0 < total < 0x800000)
    add("sum +inf of finite squares", total == INF32 and not np.any(sq == INF32))
    add("var subnormal", 0 < var < 0x800000)
    add("var underflow to +0", var == 0 and total != 0)
    add("v = eps", v == int(bits32(F32(EPS))))
    add("v normal > 2^100", 0x71800000 <= v < INF32)
    add("v = +inf, r = +0", v == INF32 and r == 0)
    n32, nb, y = s["n32"], s["normed"], s["y"]
    nm = n32 & 0x7FFFFFFF
    add("x·r subnormal", (nm > 0) & (nm < 0x800000))
    add("x·r underflow to ±0", (nm == 0) & (xm != 0) & (r != 0))
    add("x·r NaN (inf · 0)", n32 == 0xFFC00000)
    add("normed BF16 tie", ((n32 & 0xFFFF) == 0x8000) & (nm < INF32))
    add("normed BF16 subnormal", (nb & 0x7F80 == 0) & (nb & 0x7F != 0))
    add("normed -0", nb == 0x8000)
    p = bits32((bf16_to_f32(nb) * bf16_to_f32(w)).astype(F32))
    pm, exact = p & 0x7FFFFFFF, bf16_to_f32(nb).astype(np.float64) * bf16_to_f32(w).astype(np.float64)
    fin = (nb & 0x7F80 != 0x7F80) & (wm != 0x7F80)
    add("y NaN propagated", nb == 0xFFC0)
    add("y NaN from ±0 · ±inf", (nb & 0x7FFF == 0) & (wm == 0x7F80))
    add("y ±inf from an infinite weight", (nb & 0x7FFF != 0) & (nb & 0x7F80 != 0x7F80) & (wm == 0x7F80))
    add("y FP32 overflow", fin & (pm == INF32))
    add("y BF16 rounds to inf", (pm < INF32) & (y & 0x7FFF == 0x7F80))
    add("y FP32 subnormal, rounded", fin & (pm > 0) & (pm < 0x800000) & (p.astype(np.uint32).view(np.float32).astype(np.float64) != exact))
    add("y FP32 tie at 2^-149", fin & (pm < 0x800000) & ((np.abs(exact) * 2.0 ** 149) % 1 == 0.5))
    add("y FP32 underflow to ±0", fin & (pm == 0) & (exact != 0))
    add("y BF16 subnormal", (y & 0x7F80 == 0) & (y & 0x7F != 0))
    add("y BF16 rounds into the smallest normal", (pm < 0x800000) & (y & 0x7FFF == 0x80))
    add("y BF16 tie, up", fin & (pm < INF32) & ((p & 0xFFFF) == 0x8000) & ((p >> 16) & 1 == 1))
    add("y BF16 tie, down", fin & (pm < INF32) & ((p & 0xFFFF) == 0x8000) & ((p >> 16) & 1 == 0))
    add("y -0", y == 0x8000)
    add("w subnormal", (wm >> 7 == 0) & (wm != 0))
    add("w ±0", wm == 0)
    add("w ±inf", wm == 0x7F80)
    add("w finite >= 2^100", (wm >= 0x7180) & (wm < 0x7F80))
    return out


REQUIRED = [
    "x subnormal", "x ±inf", "x finite >= 2^64", "square subnormal", "square rounded at 2^-149", "square tie at 2^-149",
    "square underflow to 0", "square overflow", "sum +0", "sum subnormal", "sum +inf of finite squares", "var subnormal",
    "var underflow to +0", "v = eps", "v normal > 2^100", "v = +inf, r = +0", "x·r subnormal", "x·r underflow to ±0",
    "x·r NaN (inf · 0)", "normed BF16 tie", "normed BF16 subnormal", "normed -0", "y NaN propagated", "y NaN from ±0 · ±inf",
    "y ±inf from an infinite weight", "y FP32 overflow", "y BF16 rounds to inf", "y FP32 subnormal, rounded",
    "y FP32 tie at 2^-149", "y FP32 underflow to ±0", "y BF16 subnormal", "y BF16 rounds into the smallest normal",
    "y BF16 tie, up", "y BF16 tie, down", "y -0", "w subnormal", "w ±0", "w ±inf", "w finite >= 2^100",
]


# ---------------------------------------------------------------- the weights

SPECIAL_W = [0x0000, 0x8000, 0x7F80, 0xFF80, 0x0001, 0x8001, 0x0040, 0x007F, 0x807F, 0x0080, 0x8080, 0x0081,
             0x7F7F, 0xFF7F, 0x7F00, 0x7E80, 0x7180, 0x6000, 0x2000, 0x0D80, 0x3F80, 0xBF80, 0x3F81]


def special_weights():
    """Every other weight special (zeros, infinities, subnormals, the largest and smallest normals),
    the others uniform."""
    w = rand_full(H)
    w[::2] = np.resize(np.array(SPECIAL_W, np.uint16), len(w[::2]))
    return w


# The outputs a chosen finite weight makes of nb · w: (name, predicate on the FP32 product p, its
# BF16 y and the exact product e).
TARGETS = [
    ("BF16 tie, up", lambda p, y, e: (p & 0x7FFFFFFF < INF32) & (p & 0xFFFF == 0x8000) & ((p >> 16) & 1 == 1)),
    ("BF16 tie, down", lambda p, y, e: (p & 0x7FFFFFFF < INF32) & (p & 0xFFFF == 0x8000) & ((p >> 16) & 1 == 0)),
    ("BF16 rounds to inf", lambda p, y, e: (p & 0x7FFFFFFF < INF32) & (y & 0x7FFF == 0x7F80)),
    ("FP32 overflow", lambda p, y, e: p & 0x7FFFFFFF == INF32),
    ("FP32 tie at 2^-149", lambda p, y, e: (p & 0x7FFFFFFF < 0x800000) & ((np.abs(e) * 2.0 ** 149) % 1 == 0.5)),
    ("FP32 subnormal, rounded", lambda p, y, e: (p & 0x7FFFFFFF > 0) & (p & 0x7FFFFFFF < 0x800000) & (p.astype(np.uint32).view(np.float32).astype(np.float64) != e)),
    ("FP32 underflow to ±0", lambda p, y, e: (p & 0x7FFFFFFF == 0) & (e != 0)),
    ("BF16 subnormal", lambda p, y, e: (y & 0x7F80 == 0) & (y & 0x7F != 0)),
    ("BF16 rounds into the smallest normal", lambda p, y, e: (p & 0x7FFFFFFF < 0x800000) & (y & 0x7FFF == 0x80)),
]
FINITE_W = np.array([p for p in range(1 << 16) if p & 0x7F80 != 0x7F80], np.uint16)


def target_weights(normed):
    """A weight per value that makes nb · w one of TARGETS in turn (a typical weight where none does)."""
    w = rand_bf16(H, range(120, 130))
    wf = bf16_to_f32(FINITE_W).astype(np.float64)
    cache = {}
    k = 0
    for j, nb in enumerate(normed.tolist()):
        if nb & 0x7F80 == 0x7F80 or nb & 0x7FFF == 0:
            continue
        if nb not in cache:
            n32 = bf16_to_f32(np.array([nb], np.uint16))
            p = bits32((n32 * bf16_to_f32(FINITE_W)).astype(F32))
            y = f32_to_bf16(p.astype(np.uint32).view(np.float32)).astype(np.int64)
            e = float(n32[0]) * wf
            cache[nb] = [np.flatnonzero(f(p, y, e)) for _, f in TARGETS]
        for t in range(len(TARGETS)):
            hits = cache[nb][(k + t) % len(TARGETS)]
            if hits.size:
                w[j] = FINITE_W[rng.choice(hits)]
                k = (k + t + 1) % len(TARGETS)
                break
    return w


# ---------------------------------------------------------------- the rows

def normal_x(n=H):
    return rand_bf16(n, range(118, 131))


# Tiny normal and subnormal values: their squares do not change a sum of normal squares.
CAST_CAND = np.array([(90 << 7) | m for m in range(128)] + list(range(1, 128)), np.uint16)


def with_cast_tie(E, x, up):
    """x with values at 5 and 6 (±c) for which x · r is a BF16 tie, rounded up or down: c is
    tiny, so r does not depend on it; another x[0] until r allows such a c."""
    x = x.copy()
    x[5:7] = CAST_CAND[0]
    for attempt in range(100000):
        if attempt:
            x[0] = normal_x(1)[0]
        r = np.uint32(r_of(E, x)).view(np.float32)
        p = bits32((bf16_to_f32(CAST_CAND) * r).astype(F32))
        hit = CAST_CAND[((p & 0xFFFF) == 0x8000) & (((p >> 16) & 1) == up)]
        if hit.size:
            x[5:7] = [hit[0], hit[0] ^ 0x8000]
            assert r_of(E, x) == int(bits32(r))
            return x
    raise AssertionError("no r with a tie")


def largest_finite_sum(E, x):
    """x · 2^k for the largest k for which the sum of the squares is finite (x normal)."""
    e = (x.astype(np.int64) >> 7) & 0xFF
    best = None
    for k in range(0, 254 - int(e.max())):
        y = (x.astype(np.int64) + (k << 7)).astype(np.uint16)
        if steps(E, y, np.zeros(H, np.uint16))["total"] == INF32:
            return best
        best = y
    raise AssertionError("no overflow")


def rows(E):
    """(name, x, weight index) of every row, and the weight vectors."""
    weights = [rand_bf16(H, range(120, 130)), special_weights(), None, None]
    out = [("normal", with_cast_tie(E, normal_x(), 0), 0)]

    x = rand_bf16(H, range(100, 141))
    x[rng.random(H) < 0.05] = 0x8000
    out.append(("normal x, special weights", x, 1))

    x = normal_x()
    sub = rng.random(H) < 0.5
    x[sub] = rand_bf16(int(sub.sum()), [0])
    out.append(("subnormal x among normal ones", x, 1))
    x = rand_bf16(H, [0])
    x[3] = 0x1B00                                                 # x^2 = 2^-146, var underflows
    out.append(("subnormal x only: v = eps", x, 1))
    out.append(("subnormal squares", rand_bf16(H, range(52, 65)), 0))
    x = rand_bf16(H, [51, 52, 53, 54])
    x[:6] = [0x1A00, 0x9A00, 0x1AC0, 0x1B20, 0x1B60, 0x1980]     # x^2 = 2^-150, 4.5, 12.5, 24.5 · 2^-149; below
    out.append(("squares around 2^-149", x, 1))
    out.append(("zeros: v = eps", (rng.integers(0, 2, H) << 15).astype(np.uint16), 1))

    x = normal_x()
    x[rng.choice(H, 40, replace=False)] = rand_bf16(40, range(191, 255))
    out.append(("squares overflow: v = +inf", x, 1))
    out.append(("finite squares whose sum overflows", rand_bf16(H, range(188, 191)), 1))
    out.append(("sum just below the largest finite number", largest_finite_sum(E, normal_x()), 0))

    x = normal_x()
    x[777] = 0x7F80
    out.append(("one +inf x", x, 1))
    x = normal_x()
    x[1234] = 0xFF80
    x[rng.choice(H, 10, replace=False)] = rand_bf16(10, range(200, 255))
    out.append(("one -inf x among huge ones", x, 1))

    x = with_cast_tie(E, normal_x(), 1)
    weights[2] = target_weights(steps(E, x, np.zeros(H, np.uint16))["normed"])
    out.append(("normed ties, chosen outputs", x, 2))

    weights[3] = rand_full(H)
    out.append(("random", rand_full(H), 3))
    out.append(("random, squares finite", rand_bf16(H, range(0, 181)), 3))
    ends = [0, 1, 2, 3, 51, 52, 53, 63, 64, 65, 126, 127, 128, 180, 185, 186]
    out.append(("random near the boundaries", rand_bf16(H, ends), 1))
    out.append(("random near the boundaries, with overflow", rand_bf16(H, ends + [187, 188, 189, 190, 191, 192, 253, 254, 255]), 3))
    return out, weights


# ---------------------------------------------------------------- rsq

def rsq_cases(E):
    """v over every biased exponent and +inf, with MUFUEmulator.rsq(v)."""
    vs = []
    for biased in range(1, 255):
        hi = rng.integers(1, 64, 2)
        mants = [0, 1, 0x7FFFFF, 0x400000, 0x1FFFF, 0x20000, int(hi[0]) << 17, (int(hi[1]) << 17) - 1, int(rng.integers(0, 1 << 23))]
        vs += [(biased << 23) | m for m in mants]
    vs.append(INF32)
    v = np.array(vs, np.uint32)
    r = E.mufu.rsq(v.view(np.float32)).view(np.uint32)
    assert int(r[-1]) == 0 and int(np.asarray(E.mufu.rsq_scalar(np.float32(np.inf))).view(np.uint32)) == 0, "rsq(+inf) is not +0"
    assert int(E.mufu.corr_even[0]) == 0 and int(E.mufu.corr_odd[0]) == -1
    return v, r


# ---------------------------------------------------------------- QK-norm

QK_REQUIRED = ["x subnormal", "x ±inf", "square subnormal", "square overflow", "sum +inf of finite squares", "v = eps",
               "v = +inf, r = +0", "x·r NaN (inf · 0)", "y NaN from ±0 · ±inf", "y BF16 subnormal", "w ±inf", "w ±0"]


def qk_rows():
    """(name, which, x) of QK-norm's head rows, and the weight vectors of q (0) and k (1): k's every
    other weight special."""
    k_w = rand_full(QK_H)
    k_w[::2] = np.resize(np.array(SPECIAL_W, np.uint16), len(k_w[::2]))
    weights = [rand_bf16(QK_H, range(120, 130)), k_w]
    x_inf = normal_x(QK_H)
    x_inf[17] = 0x7F80
    x_big = normal_x(QK_H)
    x_big[rng.choice(QK_H, 5, replace=False)] = rand_bf16(5, range(191, 255))
    x_sub = normal_x(QK_H)
    x_sub[rng.random(QK_H) < 0.5] = 0x0011
    ends = [0, 1, 2, 3, 51, 52, 53, 63, 64, 65, 126, 127, 128, 180, 185, 186]
    out = [
        ("q: normal", 0, normal_x(QK_H)),
        ("k: normal", 1, normal_x(QK_H)),
        ("q: subnormal x among normal ones", 0, x_sub),
        ("k: subnormal x only: v = eps", 1, rand_bf16(QK_H, [0])),
        ("k: zeros: v = eps", 1, (rng.integers(0, 2, QK_H) << 15).astype(np.uint16)),
        ("k: one +inf x", 1, x_inf),
        ("q: squares overflow: v = +inf", 0, x_big),
        ("k: finite squares whose sum overflows", 1, rand_bf16(QK_H, range(188, 191))),
        ("q: squares around 2^-149", 0, rand_bf16(QK_H, [51, 52, 53, 54])),
        ("k: random near the boundaries", 1, rand_bf16(QK_H, ends)),
        ("q: random", 0, rand_full(QK_H)),
    ]
    return out, weights


# ---------------------------------------------------------------- output

def hexes(values, digits):
    return "".join(f"{int(v):0{digits}x}" for v in values)


def main(out_path):
    E = emulator()
    specs, weights = rows(E)
    doc = {
        "generator": "zk/tests/gen_rmsnorm_vectors.py",
        "reference": "poc/slices.py rmsnorm (eps = Dims.eps, n_outputs = 500) with poc/emu.py's Emulator.tree_sum and MUFUEmulator.rsq on the H100 tables",
        "h": H, "tokens": TOKENS, "eps": int(bits32(F32(EPS))), "mean_factor": int(bits32(F32(1.0 / H))),
        "weights": [hexes(w, 4) for w in weights],
        "rows": [],
    }
    seen = set()
    for name, x, wi in specs:
        w = weights[wi]
        assert len(x) == H and not is_nan16(x).any() and not is_nan16(w).any(), name
        s = steps(E, x, w)
        v = s["v"]
        assert 0x800000 <= v < INF32 or v == INF32, f"{name}: v = {v:#x}"
        if np.any((x & 0x7FFF) == 0x7F80):
            assert v == INF32 and s["r"] == 0, f"{name}: an infinite x with r = {s['r']:#x}"
        lab = labels(x, w, s)
        seen |= lab
        doc["rows"].append({"name": name, "labels": sorted(lab), "x": hexes(x, 4), "w": wi, "squares": hexes(s["squares"], 8),
                            "total": s["total"], "var": s["var"], "v": v, "r": s["r"], "normed": hexes(s["normed"], 4), "y": hexes(s["y"], 4)})
        print(f"{name}: total {s['total']:#010x}, var {s['var']:#010x}, v {v:#010x}, r {s['r']:#010x}; {len(lab)} cases")
    missing = [lab for lab in REQUIRED if lab not in seen]
    assert not missing, f"no row with {missing}"
    v, r = rsq_cases(E)
    doc["rsq"] = {"v": hexes(v, 8), "r": hexes(r, 8)}

    # QK-norm: the tree of 128 values from 16 rows on (q: 500 · 32, k: 500 · 8) is the one of 2560
    assert compute_block_shape(QK_H, TOKENS * min(QK_HEADS)) == compute_block_shape(H, TOKENS) == (32, 16) and should_vectorize(QK_H)
    qk_specs, qk_weights = qk_rows()
    qk = {"h": QK_H, "heads": list(QK_HEADS), "mean_factor": int(bits32(F32(1.0 / QK_H))),
          "weights": [hexes(w, 4) for w in qk_weights], "rows": []}
    qk_seen = set()
    for name, which, x in qk_specs:
        w = qk_weights[which]
        s = steps(E, x, w, TOKENS * QK_HEADS[which])
        assert 0x800000 <= s["v"] < INF32 or s["v"] == INF32, f"{name}: v = {s['v']:#x}"
        lab = labels(x, w, s)
        qk_seen |= lab
        qk["rows"].append({"name": name, "labels": sorted(lab), "which": which, "x": hexes(x, 4), "squares": hexes(s["squares"], 8),
                           "total": s["total"], "var": s["var"], "v": s["v"], "r": s["r"], "normed": hexes(s["normed"], 4), "y": hexes(s["y"], 4)})
        print(f"{name}: total {s['total']:#010x}, v {s['v']:#010x}, r {s['r']:#010x}; {len(lab)} cases")
    missing = [lab for lab in QK_REQUIRED if lab not in qk_seen]
    assert not missing, f"no QK-norm row with {missing}"
    doc["qk"] = qk
    with open(out_path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    print(f"{out_path}: {os.path.getsize(out_path)} bytes; {len(doc['rows'])} rows, {len(v)} rsq cases, {len(qk['rows'])} QK-norm rows; "
          f"cases {sorted(seen)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "zk", "tests", "rmsnorm_vectors.json"))
