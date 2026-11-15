"""Edge-case vectors for RoPE (tests/rope.rs): head rows of 128 BF16 values over the whole range with
the tables of a few positions, and every output value of each, as the PoC computes them.

    uv run --no-project --with numpy==2.3.5 python zk/tests/gen_rope_vectors.py [OUT]   # from the repository root

Writes OUT (default zk/tests/rope_vectors.json). The reference is poc/slices.py's rope, called as
Token.compute calls it (bf16_mul and bf16_add on numpy uint16 scalars), for every j of the row. The
tables are poc/rope.py's formula in float64 (position · inv_freq in float32, then cos and sin rounded
to BF16), at positions 0 (cos 1, sin 0), 1, 385 and 20,663, and a table of special values (±0, ±1,
1/2, subnormal); to the circuit any BF16 table is public data. Needs numpy.

`rows`: a head row x, its table and its outputs. Labels name the cases a row takes, and every
required case must be taken: products that are subnormal or underflow, inf · 0, sums that cancel to
+0 or -0, that overflow or round to BF16 inf, inf - inf, a NaN operand, ties of the BF16 roundings,
the sign flip of zeros, infinities and NaN.

`both_nan`: (row, table, j) where a product or the add meets two NaN operands, whose result numpy takes
from either one by its code path (out of scope), for the Rust test to see them rejected.

Patterns are hex strings, 4 digits per BF16 value.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from poc.bf16 import F32, bf16_to_f32, f32_to_bf16  # noqa: E402
from poc.slices import bf16_mul, rope  # noqa: E402

D, THETA = 128, 1_000_000.0
HALF = D // 2
SEED = 20261115
rng = np.random.default_rng(SEED)
np.seterr(all="ignore")

ONE, HALF_ONE, POS_INF, NEG_INF = 0x3F80, 0x3F00, 0x7F80, 0xFF80


def bf(sign, biased, mant=0):
    return (sign << 15) | (biased << 7) | mant


def is_nan(x):
    return (x >> 7) & 0xFF == 0xFF and x & 0x7F != 0


def rand_bf16(n, lo=0, hi=254):
    """n BF16 patterns with biased exponents in [lo, hi] (no NaN below 255), random mantissas and signs."""
    e, m, s = rng.integers(lo, hi + 1, n), rng.integers(0, 128, n), rng.integers(0, 2, n)
    return np.array((s << 15) | (e << 7) | m, np.uint16)


# ---------------------------------------------------------------- the tables

def table(position):
    """cos and sin at a position: HF's inv_freq, position · inv_freq in float32, cos and sin in float64,
    rounded to BF16 (poc/rope.py's main values)."""
    inv = (1.0 / (THETA ** (np.arange(0, D, 2, dtype=np.int64).astype(np.float32) / D))).astype(F32)
    emb = np.concatenate([inv, inv]).astype(F32) * F32(position)
    return f32_to_bf16(np.cos(emb.astype(np.float64)).astype(F32)), f32_to_bf16(np.sin(emb.astype(np.float64)).astype(F32))


def special_table():
    """(cos, sin) pairs of ±0, ±1, ±1/2, subnormal and other values, repeated: j = 10 and 22 are (1, 1)."""
    pairs = [(0x0000, 0x8001), (0x8000, 0x3F7F), (ONE, 0x0080), (ONE ^ 0x8000, 0x0000), (HALF_ONE, 0x8000), (HALF_ONE ^ 0x8000, ONE),
             (0x0001, ONE ^ 0x8000), (0x8001, HALF_ONE), (0x3F7F, HALF_ONE ^ 0x8000), (0x0080, 0x0001), (ONE, ONE), (HALF_ONE, HALF_ONE)]
    cos, sin = (np.resize(np.array(c, np.uint16), D) for c in zip(*pairs))
    return cos, sin


def tables():
    out = [(f"position {p}", *table(p)) for p in (0, 1, 385, 20_663)]
    return out + [("special values", *special_table())]


# ---------------------------------------------------------------- the rows

def rows():
    """(name, x, table index) of every row."""
    out = []
    x = rand_bf16(D, 118, 131)
    out.append(("typical", x, 2))
    x = rand_bf16(D, 118, 131)
    x[[5, 70]] = [POS_INF, NEG_INF]
    out.append(("infinities at position 0: inf · 0", x, 0))
    x = (rng.integers(0, 2, D) << 15).astype(np.uint16)
    x[:8] = [0x0000, 0x8000, 0x8000, 0x0000, 0x8000, 0x8000, 0x0000, 0x0000]
    out.append(("signed zeros", x, 1))
    out.append(("subnormal x", rand_bf16(D, 0, 0), 2))
    out.append(("tiny x: products underflow", rand_bf16(D, 1, 8), 3))
    x = rand_bf16(D, 250, 254)
    # where cos = sin = 1, x[j] + rot: a tie that rounds to BF16 inf, and an FP32 overflow
    x[[10, 10 + HALF, 22, 22 + HALF]] = [0x7F7F, 0xFB00, 0x7F00, 0xFF00]
    out.append(("huge x: sums overflow", x, 4))
    x = rand_bf16(D, 118, 131)
    x[HALF:] = x[:HALF]                                       # rot = -x[j] for j < 64
    out.append(("exact cancellation where cos = sin", x, 4))
    x = rand_bf16(D, 118, 131)
    x[[3, 90]] = [0x7FC0, 0xFF81]
    out.append(("one NaN operand", x, 3))
    x = rand_bf16(D, 0, 254)
    x[[10, 20, 74]] = [POS_INF, NEG_INF, POS_INF]
    out.append(("random full range", x, 3))
    out.append(("random full range, special table", rand_bf16(D, 0, 255), 4))
    out.append(("near the boundaries", rand_bf16(D, 0, 2), 4))
    return out


def products(x, j, cos, sin):
    """The two BF16 products of output j, and rot."""
    rot = (x[j + HALF] ^ np.uint16(0x8000)) if j < HALF else x[j - HALF]
    return int(bf16_mul(x[j], cos[j])), int(bf16_mul(rot, sin[j])), int(rot)


def two_nans(x, j, cos, sin):
    a, b, rot = products(x, j, cos, sin)
    return (is_nan(int(x[j])) and is_nan(int(cos[j]))) or (is_nan(rot) and is_nan(int(sin[j]))) or (is_nan(a) and is_nan(b))


def labels(x, cos, sin, y):
    lab = set()
    for j in range(D):
        a, b, rot = products(x, j, cos, sin)
        xf = float(bf16_to_f32(np.uint16(x[j])))
        for p, (u, v) in ((a, (int(x[j]), int(cos[j]))), (b, (rot, int(sin[j])))):
            exact = float(bf16_to_f32(np.uint16(u))) * float(bf16_to_f32(np.uint16(v)))
            f = F32(bf16_to_f32(np.uint16(u)) * bf16_to_f32(np.uint16(v)))
            if 0 < abs(float(f)) < 2.0 ** -126:
                lab.add("product FP32 subnormal")
            if f == 0 and exact != 0:
                lab.add("product underflows to ±0")
            if np.isnan(f) and not is_nan(u) and not is_nan(v):
                lab.add("product inf · 0")
            if f != 0 and np.isfinite(f) and int(np.array([f], F32).view(np.uint32)[0]) & 0xFFFF == 0x8000:
                lab.add("product BF16 tie")
        s = F32(bf16_to_f32(np.uint16(a)) + bf16_to_f32(np.uint16(b)))
        if s == 0 and np.signbit(s):
            lab.add("sum -0")
        if s == 0 and not np.signbit(s) and a & 0x7FFF != 0:
            lab.add("sum cancels to +0")
        if np.isinf(s) and np.isfinite(bf16_to_f32(np.uint16(a))) and np.isfinite(bf16_to_f32(np.uint16(b))):
            lab.add("sum overflows")
        if np.isfinite(s) and y[j] & 0x7FFF == POS_INF:
            lab.add("sum rounds to BF16 inf")
        if np.isnan(s) and not is_nan(a) and not is_nan(b):
            lab.add("inf - inf")
        if is_nan(int(x[j])) or is_nan(rot):
            lab.add("NaN operand")
        if j < HALF and x[j + HALF] & 0x7FFF == 0:
            lab.add("sign flip of a zero")
        if j < HALF and x[j + HALF] & 0x7FFF == POS_INF:
            lab.add("sign flip of an infinity")
        if np.isinf(xf):
            lab.add("x ±inf")
        if 0 < abs(xf) < 2.0 ** -126:
            lab.add("x subnormal")
    return lab


REQUIRED = ["product FP32 subnormal", "product underflows to ±0", "product inf · 0", "product BF16 tie", "sum -0", "sum cancels to +0",
            "sum overflows", "sum rounds to BF16 inf", "inf - inf", "NaN operand", "sign flip of a zero", "sign flip of an infinity",
            "x ±inf", "x subnormal"]


# ---------------------------------------------------------------- output

def hexes(values):
    return "".join(f"{int(v):04x}" for v in values)


def main(out_path):
    ts = tables()
    doc = {"generator": "zk/tests/gen_rope_vectors.py",
           "reference": "poc/slices.py rope (bf16_mul, bf16_add on numpy uint16 scalars); tables of poc/rope.py's formula",
           "d": D, "tables": [{"name": n, "cos": hexes(c), "sin": hexes(s)} for n, c, s in ts], "rows": [], "both_nan": []}
    seen = {}
    for name, x, ti in rows():
        _, cos, sin = ts[ti]
        nan2 = [j for j in range(D) if two_nans(x, j, cos, sin)]
        assert not nan2, f"{name}: two NaN operands at {nan2}"
        y = np.array([rope(x, j, cos, sin) for j in range(D)], np.uint16)
        lab = labels(x, cos, sin, y)
        for x_ in lab:
            seen[x_] = seen.get(x_, 0) + 1
        doc["rows"].append({"name": name, "labels": sorted(lab), "table": ti, "x": hexes(x), "y": hexes(y)})
        print(f"{name} ({ts[ti][0]}): {len(lab)} cases")
    missing = [x for x in REQUIRED if x not in seen]
    assert not missing, f"no row with {missing}"
    x = rand_bf16(D, 118, 131)
    x[[3, 3 + HALF]] = [0x7FC1, 0xFFC2]                       # j = 3: x[3] · cos and -x[67] · sin are both NaN
    assert two_nans(x, 3, ts[2][1], ts[2][2])
    doc["both_nan"].append({"x": hexes(x), "table": 2, "j": 3})
    with open(out_path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    print(f"{out_path}: {os.path.getsize(out_path)} bytes; {len(doc['rows'])} rows; cases {dict(sorted(seen.items()))}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "zk", "tests", "rope_vectors.json"))
