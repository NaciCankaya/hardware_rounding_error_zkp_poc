"""Edge-case vectors for the FP32 operations of FlashAttention's softmax (tests/fp32.rs): the signed
add, `fma32` and the maximum, over the whole FP32 range, as numpy computes them.

    build/venv/bin/python zk/tests/gen_fp32_vectors.py [OUT]     # from the repository root

Writes OUT (default zk/tests/fp32_vectors.json). The references: numpy float32 `a + b` on arrays
(the scalar path must agree), `fma32` of poc/bf16.py (the fused multiply-add, one rounding) on
numpy float32 scalars, as `fa2_lane_add` calls it (arrays of length 1 must agree), with the
H100's results of tests/fma32_h100_vectors.json among the cases, and Python's `max` and numpy's
`ndarray.max` as `fa2_state` calls them. Needs numpy.

An exact model (fractions; round to nearest even with gradual underflow and overflow) checks every
result and labels the cases: for `fma32` which placement of the smaller term `src/fma32.rs`
takes, whether the fold's sticky bit decides the result, and whether rounding twice (float64,
then float32) would give another one. NaN operands are out of scope (written as
such for the Rust tests to see them rejected), and so is a tile whose maximum is 0, attained by
zeros of both signs: numpy's `max` keeps one or the other by the tile's length and the zeros'
places (written with both of numpy's results).
"""
import json
import math
import os
import sys
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from poc.bf16 import fma32  # noqa: E402

SEED = 20261115
rng = np.random.default_rng(SEED)
np.seterr(all="ignore")

INF32, DEFAULT_NAN32 = 0x7F800000, 0xFFC00000
H100 = json.load(open(os.path.join(ROOT, "tests", "fma32_h100_vectors.json")))
F = np.float32


# ---------------------------------------------------------------- patterns

def f32(sign, biased, frac=0):
    return (sign << 31) | (biased << 23) | frac


def is_nan(x):
    return (x >> 23) & 0xFF == 0xFF and x & 0x7FFFFF != 0


def val(x):
    return np.array([x], np.uint32).view(F)[0]


def bits(v):
    return int(np.array([v], F).view(np.uint32)[0])


def rand32(n, lo=0, hi=254, sign=None):
    s = rng.integers(0, 2, n) if sign is None else [sign] * n
    frac = rng.integers(0, 1 << 23, n)
    kind = rng.integers(0, 6, n)
    frac = np.where(kind == 0, 0, np.where(kind == 1, 0x7FFFFF, np.where(kind == 2, 1, frac)))
    return [f32(int(a), int(e), int(m)) for a, e, m in zip(s, rng.integers(lo, hi + 1, n), frac)]


def next_up(x):
    """The next pattern away from zero (same sign)."""
    return x + 1


# ---------------------------------------------------------------- the model

def exact(x):
    """(sign, Fraction) of a finite pattern."""
    sign, biased, frac = x >> 31, (x >> 23) & 0xFF, x & 0x7FFFFF
    sig = frac | (0x800000 if biased else 0)
    return sign, Fraction(sig) * Fraction(2) ** (max(biased, 1) - 150)


def round_to(v, precision, emin, emax):
    """v (a non-zero Fraction) rounded to nearest even to `precision` bits, gradual underflow
    below 2^emin, None if it overflows (at or above 2^(emax + 1) after rounding)."""
    a = abs(v)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    last = max(e, emin) - (precision - 1)
    q = a / Fraction(2) ** last
    n = q.numerator // q.denominator
    rest = q - n
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and n % 2):
        n += 1
    r = Fraction(n) * Fraction(2) ** last
    if r >= Fraction(2) ** (emax + 1):
        return None
    return r if v > 0 else -r


def to32(sign_zero, v, labels=None):
    """The FP32 pattern of the Fraction v (exactly representable, or None: overflow with the
    sign of sign_zero's value); sign_zero is the sign of a zero result."""
    if v is None:
        return sign_zero << 31 | INF32
    if v == 0:
        return sign_zero << 31
    sign = int(v < 0)
    a = abs(v)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    if e < -126:
        m = a / Fraction(2) ** -149
        assert m.denominator == 1 and m < 1 << 23
        return sign << 31 | int(m)
    m = a / Fraction(2) ** (e - 23)
    assert m.denominator == 1 and 1 << 23 <= m < 1 << 24
    return sign << 31 | (e + 127) << 23 | (int(m) - (1 << 23))


def round32(v, labels):
    r = round_to(v, 24, -126, 127)
    if r is None:
        labels.add("overflow")
        return to32(int(v < 0), None)
    if r == 0:
        labels.add("underflow to 0")
        return to32(int(v < 0), r)
    if abs(r) < Fraction(2) ** -126:
        labels.add("subnormal result")
    return to32(int(v < 0), r)


def model_add(a, b, labels):
    (sa, va), (sb, vb) = exact(a), exact(b)
    ia, ib = (a >> 23) & 0xFF == 0xFF, (b >> 23) & 0xFF == 0xFF
    if ia and ib:
        labels.add("inf - inf" if sa != sb else "inf + inf")
        return DEFAULT_NAN32 if sa != sb else a
    if ia or ib:
        labels.add("inf + x")
        return a if ia else b
    t = (-va if sa else va) + (-vb if sb else vb)
    if t == 0:
        labels.add("-0 + -0" if sa and sb else "exact cancellation" if va else "zeros")
        return (sa & sb) << 31
    if sa != sb and va and vb:
        ka, kb = max((a >> 23) & 0xFF, 1), max((b >> 23) & 0xFF, 1)
        if abs(ka - kb) <= 1 and abs(t) < max(va, vb) / 2:
            labels.add("cancellation (near)")
        if abs(t) <= max(va, vb) * Fraction(2) ** -23:
            labels.add("1-ulp cancellation")
        d = abs(ka - kb)
        if d >= 24:
            labels.add(f"subtraction, exponent difference {min(d, 27)}")
    return round32(t, labels)


def model_fma(a, b, c, labels):
    (sa, va), (sb, vb), (sc, vc) = exact(a), exact(b), exact(c)
    inf = [(x >> 23) & 0xFF == 0xFF for x in (a, b, c)]
    sp = sa ^ sb
    if (inf[0] and vb == 0 and not inf[1]) or (inf[1] and va == 0 and not inf[0]):
        labels.add("inf · 0")
        return DEFAULT_NAN32
    if inf[0] or inf[1]:
        if inf[2] and sc != sp:
            labels.add("inf - inf")
            return DEFAULT_NAN32
        labels.add("inf · x + c")
        return sp << 31 | INF32
    if inf[2]:
        labels.add("x · y + inf")
        return c
    p = (-1) ** sp * va * vb
    t = p + (-vc if sc else vc)
    if t == 0:
        labels.add("-0 + -0" if sp and sc and p == 0 else "exact cancellation" if p != 0 else "zeros")
        return (sp & sc) << 31
    if p == 0:
        labels.add("zero product")
    if vc == 0:
        labels.add("zero addend")
    one = round_to(t, 24, -126, 127)
    if one != round_to(round_to(t, 53, -1022, 1023), 24, -126, 127):
        labels.add("two roundings differ from one")
    if p != 0 and vc != 0:
        labels.add(placement(a, b, c, p, (-1) ** sc * vc, t))
        if sticky_decides(p, (-1) ** sc * vc, one):
            labels.add("the fold's sticky bit decides the result")
    if one is not None and one != 0 and abs(one) < Fraction(2) ** -126:
        labels.add("subnormal result")
    if one == 0:
        labels.add("underflow to 0")
    if one is None:
        labels.add("overflow")
    return to32(int(t < 0), one)


def lead(v):
    a = abs(v)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    return e - 1 if Fraction(2) ** e > a else e


def sticky_decides(p, vc, one):
    """The rounding of the sum with the folded term's bits below bit 0 of S dropped (its sticky
    bit 0) is not `one`: S's unit is 2^(lead(big) - 55), the folded term is truncated to an even
    number of units."""
    big, small = (p, vc) if lead(p) >= lead(vc) else (vc, p)
    if lead(big) - lead(small) <= 8:
        return False
    unit = Fraction(2) ** (lead(big) - 55)
    q = abs(small) / unit
    trunc = 2 * (q.numerator // q.denominator // 2) * unit
    return round_to(big + (trunc if small > 0 else -trunc), 24, -126, 127) != one


def placement(a, b, c, p, vc, t):
    """The placement of the smaller term in src/fma32.rs: by the gap of the leading exponents."""
    gap = abs(lead(p) - lead(vc))
    labels = "left" if gap <= 8 else "shallow fold" if gap <= 31 else "deep fold" if gap < 62 else "deep fold, all sticky"
    if gap <= 1 and lead(t) < max(lead(p), lead(vc)) - 1:
        labels += ", cancellation"
    return labels


# ---------------------------------------------------------------- numpy

def numpy_add(pairs):
    a = np.array([p[0] for p in pairs], np.uint32).view(F)
    b = np.array([p[1] for p in pairs], np.uint32).view(F)
    arr = (a + b).view(np.uint32).astype(int).tolist()
    sca = [bits(F(x) + F(y)) for x, y in zip(a, b)]
    return arr, sca


def numpy_fma(triples):
    """fma32 on float32 scalars (`fa2_lane_add`), and on arrays of length 1 (`fa2_prob`)."""
    sca = [int(np.asarray(fma32(val(a), val(b), val(c))).view(np.uint32)) for a, b, c in triples]
    arr = [int(fma32(np.array([val(a)]), val(b), np.array([val(c)])).view(np.uint32)[0]) for a, b, c in triples]
    return sca, arr


# ---------------------------------------------------------------- the cases

SPECIAL = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x00400000, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
           0x00800001, 0x3F800000, 0xBF800000, 0x3FFFFFFF, 0x7F000000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000]
NAN = [0x7FC00000, 0x7F800001, 0xFFC00001]


def add_groups():
    g = {"specials": [(a, b) for a in SPECIAL for b in SPECIAL]}
    xs = rand32(300)
    g["exact cancellation"] = [(x, x ^ 1 << 31) for x in xs + SPECIAL[:16]] + [(0x80000000, 0x80000000), (0, 0x80000000), (0x80000000, 0)]
    # x - next(x): one ulp, also across a power of two (d = 1) and into subnormals
    g["1-ulp and near cancellation"] = [(x, next_up(x) ^ 1 << 31) for x in rand32(300, 1, 253)] + \
        [(f32(s, e, 0), f32(1 - s, e - 1, m)) for e in (2, 3, 10, 127, 254) for m in (0x7FFFFF, 0x7FFFFE, 0x400000, 1) for s in (0, 1)]
    g["subnormal sums and results"] = list(zip(rand32(300, 0, 0), rand32(300, 0, 1))) + [(0x00800000, 0x807FFFFF), (0x00800001, 0x80800000), (0x01000000, 0x80FFFFFF)]
    diffs = []
    for d in (0, 1, 2, 3, 22, 23, 24, 25, 26, 27, 28, 31, 32, 60, 200):
        for big in (0x3F800000, 0x3F800001, 0x3FFFFFFF, 0x00800000, 0x7F7FFFFF) + tuple(rand32(3, 2, 254, 0)):
            eb = (big >> 23) & 0xFF
            if eb - d < 0:
                continue
            for m in (0, 1, 0x400000, 0x400001, 0x3FFFFF, 0x7FFFFF):
                small = f32(0, eb - d, m) if eb - d > 0 else m
                for s in (0, 1):
                    diffs += [(big, small ^ s << 31), (small ^ s << 31, big)]
    g["exponent differences, both signs"] = diffs
    g["overflow"] = [(a ^ s, b ^ s) for a, b in [(0x7F7FFFFF, 0x7F7FFFFF), (0x7F7FFFFF, 0x73000000), (0x7F7FFFFF, 0x72800000), (0x7F7FFFFF, 0x73000001),
                                                 (0x7F000000, 0x7F000000)] for s in (0, 1 << 31)]
    g["softmax: prev_max - max"] = [(a, b ^ 1 << 31) for a, b in zip(rand32(300, 100, 140), rand32(300, 100, 140))]
    g["random"] = list(zip([int(x) for x in rng.integers(0, 1 << 32, 2000, dtype=np.uint64)], [int(x) for x in rng.integers(0, 1 << 32, 2000, dtype=np.uint64)]))
    ends = rng.choice([0, 1, 2, 24, 25, 26, 27, 127, 128, 252, 253, 254, 255], (2, 2000))
    g["random near the boundaries"] = [(rand32(1, int(x), int(x))[0], rand32(1, int(y), int(y))[0]) for x, y in zip(*ends)]
    return g


def tie_triples(n):
    """a·b + c whose exact sum lies within half a float64 place of a float32 tie: c in
    ±[2^k, 2^(k+1)) and a·b = ±(1 + ε)·2^(k−24), half its last place, with |ε| < 2^-29; a in
    [1, 2) and b next to 1/a, found by search."""
    out = []
    while len(out) < n:
        a = int(rng.integers(1, 1 << 23))
        inv = Fraction(1 << 23, (1 << 23) + a) * (1 << 23)
        bsig = math.ceil(inv) if rng.integers(0, 2) else math.floor(inv)
        eps = Fraction((1 << 23) + a, 1 << 23) * Fraction(bsig, 1 << 23) - 1
        if not (1 << 22) <= bsig < 1 << 23 or abs(eps) >= Fraction(1, 1 << 29):
            continue
        k = int(rng.integers(-60, 60))
        sa, sb, sc = (int(x) for x in rng.integers(0, 2, 3))
        cfrac = int(rng.choice([0, 1, 2, 0x7FFFFF, int(rng.integers(0, 1 << 23))]))
        # b = bsig·2^-23 · 2^(k-24) = (1 + f·2^-23)·2^(k-25)
        out.append((f32(sa, 127, a), f32(sb, 102 + k, 2 * bsig - (1 << 23)), f32(sc, 127 + k, cfrac)))
    return out


def fma_groups():
    g = {"specials": [(a, b, c) for a in SPECIAL[::2] for b in SPECIAL[1::2] for c in SPECIAL[::3]]}
    g["infinities"] = [(a, b, c) for a in (0x7F800000, 0xFF800000, 0x3F800000, 0x00000001, 0) for b in (0x7F800000, 0x40000000, 0x80000000)
                       for c in (0x7F800000, 0xFF800000, 0x3F800000, 0x80000000)]
    g["zeros and signs"] = [(a ^ s1, b ^ s2, c ^ s3) for a in (0, 0x3F800000, 0x00000001) for b in (0, 0x40000000) for c in (0, 0x3F800000)
                            for s1 in (0, 1 << 31) for s2 in (0, 1 << 31) for s3 in (0, 1 << 31)]
    g["near a float32 tie: one rounding against two"] = tie_triples(400)
    # sums just above a float32 tie: 2^25 + a product 2 + 4688·2^-45 (shallow), the product
    # 2 + 2^-23, itself a tie, + c below 2^-53 (deep, and all sticky); the bits that tell them from
    # the tie lie below S's bit 0, in the fold's sticky bit. With two roundings, the sticky bit
    # also decides 2^25 + 2 + 5·2^-30 and (2 + 2^-23) + 2^-52·(1 + 2^-23), where one rounding
    # keeps more of the small term
    sticky = [(0x3F800B50, 0x3FFFE962, 0x4C000000), (0x3F808000, 0x3FFF0100, 0x24FFFFFF), (0x3F808000, 0x3FFF0100, 0x00000001),
              (0x3F81166A, 0x3FFDD7DD, 0x4C000000), (0x3F808000, 0x3FFF0100, 0x25800001)]
    g["the fold's sticky bit"] = sticky + [(a ^ 1 << 31, b, c ^ 1 << 31) for a, b, c in sticky]
    g["H100"] = list(zip(H100["a"], H100["b"], H100["c"]))
    # exact cancellation: c = -a·b for products exact in FP32, and the rounding error of a·b
    small = [(f32(int(s), int(e), int(m) << 12), f32(0, int(e2), int(m2) << 12)) for s, e, m, e2, m2 in
             zip(rng.integers(0, 2, 100), rng.integers(100, 150, 100), rng.integers(0, 1 << 11, 100), rng.integers(100, 150, 100), rng.integers(0, 1 << 11, 100))]
    g["exact cancellation"] = [(a, b, bits(-(val(a) * val(b)))) for a, b in small]
    # (1 + i·2^-23)(1 + j·2^-23) - (1 + (i + j)·2^-23) = i·j·2^-46: a sum of a few bits
    few = []
    for _ in range(200):
        i, j = (int(x) for x in rng.integers(1, 1 << int(rng.integers(2, 11)), 2))
        e, s = int(rng.integers(-60, 60)), int(rng.integers(0, 2))
        few.append((f32(s, 127 + e, i), f32(0, 127, j), f32(1 - s, 127 + e, i + j)))
    g["cancellation to a few bits"] = few
    g["softmax: fma(s, c, -max·c)"] = []
    scale = F(np.float64(F(1.0 / math.sqrt(128))) * math.log2(math.e))
    for _ in range(600):
        mx = F(rng.standard_normal() * 2.0 ** rng.integers(-130, 20))
        s = mx if rng.integers(0, 4) == 0 else F(mx - abs(F(rng.standard_normal() * 2.0 ** rng.integers(-140, 25))))
        g["softmax: fma(s, c, -max·c)"].append((bits(s), bits(scale), bits(-F(mx * scale))))
    g["softmax: fma(l, r, p)"] = [(bits(F(l)), bits(F(r)), bits(F(p))) for l, r, p in
                                   zip(rng.uniform(0, 64, 400) * 2.0 ** rng.integers(-140, 1, 400), 2.0 ** -rng.uniform(0, 150, 400), rng.uniform(0, 1, 400) * (rng.integers(0, 3, 400) > 0))]
    gaps = []
    for gap in (0, 1, 2, 7, 8, 9, 10, 30, 31, 32, 33, 60, 61, 62, 63, 100):
        for _ in range(12):
            a, b = rand32(1, 100, 150)[0], rand32(1, 100, 150)[0]
            lp = ((a >> 23) & 0xFF) + ((b >> 23) & 0xFF) - 254
            for e in (lp + gap, lp - gap):
                if 1 <= e + 127 <= 254:
                    gaps.append((a, b, rand32(1, e + 127, e + 127)[0]))
    g["leading exponents' gaps"] = gaps
    g["subnormal operands"] = [(a, b, c) for a, b, c in zip(rand32(300, 0, 0), rand32(300, 0, 254), rand32(300, 0, 30))] + \
        [(a, b, c) for a, b, c in zip(rand32(100, 100, 150), rand32(100, 0, 0), rand32(100, 0, 0))]
    g["subnormal results"] = [(a, b, c) for a, b, c in zip(rand32(400, 30, 70), rand32(400, 30, 70), rand32(400, 0, 3))]
    g["overflow"] = [(a, b, c) for a, b, c in zip(rand32(200, 200, 254), rand32(200, 180, 254), rand32(200, 200, 254))]
    g["random"] = [tuple(int(x) for x in rng.integers(0, 1 << 32, 3, dtype=np.uint64)) for _ in range(2000)]
    ends = rng.choice([0, 1, 2, 60, 100, 127, 128, 150, 200, 253, 254, 255], (3, 2000))
    g["random near the boundaries"] = [tuple(rand32(1, int(e), int(e))[0] for e in col) for col in ends.T]
    return g


def max_cases():
    """(a, b, Python's max(a, b)) for every pair of specials, and tiles with numpy's max."""
    pairs = [(a, b) for a in SPECIAL for b in SPECIAL] + list(zip(rand32(300), rand32(300)))
    py = [(a, b, bits(max(val(a), val(b)))) for a, b in pairs]
    tiles = []
    for n in (1, 2, 5, 16, 17, 33, 64):
        for _ in range(6):
            t = rand32(n, 100, 140)
            tiles.append((t, bits(np.array(t, np.uint32).view(F).max())))
        t = [0x80000000 if i % 2 else 0xBF800000 for i in range(n)]
        tiles.append((t, bits(np.array(t, np.uint32).view(F).max())))
    # zeros of both signs attaining the maximum: numpy keeps either
    ambiguous = []
    for n in (2, 17, 64):
        for i, j in [(0, n - 1), (n - 1, 0)] + [(1, n // 2)] * (n > 2):
            t = [0xBF800000] * n
            t[i], t[j] = 0x80000000, 0x00000000
            ambiguous.append((t, bits(np.array(t, np.uint32).view(F).max())))
    assert len({r for _, r in ambiguous}) == 2, "numpy keeps either zero"
    return py, tiles, ambiguous


# ---------------------------------------------------------------- output

def build(groups, numpy_fn, model):
    out, seen, nan = [], {}, []
    for name, cases in groups.items():
        cases = list(dict.fromkeys(cases))
        nan += [x for x in cases if any(is_nan(v) for v in x)]
        cases = [x for x in cases if not any(is_nan(v) for v in x)]
        got, other = numpy_fn(cases)
        rows = []
        for x, r, r2 in zip(cases, got, other):
            labels = set()
            m = model(*x, labels)
            assert m == r, f"{name}: {[hex(v) for v in x]}: model {m:#x}, numpy {r:#x}"
            assert r2 == r, f"{name}: {[hex(v) for v in x]}: numpy's paths differ ({r:#x}, {r2:#x})"
            for lab in labels:
                seen[lab] = seen.get(lab, 0) + 1
            rows.append([*x, r])
        out.append({"name": name, "cases": rows})
    return out, seen, nan


REQUIRED = {
    "signed_add": ["exact cancellation", "1-ulp cancellation", "cancellation (near)", "-0 + -0", "zeros", "subnormal result", "overflow",
                   "inf + x", "inf + inf", "inf - inf", "subtraction, exponent difference 24", "subtraction, exponent difference 25",
                   "subtraction, exponent difference 26", "subtraction, exponent difference 27"],
    "fma32": ["inf · 0", "inf - inf", "inf · x + c", "x · y + inf", "exact cancellation", "-0 + -0", "zeros", "zero product", "zero addend",
              "two roundings differ from one", "the fold's sticky bit decides the result",
              "left", "left, cancellation", "shallow fold", "deep fold", "deep fold, all sticky", "subnormal result", "underflow to 0", "overflow"],
}


def main(out_path):
    doc = {
        "generator": "zk/tests/gen_fp32_vectors.py",
        "reference": "numpy float32 a + b; fma32 of poc/bf16.py (one rounding); Python's max and numpy's ndarray.max (fa2_state)",
    }
    nan_cases = {"signed_add": [[n, x] for n in NAN for x in (0x3F800000, 0x7F800000)], "fma32": [[n, 0x3F800000, 0] for n in NAN]}
    for op, groups, fn, model in [
        ("signed_add", add_groups(), numpy_add, model_add),
        ("fma32", fma_groups(), numpy_fma, model_fma),
    ]:
        groups, seen, nan = build(groups, fn, model)
        if op == "fma32":
            h100 = next(g for g in groups if g["name"] == "H100")
            assert [r[3] for r in h100["cases"]] == H100["fused"], "fma32 is not the H100's"
        missing = [lab for lab in REQUIRED[op] if lab not in seen]
        assert not missing, f"{op}: no case of {missing}"
        doc[op] = groups
        nan_cases[op] += [list(x) for x in nan]
        print(f"{op}: {len(groups)} groups, {sum(len(g['cases']) for g in groups)} cases; paths {dict(sorted(seen.items()))}")
    doc["nan"] = nan_cases
    py, tiles, ambiguous = max_cases()
    doc["max"] = py
    doc["tile_max"] = [[t, r] for t, r in tiles]
    doc["tile_max_ambiguous"] = [[t, r] for t, r in ambiguous]
    with open(out_path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    print(f"{out_path}: {os.path.getsize(out_path)} bytes; {sum(map(len, nan_cases.values()))} cases with a NaN operand, {len(ambiguous)} ambiguous tiles")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "zk", "tests", "fp32_vectors.json"))
