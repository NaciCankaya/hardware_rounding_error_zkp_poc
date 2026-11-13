"""Edge-case vectors for the product, the residual add and the FP32 gadgets (tests/pointwise.rs):
pairs over the whole BF16 and FP32 range with their results, as numpy computes them.

    build/venv/bin/python zk/tests/gen_pointwise_vectors.py [OUT]     # from the repository root

Writes OUT (default zk/tests/pointwise_vectors.json). The references: poc/slices.py's bf16_mul and
bf16_add, called as the PoC calls them, on numpy uint16 scalars; numpy float32 multiply and add on
arrays for the FP32 gadgets (fp32_mul, and fp32_add of non-negative values, as RMSNorm takes them).
Needs numpy.

A small model of IEEE-754 binary32 (exact integers; round to nearest even, gradual underflow, x86's
NaN rules) picks and labels the cases; every result written is numpy's, and the model must agree
with it on every one, as must numpy's other code path (arrays of length 1 for the BF16 operations,
scalars for FP32).

Two NaN operands are out of scope: numpy returns the second NaN (quieted) for scalars and the first
for arrays of length 1, and in long arrays the first except in the lanes after the last full
vector. Such pairs go to `both_nan` with both results, checked here, for the Rust test to see them
rejected.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from poc.bf16 import f32_to_bf16  # noqa: E402
from poc.slices import bf16_add, bf16_mul  # noqa: E402

SEED = 20261113
rng = np.random.default_rng(SEED)
np.seterr(all="ignore")

INF32, DEFAULT_NAN32, QUIET32 = 0x7F800000, 0xFFC00000, 0x400000


# ---------------------------------------------------------------- patterns

def bf(sign, biased, mant=0):
    return (sign << 15) | (biased << 7) | mant


def f32(sign, biased, frac=0):
    return (sign << 31) | (biased << 23) | frac


def is_nan32(x):
    return (x >> 23) & 0xFF == 0xFF and x & 0x7FFFFF != 0


def is_nan16(x):
    return (x >> 7) & 0xFF == 0xFF and x & 0x7F != 0


def to_bf16(bits):
    """poc/bf16.py's f32_to_bf16 of one FP32 pattern."""
    return int(f32_to_bf16(np.array([bits], np.uint32).view(np.float32))[0])


# ---------------------------------------------------------------- the model

def parts32(x):
    """(sign, value as sig · 2^k, class) of an FP32 pattern."""
    sign, biased, frac = x >> 31, (x >> 23) & 0xFF, x & 0x7FFFFF
    if biased == 255:
        return sign, None, "nan" if frac else "inf"
    sig = frac | (0x800000 if biased else 0)
    return sign, (sig, max(biased, 1) - 150), "zero" if sig == 0 else "finite"


def round32(sign, m, k, labels):
    """The FP32 pattern of (-1)^sign · m · 2^k rounded to nearest even, with gradual underflow;
    adds the path taken to labels."""
    if m == 0:
        return sign << 31
    lead = m.bit_length() - 1
    e = lead + k                      # exponent of the leading bit
    last = max(e - 23, -149)          # the result's last place
    s = last - k                      # bits dropped
    if s <= 0:
        sig, rem, half = m << -s, 0, 1
    else:
        sig, rem, half = m >> s, m & ((1 << s) - 1), 1 << (s - 1)
    up = rem > half or (rem == half and sig & 1)
    sig += up
    mag = ((last + 149) << 23) + sig
    sub = e < -126
    if rem:
        labels.add(("sub " if sub else "") + ("tie " + ("up" if up else "down") if rem == half else "inexact"))
    if sub:
        labels.add("subnormal result" if 0 < mag < 0x800000 else "rounds into the smallest normal" if mag == 0x800000 else "underflow to 0" if mag == 0 else "sub?")
        if mag == 0 and sign:
            labels.add("underflow to -0")
        if s >= 49:
            labels.add("shift >= 49 (capped)")
        if 25 <= s:
            labels.add("shift >= 25 (folded)")
    if mag >= INF32:
        labels.add("overflow by the rounding carry" if e == 127 else "overflow by magnitude")
        mag = INF32
    return (sign << 31) | mag


def model_mul32(a, b, labels):
    sa, va, ca = parts32(a)
    sb, vb, cb = parts32(b)
    if ca == "nan" and cb == "nan":
        return None
    if ca == "nan" or cb == "nan":
        labels.add("NaN operand")
        return (a if ca == "nan" else b) | QUIET32
    if {ca, cb} == {"inf", "zero"}:
        labels.add("inf · 0")
        return DEFAULT_NAN32
    if "inf" in (ca, cb):
        labels.add("inf · x")
        return ((sa ^ sb) << 31) | INF32
    if "zero" in (ca, cb):
        labels.add("zero operand" + (", -0" if sa ^ sb else ""))
    return round32(sa ^ sb, va[0] * vb[0], va[1] + vb[1], labels)


def model_add32(a, b, labels):
    sa, va, ca = parts32(a)
    sb, vb, cb = parts32(b)
    if ca == "nan" and cb == "nan":
        return None
    if ca == "nan" or cb == "nan":
        labels.add("NaN operand")
        return (a if ca == "nan" else b) | QUIET32
    if ca == "inf" and cb == "inf":
        labels.add("inf - inf" if sa != sb else "inf + inf")
        return DEFAULT_NAN32 if sa != sb else a
    if ca == "inf" or cb == "inf":
        labels.add("inf + x")
        return a if ca == "inf" else b
    k = min(va[1], vb[1])
    total = (-1) ** sa * (va[0] << (va[1] - k)) + (-1) ** sb * (vb[0] << (vb[1] - k))
    if total == 0:
        labels.add("-0 + -0" if sa and sb else "exact cancellation" if va[0] else "zeros")
        return (sa & sb) << 31
    d = abs(va[1] - vb[1]) if va[0] and vb[0] else 0
    labels.add(f"exponent difference {d}" if d in (8, 9, 10, 11, 24, 25, 26, 27) else "exponent difference > 27" if d > 27 else "")
    if sa != sb and abs(total).bit_length() < max(va[0], vb[0]).bit_length() + max(va[1], vb[1]) - k:
        labels.add("cancellation")
    return round32(int(total < 0), abs(total), k, labels)


def bf16_labels(op, a, b, labels):
    """The FP32 result of op on the widened operands, then BF16; labels BF16 rounding to inf
    and to the smallest normal."""
    r32 = (model_mul32 if op == "mul" else model_add32)(a << 16, b << 16, labels)
    if r32 is None:
        return None
    r = to_bf16(r32)
    if r & 0x7FFF == 0x7F80 and r32 & 0x7FFFFFFF != INF32:
        labels.add("BF16 rounds to inf")
    if r & 0x7FFF == 0x0080 and r32 & 0x7FFFFFFF < 0x800000:
        labels.add("BF16 rounds a subnormal into the smallest normal")
    if (b >> 7) & 0xFF == 0 and b & 0x7F or (a >> 7) & 0xFF == 0 and a & 0x7F:
        labels.add("subnormal operand")
    return r


# ---------------------------------------------------------------- numpy

def numpy_bf16(op, pairs):
    """The PoC's function on numpy scalars (its own path), and on arrays of length 1."""
    f = bf16_mul if op == "mul" else bf16_add
    scalar = [int(np.asarray(f(np.uint16(a), np.uint16(b))).reshape(-1)[0]) for a, b in pairs]
    one = [int(f(np.array([a], np.uint16), np.array([b], np.uint16))[0]) for a, b in pairs]
    return scalar, one


def numpy_fp32(op, pairs):
    """numpy float32 on arrays (one array of all pairs), and on scalars."""
    a = np.array([p[0] for p in pairs], np.uint32).view(np.float32)
    b = np.array([p[1] for p in pairs], np.uint32).view(np.float32)
    arr = (a * b if op == "mul" else a + b).view(np.uint32).astype(int).tolist()
    sca = [int(np.array([x * y if op == "mul" else x + y], np.float32).view(np.uint32)[0]) for x, y in zip(a, b)]
    return arr, sca


# ---------------------------------------------------------------- the cases

SPECIAL16 = [0x0000, 0x8000, 0x0001, 0x8001, 0x0040, 0x007F, 0x807F, 0x0080, 0x8080, 0x0081, 0x00FF,
             0x3F80, 0xBF80, 0x3FFF, 0x7F00, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80,
             0x7FC0, 0x7F81, 0xFFC1, 0xFFBF, 0x7FFF]
SPECIAL32 = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x00400000, 0x007FFFFF, 0x807FFFFF,
             0x00800000, 0x80800000, 0x00800001, 0x3F800000, 0xBF800000, 0x3FFFFFFF, 0x7F000000,
             0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
             0x7FC00000, 0x7F800001, 0xFFC00001, 0xFFBFFFFF, 0x7FC12345, 0x7FFFFFFF]


def rand16(n, lo=0, hi=255):
    return [bf(int(s), int(e), int(m)) for s, e, m in zip(rng.integers(0, 2, n), rng.integers(lo, hi + 1, n), rng.integers(0, 128, n))]


def rand32(n, lo=0, hi=255, sign=None):
    s = rng.integers(0, 2, n) if sign is None else [sign] * n
    frac = rng.integers(0, 1 << 23, n)
    kind = rng.integers(0, 5, n)
    frac = np.where(kind == 0, 0, np.where(kind == 1, 0x7FFFFF, frac))
    return [f32(int(a), int(e), int(m)) for a, e, m in zip(s, rng.integers(lo, hi + 1, n), frac)]


def pow2_16(e):
    """2^e as BF16 (subnormal below -126)."""
    return bf(0, e + 127) if e >= -126 else bf(0, 0, 1 << (e + 133))


def pow2_32(e):
    return f32(0, e + 127) if e >= -126 else f32(0, 0, 1 << (e + 149))


def unit16(m):
    """m · 2^-133 as BF16, 1 <= m < 256 (biased 0 or 1)."""
    return bf(0, m >> 7, m & 0x7F)


def divisor_pairs(t, lo, hi, limit=4):
    """Pairs (x, t / x) with both in [lo, hi), by trial division (t's odd part has small factors)."""
    out, x = [], lo
    for x in range(lo, hi):
        if t % x == 0 and lo <= t // x < hi:
            out.append((x, t // x))
            if len(out) >= limit:
                break
    return out


def bf16_mul_groups():
    g = {"specials": [(a, b) for a in SPECIAL16 for b in SPECIAL16]}
    # ties at 2^-149: m · 2^-133 times 2^-16 .. 2^-19 (and 1.5 · those): m · 2^-149 .. m · 2^-152
    g["FP32 subnormal products and their ties"] = [(unit16(m), pow2_16(e) | s) for m in list(range(1, 40)) + list(range(120, 136)) + list(range(240, 256))
                                                    for e in (-16, -17, -18, -19) for s in (0, 0x40, 0x8000)]
    g["underflow to ±0 and to 2^-149"] = [(a ^ s, b) for a in (0x0001, 0x0002, 0x0003, 0x0080, 0x00FF, 0x0C00, 0x1F80)
                                          for b in (0x3700, 0x3701, 0x3680, 0x3600, 0x2000, 0x0001, 0x0080) for s in (0, 0x8000)]
    g["products near 2^-126 .. 2^-150"] = list(zip(rand16(300, 40, 90), rand16(300, 40, 90)))
    g["subnormal times normal"] = list(zip(rand16(200, 0, 0), rand16(200, 100, 254)))
    # significands with ma · mb in [32704, 32768): (2 - 2^-8 .. 2) times a power of two, a BF16
    # tie (at 32704) or above it: 2^127 · that rounds to inf, 2^-127 · that into 2^-126
    top = [(x, y) for x in range(128, 256) for y in range(128, 256) if 32704 <= x * y < 32768]
    g["BF16 rounds to inf, overflow"] = [(bf(s, 190, x - 128), bf(0, 191, y - 128)) for x, y in top for s in (0, 1)] + [(bf(0, 190, x - 128), bf(0, 190, y - 128)) for x, y in top]
    g["overflow by magnitude"] = [(0x7F7F, 0x4000), (0x5F80, 0x5F80), (0xDF80, 0x5F80), (0x7F00, 0x4000), (0x7F7F, 0x7F7F), (0x0001, 0x7F7F)]
    g["BF16 rounds into the smallest normal"] = [(bf(s, 64, x - 128), bf(0, 63, y - 128)) for x, y in top for s in (0, 1)] + [(bf(0, 64, x - 128), bf(0, 64, y - 128)) for x, y in top]
    g["NaN payloads"] = list(zip(rand16(100, 255, 255), rand16(100))) + list(zip(rand16(100), rand16(100, 255, 255)))
    g["random"] = list(zip(rand16(2500), rand16(2500)))
    ends = lambda n: [bf(int(s), int(e), int(m)) for s, e, m in zip(rng.integers(0, 2, n), rng.choice([0, 1, 2, 3, 60, 61, 62, 63, 64, 65, 66, 67, 126, 127, 128, 189, 190, 191, 192, 252, 253, 254, 255], n), rng.integers(0, 128, n))]
    g["random near the boundaries"] = list(zip(ends(2500), ends(2500)))
    return g


def bf16_add_groups():
    g = {"specials": [(a, b) for a in SPECIAL16 for b in SPECIAL16]}
    g["subnormal sums and cancellation"] = list(zip(rand16(300, 0, 1), rand16(300, 0, 1))) + [(0x007F, 0x0001), (0x0080, 0x8001), (0x0081, 0x8080), (0x0100, 0x80FF), (0x00FF, 0x80FE), (0x0040, 0x0040)]
    xs = rand16(200)
    g["exact cancellation"] = [(x, x ^ 0x8000) for x in xs + SPECIAL16[:13]] + [(0x8000, 0x8000), (0x0000, 0x8000), (0x8000, 0x0000)]
    diff = []
    for d in (0, 1, 7, 8, 9, 10, 11, 12, 20, 100, 200, 253):
        for big in (0x3F80, 0x3F81, 0x3FFF, 0x0080, 0x7F00, 0x7F7F) + tuple(rand16(4, 2, 254)):
            eb = (big >> 7) & 0xFF
            if eb - d < 0:
                continue
            for m in (0, 1, 0x40, 0x7F):
                for s in (0, 0x8000):
                    diff.append((big, (bf(0, eb - d, m) if eb - d > 0 else m) ^ s))
    g["exponent differences around the cap"] = diff
    g["FP32 overflow and BF16 rounding to inf"] = [(a ^ s, b ^ s) for a, b in [(0x7F7F, 0x7F7F), (0x7F00, 0x7F00), (0x7F7F, 0x7B00), (0x7F7F, 0x7B01), (0x7F7F, 0x7A80),
                                                                         (0x7F7E, 0x7B00), (0x7F7F, 0x7AFF), (0x7F40, 0x7F40), (0x7F7F, 0x7F00)] for s in (0, 0x8000)]
    g["NaN payloads"] = list(zip(rand16(100, 255, 255), rand16(100))) + list(zip(rand16(100), rand16(100, 255, 255)))
    g["random"] = list(zip(rand16(2500), rand16(2500)))
    ends = lambda n: [bf(int(s), int(e), int(m)) for s, e, m in zip(rng.integers(0, 2, n), rng.choice([0, 1, 2, 3, 9, 10, 11, 126, 127, 128, 244, 245, 252, 253, 254, 255], n), rng.integers(0, 128, n))]
    g["random near the boundaries"] = list(zip(ends(2500), ends(2500)))
    return g


def fp32_mul_groups():
    g = {"specials": [(a, b) for a in SPECIAL32 for b in SPECIAL32]}
    # ties at 2^-149 in both directions: a in [1, 2) with its low j bits 100..0, times 2^(-126-j)
    ties = []
    for j in range(1, 24):
        for hi in rng.integers(0, 1 << 23, 3):
            frac = (int(hi) >> j << j) | (1 << (j - 1))
            for low in (0, 1, -1):
                ties.append((f32(0, 127, (frac + low) & 0x7FFFFF), pow2_32(-126 - j)))
    g["subnormal results and their ties"] = ties
    # normal ties: (2^23 + x) · 1.5 · 2^23 drops 23 bits, 2^22 · (3x mod 2) of them
    g["normal ties"] = [(f32(0, 127, int(x)), f32(s, 127 + int(e), 0x400000)) for x in rng.integers(0, 1 << 23, 40) for e, s in ((0, 0), (-60, 1))]
    # the smallest normal by rounding: (2^24 - 1) · 2^-150 (a tie), 2^23 - 2^-21 units; and just below
    g["rounding into the smallest normal"] = [(0x3FFFFFFF, 0x00400000), (0x3FFFFFFC, 0x00400001), (0x3FFFFFFD, 0x00400001), (0x3FFFFFFB, 0x00400001),
                                              (0xBFFFFFFF, 0x00400000), (0x3FFFFFFE, 0x00400000), (0x00400000, 0x3FFFFFFF)]
    g["underflow to ±0 and to 2^-149"] = [(a ^ s, b) for a in (0x00000001, 0x00000002, 0x00000003, 0x007FFFFF, 0x00800000, 0x3F800000, 0x3FC00000)
                                          for b in (0x33000000, 0x33000001, 0x32800000, 0x32FFFFFF, 0x0D000000, 0x00000001, 0x34000000) for s in (0, 1 << 31)]
    shifts = []
    for target in (100, 101, 102, 103, 104, 105, 110, 127, 128, 150, 151, 152, 2, 3):
        for ea in rng.integers(max(1, target - 254), min(254, target - 1) + 1, 6):
            shifts.append(tuple(rand32(1, int(ea), int(ea))) + tuple(rand32(1, target - int(ea), target - int(ea))))
    g["shifts around the cap 49 (151 - Ba - Bb)"] = shifts
    # overflow: by magnitude, by the carry, and the tie at max + half an ulp: (2^25 - 1) · 2^103
    tie = [(f32(0, 190, x - 0x800000), f32(0, 191, y - 0x800000)) for x, y in divisor_pairs((2 ** 25 - 1) << 22, 1 << 23, 1 << 24)]
    assert tie, "no split of (2^25 - 1) · 2^22"
    g["overflow by magnitude and by the rounding carry"] = tie + [(0x7F7FFFFE, 0x3F800001), (0x7F7FFFFF, 0x3F800001), (0x7F7FFFFF, 0x3F800000), (0x7F7FFFFF, 0x40000000),
                                                                  (0x5F800000, 0x5F800000), (0x5F7FFFFF, 0x5F800000), (0xDF800000, 0x5F800001), (0x7F7FFFFF, 0x3F7FFFFF)]
    sub = [(a, b) for a in rand32(1500, 1, 120) for b in rand32(1, 1, 60)]
    g["random products near 2^-149"] = [(a, b) for a, b in sub if 95 <= ((a >> 23) & 0xFF) + ((b >> 23) & 0xFF) <= 160][:600]
    g["subnormal operands"] = list(zip(rand32(300, 0, 0), rand32(300, 0, 254)))
    g["NaN payloads"] = list(zip(rand32(100, 255, 255), rand32(100))) + list(zip(rand32(100), rand32(100, 255, 255)))
    g["random"] = list(zip([int(x) for x in rng.integers(0, 1 << 32, 1500, dtype=np.uint64)], [int(x) for x in rng.integers(0, 1 << 32, 1500, dtype=np.uint64)]))
    ea = rng.integers(0, 256, 1500)
    eb = np.clip(rng.choice([100, 125, 150, 151, 152, 380, 381, 382], 1500) + rng.integers(-3, 4, 1500) - ea, 0, 255)
    g["random near the boundaries"] = [(rand32(1, int(x), int(x))[0], rand32(1, int(y), int(y))[0]) for x, y in zip(ea, eb)]
    return g


def fp32_add_groups():
    pos = [x for x in SPECIAL32 if x >> 31 == 0 and not is_nan32(x)]
    g = {"specials": [(a, b) for a in pos for b in pos]}
    g["subnormal sums"] = list(zip(rand32(300, 0, 0, 0), rand32(300, 0, 1, 0))) + [(0x007FFFFF, 0x00000001), (0x00400000, 0x00400000), (0x007FFFFF, 0x007FFFFF), (0x00000001, 0x00000001)]
    caps = []
    for d in (0, 1, 22, 23, 24, 25, 26, 27, 28, 60, 200, 253):
        for big in (0x3F800000, 0x3F800001, 0x3FFFFFFF, 0x00800000, 0x7F7FFFFF) + tuple(rand32(3, 2, 254, 0)):
            eb = (big >> 23) & 0xFF
            if eb - d < 0:
                continue
            for m in (0, 1, 0x400000, 0x400001, 0x3FFFFF, 0x7FFFFF):
                small = f32(0, eb - d, m) if eb - d > 0 else m
                caps += [(big, small), (small, big)]
    g["exponent differences around the cap 26"] = caps
    g["overflow by magnitude and by the rounding carry"] = [(0x7F7FFFFF, 0x7F7FFFFF), (0x7F7FFFFF, 0x73000000), (0x7F7FFFFF, 0x72800000), (0x7F7FFFFF, 0x73000001),
                                                            (0x7F000000, 0x7F000000), (0x7F7FFFFE, 0x73000000), (0x7F7FFFFF, 0x7F800000), (0x7F800000, 0x7F800000)]
    g["random"] = list(zip(rand32(1500, 0, 254, 0), rand32(1500, 0, 254, 0)))
    ends = rng.choice([0, 1, 2, 25, 26, 27, 127, 252, 253, 254, 255], (2, 1500))
    g["random near the boundaries"] = [(rand32(1, int(x), int(x), 0)[0], rand32(1, int(y), int(y), 0)[0]) for x, y in zip(*ends)]
    g = {k: [(a, b) for a, b in v if not is_nan32(a) and not is_nan32(b)] for k, v in g.items()}
    return g


# ---------------------------------------------------------------- output

def numpy_paths(op, a, b):
    """(numpy scalars, arrays of length 1) of op on two patterns."""
    if op.startswith("bf16"):
        return [x[0] for x in numpy_bf16(op[5:], [(a, b)])]
    x, y = np.array([a], np.uint32).view(np.float32), np.array([b], np.uint32).view(np.float32)
    one = int((x * y if op == "fp32_mul" else x + y).view(np.uint32)[0])
    return numpy_fp32(op[5:], [(a, b)])[1][0], one


def build(op, groups, numpy_fn, model):
    out_groups, labels_seen, both_nan = [], {}, []
    for name, pairs in groups.items():
        pairs = list(dict.fromkeys(pairs))
        nan2 = [p for p in pairs if model(*p, set()) is None]
        pairs = [p for p in pairs if p not in nan2]
        got, other = numpy_fn(pairs)
        cases = []
        for (a, b), r, r2 in zip(pairs, got, other):
            labels = set()
            m = model(a, b, labels)
            assert m == r, f"{op} / {name}: {a:#x}, {b:#x}: model {m:#x}, numpy {r:#x}"
            assert r2 == r, f"{op} / {name}: {a:#x}, {b:#x}: numpy's paths differ ({r:#x}, {r2:#x})"
            for lab in labels - {""}:
                labels_seen[lab] = labels_seen.get(lab, 0) + 1
            cases.append([a, b, r])
        out_groups.append({"name": name, "cases": cases})
        both_nan += [[a, b, *numpy_paths(op, a, b)] for a, b in nan2]
    return out_groups, labels_seen, both_nan


REQUIRED = {
    "bf16_mul": ["sub tie up", "sub tie down", "sub inexact", "subnormal result", "underflow to 0", "underflow to -0", "overflow by magnitude",
                 "BF16 rounds to inf", "BF16 rounds a subnormal into the smallest normal", "inf · 0", "inf · x", "NaN operand", "zero operand, -0", "subnormal operand"],
    "bf16_add": ["exact cancellation", "-0 + -0", "inf - inf", "inf + inf", "inf + x", "NaN operand", "overflow by magnitude", "BF16 rounds to inf",
                 "subnormal result", "subnormal operand", "cancellation", "exponent difference 9", "exponent difference 10", "exponent difference 11"],
    "fp32_mul": ["sub tie up", "sub tie down", "sub inexact", "subnormal result", "rounds into the smallest normal", "underflow to 0", "underflow to -0",
                 "overflow by magnitude", "overflow by the rounding carry", "shift >= 49 (capped)", "shift >= 25 (folded)", "tie up", "tie down",
                 "inf · 0", "inf · x", "NaN operand"],
    "fp32_add": ["subnormal result", "exponent difference 24", "exponent difference 25", "exponent difference 26", "exponent difference 27",
                 "exponent difference > 27", "overflow by magnitude", "overflow by the rounding carry", "tie up", "tie down", "inf + x", "inf + inf"],
}


def main(out_path):
    doc = {
        "generator": "zk/tests/gen_pointwise_vectors.py",
        "reference": "poc/slices.py bf16_mul, bf16_add on numpy uint16 scalars; numpy float32 multiply and add on arrays",
    }
    both = []
    for op, groups, fn, model in [
        ("bf16_mul", bf16_mul_groups(), lambda p: numpy_bf16("mul", p), lambda a, b, l: bf16_labels("mul", a, b, l)),
        ("bf16_add", bf16_add_groups(), lambda p: numpy_bf16("add", p), lambda a, b, l: bf16_labels("add", a, b, l)),
        ("fp32_mul", fp32_mul_groups(), lambda p: numpy_fp32("mul", p), model_mul32),
        ("fp32_add", fp32_add_groups(), lambda p: numpy_fp32("add", p), model_add32),
    ]:
        groups, seen, nan2 = build(op, groups, fn, model)
        missing = [lab for lab in REQUIRED[op] if lab not in seen]
        assert not missing, f"{op}: no case of {missing}"
        doc[op] = groups
        both += [[op] + x for x in nan2]
        print(f"{op}: {len(groups)} groups, {sum(len(g['cases']) for g in groups)} cases; paths {dict(sorted(seen.items()))}")
    # two NaNs: numpy's scalar path (the PoC's) takes the second, arrays of length 1 the first
    for op, a, b, scalar, one in both:
        q = 0x40 if op.startswith("bf16") else QUIET32
        assert scalar == b | q and one == a | q, (op, hex(a), hex(b), hex(scalar), hex(one))
    doc["both_nan"] = both
    with open(out_path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    print(f"{out_path}: {os.path.getsize(out_path)} bytes; {len(both)} pairs of two NaNs (out of scope)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "zk", "tests", "pointwise_vectors.json"))
