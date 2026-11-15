"""poc.bf16.fma32 is the fused multiply-add with one rounding: against the H100's results on operand triples that tell
one rounding from two (tests/fma32_h100_vectors.json), and against exact integer arithmetic.  No GPU.

    python -m pytest -q tests/test_fma32.py
"""
import json
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from poc.bf16 import F32, fma32

VECTORS = os.path.join(os.path.dirname(__file__), "fma32_h100_vectors.json")


def _bits(x):
    return np.asarray(x, np.float32).view(np.uint32)


def _through_float64(a, b, c):
    """The product and the sum in float64, then rounded to float32: two roundings."""
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64) + np.asarray(c, np.float64)).astype(F32)


def _exact(a, b, c):
    """a*b + c in exact arithmetic, rounded once to float32 (nearest, ties to even); finite operands."""
    s = Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c))
    if s == 0:
        return F32(float(a) * float(b) + float(c))                 # the sign of a zero sum
    sign, m = (-1 if s < 0 else 1), abs(s)
    e = m.numerator.bit_length() - m.denominator.bit_length()
    if Fraction(2) ** e > m:
        e -= 1
    q = max(e - 23, -149)                                          # the last place: 24 bits, or the subnormals'
    n, r = divmod(m / Fraction(2) ** q, 1)
    n = int(n) + (2 * r > 1 or (2 * r == 1 and int(n) & 1))
    v = Fraction(n) * Fraction(2) ** q
    return F32(sign * np.inf) if v >= Fraction(2) ** 128 else F32(sign * float(v))


def test_h100_vectors():
    v = json.load(open(VECTORS))
    a, b, c = (np.array(v[k], np.uint32).view(np.float32) for k in "abc")
    hw = np.array(v["fused"], np.uint32)
    assert np.array_equal(_bits(fma32(a, b, c)), hw)
    # scalars and a scalar factor, as poc/slices.py calls it
    assert all(_bits(fma32(a[i], b[i], c[i])) == hw[i] for i in range(0, len(a), 97))
    assert np.array_equal(_bits(fma32(a[:50], b[0], c[:50])), np.array([_bits(_exact(x, b[0], y)) for x, y in zip(a[:50], c[:50])]))
    # the vectors tell one rounding from two: the ties, and only they
    twice = _bits(_through_float64(a, b, c)) != hw
    assert twice[: v["ties"]].sum() > 500 and not twice[v["ties"]:].any()


def test_exact():
    rng = np.random.default_rng(5)
    n = 4000

    def pattern(e_lo, e_hi):
        return ((rng.integers(0, 2, n).astype(np.uint32) << 31) | (rng.integers(e_lo, e_hi, n).astype(np.uint32) << 23)
                | rng.integers(0, 1 << 23, n).astype(np.uint32)).view(np.float32)

    sets = [(pattern(100, 150), pattern(100, 150), pattern(60, 200)),            # normal results
            (pattern(1, 60), pattern(1, 60), pattern(0, 3)),                     # products below the subnormals
            (pattern(60, 70), pattern(60, 70), pattern(0, 2)),                   # subnormal results
            (pattern(180, 254), pattern(180, 254), pattern(200, 254))]           # overflow
    zeros = np.array([0.0, -0.0, 1.5, -1.5], np.float32)
    for a, b, c in sets + [tuple(np.array(t, np.float32) for t in zip(*[(x, y, z) for x in zeros for y in zeros for z in zeros]))]:
        got = _bits(fma32(a, b, c))
        want = np.array([_bits(_exact(x, y, z)) for x, y, z in zip(a, b, c)], np.uint32)
        assert np.array_equal(got, want), [(hex(_bits(x)), hex(_bits(y)), hex(_bits(z))) for x, y, z, g, w in zip(a, b, c, got, want) if g != w][:3]
