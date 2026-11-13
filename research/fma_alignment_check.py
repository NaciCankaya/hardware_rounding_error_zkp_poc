"""The alignment of the FP32 fused multiply-add circuit (zk/src/fma.rs): do its constraints fix the mode, the caps
and the shift, and which of them are needed for that?

The alignment's columns are the flags m_a, m_b1, m_b2, cap_a, cap_b2, the shift and three slacks; its constraints are
those between "the alignment by Δ" and "A: C = ..." in `fma::eval`.  With Δ = Bc + 150 - Ba - Bb and `both` (1 iff
neither the product nor the addend is zero) given, every flag is a field element that the constraints tie to small
integers: the slacks are range-checked, and each is a polynomial in the flags with integer coefficients below 2^10.
A solution in the field is then one over the rationals and the other way round (the coefficients are far below p), so
the search runs over the rationals, with the range-checked values integers in [0, 2^16) and the shift an entry of the
`Pow2` table with dropped = 0, an integer in [0, 32).

Checked for every Δ of two FP32 operands and an addend (biased exponents 1..254) and both values of `both`:
  1. with every constraint, the only solution is the honest one;
  2. per constraint: without it, is there another solution?  (No: the constraint is implied by the others, and no test
     can tell it from its absence.  Yes: it is needed; the solution printed is a witness that only it rejects.)

    python research/fma_alignment_check.py          needs z3-solver
"""
import sys
from z3 import And, Int, IntVal, Not, Or, Real, RealVal, Solver, sat, unsat

A_CAP, B1_MAX, B2_CAP, FOLD = 24, 26, 53, 24
R = 1 << 16


def honest(delta, both):
    """(m_a, m_b1, m_b2, cap_a, cap_b2, shift); the shift is free without a mode."""
    if not both:
        return (0, 0, 0, 0, 0, None)
    if delta <= 0:
        return (1, 0, 0, int(-delta > A_CAP), 0, min(-delta, A_CAP))
    if delta <= B1_MAX:
        return (0, 1, 0, 0, 0, delta)
    return (0, 0, 1, 0, int(delta > B2_CAP), min(delta, B2_CAP) - (FOLD - 1))


def system(delta, both):
    ma, mb1, mb2, ca, cb2 = (Real(n) for n in ("m_a", "m_b1", "m_b2", "cap_a", "cap_b2"))
    shift, lo, hi, cap = Int("shift"), Int("delta_lo"), Int("delta_hi"), Int("cap_slack")
    d = IntVal(delta)
    free_a, free_b2 = ma - ca, mb2 - cb2
    cons = {
        "assert_bool(m_a)": Or(ma == 0, ma == 1),
        "assert_bool(m_b1)": Or(mb1 == 0, mb1 == 1),
        "assert_bool(m_b2)": Or(mb2 == 0, mb2 == 1),
        "assert_bool(cap_a)": Or(ca == 0, ca == 1),
        "assert_bool(cap_b2)": Or(cb2 == 0, cb2 == 1),
        "m_a + m_b1 + m_b2 = both": ma + mb1 + mb2 == both,
        "cap_a * (1 - m_a) = 0": ca * (1 - ma) == 0,
        "cap_b2 * (1 - m_b2) = 0": cb2 * (1 - mb2) == 0,
        "range of delta_lo": And(lo == -d * ma + (d - 1) * mb1 + (d - (B1_MAX + 1)) * mb2, lo >= 0, lo < R),
        "range of delta_hi": And(hi == (B1_MAX - d) * mb1, hi >= 0, hi < R),
        "range of cap_slack": And(cap == free_a * (d + A_CAP) - (d + A_CAP + 1) * ca + free_b2 * (B2_CAP - d) + (d - (B2_CAP + 1)) * cb2,
                                  cap >= 0, cap < R),
        "lookup of (shift, pow)": And(shift >= 0, shift < 32),
        "free_a * (delta + shift) = 0": free_a * (d + shift) == 0,
        "cap_a: shift = 24": ca * (shift - A_CAP) == 0,
        "m_b1: shift = delta": mb1 * (shift - d) == 0,
        "free_b2 * (delta - 23 - shift) = 0": free_b2 * (d - (FOLD - 1) - shift) == 0,
        "cap_b2: shift = 30": cb2 * (shift - (B2_CAP - (FOLD - 1))) == 0,
    }
    h = honest(delta, both)
    same = And(ma == h[0], mb1 == h[1], mb2 == h[2], ca == h[3], cb2 == h[4], *([shift == h[5]] if h[5] is not None else []))
    return cons, same, (ma, mb1, mb2, ca, cb2, shift)


def other_solution(delta, both, without=None):
    cons, same, names = system(delta, both)
    s = Solver()
    s.set("timeout", 20000)
    s.add(*[c for n, c in cons.items() if n != without], Not(same))
    r = s.check()
    if r == sat:
        m = s.model()
        return {str(v): str(m.eval(v, model_completion=True)) for v in names}
    assert r == unsat, f"z3 gave {r} for delta {delta}, both {both}, without {without}"
    return None


deltas = range(1 + 150 - 254 - 254, 254 + 150 - 1 - 1 + 1)
cases = [(d, b) for d in deltas for b in (0, 1)]
print(f"{len(cases)} cases: delta in [{deltas[0]}, {deltas[-1]}], both in (0, 1)")
bad = [(d, b, sol) for d, b in cases if (sol := other_solution(d, b))]
print(f"1. every constraint: {len(bad)} cases with a solution other than the honest one", bad[:3])
assert not bad
names = list(system(0, 1)[0])
print("2. without one constraint:")
for name in names:
    found = [(d, b, sol) for d, b in cases if (sol := other_solution(d, b, name))]
    if found:
        d, b, sol = found[0]
        print(f"   needed   {name}: {len(found)} cases, e.g. delta {d}, both {b}: {sol} (honest {honest(d, b)})")
    else:
        print(f"   implied  {name}")
    sys.stdout.flush()
