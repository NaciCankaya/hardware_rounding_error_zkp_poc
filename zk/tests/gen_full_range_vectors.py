"""Edge-case GEMM vectors for the full-range block FMA (tests/full_range.rs): dot products of
BF16 vectors over the whole BF16 range, with the FP32 accumulator after every block FMA and the
BF16 result, as the emulator computes them.

    build/venv/bin/python zk/tests/gen_full_range_vectors.py [OUT]     # from the repository root

Writes OUT (default zk/tests/full_range_vectors.json). The reference is the emulator's
TensorCoreEmulator for the H100 (bf16 -> fp32; ../../emulator, unmodified), called as
poc/emu.py's Emulator.dot calls it; the epilogue is poc/bf16.py's f32_to_bf16. The emulator
compiles its C into /tmp on construction. Needs numpy.

Vectors come in groups: one vector `a` and several `b`, as a GEMM row of A against columns of B
(one proof statement in the Rust test). K = 64, four block FMAs per dot product. A small model
of hw_block_fma_pre below picks and labels the cases; every state written is the emulator's, and
the model must agree with it on every one.

Also written: `parts`, the emulator's extract_parts of every BF16 pattern with biased exponent
0, 1, 254 or 255 (sign, exponent, significand), where its decoding differs from a normal one.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "emulator"))

from tc_emulator import TensorCoreEmulator  # noqa: E402
from tc_profiles import get_profile  # noqa: E402

from poc.bf16 import f32_to_bf16  # noqa: E402

K = 64
NFMA = 16
SEED = 20261112

# ---------------------------------------------------------------- BF16 patterns

POS_INF, NEG_INF = 0x7F80, 0xFF80
ONE = 0x3F80


def bf(sign, biased, mant=0):
    return (sign << 15) | (biased << 7) | mant


def pow2(e, sign=0):
    """2^e as a normal BF16 value."""
    assert -126 <= e <= 127
    return bf(sign, e + 127)


# ---------------------------------------------------------------- a model of hw_block_fma_pre

def extract_parts(bits):
    sign, biased, mant = bits >> 15, (bits >> 7) & 0xFF, bits & 0x7F
    if biased == 0:
        return sign, -126, mant
    if biased == 255:
        return sign, 128, mant
    return sign, biased - 127, 0x80 | mant


def fp32_parts(bits):
    sign, biased, frac = bits >> 31, (bits >> 23) & 0xFF, bits & 0x7FFFFF
    if biased == 0:
        return (sign, -150, 0) if frac == 0 else (sign, -126, frac)
    if biased == 255:
        return sign, 128, frac
    return sign, biased - 127, frac | 0x800000


def block_fma(acc, a, b):
    """hw_block_fma_pre for H100 BF16 (NEAB 2, SHIFT_CONST 11, window 27, truncation).
    Returns the FP32 result and a label of the path taken."""
    prods = []
    for x, y in zip(a, b):
        sa, ea, ma = extract_parts(x)
        sb, eb, mb = extract_parts(y)
        prods.append((sa ^ sb, ea + eb, ma * mb))
    s, e, sig = fp32_parts(acc)
    max_exp, floor = -200, True
    if sig and e > max_exp:
        max_exp, floor = e, False
    for _, pe, ps in prods:
        if ps and pe > max_exp:
            max_exp, floor = pe, False
    total = 0
    if sig:
        d = max_exp - e
        v = (sig << (2 - d)) if d <= 2 else (0 if d >= 26 else sig >> (d - 2))
        total += -v if s else v
    dmax = 0
    for ps_, pe, pm in prods:
        if pm:
            d = max_exp - pe
            dmax = max(dmax, d)
            v = (pm << (11 - d)) if d <= 11 else pm >> (d - 11)
            v &= (1 << 27) - 1
            total += -v if ps_ else v
    if sig:
        dmax = max(dmax, max_exp - e)
    if total == 0:
        return 0, "zero" + ("/floor" if floor else ""), dmax
    sign, mag = int(total < 0), abs(total)
    msb = mag.bit_length() - 1
    rsig = (mag >> (msb - 23)) if msb > 23 else (mag << (23 - msb))
    biased = max_exp + msb - 25 + 127
    if biased <= 0:
        return 0, "uf" + "+-"[sign] + ("/floor" if floor else ""), dmax
    if biased >= 255:
        return (sign << 31) | 0x7F800000, "of" + "+-"[sign], dmax
    return (sign << 31) | (biased << 23) | (rsig & 0x7FFFFF), "normal", dmax


def model(a, b):
    acc, states, labels, dmax = 0, [], [], 0
    for t in range(K // NFMA):
        k = slice(NFMA * t, NFMA * (t + 1))
        acc, label, d = block_fma(acc, a[k], b[k])
        states.append(acc)
        labels.append(label)
        dmax = max(dmax, d)
    return states, labels, dmax


# ---------------------------------------------------------------- the emulator

def widen(bits):
    return (np.asarray(bits, np.uint16).astype(np.uint32) << 16).view(np.float32)


class Reference:
    def __init__(self):
        self.tc = TensorCoreEmulator(get_profile("H100", "bf16", "fp32"))
        p = self.tc.profile
        assert (p.nfma, p.neab, p.window_bits, p.round_mode, p.products_per_mma) == (16, 2, 27, "trunc", 16), p.describe()

    def states(self, a, bs):
        """The accumulator after each block FMA of a against every b, as Emulator.dot computes
        it: the K-walk of each prefix of 16t values."""
        A, B = widen(a), np.stack([widen(b) for b in bs], axis=1)
        out = []
        for t in range(1, K // NFMA + 1):
            k = NFMA * t
            c = self.tc.matmul(np.ascontiguousarray(A[None, :k]), np.ascontiguousarray(B[:k]))[0]
            out.append(c.view(np.uint32).astype(int).tolist())
        return [list(s) for s in zip(*out)]

    def parts(self, patterns):
        """extract_parts of the emulator's C, as its matmul calls it."""
        signs, exps, sigs = self.tc._extract(widen(patterns))
        return list(zip(signs.astype(int).tolist(), exps.astype(int).tolist(), sigs.astype(int).tolist()))


# ---------------------------------------------------------------- the groups

rng = np.random.default_rng(SEED)


def blocks(*parts):
    """A K-vector from four 16-value blocks (a scalar fills its block)."""
    out = []
    for p in parts:
        out.extend([p] * NFMA if isinstance(p, int) else list(p))
    assert len(out) == K, len(out)
    return out


def rand_patterns(n, biased_lo=0, biased_hi=255):
    biased = rng.integers(biased_lo, biased_hi + 1, n)
    mant = rng.integers(0, 128, n)
    sign = rng.integers(0, 2, n)
    return [int(bf(s, e, m)) for s, e, m in zip(sign, biased, mant)]


def neg(v):
    return [x ^ 0x8000 for x in v] if isinstance(v, list) else v ^ 0x8000


def group_one():
    """a = 1.0: every product is b's value, so b places the products exactly."""
    a = [ONE] * K
    z = [0] * NFMA
    small = [pow2(0), pow2(-1), pow2(-2), pow2(-3)] * 4
    max_n = bf(0, 254, 0x7F)
    fp32_max = [pow2(127), pow2(127), pow2(102, 1), pow2(102, 1), pow2(102, 1), pow2(102, 1)] + [0] * 10
    sub = [bf(0, 0, m) for m in range(1, 16)] + [0]     # 120 * 2^-133 < 2^-126
    cases = {
        "max normals overflow to +inf, then further blocks": blocks([max_n] * 16, small, small, z),
        "-inf mid-walk, then a zero block (+0), then normal": blocks(small, neg([max_n] * 16), z, small),
        "overflow in the last block": blocks(small, small, small, [max_n] * 16),
        "overflow in the last block, negative": blocks(small, small, small, neg([max_n] * 16)),
        "2^128 exactly: biased 255, +inf": blocks(z, z, z, [pow2(127), pow2(127)] + [0] * 14),
        "2^127: biased 254, normal": blocks(z, z, z, [pow2(127)] + [0] * 15),
        "FP32 max 0x7F7FFFFF, rounds to BF16 +inf": blocks(z, z, z, fp32_max),
        "FP32 -max 0xFF7FFFFF, rounds to BF16 -inf": blocks(z, z, z, neg(fp32_max)),
        "15 max BF16 normals: +inf": blocks(z, z, z, [max_n] * 15 + [0]),
        "min normal 2^-126: biased 1": blocks(z, z, z, [pow2(-126)] + [0] * 15),
        "min normal, negative": blocks(z, z, z, [pow2(-126, 1)] + [0] * 15),
        "2^-126 - 2^-127: biased 0, +0": blocks(z, z, z, [pow2(-126), bf(1, 0, 64)] + [0] * 14),
        "2^-127 - 2^-126: biased 0, +0 from a negative sum": blocks(z, z, z, [pow2(-126, 1), bf(0, 0, 64)] + [0] * 14),
        "subnormals underflow to +0": blocks(z, z, z, sub),
        "negative subnormals underflow to +0": blocks(z, z, z, neg(sub)),
        "subnormal sum reaches a normal": blocks(z, z, z, [bf(0, 0, 0x7F)] * 16),
        "accumulator cancels to underflow, negative sum": blocks([pow2(-126)] + [0] * 15, [bf(1, 1, 1)] + [0] * 15, z, z),
        "accumulator cancels to underflow, positive sum": blocks([bf(0, 1, 1)] + [0] * 15, [pow2(-126, 1)] + [0] * 15, z, z),
        "exact cancellation in a block": blocks([pow2(e % 7, s) for e in range(8) for s in (0, 1)], small, z, z),
        "exact cancellation with the accumulator": blocks(z, z, [ONE] + [0] * 15, [pow2(0, 1)] + [0] * 15),
        "exact cancellation in the last block": blocks(z, z, small, neg(small)),
        "-0 everywhere: +0": blocks(*([0x8000] * 4)),
        "+-inf count as zero": blocks([POS_INF, NEG_INF] * 8, [POS_INF] + small[1:], small, [NEG_INF] * 16),
        "NaN times 1: exponent 128": blocks([0x7FC0] + [0] * 15, [0x7F81] + [0] * 15, [0xFFFF] + small[1:], [0x7FC0, 0x7FC0] + [0] * 14),
        "NaN dominates a block of normals, then cancels": blocks([0x7F81] + small[1:], small, [0xFF81] + small[1:], small),
    }
    return "a = 1.0", a, cases


def group_tiny():
    """a around 2^-110: products of small b fall below the floor 2^-200."""
    a = rand_patterns(K, 15, 19)
    z = [0] * NFMA

    def at(lo, hi):
        return rand_patterns(NFMA, lo, hi)
    cases = {
        "every product below 2^-200: the floor, +0": blocks(at(20, 30), at(20, 30), at(20, 30), at(20, 30)),
        "products around 2^-200": blocks(at(30, 45), at(30, 45), at(30, 45), at(30, 45)),
        "products just above 2^-200, underflow": blocks(at(36, 40), z, z, at(36, 40)),
        "subnormal b: products near 2^-236": blocks(at(0, 0), at(0, 0), at(0, 0), at(0, 0)),
        "normal products, then tiny ones": blocks(at(200, 230), at(20, 40), at(0, 0), at(20, 30)),
        "underflow, then normal": blocks(at(60, 80), at(60, 80), at(200, 240), at(60, 80)),
        "products near 2^-126": blocks(at(100, 115), at(100, 115), at(100, 115), at(100, 115)),
        "mixed full range": blocks(at(0, 255), at(0, 255), at(0, 255), at(0, 255)),
    }
    return "a around 2^-110", a, cases


def group_subnormal():
    """a subnormal (and some +-0)."""
    a = rand_patterns(K, 0, 0)
    for i in rng.choice(K, 6, replace=False):
        a[i] = int(rng.integers(0, 2)) << 15
    z = [0] * NFMA

    def at(lo, hi):
        return rand_patterns(NFMA, lo, hi)
    cases = {
        "subnormal times large: normal results": blocks(at(240, 254), at(240, 254), at(240, 254), at(240, 254)),
        "subnormal times 2^127: the largest products": blocks([pow2(127)] * 16, [pow2(127, 1)] * 16, z, [pow2(127)] * 16),
        "subnormal times subnormal: 2^-252, the floor": blocks(at(0, 0), at(0, 0), at(0, 0), at(0, 0)),
        "subnormal times 1": blocks([ONE] * 16, [ONE] * 16, [ONE] * 16, [ONE] * 16),
        "around biased 1": blocks(at(120, 135), at(120, 135), at(120, 135), at(120, 135)),
        "subnormal times NaN and inf": blocks([0x7F81, 0x7FFF, POS_INF, NEG_INF] * 4, at(0, 255), [0xFFC0] * 16, at(250, 255)),
        "random full range": blocks(at(0, 255), at(0, 255), at(0, 255), at(0, 255)),
    }
    return "a subnormal", a, cases


def group_specials():
    """a holds every kind of special pattern."""
    specials = [0x0000, 0x8000, POS_INF, NEG_INF, 0x7F81, 0x7FC0, 0xFFFF, 0xFF81,
                0x0001, 0x807F, 0x0080, 0x8080, 0x7F7F, 0xFF7F, ONE, 0xBF80]
    a = specials * 4
    z = [0] * NFMA
    cases = {
        "a squared": blocks(*(specials,) * 4),
        "times 1": blocks(*([ONE] * 4)),
        "times NaN: 128 + 128 = 256, and 128 - 126": blocks([0x7FC0] * 16, [0xFF81] * 16, [0x0001] * 16, z),
        "the largest distance: 256 against -252": blocks([0, 0, 0, 0, 0x7FC0, 0, 0, 0, 0x0001, 0x0001, 0, 0, 0, 0, 0, 0], z, z, z),
        "times +inf: only zeros": blocks(*([POS_INF] * 4)),
        "times subnormals": blocks(*([rand_patterns(NFMA, 0, 0)] * 4)),
        "times min and max normals": blocks([0x0080] * 16, [0x7F7F] * 16, [0x8080] * 16, [0xFF7F] * 16),
    }
    for i in range(9):
        cases[f"random full range {i}"] = blocks(*(rand_patterns(NFMA) for _ in range(4)))
    return "a of special patterns", a, cases


def group_random(i, a_range=(0, 255), b_range=(0, 255), n=32):
    a = rand_patterns(K, *a_range)
    cases = {f"random {j}": rand_patterns(K, *b_range) for j in range(n)}
    return f"random {i}: a biased in {list(a_range)}, b in {list(b_range)}", a, cases


def groups():
    out = [group_one(), group_tiny(), group_subnormal(), group_specials()]
    out += [group_random(i) for i in range(8)]
    out += [group_random(8 + i, (97, 157), (0, 255)) for i in range(2)]
    out += [group_random(10 + i, (120, 134), (110, 144)) for i in range(2)]
    return out


# ---------------------------------------------------------------- output

def main(out_path):
    ref = Reference()

    # extract_parts: the model's is the emulator's on every pattern
    every = list(range(1 << 16))
    c_parts = ref.parts(every)
    assert c_parts == [extract_parts(p) for p in every], "extract_parts differs from the emulator's"
    parts = [[p, *c_parts[p]] for p in every if (p >> 7) & 0xFF in (0, 1, 254, 255)]

    out_groups, labels_seen, n_cases, dmax_all = [], {}, 0, 0
    for name, a, cases in groups():
        bs = list(cases.values())
        states = ref.states(a, bs)
        group = {"name": name, "a": a, "cases": []}
        for (case, b), st in zip(cases.items(), states):
            m_states, labels, dmax = model(a, b)
            assert m_states == st, f"{name} / {case}: model {[hex(x) for x in m_states]} != emulator {[hex(x) for x in st]}"
            for lab in labels:
                labels_seen[lab] = labels_seen.get(lab, 0) + 1
            dmax_all = max(dmax_all, dmax)
            bf16 = int(f32_to_bf16(np.array([st[-1]], np.uint32).view(np.float32))[0])
            group["cases"].append({"name": case, "b": b, "states": st, "bf16": bf16, "blocks": labels})
            n_cases += 1
        out_groups.append(group)

    doc = {
        "generator": "zk/tests/gen_full_range_vectors.py",
        "reference": "emulator/tc_emulator.py TensorCoreEmulator(H100, bf16, fp32).matmul, as poc/emu.py Emulator.dot; "
                     "poc/bf16.py f32_to_bf16",
        "k": K,
        "groups": out_groups,
        "parts": parts,
    }
    with open(out_path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    print(f"{out_path}: {len(out_groups)} groups, {n_cases} cases, {len(parts)} decoded patterns; "
          f"largest distance {dmax_all}; block paths {dict(sorted(labels_seen.items()))}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "zk", "tests", "full_range_vectors.json"))
