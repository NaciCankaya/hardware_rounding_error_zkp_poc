"""MUFU.RCP as an integer datapath: its ROM recovered from the H100's outputs, and the model checked
against the emulator's `MUFUEmulator.rcp` on every FP32 pattern. The model is the one
`src/mufu.rs` has for MUFU.RSQ (Oberman and Siu's quadratic interpolator), with RCP's own segments,
coefficient weights and rounding constant; this script is its reference.

    POC_TABLES=build/vectors/zk_poc_vectors_Qwen3-4B_H100/tables \\
        build/venv/bin/python zk/tests/gen_mufu_rcp_rom.py [--rust]     # from the repository root

`--rust` prints the ROM as a Rust array. Needs numpy; 1 GB of memory, a few minutes.

The model, for a positive normal v = x0 · 2^k, x0 in [1, 2) (the sign passes through):
  * the segment s = the top 7 mantissa bits selects (C0, C1, C2) from a ROM of 128 entries;
    xl = the low 16 mantissa bits;
  * sq = the partial products of xl^2 of weight >= 2^17 (no carries from the others);
  * Y = (C0·2^14 + 4047 − C1·2xl + C2·(sq >> 16)) >> 16, the significand of 1/x0 in (1/2, 1]
    in 2^-24 units: C0 <= 2^26 (2^26 for s = 0 only), C1 < 2^16, C2 < 2^10;
  * the pattern of the result is (252 − biased)·2^23 + Y. For x0 = 1, Y = 2^24 carries into the
    exponent, so x0 = 1 needs no special case (unlike MUFU.RSQ's).
C1 and C2 have one bit more weight than RSQ's. RSQ's 17-bit squarer gives the same terms on
xl17 = 2xl (its low bit 0): C1·xl17 and C2·(sq17 >> 18). The rounding constant 4047 is forced
modulo 2^14 up to one: 4046 gives the same results (RSQ's −1 is forced).

The emulator's MUFU.RCP is the correctly rounded 1/v (float64, then float32) plus the correction
of v's mantissa (`mufu_rcp.npy`), and ±inf for ±0 and ±0 for ±inf. For a normal v whose result is
normal (biased exponent 1..252, or 253 with a zero mantissa) the correction depends on the mantissa
only, so Y is recovered from the emulator on [1, 2), and the model holds on every exponent. Outside
that, the model does not apply and the attention's v (a sum of probabilities, at least about 1)
never is: a subnormal v (the emulator adds the correction to inf or to a huge result), a result
below 2^-126 (it adds it to a subnormal; MUFU.RCP flushes to zero), and NaN.

Checked here: the ROM is the only one in a window around the least-squares fit of each segment
(and fits all its xl), Y is the emulator's on all 2^23 mantissas, and the patterns are the
emulator's on all 2^32 patterns but those outside the model (counted).
"""
import hashlib
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "emulator"))

from poc import config  # noqa: E402
from mufu_emulator import MUFUEmulator  # noqa: E402

SEGMENT_BITS, XL_BITS, SQUARER_CUT, SQUARER_SHIFT = 7, 16, 17, 16
ROUNDING = 4047
MANTISSAS = 1 << 23
INF32 = 0x7F800000
np.seterr(all="ignore")


# ---------------------------------------------------------------- the datapath (integers only)

def square(xl, bits, cut, shift):
    """The truncated squarer: the partial products of xl^2 of weight >= 2^cut, >> shift."""
    xl = np.asarray(xl, np.int64)
    sq = np.zeros_like(xl)
    for i in range(bits):
        bi = (xl >> i) & 1
        if 2 * i >= cut:
            sq += bi << (2 * i)
        for j in range(max(i + 1, cut - (i + 1)), bits):
            sq += (bi & (xl >> j) & 1) << (i + j + 1)
    return sq >> shift


def significand(rom, m):
    """Y, the significand of 1/x0 in 2^-24 units, for mantissas m (x0 = 1 + m·2^-23)."""
    m = np.asarray(m, np.int64)
    c0, c1, c2 = (rom[m >> XL_BITS, i] for i in range(3))
    xl = m & ((1 << XL_BITS) - 1)
    return (c0 * (1 << 14) + ROUNDING - c1 * 2 * xl + c2 * square(xl, XL_BITS, SQUARER_CUT, SQUARER_SHIFT)) >> 16


def rcp(v, y):
    """MUFU.RCP of the patterns v (and whether each is inside the model); y = `significand` of
    every mantissa (it depends on nothing else)."""
    v = np.asarray(v, np.int64)
    sign, biased, mant = v >> 31, (v >> 23) & 0xFF, v & (MANTISSAS - 1)
    zero, inf = (biased == 0) & (mant == 0), (biased == 255) & (mant == 0)
    normal = ((biased >= 1) & (biased <= 252)) | ((biased == 253) & (mant == 0))
    out = np.where(zero, INF32, np.where(inf, 0, (252 - biased) * MANTISSAS + y[mant]))
    return (sign << 31) | out, normal | zero | inf


# ---------------------------------------------------------------- recovering the ROM

def recover(y, seg_bits, xl_bits, q, rounding, slope=8, curve=3):
    """The ROM (C0, |C1|, C2) per segment, from the significands y of every fraction: the integers
    with y = (C0·2^14 + rounding ± C1·2xl + C2·q) >> 16 on all of the segment's xl, where q is the
    squarer's output for each xl. Searches C1 and C2 around the least-squares fit; fails unless
    exactly one pair fits each segment."""
    xl = np.arange(1 << xl_bits, dtype=np.int64)
    rom = []
    for s in range(1 << seg_bits):
        t = y[s << xl_bits:(s + 1) << xl_bits].astype(np.int64) << 16
        fit = np.linalg.lstsq(np.stack([np.ones(xl.size), xl, q], 1).astype(np.float64), t + (1 << 15), rcond=None)[0]
        b, c = round(fit[1]), round(fit[2])
        b1 = np.arange(b - slope, b + slope + 1, dtype=np.int64)
        fits = []
        for c2 in range(c - curve, c + curve + 1):
            r = t[None, :] - b1[:, None] * xl[None, :] - c2 * q[None, :]
            lo, hi = r.max(1), r.min(1) + (1 << 16) - 1          # the A = C0·2^14 + rounding that fit
            fits += [(int(b1[i]), c2, int(lo[i]), int(hi[i])) for i in np.nonzero(lo <= hi)[0]]
        assert len(fits) == 1, f"segment {s}: {len(fits)} (C1, C2) fit: {fits[:4]}"
        c1, c2, lo, hi = fits[0]
        c0 = -(-(lo - rounding) >> 14)
        assert c0 * (1 << 14) + rounding <= hi and c1 % 2 == 0, f"segment {s}: A in [{lo}, {hi}], C1 {c1}"
        rom.append((c0, abs(c1) // 2, c2))
    return np.array(rom, np.int64)


def rust(rom):
    """The ROM as a Rust array, four entries per line."""
    entries = [f"({c0}, {c1}, {c2})," for c0, c1, c2 in rom.tolist()]
    return "\n".join("    " + " ".join(entries[i:i + 4]) for i in range(0, len(entries), 4))


# ---------------------------------------------------------------- the emulator

def checksum(name):
    for line in open(os.path.join(ROOT, "data", "h100_tables.sha256")):
        if not line.startswith("#") and line.split()[1:2] == [name]:
            return line.split()[0]
    raise KeyError(name)


def emulator():
    """MUFUEmulator with the MUFU.RCP table only, checked against data/h100_tables.sha256."""
    path = os.path.join(config.TABLES, "H100", "mufu_rcp.npy")
    m = MUFUEmulator.__new__(MUFUEmulator)
    m.gpu_name, m.corr_rcp = "H100", np.load(path)
    assert hashlib.sha256(m.corr_rcp.tobytes()).hexdigest() == checksum("mufu_rcp.npy"), f"{path} is not the H100's table"
    return m


def emulator_rcp(E, v):
    return E.rcp(np.asarray(v, np.uint32).view(np.float32)).view(np.uint32).astype(np.int64)


def main():
    E = emulator()
    t0 = time.time()
    # Y on [1, 2) from the emulator: 1/x0 in (1/2, 1], biased 126, or 1.0 for x0 = 1
    m = np.arange(MANTISSAS, dtype=np.int64)
    r = emulator_rcp(E, (127 << 23) | m)
    want = r - 125 * MANTISSAS
    assert (want >= 1 << 23).all() and (want <= 1 << 24).all()
    xl = np.arange(1 << XL_BITS, dtype=np.int64)
    rom = recover(want, SEGMENT_BITS, XL_BITS, square(xl, XL_BITS, SQUARER_CUT, SQUARER_SHIFT), ROUNDING)
    print(f"ROM: {len(rom)} segments, C0 {rom[:, 0].min()}..{rom[:, 0].max()}, |C1| {rom[:, 1].min()}..{rom[:, 1].max()}, "
          f"C2 {rom[:, 2].min()}..{rom[:, 2].max()} ({time.time() - t0:.0f} s)")
    y = significand(rom, m)
    assert (y == want).all(), f"{int((y != want).sum())} mantissas differ"
    print(f"Y: all {MANTISSAS} mantissas agree ({time.time() - t0:.0f} s)")

    # every pattern, one (sign, biased exponent) at a time; outside the model by biased exponent
    agree, outside = 0, {"subnormal v": 0, "a result below 2^-126": 0, "NaN": 0}
    for top in range(512):
        v = (top << 23) | m
        got, inside = rcp(v, y)
        want = emulator_rcp(E, v)
        assert (got[inside] == want[inside]).all(), f"sign and exponent {top:#x}: {int((got != want)[inside].sum())} differ"
        agree += int(inside.sum())
        biased = top & 0xFF
        outside["subnormal v" if biased == 0 else "NaN" if biased == 255 else "a result below 2^-126"] += int((~inside).sum())
    assert agree + sum(outside.values()) == 2**32
    print(f"all 2^32 patterns: {agree} agree, outside the model {outside} ({time.time() - t0:.0f} s)")
    if "--rust" in sys.argv:
        print(rust(rom))


if __name__ == "__main__":
    main()
