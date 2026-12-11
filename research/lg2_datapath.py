"""MUFU.LG2 on the H100 as a closed form: a 64-entry ROM and one quadratic interpolation, checked against the
measured table (poc/lg2.py, mufu_lg2.npy) on every positive normal FP32 input, and against outputs read directly
from the hardware.

    python research/lg2_datapath.py TABLES_DIR/H100 [--raw lg2_ftz.u32] [--workers N]

The datapath (the quadratic interpolator of Oberman and Siu, ARITH-17 2005, as for MUFU.RSQ, EX2 and RCP; the ROM
is recovered from the H100's outputs), for a positive normal x = 2^n * x0, x0 = 1 + m / 2^23 in [1, 2):

  F(m), log2(x0) in units of 2^-36:
      s = m >> 17 (segment, 6 bits), xl = m mod 2^17
      (C0, C1, C2) = ROM[s]                                       26, 16 and 11 bits
      sq = the partial products of xl^2 of weight >= 2^19         (the squarer of MUFU.RSQ and MUFU.EX2)
      F = floor((C0 * 2^12 + C1 * xl - C2 * (sq >> 19) + BIAS) / 4)
  S = n * 2^36 + F                    fixed point, 36 fraction bits, two's complement (0 < F < 2^36)
  mag = S if S >= 0 else ~S = -S - 1  (the bits of a negative S inverted)
  lg2(x) = (-1)^[S < 0] * the top 24 bits of mag (truncated) * 2^(msb(mag) - 23 - 36)
  x = 1.0 -> +0                       (special: F(0) = 7377, so 0.5 gives -(1 - 2^-23) and 2.0 gives 1.0)

The result is never subnormal (|lg2(x)| >= 813 * 2^-36). F's error, F * 2^-36 - log2(x0), lies in [-5.0e-8, 1.62e-7]
(below 2^-22.5); the result's adds the truncation (up to 2^-22.1 for x in [0.5, 2)). The ROM was fitted segment by
segment to the intervals the outputs give for F(m) (as poc/lg2.py derives them); with the fitted C1 and C2, BIAS is
the only value modulo 2^12 that leaves every segment a C0, and a search around each entry (C2 within +-60, every C1
and C0) found no other entry that fits. Special inputs (zero, subnormal, negative, infinite, NaN) are not modelled;
poc/lg2.py has the hardware's rules for them.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SEGMENT_BITS, XL_BITS, SQUARER_CUT, C0_SHIFT, OUT_SHIFT, BIAS = 6, 17, 19, 12, 2, 837
FRAC = 36
ROM = [
    (7, 47272, 1454), (1501082, 46545, 1410), (2979248, 45840, 1370), (4435178, 45156, 1330),
    (5869541, 44492, 1292), (7282962, 43847, 1254), (8676044, 43221, 1220), (10049363, 42612, 1184),
    (11403483, 42020, 1152), (12738917, 41444, 1118), (14056184, 40884, 1088), (15355769, 40339, 1060),
    (16638140, 39809, 1036), (17903743, 39292, 1008), (19153023, 38788, 982), (20386388, 38297, 958),
    (21604233, 37818, 932), (22806955, 37351, 910), (23994917, 36896, 890), (25168476, 36451, 866),
    (26327983, 36018, 850), (27473763, 35594, 828), (28606145, 35180, 808), (29725438, 34776, 792),
    (30831938, 34380, 770), (31925933, 33994, 754), (33007706, 33616, 736), (34077525, 33247, 722),
    (35135650, 32886, 708), (36182341, 32532, 692), (37217834, 32186, 678), (38242366, 31847, 662),
    (39256173, 31516, 652), (40259472, 31191, 638), (41252485, 30872, 622), (42235415, 30561, 614),
    (43208464, 30255, 600), (44171830, 29955, 586), (45125709, 29662, 578), (46070275, 29374, 566),
    (47005716, 29091, 552), (47932209, 28814, 542), (48849920, 28542, 532), (49759008, 28276, 524),
    (50659645, 28014, 514), (51551985, 27757, 506), (52436169, 27505, 498), (53312352, 27257, 488),
    (54180676, 27013, 476), (55041283, 26774, 468), (55894308, 26540, 464), (56739878, 26309, 454),
    (57578134, 26082, 446), (58409191, 25859, 438), (59233179, 25640, 432), (60050209, 25424, 422),
    (60860399, 25213, 418), (61663869, 25004, 408), (62460730, 24799, 402), (63251080, 24598, 398),
    (64035037, 24399, 390), (64812691, 24204, 384), (65584149, 24012, 378), (66349508, 23823, 372),
]


def square(xl):
    """The kept partial products of xl^2 (weight >= 2^19), >> 19.  xl: int64 array."""
    sq = np.zeros_like(xl)
    bits = [(xl >> i) & 1 for i in range(XL_BITS)]
    for i in range(XL_BITS):
        if 2 * i >= SQUARER_CUT:
            sq += bits[i] << (2 * i)
        for j in range(i + 1, XL_BITS):
            if i + j + 1 >= SQUARER_CUT:
                sq += (bits[i] & bits[j]) << (i + j + 1)
    return sq >> SQUARER_CUT


def log_table():
    """F(m) for every mantissa m."""
    m = np.arange(1 << 23, dtype=np.int64)
    rom = np.array(ROM, dtype=np.int64)[m >> XL_BITS]
    xl = m & ((1 << XL_BITS) - 1)
    f = (rom[:, 0] * (1 << C0_SHIFT) + rom[:, 1] * xl - rom[:, 2] * square(xl) + BIAS) >> OUT_SHIFT
    assert f.min() > 0 and f.max() < (1 << FRAC) - 1
    return f


def lg2(bits, F):
    """The model on positive normal FP32 bit patterns (int64 array)."""
    s = (((bits >> 23) - 127) << FRAC) + F[bits & 0x7FFFFF]
    neg = s < 0
    mag = np.where(neg, ~s, s)
    msb = np.zeros_like(mag)
    for k in range(5, -1, -1):                                                 # the leading bit, by bisection
        up = (mag >> (msb + (1 << k))) > 0
        msb += np.where(up, 1 << k, 0)
    sig = np.where(msb >= 23, mag >> np.maximum(msb - 23, 0), mag << np.maximum(23 - msb, 0))
    out = (neg.astype(np.int64) << 31) | ((msb - FRAC + 127) << 23) | (sig - (1 << 23))
    return np.where(bits == 0x3F800000, 0, out)


def _check(args):
    E, tables, raw, F = args
    from poc import lg2 as emu
    bits = (E << 23) | np.arange(1 << 23, dtype=np.int64)
    got = lg2(bits, F)
    table = np.load(os.path.join(tables, emu.TABLE), mmap_mode="r")
    want = emu.lg2_bits(bits.astype(np.uint32), np.asarray(table)).astype(np.int64)  # the emulator on the measured table
    bad = np.flatnonzero(got != want)
    out = [E, bad.size, [(int(bits[i]), int(got[i]), int(want[i])) for i in bad[:3]], 0]
    if raw:
        hw = np.memmap(raw, dtype=np.uint32, mode="r")[E << 23:(E + 1) << 23].astype(np.int64)
        out[3] = int((got != hw).sum())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", help="directory with mufu_lg2.npy")
    ap.add_argument("--raw", help="uint32[2^32]: lg2.approx.ftz.f32 read from the hardware for every input pattern "
                                  "(python -m poc.lg2 dump)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    F, t0 = log_table(), time.time()
    n = bad = bad_raw = 0
    examples = []
    with Pool(a.workers) as p:
        for E, b, ex, br in p.imap_unordered(_check, [(E, a.tables, a.raw, F) for E in range(1, 255)]):
            n, bad, bad_raw, examples = n + (1 << 23), bad + b, bad_raw + br, examples + ex
    print(f"emulator table: {n} positive normal inputs compared, {bad} differ ({time.time() - t0:.0f} s)")
    for x, g, h in examples[:8]:
        print(f"  x {x:#010x}: model {g:#010x}, emulator {h:#010x}")
    if a.raw:
        print(f"hardware: {n} positive normal inputs compared, {bad_raw} differ")


if __name__ == "__main__":
    main()
