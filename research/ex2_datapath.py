"""MUFU.EX2 on the H100 as a closed form: a 64-entry ROM and one quadratic interpolation, checked
against the emulator's measured table (emulator/mufu_emulator.py, mufu_ex2_full.npy) on every FP32
input, and against outputs read directly from the hardware.

    python research/ex2_datapath.py TABLES_DIR/H100 [--workers N] [--pairs ex2_selftest.npz]

The datapath (the quadratic interpolator of Oberman and Siu, ARITH-17 2005; the ROM is recovered from
the H100's outputs):

  x = (-1)^sign * |x|,   t = floor(|x| * 2^23)  (the bits of |x| below 2^-23 are dropped),
  n = t >> 23 (integer part), fr = t mod 2^23 (fraction, 23 bits)

  |x| < 2^-23 (t = 0)        ->  1.0
  x >= 128                   ->  +inf
  x > 0                      ->  2^n * S(fr)
  x < 0, fr = 0              ->  2^-n                      (exact)
  x < 0, fr != 0             ->  2^(-n-1) * S(~fr)          (~fr = 2^23 - 1 - fr, the fraction's bits inverted)
  a result below 2^-126      ->  +0                        (flush to zero)

  S(f), the significand of 2^(f / 2^23) in [1, 2), 2^-23 units:
      s = f >> 17 (segment, 6 bits), xl = f mod 2^17
      (C0, C1, C2) = ROM[s]                                 26, 16 and 10 bits
      sq = the partial products of xl^2 of weight >= 2^19   (no carries from the others; a multiple of 2^19)
      S = floor((C0 * 2^13 + C1 * xl + C2 * (sq >> 19) + BIAS) / 2^15)

The squarer is the one of MUFU.RSQ.  NaN inputs are not modelled (the hardware returns 0x7FFFFFFF, the
emulator other NaN patterns); they are not compared.
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

SEGMENT_BITS, XL_BITS, SQUARER_CUT, BIAS = 6, 17, 19, 6114
ROM = [
    (33554435, 22713, 494), (33919818, 22960, 501), (34289182, 23210, 506), (34662565, 23463, 511),
    (35040018, 23718, 518), (35421577, 23977, 521), (35807292, 24238, 527), (36197209, 24502, 532),
    (36591372, 24768, 541), (36989825, 25038, 546), (37392616, 25311, 551), (37799797, 25586, 559),
    (38211409, 25865, 564), (38627504, 26147, 568), (39048131, 26431, 577), (39473337, 26719, 583),
    (39903173, 27010, 589), (40337690, 27304, 596), (40776937, 27602, 600), (41220970, 27902, 609),
    (41669836, 28206, 615), (42123592, 28513, 622), (42582286, 28824, 627), (43045977, 29138, 633),
    (43514717, 29455, 641), (43988561, 29776, 647), (44467565, 30100, 655), (44951786, 30428, 661),
    (45441278, 30759, 670), (45936101, 31094, 677), (46436314, 31432, 686), (46941971, 31775, 691),
    (47453135, 32121, 699), (47969867, 32471, 705), (48492225, 32824, 715), (49020269, 33182, 721),
    (49554065, 33543, 730), (50093674, 33908, 739), (50639159, 34277, 748), (51190582, 34651, 753),
    (51748011, 35028, 763), (52311510, 35409, 773), (52881146, 35795, 779), (53456983, 36185, 787),
    (54039091, 36579, 796), (54627538, 36977, 806), (55222393, 37380, 813), (55823725, 37787, 822),
    (56431607, 38198, 833), (57046106, 38614, 842), (57667297, 39035, 849), (58295254, 39460, 858),
    (58930048, 39889, 870), (59571754, 40324, 877), (60220447, 40763, 887), (60876205, 41207, 896),
    (61539104, 41655, 909), (62209220, 42109, 917), (62886634, 42568, 925), (63571424, 43031, 938),
    (64263672, 43500, 946), (64963458, 43973, 959), (65670863, 44452, 969), (66385972, 44936, 980),
]
MASK = (1 << 23) - 1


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


def significand_table():
    """S(f) - 2^23 for every 23-bit fraction f."""
    f = np.arange(1 << 23, dtype=np.int64)
    rom = np.array(ROM, dtype=np.int64)[f >> XL_BITS]
    xl = f & ((1 << XL_BITS) - 1)
    s = (rom[:, 0] * (1 << 13) + rom[:, 1] * xl + rom[:, 2] * square(xl) + BIAS) >> 15
    assert s.min() == 1 << 23 and s.max() < 1 << 24
    return s - (1 << 23)


def ex2(bits, S):
    """The model on FP32 bit patterns (int64 array); NaN inputs give -1."""
    sign, E, m = bits >> 31, (bits >> 23) & 0xFF, bits & MASK
    sh = np.clip(E - 127, -24, 7)
    sig = m | (1 << 23)
    t = np.where(sh >= 0, sig << np.maximum(sh, 0), sig >> np.maximum(-sh, 0))
    n, fr = t >> 23, t & MASK
    pos = ((127 + n) << 23) | S[fr]
    whole = fr == 0
    be = np.where(whole, 127 - n, 126 - n)
    neg = np.where(be < 1, 0, (be << 23) | np.where(whole, 0, S[MASK - fr]))
    out = np.where(sign == 0, pos, neg)
    out = np.where(E <= 103, 0x3F800000, out)                                  # |x| < 2^-23
    out = np.where(E >= 134, np.where(sign == 0, 0x7F800000, 0), out)          # |x| >= 128, and +-inf
    return np.where((E == 255) & (m != 0), -1, out)


def _check(args):
    i, table_path, S = args
    table = np.load(table_path, mmap_mode="r")
    lo, hi = i << 26, (i + 1) << 26
    x = np.arange(lo, hi, dtype=np.uint32).view(np.float32)
    with np.errstate(all="ignore"):                                            # the emulator's MUFUEmulator.ex2
        exact = np.exp2(x.astype(np.float64)).astype(np.float32)
    hw = exact.view(np.int32) + table[lo:hi].astype(np.int32)
    hw = np.where(((hw & 0x7F800000) == 0) & ((hw & 0x7FFFFFFF) != 0), 0, hw).view(np.uint32).astype(np.int64)
    got = ex2(np.arange(lo, hi, dtype=np.int64), S)
    compared = got >= 0
    bad = np.flatnonzero(compared & (got != hw))
    return int(compared.sum()), bad.size, [(lo + int(b), int(got[b]), int(hw[b])) for b in bad[:3]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", help="directory with mufu_ex2_full.npy")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pairs", help="npz with in_bits, out_bits read directly from the hardware")
    a = ap.parse_args()
    S = significand_table()
    t0 = time.time()
    path = os.path.join(a.tables, "mufu_ex2_full.npy")
    n = bad = 0
    examples = []
    with Pool(a.workers) as p:
        for c, b, ex in p.imap_unordered(_check, [(i, path, S) for i in range(64)]):
            n, bad, examples = n + c, bad + b, examples + ex
    print(f"emulator table: {n} non-NaN inputs compared, {bad} differ ({time.time() - t0:.0f} s)")
    for x, g, h in examples[:8]:
        print(f"  x {x:#010x}: model {g:#010x}, emulator {h:#010x}")
    if a.pairs:
        z = np.load(a.pairs)
        i, o = z["in_bits"].astype(np.int64), z["out_bits"].astype(np.int64)
        got = ex2(i, S)
        nan = got < 0
        print(f"hardware pairs: {int((~nan).sum())} non-NaN inputs compared, {int((got != o)[~nan].sum())} differ; "
              f"{int(nan.sum())} NaN inputs, of which {int((o[nan] == 0x7FFFFFFF).sum())} give 0x7FFFFFFF on the hardware")


if __name__ == "__main__":
    main()
