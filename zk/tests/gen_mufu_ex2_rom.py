"""MUFU.EX2 as an integer datapath: its ROM recovered from the H100's outputs, and the model checked
against the emulator's `MUFUEmulator.ex2` on every FP32 pattern. The interpolator is MUFU.RSQ's
(`src/mufu.rs`, Oberman and Siu) with EX2's own segments, coefficient weights and rounding constant,
after a range reduction to fixed point; this script is its reference.

    POC_TABLES=build/vectors/zk_poc_vectors_Qwen3-4B_H100/tables \\
        build/venv/bin/python zk/tests/gen_mufu_ex2_rom.py [--rust]     # from the repository root

`--rust` prints the ROM as a Rust array. Needs numpy and the 4.3 GB `mufu_ex2_full.npy`, which is
memory-mapped (1 GB of memory); 6 minutes.

The model, for a pattern x that is not NaN:
  * range reduction: U = trunc(|x|·2^23), |x| in fixed point with 23 fraction bits, truncated
    toward zero (0 for |x| < 2^-23, subnormals included); n = U >> 23 and g = U mod 2^23;
  * 2^x = 2^p · 2^(f·2^-23): for x >= 0, p = n and f = g; for x < 0, the complement of U,
    ~U = −U − 1: p = −n − 1 and f = 2^23 − 1 − g, except for g = 0 (an integer |x|, or
    |x| < 2^-23), which is exact: p = −n and f = 0;
  * the interpolator: the segment s = the top 6 bits of f selects (C0, C1, C2) from a ROM of 64
    entries; xl = the low 17 bits of f; sq = the partial products of xl^2 of weight >= 2^19 (RSQ's
    squarer); Y = (C0·2^14 + 12229 + C1·2xl + C2·(sq >> 18)) >> 16, the significand of
    2^(f·2^-23) in [1, 2) in 2^-23 units: C0 < 2^26, C1 < 2^16, C2 < 2^10;
  * the result: with the biased exponent e = 127 + p, the pattern (e − 1)·2^23 + Y; +inf for
    e >= 255 (x >= 128), +0 for e <= 0 (x < −126: FTZ).
C1 has one bit more weight than RSQ's and C2 one bit less (sq >> 18, not >> 17). The rounding
constant 12229 is forced modulo 2^14 up to one: 12228 gives the same results.

The emulator's MUFU.EX2 is the correctly rounded 2^x (float64, then float32) plus the correction of
x's pattern (`mufu_ex2_full.npy`, one per pattern), and +0 for a subnormal result. The model is it
on every pattern but NaN, where the emulator adds a correction clipped to ±127 to the quieted NaN
(the H100 returns its canonical NaN). The attention's arguments (x <= 0, or tiny and positive) are
all inside.

Checked here: the ROM is the only one in a window around the least-squares fit of each segment
(and fits all its xl); Y is the emulator's on [1, 2), every f; and the patterns are the emulator's on
all 2^32 patterns but NaN (counted), with Y computed once per f (it depends on nothing else).
"""
import hashlib
import mmap
import os
import sys
import time

import numpy as np

from gen_mufu_rcp_rom import checksum, recover, rust, square  # (puts the repository and ../emulator on the path)
from poc import config
from mufu_emulator import MUFUEmulator

SEGMENT_BITS, XL_BITS, SQUARER_CUT, SQUARER_SHIFT = 6, 17, 19, 18
ROUNDING = 12229
FRACTIONS = 1 << 23
INF32 = 0x7F800000
CHUNK = 1 << 22


# ---------------------------------------------------------------- the datapath (integers only)

def significand(rom, f):
    """Y, the significand of 2^(f·2^-23) in 2^-23 units, for fractions f."""
    f = np.asarray(f, np.int64)
    c0, c1, c2 = (rom[f >> XL_BITS, i] for i in range(3))
    xl = f & ((1 << XL_BITS) - 1)
    return (c0 * (1 << 14) + ROUNDING + c1 * 2 * xl + c2 * square(xl, XL_BITS, SQUARER_CUT, SQUARER_SHIFT)) >> 16


def reduce(x):
    """(n, f) with MUFU.EX2(x) = 2^n · 2^(f·2^-23) before FTZ and overflow, for patterns x."""
    x = np.asarray(x, np.int64)
    sign, biased, mant = x >> 31, (x >> 23) & 0xFF, x & (FRACTIONS - 1)
    sig = mant | np.where(biased > 0, FRACTIONS, 0)                 # |x| = sig · 2^(biased − 150)
    # U = trunc(|x|·2^23) = sig · 2^(biased − 127); from |x| = 2^8 on, U >= 2^31 is all that matters
    up, down = np.clip(biased - 127, 0, 8), np.clip(127 - biased, 0, 24)
    u = np.where(biased >= 127, sig << up, sig >> down)
    n, g = u >> 23, u & (FRACTIONS - 1)
    z = g == 0
    n = np.where(sign == 0, n, -n - 1 + z)
    f = np.where((sign == 0) | z, g, FRACTIONS - 1 - g)
    return n, f


def ex2(x, y):
    """MUFU.EX2 of the patterns x (and whether each is inside the model, not NaN); y = `significand`
    of every fraction."""
    x = np.asarray(x, np.int64)
    n, f = reduce(x)
    e = 127 + n
    out = np.where(e >= 255, INF32, np.where(e <= 0, 0, (e - 1) * FRACTIONS + y[f]))
    return out, ((x >> 23) & 0xFF != 0xFF) | (x & (FRACTIONS - 1) == 0)


# ---------------------------------------------------------------- the emulator

def emulator():
    """MUFUEmulator with the MUFU.EX2 table only, memory-mapped (its checksum is checked in `main`)."""
    m = MUFUEmulator.__new__(MUFUEmulator)
    m.gpu_name = "H100"
    m.ex2_full_table = np.load(os.path.join(config.TABLES, "H100", "mufu_ex2_full.npy"), mmap_mode="r")
    assert m.ex2_full_table.shape == (1 << 32,) and m.ex2_full_table.dtype == np.int8
    return m


def emulator_ex2(E, x):
    return E.ex2(np.asarray(x, np.uint32).view(np.float32)).view(np.uint32).astype(np.int64)


def main():
    np.seterr(all="ignore")
    E = emulator()
    t0 = time.time()
    # Y on [1, 2) from the emulator: 2^x = 2 · 2^(f·2^-23), biased 128
    f = np.arange(FRACTIONS, dtype=np.int64)
    want = emulator_ex2(E, (127 << 23) | f) - 127 * FRACTIONS
    assert (want >= 1 << 23).all() and (want < 1 << 24).all()
    xl = np.arange(1 << XL_BITS, dtype=np.int64)
    rom = recover(want, SEGMENT_BITS, XL_BITS, square(xl, XL_BITS, SQUARER_CUT, SQUARER_SHIFT), ROUNDING)
    print(f"ROM: {len(rom)} segments, C0 {rom[:, 0].min()}..{rom[:, 0].max()}, C1 {rom[:, 1].min()}..{rom[:, 1].max()}, "
          f"C2 {rom[:, 2].min()}..{rom[:, 2].max()} ({time.time() - t0:.0f} s)")
    y = significand(rom, f)
    assert (y == want).all(), f"{int((y != want).sum())} fractions differ"
    print(f"Y: all {FRACTIONS} fractions agree ({time.time() - t0:.0f} s)")

    # every pattern, in the table's order, hashing the table on the way
    h, agree, nan = hashlib.sha256(), 0, 0
    for start in range(0, 1 << 32, CHUNK):
        h.update(np.ascontiguousarray(E.ex2_full_table[start:start + CHUNK]).view(np.uint8))
        x = np.arange(start, start + CHUNK, dtype=np.int64)
        got, inside = ex2(x, y)
        want = emulator_ex2(E, x)
        bad = inside & (got != want)
        assert not bad.any(), f"{int(bad.sum())} differ from {start:#010x} on, e.g. {[hex(v) for v in x[bad][:4]]}"
        agree += int(inside.sum())
        nan += int((~inside).sum())
        E.ex2_full_table._mmap.madvise(mmap.MADV_DONTNEED)      # unmap the pages read: 4.3 GB otherwise
    assert h.hexdigest() == checksum("mufu_ex2_full.npy"), "mufu_ex2_full.npy is not the H100's table"
    print(f"all 2^32 patterns: {agree} agree, {nan} NaN outside the model ({time.time() - t0:.0f} s)")
    if "--rust" in sys.argv:
        print(rust(rom))


if __name__ == "__main__":
    main()
