"""Edge-case vectors for MUFU.RCP and MUFU.EX2 (tests/mufu.rs): inputs over the whole FP32 range
with the emulator's results on the H100's tables.

    POC_TABLES=build/vectors/zk_poc_vectors_Qwen3-4B_H100/tables \\
        build/venv/bin/python zk/tests/gen_mufu_vectors.py [OUT]     # from the repository root

Writes OUT (default zk/tests/mufu_vectors.json). The reference: `MUFUEmulator.rcp` and
`MUFUEmulator.ex2` (emulator/mufu_emulator.py), as `poc/emu.py` loads them (the EX2 table
memory-mapped), through the ROM scripts' `emulator`. Needs numpy.

Besides the results, the vectors hold the emulator's correctly rounded part alone (float64, then
float32, before the correction), for the Rust test to check its own copy of the emulator, and the
inputs outside each model (rejected there): for RCP a subnormal v, a result below 2^-126 and NaN;
for EX2 NaN.
"""
import json
import os
import sys

import numpy as np

import gen_mufu_ex2_rom as X
import gen_mufu_rcp_rom as R

SEED = 20261115
rng = np.random.default_rng(SEED)
np.seterr(all="ignore")


def f32(sign, biased, frac=0):
    return (sign << 31) | (biased << 23) | frac


def bits(x):
    return int(np.float32(x).view(np.uint32))


def rand_frac(n):
    return [int(m) for m in rng.integers(0, 1 << 23, n)]


def hexes(xs):
    return "".join(f"{x:08x}" for x in xs)


# ---------------------------------------------------------------- the cases

def rcp_inputs():
    """Every biased exponent 1..252 with edge mantissas (zero, one, all ones, segment and xl
    boundaries, random), both signs; 2^126; ±0, ±inf; softmax-like sums."""
    fracs = [0, 1, 2, 0x7FFFFF, 0x7FFFFE, 0x400000, 0x10000, 0xFFFF, 0x1FFFF, 0x7F0000, 0x00FFFF]
    xs = [f32(s, b, m) for b in range(1, 253) for m in fracs + rand_frac(3) for s in (0, 1)]
    xs += [f32(s, 253, 0) for s in (0, 1)] + [0, 1 << 31, X.INF32, X.INF32 | 1 << 31]
    xs += [bits(v) for v in rng.uniform(0.5, 4096, 2000).astype(np.float32)]
    xs += [f32(0, 127, s << 16 | x) for s in range(128) for x in (0, 1, 0x8000, 0xFFFF)]
    out = [0x00000001, 0x007FFFFF, 0x80400000, 0x00000100, 0x7E800001, 0xFE800001, 0x7EFFFFFF, 0x7F000000, 0x7F7FFFFF, 0xFF7FFFFF,
           0x7FC00000, 0x7F800001, 0xFFFFFFFF]
    return list(dict.fromkeys(xs)), out


def ex2_inputs():
    """Every biased exponent with random and edge mantissas, both signs; the integers and their
    neighbours around the exponent's flush to zero (-126) and overflow (128); |x| around 2^-23,
    where U starts; negative x with g = 0, 1 and 2^23 - 1; the segment boundaries of f; ±0, ±inf;
    softmax-like arguments."""
    fracs = [0, 1, 0x7FFFFF, 0x400000, 0x400001]
    xs = [f32(s, b, m) for b in range(256) for m in fracs + rand_frac(4) for s in (0, 1) if b < 255 or m == 0]
    for k in list(range(-130, -120)) + list(range(-3, 4)) + list(range(124, 131)):
        x = bits(k)
        xs += [x, x + 1, x - 1, x + 2, x - 2] if k else [0, 1, 1 << 31, 1 << 31 | 1]
    xs += [f32(s, b, m) for s in (0, 1) for b in range(100, 108) for m in (0, 1, 0x7FFFFF, 0x7FFFFE)]
    # x < 0 with g = 0: -n exactly, and |x| below 2^-23; g = 1 and 2^23 - 1 at n = 0 and 5
    xs += [bits(-(n + g * 2.0 ** -23)) for n in (0, 1, 5, 100, 125, 126, 127) for g in (0, 1, (1 << 23) - 1, 1 << 22)]
    # the segment boundaries of f, from both signs (f = 2^23 - 1 - g for x < 0)
    xs += [bits(sg * (1 + (s << 17 | t) * 2.0 ** -23)) for s in range(64) for t in (0, 1, (1 << 17) - 1) for sg in (1, -1)]
    xs += [bits(v) for v in rng.uniform(-150, 1, 2000).astype(np.float32)]
    xs += [bits(v) for v in -np.abs(rng.standard_normal(1000).astype(np.float32)) * np.float32(2.0) ** rng.integers(-30, 8, 1000).astype(np.float32)]
    xs += [int(x) for x in rng.integers(0, 1 << 32, 3000, dtype=np.uint64)]
    xs = [x for x in xs if not ((x >> 23) & 0xFF == 0xFF and x & 0x7FFFFF)]
    out = [0x7FC00000, 0x7F800001, 0xFFFFFFFF, 0xFFC00000, 0x7FBFFFFF]
    return list(dict.fromkeys(xs)), out


# ---------------------------------------------------------------- output

def main(out_path):
    Er, Ex = R.emulator(), X.emulator()
    # the inputs inside each model (`rcp`, `ex2` of the ROM scripts; the significands do not matter)
    xs, rcp_out = rcp_inputs()
    assert R.rcp(np.array(xs, np.int64), np.zeros(R.MANTISSAS, np.int64))[1].all()
    assert not R.rcp(np.array(rcp_out, np.int64), np.zeros(R.MANTISSAS, np.int64))[1].any()
    v = np.array(xs, np.uint32)
    rcp = R.emulator_rcp(Er, v)
    rcp_exact = (1.0 / v.view(np.float32).astype(np.float64)).astype(np.float32).view(np.uint32)

    ys, ex2_out = ex2_inputs()
    assert X.ex2(np.array(ys, np.int64), np.zeros(X.FRACTIONS, np.int64))[1].all()
    assert not X.ex2(np.array(ex2_out, np.int64), np.zeros(X.FRACTIONS, np.int64))[1].any()
    x = np.array(ys, np.uint32)
    ex2 = X.emulator_ex2(Ex, x)
    ex2_exact = np.exp2(x.view(np.float32).astype(np.float64)).astype(np.float32).view(np.uint32)

    doc = {
        "generator": "zk/tests/gen_mufu_vectors.py",
        "reference": "MUFUEmulator.rcp and .ex2 (emulator/mufu_emulator.py) on the H100's tables",
        "rcp": {"v": hexes(xs), "r": hexes(rcp.tolist()), "exact": hexes(rcp_exact.tolist()), "out_of_scope": hexes(rcp_out)},
        "ex2": {"x": hexes(ys), "r": hexes(ex2.tolist()), "exact": hexes(ex2_exact.tolist()), "out_of_scope": hexes(ex2_out)},
    }
    with open(out_path, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
        fh.write("\n")
    print(f"{out_path}: {os.path.getsize(out_path)} bytes; {len(xs)} RCP and {len(ys)} EX2 inputs")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "mufu_vectors.json"))
