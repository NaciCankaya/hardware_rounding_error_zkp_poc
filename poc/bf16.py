"""Exact BF16 / FP32 helpers on numpy.  BF16 values travel as uint16 bit patterns."""
import numpy as np

F32 = np.float32


def bf16_to_f32(bits):
    """BF16 bit patterns -> the same values as float32 (exact)."""
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    """float32 -> BF16 bit patterns: the raw rounding (add 0x7FFF plus the kept part's last bit, drop the low 16 bits),
    round to nearest even.  On every finite value and both infinities this is what torch's CUDA .to(bfloat16) and the
    GEMM epilogue give (checked against the H100 on all high 16-bit words with low words 0000, 0001, 7FFE, 7FFF, 8000,
    8001, FFFF).  Not on NaN: a NaN input may come out as another NaN pattern or as infinity (0x7F800001 -> 0x7F80),
    where CUDA gives its canonical NaN 0x7FFF.  The protocol's values are finite; an emulated element that met a NaN
    would not be modelled.  bf16_mul and bf16_add (poc/slices.py) inherit this: equal to CUDA's elementwise BF16 on
    every pair of finite inputs, differing only in NaN patterns."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def fma32(a, b, c):
    """a*b + c with one rounding to float32: the fused multiply-add, as the GPU computes it (the
    H100's results on operand triples that tell one rounding from two: tests/fma32_h100_vectors.json).

    The product of two float32 values is exact in float64.  The float64 sum is rounded to odd: its
    rounding error is known exactly (TwoSum), and an inexact sum with an even last bit moves to its
    neighbour on the error's side.  The rounding to float32 then takes it as it would the exact sum
    (float64 has more than two bits beyond float32's).  Rounding the float64 sum to nearest instead
    would round twice: where the exact sum lies just beside the middle of two float32 values, that
    gives the other one."""
    p = np.asarray(a, np.float64) * np.asarray(b, np.float64)
    c = np.asarray(c, np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        s = p + c
        t = s - p
        err = (p - (s - t)) + (c - t)
        even = (np.asarray(s).view(np.int64) & 1) == 0
        odd = np.nextafter(s, np.where(err > 0, np.inf, -np.inf))
        return np.where((err != 0) & even & np.isfinite(s), odd, s).astype(np.float32)
