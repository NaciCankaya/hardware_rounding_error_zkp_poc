"""Exact BF16 / FP32 helpers on numpy.  BF16 values travel as uint16 bit patterns."""
import numpy as np

F32 = np.float32


def bf16_to_f32(bits):
    """BF16 bit patterns -> the same values as float32 (exact)."""
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    """float32 -> BF16 bit patterns, round to nearest even (what torch .to(bfloat16) and the
    GEMM epilogue do)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def fma32(a, b, c):
    """a*b + c with one rounding to float32, evaluated through float64 exactly as the
    emulator's fma_f32_vec does."""
    return (np.asarray(a, np.float64) * np.float64(b) + np.asarray(c, np.float64)).astype(np.float32)
