"""MUFU.LG2 on the H100: the measured table, and the emulator of lg2.approx.ftz.f32, lg2.approx.f32 and of
logf / __logf as --use_fast_math compiles them (FlashAttention's split-KV decode path uses both).

    python -m poc.lg2 small                  # the kernels on 2^20 inputs (the compute-sanitizer run)
    python -m poc.lg2 build [OUT.npy]        # measure every input, derive the table, check the emulator
                                             # on every input (default: POC_TABLES/H100/mufu_lg2.npy)
    python -m poc.lg2 dump OUT.u32           # lg2.approx.ftz.f32 of every input pattern, uint32[2^32] (16 GiB),
                                             # for research/lg2_datapath.py --raw

What the compiler makes of it (sm_90, nvcc 13.4, cuobjdump -sass):
  lg2.approx.ftz.f32   MUFU.LG2 alone
  lg2.approx.f32       FSETP.GEU P0, |x|, 2^-126; @!P0 FMUL x, x, 2^24; MUFU.LG2; @!P0 FADD r, r, -24
  logf, __logf         MUFU.LG2, then FMUL.FTZ r, r, 0.6931471824645996 (ln 2 in FP32, 0x3F317218)
                       (--use_fast_math: logf is __logf, and both are lg2.approx.ftz.f32 times ln 2)

What the hardware computes, read off its outputs for all 2^32 inputs. For a positive normal x = 2^n * (1 + m/2^23):

  S = n * 2^36 + F(m)               a fixed-point number with 36 fraction bits, two's complement
  |S| as the unit sees it:          S if S >= 0, else ~S = -S - 1 (the bits inverted: one less than -S)
  result                            that magnitude truncated to 24 significant bits (towards zero), with the
                                    sign of S: never subnormal, never rounded up
  x = 1.0                           +0 (F(0) is not 0: 0.5 gives -(1 - 2^-23), not -1)

F(m), log2(1 + m/2^23) in units of 2^-36 (its error is in [-5.0e-8, 1.62e-7], below 2^-22.5), depends on the
mantissa alone: one value per mantissa reproduces the outputs at all 254 exponents. Not every bit of F(m) is
visible (an output has 24 significant bits; F has up to 36), so the outputs give each F(m) as an interval; the
table holds the smallest value of each, and any value in the interval gives the same outputs.
research/lg2_datapath.py has F as a closed form (a quadratic interpolator with a 64-entry ROM) and checks it
against this table.

Special inputs (ftz): +-0 and subnormals (either sign) -> -inf; +inf -> +inf; any other negative value (-inf too)
and every NaN -> 0x7FFFFFFF.  Without ftz, |x| < 2^-126 goes through x * 2^24 and an FADD of -24 (round to
nearest), as the SASS above.

Table (POC_TABLES/H100/mufu_lg2.npy): int64[2^23], F(m) for every mantissa m, 64 MiB.
"""
import os
import sys
import time

import numpy as np

from . import config

TABLE = "mufu_lg2.npy"
FRAC = 36                      # fraction bits of S
LN2_BITS = 0x3F317218          # the FP32 constant of __logf's FMUL
HW_NAN_BITS = 0x7FFFFFFF
NEG_INF = 0xFF800000
POS_INF = 0x7F800000
ONE = 0x3F800000
BUILD = os.path.join(config.ROOT, "build", "lg2")

CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

// out[i] = f(the FP32 value with the bit pattern base + i)
__global__ void lg2_ftz_kernel(uint32_t base, uint32_t n, uint32_t* __restrict__ out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = __uint_as_float(base + i), r;
        asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        out[i] = __float_as_uint(r);
    }
}

__global__ void lg2_kernel(uint32_t base, uint32_t n, uint32_t* __restrict__ out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = __uint_as_float(base + i), r;
        asm volatile("lg2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
        out[i] = __float_as_uint(r);
    }
}

// FlashAttention's __logf(sum) (softmax.h) and logf(lse_sum) (the combine kernel), under --use_fast_math
__global__ void logf_kernel(uint32_t base, uint32_t n, uint32_t* __restrict__ out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float_as_uint(logf(__uint_as_float(base + i)));
}

void run(int64_t variant, int64_t base, torch::Tensor out) {
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kInt32 && out.is_contiguous());
    TORCH_CHECK(base >= 0 && base + out.numel() <= (int64_t(1) << 32) && out.numel() > 0);
    uint32_t n = (uint32_t)out.numel();
    int threads = 256;
    unsigned blocks = (n + threads - 1) / threads;
    uint32_t* p = reinterpret_cast<uint32_t*>(out.data_ptr<int32_t>());
    switch (variant) {
        case 0: lg2_ftz_kernel<<<blocks, threads>>>((uint32_t)base, n, p); break;
        case 1: lg2_kernel<<<blocks, threads>>>((uint32_t)base, n, p); break;
        case 2: logf_kernel<<<blocks, threads>>>((uint32_t)base, n, p); break;
        default: TORCH_CHECK(false, "variant");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
CPP = "void run(int64_t variant, int64_t base, torch::Tensor out);"
VARIANTS = ("lg2.approx.ftz.f32", "lg2.approx.f32", "logf (fast math)")

_ext = None


def _module():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
        os.makedirs(BUILD, exist_ok=True)
        _ext = load_inline(name="mufu_lg2_probe", cpp_sources=CPP, cuda_sources=CUDA_SRC, functions=["run"],
                           extra_cuda_cflags=["--use_fast_math", "-O3"], build_directory=BUILD, verbose=False)
    return _ext


def measure(variant, base, n):
    """The hardware's outputs (uint32 patterns) for the input patterns base .. base + n - 1."""
    import torch
    out = torch.empty(n, dtype=torch.int32, device="cuda")
    _module().run(variant, base, out)
    torch.cuda.synchronize()
    return out.cpu().numpy().view(np.uint32)


# ---------------------------------------------------------------- the emulator

def _positive_normal(bits, F):
    """MUFU.LG2 of positive normal patterns (int64 array), x = 1.0 included as the datapath would give it."""
    n = ((bits >> 23) & 0xFF) - 127
    s = (n << FRAC) + F[bits & 0x7FFFFF]
    neg = s < 0
    mag = np.where(neg, -s - 1, s)                                   # > 0: F(m) is in (0, 2^36 - 1)
    msb = np.frexp(mag.astype(np.float64))[1] - 1                    # exact: mag < 2^43
    sig = np.where(msb >= 23, mag >> np.maximum(msb - 23, 0), mag << np.maximum(23 - msb, 0))
    return (neg.astype(np.int64) << 31) | ((msb - FRAC + 127) << 23) | (sig & 0x7FFFFF)


def lg2_bits(bits, F, ftz=True):
    """lg2.approx.ftz.f32 (ftz) or lg2.approx.f32 of FP32 patterns; F is the table. Returns uint32 patterns."""
    b = np.asarray(bits, dtype=np.uint32).astype(np.int64)
    sign, E, m = b >> 31, (b >> 23) & 0xFF, b & 0x7FFFFF
    out = _positive_normal(np.where((sign == 0) & (E > 0) & (E < 255), b, ONE), F)
    out = np.where(b == ONE, 0, out)
    out = np.where(E == 0, NEG_INF, out)                             # +-0 and subnormals: -inf
    out = np.where((E == 255) & (sign == 0) & (m == 0), POS_INF, out)
    out = np.where(((E == 255) & (m != 0)) | ((sign == 1) & (E > 0)), HW_NAN_BITS, out)
    out = out.astype(np.uint32)
    if not ftz:
        tiny = np.flatnonzero((E == 0) & (m != 0))                   # zero gives -inf either way
        if tiny.size:
            with np.errstate(all="ignore"):
                x = (b[tiny].astype(np.uint32).view(np.float32) * np.float32(2.0 ** 24)).astype(np.float32)
                r = lg2_bits(x.view(np.uint32), F).view(np.float32) + np.float32(-24.0)
            r = r.astype(np.float32).view(np.uint32)
            out[tiny] = np.where(np.isnan(r.view(np.float32)), HW_NAN_BITS, r)
    return out


def fast_logf_bits(bits, F):
    """logf / __logf under --use_fast_math: lg2.approx.ftz.f32 times ln 2 (FMUL.FTZ, round to nearest)."""
    with np.errstate(all="ignore"):
        r = (lg2_bits(bits, F).view(np.float32) * np.uint32(LN2_BITS).view(np.float32)).astype(np.float32)
    r = r.view(np.uint32)
    # FTZ: a product below 2^-126 would be flushed; |lg2| >= 2^-27 never gives one
    return np.where(np.isnan(r.view(np.float32)), np.uint32(HW_NAN_BITS), r).astype(np.uint32)


class Lg2:
    """MUFU.LG2 from the measured table (POC_TABLES/<gpu>/mufu_lg2.npy)."""

    def __init__(self, gpu="H100", cache_dir=config.TABLES):
        self.F = np.load(os.path.join(cache_dir, gpu, TABLE))
        assert self.F.dtype == np.int64 and self.F.shape == (1 << 23,)

    def lg2(self, x, ftz=True):
        """lg2.approx.ftz.f32 (ftz=True, as --use_fast_math) or lg2.approx.f32 of float32 values."""
        x = np.asarray(x, dtype=np.float32)
        return lg2_bits(x.reshape(-1).view(np.uint32), self.F, ftz).view(np.float32).reshape(x.shape)

    def logf(self, x):
        """logf(x) and __logf(x) compiled with --use_fast_math (FlashAttention's), of float32 values."""
        x = np.asarray(x, dtype=np.float32)
        return fast_logf_bits(x.reshape(-1).view(np.uint32), self.F).view(np.float32).reshape(x.shape)


# ---------------------------------------------------------------- the table

def _s_interval(out, n):
    """The integers F that give the outputs `out` (uint32, positive normal inputs of exponent n): [lo, hi]."""
    o = out.astype(np.int64)
    sign, be, man = o >> 31, (o >> 23) & 0xFF, o & 0x7FFFFF
    assert ((be > 0) & (be < 255)).all(), "a zero, subnormal, infinite or NaN output for a positive normal input"
    sh = be - 127 - 23 + FRAC                                        # the output is sig * 2^sh in units of 2^-36
    sig = man | (1 << 23)
    assert ((sig & ((1 << np.maximum(-sh, 0)) - 1)) == 0).all(), "an output off the 2^-36 grid"
    mag = np.where(sh < 0, sig >> np.maximum(-sh, 0), sig << np.maximum(sh, 0))
    ulp = 1 << np.maximum(sh, 0)                                     # truncated: mag <= |S| or ~S < mag + ulp
    lo = np.where(sign == 0, mag, -mag - ulp)                        # S = -(magnitude) - 1 for a negative output
    hi = np.where(sign == 0, mag + ulp - 1, -mag - 1)
    return lo - (n << FRAC), hi - (n << FRAC)


def derive(log=print):
    """Measures lg2.approx.ftz.f32 on every positive normal input and returns F: per mantissa the smallest value
    that gives the hardware's outputs at all 254 exponents (x = 1.0 aside)."""
    lo = np.full(1 << 23, -(1 << 62), np.int64)
    hi = np.full(1 << 23, 1 << 62, np.int64)
    for E in range(1, 255):
        out = measure(0, E << 23, 1 << 23)
        if E == 127:
            assert out[0] == 0, f"lg2(1.0) = {int(out[0]):#010x}"
            out[0] = out[1]                                          # x = 1.0 gives +0 (a special case): not used
        a, b = _s_interval(out, E - 127)
        if E == 127:
            a[0], b[0] = lo[0], hi[0]
        lo, hi = np.maximum(lo, a), np.minimum(hi, b)
    bad = np.flatnonzero(lo > hi)
    assert bad.size == 0, f"no F(m) fits the outputs at every exponent for {bad.size} mantissas, e.g. {bad[:5]}"
    w = hi - lo + 1
    log(f"  F(m) from 254 exponents: every mantissa fits; F in [{lo.min()}, {hi.max()}], "
        f"{int((w == 1).sum())} values exact, intervals up to {w.max()} wide")
    return lo


def check(F, chunk=1 << 24, workers=16, log=print):
    """Every one of the 2^32 inputs, for each of the three variants: the emulator against the hardware."""
    from concurrent.futures import ThreadPoolExecutor
    emulate = (lambda b: lg2_bits(b, F), lambda b: lg2_bits(b, F, ftz=False), lambda b: fast_logf_bits(b, F))

    def compare(v, base, hw):
        bits = np.arange(base, base + hw.size, dtype=np.int64).astype(np.uint32)
        bad = np.flatnonzero(emulate[v](bits) != hw)
        return v, bad.size, [(base + int(i), int(hw[i])) for i in bad[:3]]

    differ, examples, t0 = [0, 0, 0], [], time.time()
    with ThreadPoolExecutor(workers) as pool:
        jobs = []
        for base in range(0, 1 << 32, chunk):
            for v in range(3):
                jobs.append(pool.submit(compare, v, base, measure(v, base, chunk)))
            while len(jobs) > 2 * workers:
                v, n, ex = jobs.pop(0).result()
                differ[v] += n
                examples += ex
        for j in jobs:
            v, n, ex = j.result()
            differ[v] += n
            examples += ex
    for v, name in enumerate(VARIANTS):
        log(f"  {name}: all 2^32 inputs compared, {differ[v]} differ")
    for x, hw in examples[:8]:
        log(f"    x {x:#010x}: hardware {hw:#010x}")
    log(f"  ({time.time() - t0:.0f} s)")
    return sum(differ) == 0


def build(path, log=print):
    """Measures, derives and checks the table on the GPU in use, and saves it to `path` (not overwritten)."""
    import torch
    assert torch.cuda.is_available(), "needs a GPU"
    name = torch.cuda.get_device_name(0)
    assert "H100" in name, f"the tables describe the H100; this GPU is {name}"
    assert not os.path.exists(path), f"{path} exists"
    log(f"MUFU.LG2: measuring on {name}")
    F = derive(log)
    assert check(F, log=log), "the emulator differs from the hardware"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part.npy"
    np.save(tmp, F)
    os.rename(tmp, path)
    log(f"MUFU.LG2: saved to {path}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "small":
        import torch
        print(torch.cuda.get_device_name(0))
        for v, name in enumerate(VARIANTS):
            o = measure(v, ONE - (1 << 19), 1 << 20)
            print(f"{name}: x = 1.0 - 2^-24, 1.0, 1.0 + 2^-23 -> {[hex(int(y)) for y in o[(1 << 19) - 1:(1 << 19) + 2]]}")
            o = measure(v, 0, 1 << 16)
            print(f"{name}: x = 0, 2^-149 -> {[hex(int(y)) for y in o[:2]]}")
    elif cmd == "build":
        build(sys.argv[2] if len(sys.argv) > 2 else os.path.join(config.TABLES, "H100", TABLE))
    elif cmd == "dump" and len(sys.argv) > 2:
        with open(sys.argv[2], "wb") as f:
            for base in range(0, 1 << 32, 1 << 26):
                f.write(measure(0, base, 1 << 26).tobytes())
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
