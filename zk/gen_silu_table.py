"""The `Silu` table (src/silu.rs, src/table.rs): silu of every BF16 pattern, as PyTorch's
silu_kernel computes it on the H100, from the formula. Self-contained, standard
library only. build.rs runs it.

    python3 gen_silu_table.py CHECKSUMS OUT

Writes the 65,536 results as little-endian 16-bit words, indexed by the pattern, and fails
unless their SHA-256 is the checksum CHECKSUMS lists for the table measured on the H100
(`silu_bf16.npy` in ../data/h100_tables.sha256, a checksum of the array data).

silu(x) = x / (1 + exp(-x)): x widened to FP32, e = exp(-x), d = 1 + e and q = x / d in FP32,
round to nearest even, then BF16(q). CUDA's expf is not correctly rounded, but a one-ulp
error in exp(-x) never changes the BF16 result, so the correctly rounded exp gives the GPU's
outputs.
"""
import hashlib
import struct
import sys
from decimal import ROUND_HALF_EVEN, Context, Decimal

FP32_INF = 0x7F800000
FP32_ONE = 0x3F800000
BF16_INF = 0x7F80
BF16_NAN = 0x7FFF            # the canonical NaN, after the conversion to BF16

EXP_OVERFLOW = 89            # exp(x) rounds to inf from about x = 88.72 on
EXP_UNDERFLOW = -104         # and to +0 below about x = -103.97
EXP_ONE = -25                # for |x| <= 2^-25, exp(x) rounds to 1


def fp32_value(bits):
    """A finite FP32 pattern -> (sign, mag, exp2) with value (-1)**sign * mag * 2**exp2."""
    sign, biased, frac = bits >> 31, (bits >> 23) & 0xFF, bits & 0x7FFFFF
    if biased == 0xFF:
        raise ValueError(f"not a finite FP32 value: {bits:#010x}")
    if biased == 0:
        return sign, frac, -149
    return sign, frac | 0x800000, biased - 150


def nearest_fp32(sign, num, exp2, den=1):
    """The FP32 pattern nearest to (-1)**sign * num / den * 2**exp2, ties to even, with
    subnormals and overflow to inf."""
    if num == 0:
        return sign << 31
    e = num.bit_length() - den.bit_length()
    if (num << max(-e, 0)) < (den << max(e, 0)):
        e -= 1
    q = max(e + exp2, -126) - 23
    n, d = (num << (exp2 - q), den) if exp2 >= q else (num, den << (q - exp2))
    sig, rem = divmod(n, d)
    if 2 * rem > d or (2 * rem == d and sig & 1):
        sig += 1
    bits = ((q + 149) << 23) + sig
    return (sign << 31) | min(bits, FP32_INF)


def fp32_add(a_bits, b_bits):
    sa, ma, ea = fp32_value(a_bits)
    sb, mb, eb = fp32_value(b_bits)
    e = min(ea, eb)
    total = (-1) ** sa * (ma << (ea - e)) + (-1) ** sb * (mb << (eb - e))
    if total == 0:
        return (sa & sb) << 31
    return nearest_fp32(int(total < 0), abs(total), e)


def fp32_div(a_bits, b_bits):
    sa, ma, ea = fp32_value(a_bits)
    sb, mb, eb = fp32_value(b_bits)
    return nearest_fp32(sa ^ sb, ma, ea - eb, mb)


def expf(x_bits):
    """exp(x) in FP32, correctly rounded, for a finite FP32 x: Python's decimal exp, with
    the precision doubled until both ends of its one-ulp interval round alike."""
    sign, mag, e = fp32_value(x_bits)
    if mag == 0:
        return FP32_ONE
    if mag.bit_length() + e > EXP_OVERFLOW.bit_length():   # |x| >= 128
        return 0 if sign else FP32_INF
    x = Decimal(f"{'-' if sign else ''}{mag * 5 ** -e}E{e}") if e < 0 else Decimal((-1) ** sign * (mag << e))
    if x > EXP_OVERFLOW:
        return FP32_INF
    if x < EXP_UNDERFLOW:
        return 0
    if mag.bit_length() + e <= EXP_ONE:
        return FP32_ONE
    digits = 40
    while True:
        v = x.exp(Context(prec=digits, rounding=ROUND_HALF_EVEN))
        _, coefficient, k = v.as_tuple()
        u = v.adjusted() - digits + 1
        m = min(k, u)
        c, ulp = int("".join(map(str, coefficient))) * 10 ** (k - m), 10 ** (u - m)
        ends = [nearest_fp32(0, n * 10 ** max(m, 0), 0, 10 ** max(-m, 0)) for n in (c - ulp, c + ulp)]
        if ends[0] == ends[1]:
            return ends[0]
        digits *= 2


def fp32_to_bf16_rne(bits):
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def silu(x_bits):
    if (x_bits >> 7) & 0xFF == 0xFF:
        return BF16_INF if x_bits == BF16_INF else BF16_NAN
    x = x_bits << 16
    if x & 0x7FFFFFFF == 0:
        return x_bits
    e = expf(x ^ 0x80000000)
    if e == FP32_INF:
        return x_bits & 0x8000
    d = fp32_add(FP32_ONE, e)
    return fp32_to_bf16_rne(fp32_div(x, d))


def main():
    checksums, out = sys.argv[1], sys.argv[2]
    want = next(line.split()[0] for line in open(checksums) if line.split()[1:2] == ["silu_bf16.npy"])
    data = struct.pack("<65536H", *(silu(b) for b in range(1 << 16)))
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        sys.exit(f"the SiLU table's SHA-256 is {got}, the H100's ({checksums}) {want}")
    with open(out, "wb") as f:
        f.write(data)


if __name__ == "__main__":
    main()
