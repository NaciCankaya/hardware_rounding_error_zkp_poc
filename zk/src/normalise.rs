//! Step 5 of the block FMA (`air.rs`): the emulator's `fixed_to_fp32_trunc`.
//!
//! It converts the exact sum back to FP32 by truncation: with `msb` the index of the
//! leading bit of `mag = |total|`, the exponent is `max_exp + msb - 25` and the
//! significand is the top 24 bits of `mag`. A zero total gives +0.
//! Constraints: (msb, 2^msb, 0) is looked up in the `Pow2` table (`table.rs`), so
//! 0 <= msb < 32; `2^msb <= mag < 2^(msb+1)` pins `msb`; `mag * 2^23 = sig * 2^msb + rem`
//! with `0 <= rem < 2^msb` gives `sig = floor(mag * 2^23 / 2^msb)`, which is the
//! emulator's `mag >> (msb - 23)` or `mag << (23 - msb)`.
//!
//! The biased exponent `biased = max_exp + msb - 25 + 127` is an integer in [-98, 389]
//! (`max_exp` in [-200, 256], `max_exponent.rs`). The emulator has three cases for a
//! non-zero total, each with a selector:
//!   * `biased <= 0`: +0, positive even for a negative total (`uf`);
//!   * `biased >= 255`: `sign << 31 | 0x7F800000`, ±inf (`of`);
//!   * otherwise the normal number `sign << 31 | biased << 23 | (sig & 0x7FFFFF)`
//!     (`normal = nz - uf - of`).
//!
//! `uf`, `of` and `normal` are bits, so exactly one case holds for a non-zero total and
//! none for a zero one (`uf + of <= nz`). The case's bounds are range-checked in one 16-bit limb
//! each: `-biased` (uf), `biased - 255` (of), `biased - 1` and `254 - biased` (normal).
//! As these are integers of absolute value below 2^10, a check modulo p is the check over
//! the integers, and the bounds of the three cases exclude each other: a prover cannot
//! choose another case than the emulator's.
//!
//! Every other value is range-checked as 16-bit limbs (`range.rs`). The fraction
//! bits must lie below 2^23 exactly; the others only need to be small enough that no
//! equation below wraps around modulo p, and are checked below 2^32, two full limbs. That
//! also excludes a negative difference, which modulo p lies far above 2^32 (`range.rs`).

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::gadgets::fill::{fe, nonzero};
use crate::gadgets::{is_nonzero, not, signed};
use crate::range::{self, checked_value, num_limbs, range_check};
use crate::table::lookup_pow2;

/// |total| < 17 * 2^27 < 2^32, and so are the differences of the leading-bit and
/// remainder checks; checked below 2^32.
pub const WIDE_BITS: usize = 32;
pub const FRAC_BITS: usize = 23;
/// The bounds of the biased exponent's case, checked below 2^16, one limb.
pub const BIASED_BITS: usize = 16;
/// The emulator's biased exponent of ±inf.
pub const BIASED_INF: u64 = 255;

#[repr(C)]
pub struct NormaliseCols<T> {
    /// 1 iff total < 0. **Reference value** (the emulator's `sign`).
    pub sign: T,
    /// |total| in 16-bit limbs. **Reference value** (the emulator's `mag`).
    pub mag: [T; num_limbs(WIDE_BITS)],
    /// 1 iff total != 0. **Proof helper** (the emulator's `if (sum == 0)`).
    pub nz: T,
    /// 1 / mag, or anything if mag = 0. **Proof helper** for `nz`.
    pub nz_inv: T,
    /// Index of the leading bit of mag (0 if mag = 0). **Reference value** (the emulator's
    /// `msb`).
    pub msb: T,
    /// 2^msb. **Proof helper**.
    pub pow: T,
    /// mag - 2^msb in 16-bit limbs. **Proof helper**: proves 2^msb <= mag.
    pub above: [T; num_limbs(WIDE_BITS)],
    /// 2^(msb+1) - 1 - mag in 16-bit limbs. **Proof helper**: proves mag < 2^(msb+1).
    pub below: [T; num_limbs(WIDE_BITS)],
    /// The 23 fraction bits of the result, in 16-bit limbs. **Reference value** (the
    /// emulator's `result_sig` after `&= 0x7FFFFF`; the significand is 2^23 + this).
    pub frac: [T; num_limbs(FRAC_BITS)],
    /// The bits of mag below the 24 kept ones, rem = mag * 2^23 - sig * 2^msb, in 16-bit
    /// limbs. **Proof helper**.
    pub rem: [T; num_limbs(WIDE_BITS)],
    /// 2^msb - 1 - rem in 16-bit limbs. **Proof helper**: proves rem < 2^msb.
    pub rem_slack: [T; num_limbs(WIDE_BITS)],
    /// 1 iff total != 0 and biased <= 0: the result is +0. **Proof helper** (the
    /// emulator's `if (biased <= 0) return 0.0f`).
    pub uf: T,
    /// 1 iff total != 0 and biased >= 255: the result is ±inf. **Proof helper** (the
    /// emulator's `if (biased >= 255)`).
    pub of: T,
    /// The lower bound of the case: biased - 1 (normal), biased - 255 (`of`), -biased
    /// (`uf`), 0 for a zero total; one 16-bit limb. **Proof helper**: proves biased >= 1,
    /// biased >= 255 or biased <= 0.
    pub biased_min: [T; 1],
    /// 254 - biased for a normal result, else 0; one 16-bit limb. **Proof helper**: proves
    /// biased <= 254.
    pub biased_max: [T; 1],
}

/// The emulator's `fixed_to_fp32_trunc`: returns the FP32 bit pattern, of degree 2:
/// +0, a normal number (biased in [1, 254]) or ±inf, below 2^32.
///
/// No wrap-around: mag * 2^23 < 2^55 and sig * 2^msb + rem < 2^24 * 2^31 + 2^32 < p.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, n: &NormaliseCols<AB::Var>, total: AB::Expr, max_exp: AB::Var) -> AB::Expr {
    // sign = 1 if total < 0 else 0; mag = -total if sign else total
    let mag = checked_value::<AB>(builder, &n.mag, WIDE_BITS);
    builder.assert_bool(n.sign);
    builder.assert_eq(total, signed::<AB>(n.sign.into(), mag.clone()));
    // if total == 0: return +0
    is_nonzero::<AB>(builder, mag.clone(), n.nz, n.nz_inv);
    builder.when(not::<AB>(n.nz)).assert_zero(n.sign);

    // msb = mag.bit_length() - 1, i.e. 2^msb <= mag < 2^(msb+1), with pow = 2^msb, msb < 32
    lookup_pow2::<AB>(builder, n.msb.into(), n.pow.into(), AB::Expr::ZERO);
    range_check::<AB>(builder, (mag.clone() - n.pow) * n.nz, &n.above, WIDE_BITS);
    range_check::<AB>(builder, (n.pow * AB::Expr::TWO - AB::Expr::ONE - mag.clone()) * n.nz, &n.below, WIDE_BITS);

    // sig = floor(mag * 2^23 / 2^msb), in [2^23, 2^24)
    let frac = checked_value::<AB>(builder, &n.frac, FRAC_BITS);
    let sig = frac.clone() + AB::Expr::from_u64(1 << 23) * n.nz;
    let rem = checked_value::<AB>(builder, &n.rem, WIDE_BITS);
    builder
        .when(n.nz)
        .assert_eq(mag * AB::Expr::from_u64(1 << 23), sig * n.pow + rem.clone());
    range_check::<AB>(builder, (n.pow - AB::Expr::ONE - rem.clone()) * n.nz, &n.rem_slack, WIDE_BITS);

    // biased = exp + 127 = max_exp + msb - 25 + 127; one case: uf, of or normal (or a zero total)
    let msb: AB::Expr = n.msb.into();
    let biased = msb.clone() + max_exp + AB::Expr::from_u64(102);
    builder.assert_bool(n.uf);
    builder.assert_bool(n.of);
    let normal = AB::Expr::from(n.nz) - n.uf - n.of;
    builder.assert_bool(normal.clone());
    // if biased <= 0: +0; if biased >= 255: ±inf; else 1 <= biased <= 254
    let low = normal.clone() * (biased.clone() - AB::Expr::ONE)
        + AB::Expr::from(n.of) * (biased.clone() - AB::Expr::from_u64(BIASED_INF))
        - AB::Expr::from(n.uf) * biased.clone();
    range_check::<AB>(builder, low, &n.biased_min, BIASED_BITS);
    range_check::<AB>(builder, normal.clone() * (AB::Expr::from_u64(254) - biased.clone()), &n.biased_max, BIASED_BITS);

    // a zero total has no leading bit and no remainder
    builder.when(not::<AB>(n.nz)).assert_zero(frac.clone());
    builder.when(not::<AB>(n.nz)).assert_zero(msb);
    builder.when(not::<AB>(n.nz)).assert_zero(rem);

    // normal: (sign << 31) | (biased << 23) | (sig & 0x7FFFFF); of: (sign << 31) | 0x7F800000;
    // uf and a zero total: +0
    let sign = AB::Expr::from(n.sign) * not::<AB>(n.uf);
    let biased_out = biased * normal.clone() + AB::Expr::from(n.of) * AB::Expr::from_u64(BIASED_INF);
    AB::Expr::from_u64(1 << 31) * sign + AB::Expr::from_u64(1 << 23) * biased_out + frac * normal
}

// ---------------------------------------------------------------- witness

/// Fills the columns and returns the FP32 result bits.
pub fn fill<F: Field>(n: &mut NormaliseCols<F>, total: i64, max_exp: i64) -> u32 {
    let mag = total.abs();
    let sign = (total < 0) as i64;
    n.sign = F::from_bool(sign == 1);
    range::fill(&mut n.mag, mag);
    (n.nz, n.nz_inv) = nonzero(mag);
    if mag == 0 {
        n.pow = F::ONE;
        return 0;
    }
    let msb = 63 - mag.leading_zeros() as i64;
    let pow = 1i64 << msb;
    n.msb = fe(msb);
    n.pow = fe(pow);
    range::fill(&mut n.above, mag - pow);
    range::fill(&mut n.below, 2 * pow - 1 - mag);
    let sig = (mag << 23) >> msb;
    let rem = (mag << 23) & (pow - 1);
    range::fill(&mut n.frac, sig - (1 << 23));
    range::fill(&mut n.rem, rem);
    range::fill(&mut n.rem_slack, pow - 1 - rem);
    let biased = max_exp + msb - 25 + 127;
    let (uf, of) = (biased <= 0, biased >= BIASED_INF as i64);
    n.uf = F::from_bool(uf);
    n.of = F::from_bool(of);
    let (low, high) = match (uf, of) {
        (true, _) => (-biased, 0),
        (_, true) => (biased - BIASED_INF as i64, 0),
        _ => (biased - 1, 254 - biased),
    };
    range::fill(&mut n.biased_min, low);
    range::fill(&mut n.biased_max, high);
    match (uf, of) {
        (true, _) => 0,
        (_, true) => ((sign as u32) << 31) | 0x7F80_0000,
        _ => ((sign as u32) << 31) | ((biased as u32) << 23) | ((sig as u32) & 0x7F_FFFF),
    }
}
