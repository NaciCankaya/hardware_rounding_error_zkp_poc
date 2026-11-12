//! Step 5 of the reference: `normalise_to_fp32(total, max_exp)`.
//!
//! Python converts the exact sum back to FP32 by truncation: with `msb` the index of the
//! leading bit of `mag = |total|`, the exponent is `max_exp + msb - 25` and the
//! significand is the top 24 bits of `mag`. A zero total gives +0.
//! Constraints: (msb, 2^msb, 0) is looked up in the `Pow2` table (`table.rs`), so
//! 0 <= msb < 32; `2^msb <= mag < 2^(msb+1)` pins `msb`; `mag * 2^23 = sig * 2^msb + rem`
//! with `0 <= rem < 2^msb` gives `sig = floor(mag * 2^23 / 2^msb)`, which is Python's
//! `mag >> (msb - 23)` or `mag << (23 - msb)`.
//!
//! The biased exponent must lie in [1, 254]: Python's underflow flush to +0 and its
//! overflow error are unreachable for in-scope inputs: a non-zero product keeps the result
//! above 2^-106, and from 2^107 on the accumulator drops every product and is the result.
//!
//! Every other value is range-checked as 16-bit limbs (`range.rs`). The fraction
//! bits must lie below 2^23 exactly; the others only need to be small enough that no
//! equation below wraps around modulo p, and are checked below 2^32, two full limbs. That
//! also excludes a negative difference, which modulo p lies far above 2^32 (`range.rs`).

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::decode::OutOfScope;
use crate::gadgets::fill::{fe, nonzero};
use crate::gadgets::{is_nonzero, not, signed};
use crate::range::{self, checked_value, num_limbs, range_check};
use crate::table::lookup_pow2;

/// |total| < 17 * 2^27 < 2^32, and so are the differences of the leading-bit and
/// remainder checks; checked below 2^32.
pub const WIDE_BITS: usize = 32;
pub const FRAC_BITS: usize = 23;
/// biased - 1 and 254 - biased, checked below 2^16, one limb.
pub const BIASED_BITS: usize = 16;

#[repr(C)]
pub struct NormaliseCols<T> {
    /// 1 iff total < 0. **Reference value** (Python `sign`).
    pub sign: T,
    /// |total| in 16-bit limbs. **Reference value** (Python `mag`).
    pub mag: [T; num_limbs(WIDE_BITS)],
    /// 1 iff total != 0. **Proof helper** (Python's `if total == 0`).
    pub nz: T,
    /// 1 / mag, or anything if mag = 0. **Proof helper** for `nz`.
    pub nz_inv: T,
    /// Index of the leading bit of mag (0 if mag = 0). **Reference value** (Python `msb`).
    pub msb: T,
    /// 2^msb. **Proof helper**.
    pub pow: T,
    /// mag - 2^msb in 16-bit limbs. **Proof helper**: proves 2^msb <= mag.
    pub above: [T; num_limbs(WIDE_BITS)],
    /// 2^(msb+1) - 1 - mag in 16-bit limbs. **Proof helper**: proves mag < 2^(msb+1).
    pub below: [T; num_limbs(WIDE_BITS)],
    /// The 23 fraction bits of the result, in 16-bit limbs. **Reference value** (Python
    /// `sig & 0x7FFFFF`; the significand is 2^23 + this).
    pub frac: [T; num_limbs(FRAC_BITS)],
    /// The bits of mag below the 24 kept ones, rem = mag * 2^23 - sig * 2^msb, in 16-bit
    /// limbs. **Proof helper**.
    pub rem: [T; num_limbs(WIDE_BITS)],
    /// 2^msb - 1 - rem in 16-bit limbs. **Proof helper**: proves rem < 2^msb.
    pub rem_slack: [T; num_limbs(WIDE_BITS)],
    /// biased - 1, one 16-bit limb. **Proof helper**: proves biased >= 1 (no underflow).
    pub biased_min: [T; 1],
    /// 254 - biased, one 16-bit limb. **Proof helper**: proves biased <= 254 (no overflow).
    pub biased_max: [T; 1],
}

/// Python `normalise_to_fp32(total, max_exp)`: returns the FP32 bit pattern.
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

    // biased = exp + 127 = max_exp + msb - 25 + 127, in [1, 254]
    let msb: AB::Expr = n.msb.into();
    let biased = msb.clone() + max_exp + AB::Expr::from_u64(102);
    range_check::<AB>(builder, (biased.clone() - AB::Expr::ONE) * n.nz, &n.biased_min, BIASED_BITS);
    range_check::<AB>(builder, (AB::Expr::from_u64(254) - biased.clone()) * n.nz, &n.biased_max, BIASED_BITS);

    // a zero total has no leading bit and no remainder
    builder.when(not::<AB>(n.nz)).assert_zero(frac.clone());
    builder.when(not::<AB>(n.nz)).assert_zero(msb);
    builder.when(not::<AB>(n.nz)).assert_zero(rem);

    // (sign << 31) | (biased << 23) | (sig & 0x7FFFFF), all 0 for a zero total
    AB::Expr::from_u64(1 << 31) * n.sign + AB::Expr::from_u64(1 << 23) * biased * n.nz + frac
}

// ---------------------------------------------------------------- witness

/// Fills the columns and returns the FP32 result bits.
pub fn fill<F: Field>(n: &mut NormaliseCols<F>, total: i64, max_exp: i64) -> Result<u32, OutOfScope> {
    let mag = total.abs();
    let sign = (total < 0) as i64;
    n.sign = F::from_bool(sign == 1);
    range::fill(&mut n.mag, mag);
    (n.nz, n.nz_inv) = nonzero(mag);
    if mag == 0 {
        n.pow = F::ONE;
        return Ok(0);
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
    if !(1..=254).contains(&biased) {
        // Python: flush to +0 / OutOfScope. Unreachable for in-scope inputs.
        return Err(OutOfScope(format!("FP32 result with biased exponent {biased} is not normal")));
    }
    range::fill(&mut n.biased_min, biased - 1);
    range::fill(&mut n.biased_max, 254 - biased);
    Ok(((sign as u32) << 31) | ((biased as u32) << 23) | ((sig as u32) & 0x7F_FFFF))
}
