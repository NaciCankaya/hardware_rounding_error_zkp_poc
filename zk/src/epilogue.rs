//! The epilogue, `fp32_to_bf16_rne(bits)`: the CUTLASS conversion of an FP32 result to
//! BF16 (round to nearest, ties to even), as the PoC's `f32_to_bf16` (`poc/bf16.py`):
//!
//!     rounding_bias = 0x7FFF + ((bits >> 16) & 1)
//!     return ((bits + rounding_bias) >> 16) & 0xFFFF
//!
//! Constraints: bits = (2h + lsb)·2^16 + lo splits the pattern, so lsb = (bits >> 16) & 1;
//! lo + rounding_bias = carry·2^16 + rest gives (bits + rounding_bias) >> 16 = hi + carry,
//! with hi = bits >> 16. h, lo and rest are one 16-bit limb each (`range.rs`).
//!
//! `& 0xFFFF` is a no-op here: `bits` is a block FMA result, +0, a normal number or ±inf
//! (0x7F800000 / 0xFF800000), so bits <= 0xFF800000 and hi + carry <= 0xFF80 (where
//! hi = 0xFF80, lo = 0 and there is no carry). ±inf gives lo = 0, lsb = 0, no carry: BF16
//! ±inf (0x7F80 / 0xFF80). The largest normal numbers round up to it, as in `f32_to_bf16`:
//! 0x7F7FFFFF has lsb = 1 and lo = 0xFFFF, so the carry makes hi + carry = 0x7F80. The
//! other operations (`bf16_add.rs`, `rmsnorm.rs`, the product) convert zeros, subnormal and
//! normal numbers and ±inf, and the product and RMSNorm NaN: the default 0xFFC00000 or (the
//! product) a widened BF16 NaN with its quiet bit set, both with lo = 0, so there is no carry
//! either. (Only
//! patterns from 0xFFFF8000 on, NaNs with every fraction bit of the high half set and
//! lo >= 0x8000, would carry past 0xFFFF; none is converted.)

use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::range::{self, checked_value};

#[repr(C)]
pub struct EpilogueCols<T> {
    /// bits >> 17, one 16-bit limb. **Proof helper**.
    pub h: [T; 1],
    /// (bits >> 16) & 1. **Reference value** (`(u >> 16) & 1` in `f32_to_bf16`).
    pub lsb: T,
    /// bits & 0xFFFF, one 16-bit limb. **Proof helper**.
    pub lo: [T; 1],
    /// 1 iff lo + rounding_bias >= 2^16: the carry into bit 16. **Proof helper**.
    pub carry: T,
    /// (lo + rounding_bias) mod 2^16, one 16-bit limb. **Proof helper**.
    pub rest: [T; 1],
}

/// `fp32_to_bf16_rne(bits)` for an FP32 pattern `bits` < 2^32: returns the BF16
/// pattern.
///
/// No wrap-around: (2h + lsb)·2^16 + lo < 2^34 and lo + rounding_bias < 2^17.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &EpilogueCols<AB::Var>, bits: AB::Expr) -> AB::Expr {
    eval_split::<AB>(builder, c, bits).0
}

/// `eval`, and the halves of the pattern it splits: (the BF16 pattern, bits >> 16, bits & 0xFFFF).
/// For `bits` < 2^32 the halves are the pattern's: lo is one 16-bit limb, so hi = (bits - lo) / 2^16
/// is below 2^16 too. A commitment holds an FP32 value as these two, the low half first.
pub fn eval_split<AB: InteractionBuilder>(builder: &mut AB, c: &EpilogueCols<AB::Var>, bits: AB::Expr) -> (AB::Expr, AB::Expr, AB::Expr) {
    // hi = bits >> 16 = 2h + lsb, lo = bits & 0xFFFF
    builder.assert_bool(c.lsb);
    let h = checked_value::<AB>(builder, &c.h, 16);
    let lo = checked_value::<AB>(builder, &c.lo, 16);
    let hi = h * AB::Expr::TWO + c.lsb;
    builder.assert_eq(bits, hi.clone() * AB::Expr::from_u32(1 << 16) + lo.clone());

    // rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    let rounding_bias = AB::Expr::from_u32(0x7FFF) + c.lsb;

    // (bits + rounding_bias) >> 16 = hi + carry
    builder.assert_bool(c.carry);
    let rest = checked_value::<AB>(builder, &c.rest, 16);
    builder.assert_eq(lo.clone() + rounding_bias, AB::Expr::from_u32(1 << 16) * c.carry + rest);
    (hi.clone() + c.carry, hi, lo)
}

// ---------------------------------------------------------------- witness

/// The PoC's `f32_to_bf16` of one FP32 pattern.
pub fn fp32_to_bf16_rne(bits: u32) -> u16 {
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias) >> 16) & 0xFFFF) as u16
}

/// Fills the columns for an FP32 pattern and returns the BF16 pattern.
pub fn fill<F: Field>(c: &mut EpilogueCols<F>, bits: u32) -> u16 {
    let (lo, lsb) = (bits & 0xFFFF, (bits >> 16) & 1);
    let sum = lo + 0x7FFF + lsb;
    range::fill(&mut c.h, (bits >> 17) as i64);
    c.lsb = F::from_u32(lsb);
    range::fill(&mut c.lo, lo as i64);
    c.carry = F::from_u32(sum >> 16);
    range::fill(&mut c.rest, (sum & 0xFFFF) as i64);
    fp32_to_bf16_rne(bits)
}
