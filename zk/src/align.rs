//! Step 3 of the block FMA (`air.rs`): the emulator's `align_raw_product` and `align_fp32`.
//!
//! Each places a term in the 27-bit window, truncating toward zero, and returns the
//! signed value. With the distance `d = max_exp - exponent` from `max_exponent.rs`, every
//! branch of both functions computes
//!     v = floor(sig * 2^shift / 2^d),   returned as -v if sign else v,
//! with `shift = SHIFT_CONST = 11` for a product (`raw_sig` < 2^16, whatever its leading
//! bit: subnormal and NaN operands give products below 2^15) and `PARAM_NEAB = 2` for the
//! accumulator (`sig` < 2^24, whatever its leading bit: the emulator places it as if at bit
//! 23, also for a subnormal or NaN accumulator, whose significand lies below 2^23), for
//! every d in [0, 508]:
//!   * `align_raw_product`, `shift = 11 - d`: if `shift >= 0` the left shift
//!     `sig << (11 - d)`, exact; else the right shift `sig >> (d - 11)`, truncating. Its
//!     early `return 0`s, `shift + msb < 0` and `trunc > msb` (msb the leading bit of
//!     `raw_sig`), both mean `raw_sig < 2^(msb+1) <= 2^(d - 11)`: the floor is 0 there too;
//!   * `align_fp32`, `lsb_pos = 2 - d`: if `lsb_pos >= 0` the left shift `sig << (2 - d)`;
//!     else the right shift `sig >> (d - 2)`. Its early `return 0`s, `msb_pos = 25 - d < 0`
//!     and `trunc = d - 2 >= 24`, both mean d >= 26, where `sig * 4 < 2^26 <= 2^d`: the
//!     floor is 0 there too;
//!   * a zero significand (±0, ±inf, a zero product) returns 0 = the floor;
//!   * `v &= WINDOW_MASK` never changes v, since sig * 2^shift < 2^27 (2^16 * 2^11 and
//!     2^24 * 2^2).
//!
//! The early returns come before any shift, so the emulator never shifts by d >= 32.
//!
//! Constraints: (d, 2^d, dropped) is looked up in the `Pow2` table (`table.rs`), which
//! also proves 0 <= d < 2^9 for `max_exponent.rs`. If d < 32, `sig * 2^shift = v * 2^d + r`
//! with `0 <= r < 2^d` (division with remainder, which determines v); if d >= 32 the term
//! is dropped, v = 0 (the floor is 0: sig * 2^shift < 2^27). The values v, r and
//! 2^d - 1 - r are range-checked below 2^32, two 16-bit limbs (`range.rs`).

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::decode::Decoded;
use crate::gadgets::fill::fe;
use crate::gadgets::{not, signed};
use crate::product::Product;
use crate::range::{self, checked_value, num_limbs, range_check};
use crate::table::{DROPPED_FROM, lookup_pow2};

pub const SHIFT_PROD: u64 = 11; // the emulator's SHIFT_CONST
pub const SHIFT_ACC: u64 = 2; // the emulator's PARAM_NEAB
// v and r lie below 2^27 (the window). Checked below 2^32, two full limbs: that suffices
// for v * 2^d + r not to wrap around. 2^d - 1 - r < 2^31 with d < 32, and the same bound
// excludes a negative difference, which modulo p lies far above 2^32 (`range.rs`).
pub const V_BITS: usize = 32;
pub const R_BITS: usize = 32;
pub const SLACK_BITS: usize = 32;

/// Alignment of one term. The distance d comes from `max_exponent::TermCols`.
#[repr(C)]
pub struct AlignCols<T> {
    /// 1 iff d >= 32: the term falls entirely below the window and v = 0. **Proof
    /// helper** (the emulator: one of the early `return 0`s).
    pub dropped: T,
    /// 2^d, or 0 if d >= 32. **Proof helper**: the divisor in the alignment equation.
    pub pow: T,
    /// |v|, the aligned and truncated magnitude, in 16-bit limbs; in [0, 2^27).
    /// **Reference value** (`aligned` in `align_raw_product` / `align_fp32`).
    pub v_limbs: [T; num_limbs(V_BITS)],
    /// The bits cut off by the truncation, r = sig * 2^shift - v * 2^d, in 16-bit limbs.
    /// **Proof helper**.
    pub r_limbs: [T; num_limbs(R_BITS)],
    /// 2^d - 1 - r in 16-bit limbs. **Proof helper**: proves r < 2^d.
    pub slack_limbs: [T; num_limbs(SLACK_BITS)],
}

/// The emulator's `align_raw_product`: returns the signed aligned value.
pub fn eval_product<AB: InteractionBuilder>(
    builder: &mut AB,
    c: &AlignCols<AB::Var>,
    p: &Product<AB::Expr>,
    d: AB::Var,
) -> AB::Expr {
    let v = eval_magnitude::<AB>(builder, c, p.raw_sig.clone(), d, SHIFT_PROD);
    signed::<AB>(p.sign.clone(), v)
}

/// The emulator's `align_fp32`: returns the signed aligned value.
pub fn eval_accumulator<AB: InteractionBuilder>(
    builder: &mut AB,
    c: &AlignCols<AB::Var>,
    acc: &Decoded<AB::Expr>,
    d: AB::Var,
) -> AB::Expr {
    let v = eval_magnitude::<AB>(builder, c, acc.sig.clone(), d, SHIFT_ACC);
    signed::<AB>(acc.sign.clone(), v)
}

/// |v| = floor(sig * 2^shift / 2^d), or 0 if d >= 32.
///
/// No wrap-around: sig * 2^shift < 2^27 and v * 2^d + r < 2^32 * 2^31 + 2^32 < p, both
/// non-negative.
fn eval_magnitude<AB: InteractionBuilder>(
    builder: &mut AB,
    c: &AlignCols<AB::Var>,
    sig: AB::Expr,
    d: AB::Var,
    shift: u64,
) -> AB::Expr {
    // pow = 2^d if d < 32; dropped = (d >= 32)
    lookup_pow2::<AB>(builder, d.into(), c.pow.into(), c.dropped.into());

    let v = checked_value::<AB>(builder, &c.v_limbs, V_BITS);
    let r = checked_value::<AB>(builder, &c.r_limbs, R_BITS);

    // In the window: sig * 2^shift = v * 2^d + r  with  0 <= r < 2^d.
    builder
        .when(not::<AB>(c.dropped))
        .assert_eq(sig * AB::Expr::from_u64(1 << shift), v.clone() * c.pow + r.clone());
    range_check::<AB>(builder, (c.pow - AB::Expr::ONE - r.clone()) * not::<AB>(c.dropped), &c.slack_limbs, SLACK_BITS);

    // Below the window: nothing survives.
    builder.when(c.dropped).assert_zero(v.clone());
    builder.when(c.dropped).assert_zero(r);
    v
}

// ---------------------------------------------------------------- witness

/// Fills the columns for a term (sign, sig) at distance d and returns the signed v.
pub fn fill<F: Field>(c: &mut AlignCols<F>, sign: i64, sig: i64, d: i64, shift: u64) -> i64 {
    let dropped = d >= DROPPED_FROM as i64;
    let (v, r) = if dropped { (0, 0) } else { ((sig << shift) >> d, (sig << shift) & ((1 << d) - 1)) };
    c.dropped = F::from_bool(dropped);
    c.pow = if dropped { F::ZERO } else { fe(1 << d) };
    range::fill(&mut c.v_limbs, v);
    range::fill(&mut c.r_limbs, r);
    range::fill(&mut c.slack_limbs, if dropped { 0 } else { (1 << d) - 1 - r });
    if sign == 1 { -v } else { v }
}
