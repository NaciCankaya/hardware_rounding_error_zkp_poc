//! Step 2 of the block FMA (`air.rs`): `max_exp` of the accumulator and the products.
//!
//! The emulator (`hw_block_fma_pre`) starts from -200 and raises it to the exponent of
//! every non-zero product (`raw_exp`) and of the non-zero accumulator (`exp`) above it:
//!     max_exp = max(-200, exponents of the non-zero terms).
//! Its `if (max_exp < -200) return 0` never fires. Constraints, per term t:
//!   * `nz_t` = 1 iff the term is non-zero (the emulator's tests of `raw_sigs[i]` / `sig`);
//!   * the distance `d_t = max_exp - exp_t` (0 for a zero term) lies in [0, 2^9), so
//!     `max_exp >= exp_t`. That range comes from the lookup of d in the `Pow2` table,
//!     which `align.rs` makes for every term (`table::lookup_pow2`);
//!
//! and for the floor -200 a term of its own that is always there: `floor_d = max_exp + 200`
//! is range-checked (one 16-bit limb), so `max_exp >= -200`. One selector picks what
//! attains `max_exp`: `is_max` on a non-zero term with d = 0, or `is_floor` with
//! `max_exp = -200`. So `max_exp` is at least every candidate and equal to one of them.
//! If every term is zero, the floor is selected and the sum is 0 (result +0).
//!
//! Ranges: a product's exponent lies in [-252, 256] (`product.rs`), a non-zero
//! accumulator's in [-126, 128], so `max_exp` in [-200, 256], an integer, and every
//! distance is at most 256 + 252 = 508 < 2^9. The equation of d holds over the integers:
//! both sides lie far below p in absolute value.
//!
//! When the floor attains the maximum (the accumulator ±0 or ±inf, no product above
//! 2^-200), the result always underflows to +0 (`normalise.rs`: the biased exponent is at
//! most -200 + 31 - 25 + 127 < 0).
//!
//! The distances are what alignment needs (`align_raw_product`'s `shift` is
//! `raw_exp - max_exp + SHIFT_CONST` = 11 - d), so `align.rs` reads `d` from here.

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::air::NFMA;
use crate::decode::Decoded;
use crate::gadgets::fill::{fe, nonzero};
use crate::gadgets::is_nonzero;
use crate::product::Product;
use crate::range::{self, range_check};

/// The emulator's initial `max_exp`.
pub const FLOOR: i64 = -200;
/// max_exp + 200 <= 456, checked below 2^16 (one limb).
pub const FLOOR_D_BITS: usize = 16;

/// The relation of one term (a product or the accumulator) to `max_exp`.
#[repr(C)]
pub struct TermCols<T> {
    /// 1 iff the term is non-zero (its significand is non-zero). **Proof helper**
    /// (the emulator's tests of `raw_sigs[i]` / `sig`).
    pub nz: T,
    /// 1 / significand, or anything for a zero term. **Proof helper** for `nz`.
    pub nz_inv: T,
    /// Distance `d = max_exp - exponent`, 0 for a zero term, in [0, 2^9).
    /// **Reference value**: the emulator's `shift` is `11 - d` for a product and
    /// `lsb_pos` is `2 - d` for the accumulator. Its range also proves `max_exp >= exponent`.
    pub d: T,
    /// 1 for the one term whose exponent is `max_exp`. **Proof helper**.
    pub is_max: T,
}

#[repr(C)]
pub struct MaxExponentCols<T> {
    /// The alignment reference. **Reference value** (`max_exp` in `hw_block_fma_pre`).
    pub max_exp: T,
    /// 1 iff no non-zero term lies above -200: `max_exp` stays the emulator's initial -200.
    /// **Proof helper** (the selector of the floor).
    pub is_floor: T,
    /// `max_exp + 200`, one 16-bit limb. **Proof helper**: proves `max_exp >= -200`.
    pub floor_d: [T; 1],
    pub acc: TermCols<T>,
    pub prods: [TermCols<T>; NFMA],
}

/// The emulator's `max_exp` of the accumulator and the products, with its floor -200.
pub fn eval<AB: InteractionBuilder>(
    builder: &mut AB,
    c: &MaxExponentCols<AB::Var>,
    acc: &Decoded<AB::Expr>,
    prods: &[Product<AB::Expr>],
) {
    let terms = core::iter::once((&c.acc, acc.exp.clone(), acc.sig.clone()))
        .chain(c.prods.iter().zip(prods).map(|(t, p)| (t, p.raw_exp.clone(), p.raw_sig.clone())));

    // max_exp = -200, then raised by the terms: max_exp >= -200, and = -200 if the floor is selected
    let floor_d = AB::Expr::from(c.max_exp) + AB::Expr::from_u64(FLOOR.unsigned_abs());
    range_check::<AB>(builder, floor_d.clone(), &c.floor_d, FLOOR_D_BITS);
    builder.assert_bool(c.is_floor);
    builder.when(c.is_floor).assert_zero(floor_d);
    let mut n_max = AB::Expr::from(c.is_floor);
    for (t, exp, sig) in terms {
        is_nonzero::<AB>(builder, sig, t.nz, t.nz_inv);
        // d = max_exp - exp for a non-zero term; d < 2^9 (align.rs) => max_exp >= exp
        builder.assert_eq(t.d, (AB::Expr::from(c.max_exp) - exp) * t.nz);
        // the selected term is non-zero and attains the maximum
        builder.assert_bool(t.is_max);
        builder.when(t.is_max).assert_one(t.nz);
        builder.when(t.is_max).assert_zero(t.d);
        n_max += t.is_max.into();
    }
    builder.assert_one(n_max); // exactly one selected term, or the floor
}

// ---------------------------------------------------------------- witness

/// The emulator's `max_exp` over terms (exponent, significand), the accumulator first:
/// max(-200, exponents of the non-zero terms). Returns it and the first term attaining
/// it, or None if the floor does (the emulator raises `max_exp` only for a term above it).
pub fn max_exponent(terms: &[(i64, i64)]) -> (i64, Option<usize>) {
    let mut best = (FLOOR, None);
    for (i, &(exp, sig)) in terms.iter().enumerate() {
        if sig != 0 && exp > best.0 {
            best = (exp, Some(i));
        }
    }
    best
}

/// Fills the columns for the accumulator and the products, each given as
/// (exponent, significand). Returns max_exp.
pub fn fill<F: Field>(c: &mut MaxExponentCols<F>, acc: (i64, i64), prods: &[(i64, i64)]) -> i64 {
    let terms: Vec<(i64, i64)> = core::iter::once(acc).chain(prods.iter().copied()).collect();
    let (max_exp, at) = max_exponent(&terms);
    c.max_exp = fe(max_exp);
    c.is_floor = F::from_bool(at.is_none());
    range::fill(&mut c.floor_d, max_exp - FLOOR);
    let cols = core::iter::once(&mut c.acc).chain(c.prods.iter_mut());
    for (i, (t, &(exp, sig))) in cols.zip(&terms).enumerate() {
        (t.nz, t.nz_inv) = nonzero(sig);
        t.d = fe(if sig != 0 { max_exp - exp } else { 0 });
        t.is_max = F::from_bool(at == Some(i));
    }
    max_exp
}
