//! Step 2 of the reference: `max_exponent(acc, prods)`.
//!
//! Python: the largest exponent among the non-zero products (`raw_exp`) and the
//! non-zero accumulator (`exp`). Constraints, per term t:
//!   * `nz_t` = 1 iff the term is non-zero (Python's `if p.raw_sig` / `if acc_sig`);
//!   * the distance `d_t = max_exp - exp_t` (0 for a zero term) lies in [0, 2^8), so
//!     `max_exp >= exp_t`. That range comes from the lookup of d in the `Pow2` table,
//!     which `align.rs` makes for every term (`table::lookup_pow2`);
//!
//! and one selector `is_max` picks a non-zero term with `d = 0`, so `max_exp` is
//! attained. If every term is zero, `all_zero` replaces the selector: `max_exp` is then
//! unused (all distances are 0 and the sum is 0).
//!
//! The distances are what alignment needs (Python: `shift = raw_exp - max_exp + 11`),
//! so `align.rs` reads `d` from here.
//!
//! The Python sentinel (-200) never matters in scope: every non-zero exponent is >= -126.

use p3_air::AirBuilder;
use p3_field::Field;

use crate::air::NFMA;
use crate::decode::Decoded;
use crate::gadgets::fill::{fe, nonzero};
use crate::gadgets::is_nonzero;
use crate::product::Product;

/// The relation of one term (a product or the accumulator) to `max_exp`.
#[repr(C)]
pub struct TermCols<T> {
    /// 1 iff the term is non-zero (its significand is non-zero). **Proof helper**
    /// (Python's `if p.raw_sig` / `if acc_sig`).
    pub nz: T,
    /// 1 / significand, or anything for a zero term. **Proof helper** for `nz`.
    pub nz_inv: T,
    /// Distance `d = max_exp - exponent`, 0 for a zero term, in [0, 2^8).
    /// **Reference value**: Python's alignment shift is `11 - d` for a product and
    /// `2 - d` for the accumulator. Its range also proves `max_exp >= exponent`.
    pub d: T,
    /// 1 for the one term whose exponent is `max_exp`. **Proof helper**.
    pub is_max: T,
}

#[repr(C)]
pub struct MaxExponentCols<T> {
    /// The alignment reference. **Reference value** (Python `max_exp`, `m` in `block_fma`).
    pub max_exp: T,
    /// 1 iff every term is zero (Python: the maximum stays at the sentinel -200).
    /// **Proof helper**.
    pub all_zero: T,
    pub acc: TermCols<T>,
    pub prods: [TermCols<T>; NFMA],
}

/// Python `max_exponent(acc, prods)`.
pub fn eval<AB: AirBuilder>(
    builder: &mut AB,
    c: &MaxExponentCols<AB::Var>,
    acc: &Decoded<AB::Expr>,
    prods: &[Product<AB::Expr>],
) {
    let terms = core::iter::once((&c.acc, acc.exp.clone(), acc.sig.clone()))
        .chain(c.prods.iter().zip(prods).map(|(t, p)| (t, p.raw_exp.clone(), p.raw_sig.clone())));

    builder.assert_bool(c.all_zero);
    let mut n_max = AB::Expr::from(c.all_zero);
    for (t, exp, sig) in terms {
        is_nonzero::<AB>(builder, sig, t.nz, t.nz_inv);
        // d = max_exp - exp for a non-zero term; d < 2^8 (align.rs) => max_exp >= exp
        builder.assert_eq(t.d, (AB::Expr::from(c.max_exp) - exp) * t.nz);
        // the selected term is non-zero and attains the maximum
        builder.assert_bool(t.is_max);
        builder.when(t.is_max).assert_one(t.nz);
        builder.when(t.is_max).assert_zero(t.d);
        builder.when(c.all_zero).assert_zero(t.nz);
        n_max += t.is_max.into();
    }
    builder.assert_one(n_max); // exactly one selected term, or all_zero
}

// ---------------------------------------------------------------- witness

/// Python `max_exponent` over terms (exponent, significand), the accumulator first.
/// Returns (max_exp, index of the first term attaining it), or None if every term is
/// zero.
pub fn max_exponent(terms: &[(i64, i64)]) -> Option<(i64, usize)> {
    let mut best: Option<(i64, usize)> = None;
    for (i, &(exp, sig)) in terms.iter().enumerate() {
        if sig != 0 && best.is_none_or(|(b, _)| exp > b) {
            best = Some((exp, i));
        }
    }
    best
}

/// Fills the columns for the accumulator and the products, each given as
/// (exponent, significand). Returns max_exp (0 if every term is zero).
pub fn fill<F: Field>(c: &mut MaxExponentCols<F>, acc: (i64, i64), prods: &[(i64, i64)]) -> i64 {
    let terms: Vec<(i64, i64)> = core::iter::once(acc).chain(prods.iter().copied()).collect();
    let max = max_exponent(&terms);
    let max_exp = max.map_or(0, |(e, _)| e);
    c.max_exp = fe(max_exp);
    c.all_zero = F::from_bool(max.is_none());
    let cols = core::iter::once(&mut c.acc).chain(c.prods.iter_mut());
    for (i, (t, &(exp, sig))) in cols.zip(&terms).enumerate() {
        (t.nz, t.nz_inv) = nonzero(sig);
        t.d = fe(if sig != 0 { max_exp - exp } else { 0 });
        t.is_max = F::from_bool(max.is_some_and(|(_, j)| i == j));
    }
    max_exp
}
