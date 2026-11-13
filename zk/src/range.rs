//! Range checks by lookup: a value is split into 16-bit limbs, and every
//! limb is looked up on the bus `RANGE` in the table 0..2^16 (`table.rs`).
//!
//! A check of a difference of small integers below 2^32 or less also proves it non-negative:
//! a negative one is p minus a small number modulo the Goldilocks prime p ~ 2^64, far above
//! 2^32, so no limbs represent it.

use p3_field::PrimeCharacteristicRing;
use p3_lookup::{Count, InteractionBuilder};

use crate::table::RANGE;

pub const LIMB_BITS: usize = 16;

/// The number of limbs of a value of `bits` bits.
pub const fn num_limbs(bits: usize) -> usize {
    bits.div_ceil(LIMB_BITS)
}

/// `Σ limbs[i] * 2^(16i)`
pub fn limbs_value<AB: p3_air::AirBuilder>(limbs: &[AB::Var]) -> AB::Expr {
    limbs
        .iter()
        .enumerate()
        .fold(AB::Expr::ZERO, |acc, (i, &l)| acc + AB::Expr::from(l) * AB::Expr::from_u64(1 << (LIMB_BITS * i)))
}

/// 0 <= x < 2^bits: x equals the value of its limbs (`checked_value`).
pub fn range_check<AB: InteractionBuilder>(builder: &mut AB, x: AB::Expr, limbs: &[AB::Var], bits: usize) {
    let value = checked_value::<AB>(builder, limbs, bits);
    builder.assert_eq(x, value);
}

/// The value of the limbs, which lies in [0, 2^bits): each limb is looked up in 0..2^16,
/// and a top limb of w < 16 bits also as limb * 2^(16 - w), which proves limb < 2^w.
/// Sound for bits < 64: the limb sum is then an integer below p.
pub fn checked_value<AB: InteractionBuilder>(builder: &mut AB, limbs: &[AB::Var], bits: usize) -> AB::Expr {
    debug_assert!(bits < 64 && limbs.len() == num_limbs(bits));
    for &l in limbs {
        RANGE.lookup_key(builder, [l], Count::bounded(AB::Expr::ONE, 1));
    }
    let top = bits - LIMB_BITS * (limbs.len() - 1);
    if top < LIMB_BITS {
        let shifted = AB::Expr::from(*limbs.last().unwrap()) * AB::Expr::from_u64(1 << (LIMB_BITS - top));
        RANGE.lookup_key(builder, [shifted], Count::bounded(AB::Expr::ONE, 1));
    }
    limbs_value::<AB>(limbs)
}

/// Fills the limbs of x, 0 <= x < 2^(16·limbs.len()).
pub fn fill<F: PrimeCharacteristicRing>(limbs: &mut [F], x: i64) {
    debug_assert!(x >= 0 && (x as u64) >> (LIMB_BITS * limbs.len()) == 0);
    for (i, l) in limbs.iter_mut().enumerate() {
        *l = F::from_u64((x as u64 >> (LIMB_BITS * i)) & ((1 << LIMB_BITS) - 1));
    }
}
