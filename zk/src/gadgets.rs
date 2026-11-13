//! Small constraint gadgets shared by the block FMA AIR.
//!
//! Every gadget is an integer statement. Its soundness argument (no wrap-around modulo
//! the Goldilocks prime p ~ 2^64) is given next to it.

use p3_air::AirBuilder;
use p3_field::PrimeCharacteristicRing;

/// `Σ bits[i] * 2^i`
pub fn bits_value<AB: AirBuilder>(bits: &[AB::Var]) -> AB::Expr {
    bits.iter()
        .enumerate()
        .fold(AB::Expr::ZERO, |acc, (i, &b)| acc + AB::Expr::from(b) * AB::Expr::from_u64(1 << i))
}

/// nz = 1 if x != 0, nz = 0 if x == 0 (inv is a hint for 1/x).
pub fn is_nonzero<AB: AirBuilder>(builder: &mut AB, x: AB::Expr, nz: AB::Var, inv: AB::Var) {
    builder.assert_bool(nz);
    builder.assert_zero(not::<AB>(nz) * x.clone()); // x != 0  =>  nz = 1
    builder.when(nz).assert_one(x * inv); //            nz = 1  =>  x != 0
}

pub fn not<AB: AirBuilder>(v: AB::Var) -> AB::Expr {
    AB::Expr::ONE - v
}

/// x XOR y for bits x, y
pub fn xor<AB: AirBuilder>(x: AB::Expr, y: AB::Expr) -> AB::Expr {
    x.clone() + y.clone() - AB::Expr::TWO * x * y
}

/// (-1)^s * v for a sign bit s
pub fn signed<AB: AirBuilder>(s: AB::Expr, v: AB::Expr) -> AB::Expr {
    (AB::Expr::ONE - s * AB::Expr::TWO) * v
}

/// Helpers for filling the columns of these gadgets in a witness.
pub mod fill {
    use p3_field::{Field, PrimeCharacteristicRing};

    /// An integer as a field element.
    pub fn fe<F: PrimeCharacteristicRing>(x: i64) -> F {
        if x >= 0 { F::from_u64(x as u64) } else { -F::from_u64(x.unsigned_abs()) }
    }

    /// (nz, nz_inv) for `is_nonzero`.
    pub fn nonzero<F: Field>(x: i64) -> (F, F) {
        if x == 0 { (F::ZERO, F::ZERO) } else { (F::ONE, fe::<F>(x).inverse()) }
    }
}
