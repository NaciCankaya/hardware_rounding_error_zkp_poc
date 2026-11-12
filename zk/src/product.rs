//! Step 1 of the reference: `product(a_bits, b_bits)`.
//!
//! Python: decode both operands, then signs XOR, exponents add, significands multiply
//! as integers. The product is not normalised: `raw_sig` lies in [2^14, 2^16), or is 0
//! if either operand is zero. Constraints: the operands are decoded by `decode.rs`;
//! `raw_sig` is a column equal to `sig_a * sig_b`; `sign` and `raw_exp` are expressions.

use p3_lookup::InteractionBuilder;

use crate::decode::{self, Bf16Cols, OutOfScope};
use crate::gadgets::xor;

/// Python `Product`: value = (-1)^sign * raw_sig * 2^(raw_exp - 14).
#[derive(Clone, Debug)]
pub struct Product<E> {
    pub sign: E,
    /// `exp_a + exp_b`, in [-80, 80] (unused for a zero product).
    pub raw_exp: E,
    /// `sig_a * sig_b`, in {0} ∪ [2^14, 2^16).
    pub raw_sig: E,
}

#[repr(C)]
pub struct ProductCols<T> {
    /// The operand `a_bits`.
    pub a: Bf16Cols<T>,
    /// The operand `b_bits`.
    pub b: Bf16Cols<T>,
    /// `sig_a * sig_b`. **Reference value** (Python `Product.raw_sig`). A column rather
    /// than an expression to keep the alignment constraints at degree 3.
    pub raw_sig: T,
}

/// Python `product(a_bits, b_bits)`. Returns the two bit patterns and the product.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &ProductCols<AB::Var>) -> (AB::Expr, AB::Expr, Product<AB::Expr>) {
    // sa, ea, ma = decode_bf16(a_bits); sb, eb, mb = decode_bf16(b_bits)
    let (a_bits, a) = decode::eval_bf16::<AB>(builder, &c.a);
    let (b_bits, b) = decode::eval_bf16::<AB>(builder, &c.b);
    // Product(sa ^ sb, ea + eb, ma * mb)
    builder.assert_eq(c.raw_sig, a.sig.clone() * b.sig.clone());
    let p = Product { sign: xor::<AB>(a.sign, b.sign), raw_exp: a.exp + b.exp, raw_sig: c.raw_sig.into() };
    (a_bits, b_bits, p)
}

// ---------------------------------------------------------------- witness

/// Fills the columns and returns the product (sign, raw_exp, raw_sig).
pub fn fill<F: p3_field::Field>(c: &mut ProductCols<F>, a_bits: u16, b_bits: u16) -> Result<(i64, i64, i64), OutOfScope> {
    let (sa, ea, ma) = decode::fill_bf16(&mut c.a, a_bits)?;
    let (sb, eb, mb) = decode::fill_bf16(&mut c.b, b_bits)?;
    c.raw_sig = crate::gadgets::fill::fe(ma * mb);
    Ok((sa ^ sb, ea + eb, ma * mb))
}
