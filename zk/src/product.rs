//! Step 1 of the block FMA (`air.rs`): the product of two BF16 operands (the emulator's
//! product loop in `hw_block_fma_pre`).
//!
//! Decode both operands, then signs XOR, exponents add, significands multiply
//! as integers. The product is not normalised. With the emulator's `extract_parts`
//! (`decode.rs`) every operand pattern decodes: `raw_exp` lies in [-252, 256] (-126 - 126
//! to 128 + 128), and `raw_sig` in [2^14, 2^16) for two normal operands, below 2^15 if one
//! is subnormal or NaN (7-bit significand), 0 if one is ±0 or ±inf. Constraints: the
//! operands are decoded by `decode.rs`; `raw_sig` is a column equal to `sig_a * sig_b`;
//! `sign` and `raw_exp` are expressions.

use p3_lookup::InteractionBuilder;

use crate::decode::{self, Bf16Cols};
use crate::gadgets::xor;

/// A product, the emulator's `prod_signs[i]`, `raw_exps[i]` and `raw_sigs[i]`:
/// value = (-1)^sign * raw_sig * 2^(raw_exp - 14).
#[derive(Clone, Debug)]
pub struct Product<E> {
    pub sign: E,
    /// `exp_a + exp_b`, in [-252, 256] (unused for a zero product).
    pub raw_exp: E,
    /// `sig_a * sig_b`, below 2^16, 0 for a zero product.
    pub raw_sig: E,
}

#[repr(C)]
pub struct ProductCols<T> {
    /// The operand `a_bits`.
    pub a: Bf16Cols<T>,
    /// The operand `b_bits`.
    pub b: Bf16Cols<T>,
    /// `sig_a * sig_b`. **Reference value** (the emulator's `raw_sigs[i]`). A column rather
    /// than an expression to keep the alignment constraints at degree 3.
    pub raw_sig: T,
}

/// The product of `a_bits` and `b_bits`. Returns the two bit patterns and the product.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &ProductCols<AB::Var>) -> (AB::Expr, AB::Expr, Product<AB::Expr>) {
    // sa, ea, ma = extract_parts(a_bits); sb, eb, mb = extract_parts(b_bits)
    let (a_bits, a) = decode::eval_parts::<AB>(builder, &c.a);
    let (b_bits, b) = decode::eval_parts::<AB>(builder, &c.b);
    // Product(sa ^ sb, ea + eb, ma * mb)
    builder.assert_eq(c.raw_sig, a.sig.clone() * b.sig.clone());
    let p = Product { sign: xor::<AB>(a.sign, b.sign), raw_exp: a.exp + b.exp, raw_sig: c.raw_sig.into() };
    (a_bits, b_bits, p)
}

// ---------------------------------------------------------------- witness

/// Fills the columns and returns the product (sign, raw_exp, raw_sig).
pub fn fill<F: p3_field::Field>(c: &mut ProductCols<F>, a_bits: u16, b_bits: u16) -> (i64, i64, i64) {
    let (sa, ea, ma) = decode::fill_parts(&mut c.a, a_bits);
    let (sb, eb, mb) = decode::fill_parts(&mut c.b, b_bits);
    c.raw_sig = crate::gadgets::fill::fe(ma * mb);
    (sa ^ sb, ea + eb, ma * mb)
}
