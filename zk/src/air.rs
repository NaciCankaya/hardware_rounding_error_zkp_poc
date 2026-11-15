//! One H100 BF16 block FMA as AIR constraints: one trace row = one call of the emulator's
//! `hw_block_fma_pre` (`emulator/tc_emulator.py`), on every input: every BF16 pattern
//! (`extract_parts`) and every accumulator pattern (`fp32_parts`), a floor of -200 for the
//! maximum exponent, and results that underflow to +0 or overflow to ±inf
//! (`fixed_to_fp32_trunc`). `eval_block_fma` constrains one row and returns its input and
//! output bit patterns; the K-walk AIR (`hidden.rs`) chains the rows of a K-walk and sends
//! the operands on the bus, and so do FlashAttention's (`fa2.rs`).
//!
//! `eval_block_fma` follows `hw_block_fma_pre` step by step; each step is one module:
//!
//! | Emulator                        | Rust                                   |
//! |---------------------------------|----------------------------------------|
//! | `fp32_parts` (accumulator)      | `decode::eval_acc`                     |
//! | `extract_parts` (operands)      | `decode::eval_parts`                   |
//! | the product loop (step 1)       | `product::eval` (decodes a and b)      |
//! | the `max_exp` loop (step 2)     | `max_exponent::eval`                   |
//! | `align_fp32` (step 3a)          | `align::eval_accumulator`              |
//! | `align_raw_product` (step 3b)   | `align::eval_product`                  |
//! | `sum += ...` (step 4)           | here                                   |
//! | `fixed_to_fp32_trunc` (step 5)  | `normalise::eval`                      |
//!
//! Every column is documented as one of:
//!   * **Reference value**: a value the emulator, the PoC or the MUFU.RSQ model (`mufu.rs`)
//!     also computes (named there where it has a name), possibly in binary;
//!   * **Proof helper**: exists only so the constraints can express a step (inverses,
//!     slack values of range checks, factors that keep the degree at 3, ...).
//!
//! Design: Goldilocks field (p ~ 2^64), so every intermediate is a plain integer;
//! range checks and functions by lookup into tables (`range.rs`, `table.rs`); max
//! constraint degree 3.

use p3_lookup::InteractionBuilder;

use crate::align::{self, AlignCols};
use crate::decode::{self, AccCols};
use crate::max_exponent::{self, MaxExponentCols};
use crate::normalise::{self, NormaliseCols};
use crate::product::{self, ProductCols};

pub const NFMA: usize = 16; // products per block FMA (H100)

/// One trace row: the columns of each step, in the order of `hw_block_fma_pre`.
#[repr(C)]
pub struct BlockFmaCols<T> {
    /// `acc = fp32_parts(acc_bits)`, every pattern.
    pub acc_in: AccCols<T>,
    /// Step 1: `prods[i] = product(a_bits[i], b_bits[i])`, including the operands.
    pub prods: [ProductCols<T>; NFMA],
    /// Step 2: `m`, the emulator's `max_exp` of `acc` and `prods`.
    pub max_exponent: MaxExponentCols<T>,
    /// Step 3a: `aligned_acc = align_fp32(acc, m)`.
    pub align_acc: AlignCols<T>,
    /// Step 3b: `aligned[i] = align_raw_product(prods[i], m)`.
    pub align_prods: [AlignCols<T>; NFMA],
    /// Step 5: `acc_out = fixed_to_fp32_trunc(total, m)`.
    pub normalise: NormaliseCols<T>,
}

pub const NUM_COLS: usize = core::mem::size_of::<BlockFmaCols<u8>>();

/// The bit patterns a block FMA row reads and produces.
pub struct BlockFmaIo<E> {
    /// `acc_bits` (FP32).
    pub acc_in: E,
    /// `a_bits[0..16]` (BF16).
    pub a: Vec<E>,
    /// `b_bits[0..16]` (BF16).
    pub b: Vec<E>,
    /// The result (FP32).
    pub acc_out: E,
}

/// Constrains `row` to be one call of `hw_block_fma_pre`, following it step by step.
/// Returns the input and output bit patterns, which the caller binds to its statement
/// (`hidden::HiddenKWalkAir`: the chain and the bus).
pub fn eval_block_fma<AB: InteractionBuilder>(builder: &mut AB, row: &BlockFmaCols<AB::Var>) -> BlockFmaIo<AB::Expr> {
    let m = row.max_exponent.max_exp;

    // acc = fp32_parts(acc_bits)
    let (acc_bits, acc) = decode::eval_acc::<AB>(builder, &row.acc_in);

    // prods = [product(a, b) for a, b in zip(a_bits, b_bits)]
    let (mut a_bits, mut b_bits, mut prods) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..NFMA {
        let (a, b, p) = product::eval::<AB>(builder, &row.prods[i]);
        a_bits.push(a);
        b_bits.push(b);
        prods.push(p);
    }

    // m = max_exp of acc and prods
    max_exponent::eval::<AB>(builder, &row.max_exponent, &acc, &prods);
    let d = &row.max_exponent; // the distances m - exponent, used for alignment

    // aligned_acc = align_fp32(acc, m)
    let aligned_acc = align::eval_accumulator::<AB>(builder, &row.align_acc, &acc, d.acc.d);

    // aligned = [align_raw_product(p, m) for p in prods]
    let aligned: Vec<AB::Expr> = (0..NFMA)
        .map(|i| align::eval_product::<AB>(builder, &row.align_prods[i], &prods[i], d.prods[i].d))
        .collect();

    // total = aligned_acc + sum(aligned)
    let total = aligned.into_iter().fold(aligned_acc, |s, v| s + v);

    // acc_out = fixed_to_fp32_trunc(total, m)
    let acc_out = normalise::eval::<AB>(builder, &row.normalise, total, m);

    BlockFmaIo { acc_in: acc_bits, a: a_bits, b: b_bits, acc_out }
}
