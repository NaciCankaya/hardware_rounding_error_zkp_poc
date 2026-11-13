//! Witness generation: the integer computation of the emulator's `hw_block_fma_pre`,
//! writing every intermediate value into one trace row.

use p3_field::Field;

use crate::air::*;
use crate::align::{self, SHIFT_ACC, SHIFT_PROD};
use crate::cols::view_mut;
use crate::decode::{self, OutOfScope};
use crate::max_exponent;
use crate::normalise;
use crate::product;

/// One block FMA: the inputs as bit patterns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockFmaInput {
    pub acc: u32,
    pub a: [u16; NFMA],
    pub b: [u16; NFMA],
}

/// Fills `row` for one block FMA, following `hw_block_fma_pre` step by step, and returns
/// the result. Fails only for an accumulator that is subnormal or NaN, which no block FMA
/// produces.
pub fn fill_row<F: Field>(row: &mut BlockFmaCols<F>, input: &BlockFmaInput) -> Result<u32, OutOfScope> {
    // acc = fp32_parts(acc_bits)
    let (acc_sign, acc_exp, acc_sig) = decode::fill_acc(&mut row.acc_in, input.acc)?;

    // prods = [product(a, b) for a, b in zip(a_bits, b_bits)]
    let mut prods = Vec::with_capacity(NFMA);
    for i in 0..NFMA {
        prods.push(product::fill(&mut row.prods[i], input.a[i], input.b[i]));
    }

    // m = max_exp of acc and prods
    let exps: Vec<(i64, i64)> = prods.iter().map(|&(_, e, s)| (e, s)).collect();
    let m = max_exponent::fill(&mut row.max_exponent, (acc_exp, acc_sig), &exps);
    let dist = |exp: i64, sig: i64| if sig != 0 { m - exp } else { 0 };

    // aligned_acc = align_fp32(acc, m)
    let aligned_acc = align::fill(&mut row.align_acc, acc_sign, acc_sig, dist(acc_exp, acc_sig), SHIFT_ACC);

    // aligned = [align_raw_product(p, m) for p in prods]
    let mut aligned = [0i64; NFMA];
    for (i, &(sign, exp, sig)) in prods.iter().enumerate() {
        aligned[i] = align::fill(&mut row.align_prods[i], sign, sig, dist(exp, sig), SHIFT_PROD);
    }

    // total = aligned_acc + sum(aligned)
    let total = aligned_acc + aligned.iter().sum::<i64>();

    // acc_out = fixed_to_fp32_trunc(total, m)
    Ok(normalise::fill(&mut row.normalise, total, m))
}

/// One row as a vector of field elements, and the result.
pub fn row<F: Field>(input: &BlockFmaInput) -> Result<(Vec<F>, u32), OutOfScope> {
    let mut v = F::zero_vec(NUM_COLS);
    let r: &mut BlockFmaCols<F> = view_mut(&mut v);
    let acc_out = fill_row(r, input)?;
    Ok((v, acc_out))
}

/// The padding row: a block FMA of zeros (+0 accumulator, +0 operands, result +0).
pub fn zero_input() -> BlockFmaInput {
    BlockFmaInput { acc: 0, a: [0; NFMA], b: [0; NFMA] }
}
