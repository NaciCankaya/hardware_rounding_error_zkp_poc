//! FlashAttention's output accumulation over one block of 16 keys: `fa2_value` of the
//! sampled-replay PoC (`poc/slices.py`), for one head and every value d of its row,
//!
//! ```text
//! O[d] = the accumulators after the block processed before, or +0 for the first one
//! O[d] = O[d] · r                         on a tile's first block, by the tile's rescale factor
//! O[d] = block_fma(O[d], p, v[.][d])      the tensor core's fused sum of the 16 products of the
//!                                         keys' BF16 probabilities and their value rows' entries
//! ```
//!
//! Blocks go in the order of their tiles, last tile first, and in order within a tile (`block`).
//! A block with fewer than 16 keys sums fewer products: the others' operands are zeros here,
//! which the block FMA counts as no term.
//!
//! One value d per row: the rescale as an FP32 multiply (`fp32::eval_mul`: by r, or by 1 off a
//! tile's first block, which is exact), the block FMA (`air::eval_block_fma`) and the halves of
//! its FP32 result (`epilogue::eval_split`).
//!
//! Bus (`hidden::BUS`), values under their positions: stream 0 = the head's accumulators, an
//! FP32 value as its halves 2n (low) and 2n + 1; stream 1 = its entries, key n's probability as
//! 3n; stream 2 = its states, tile j's factor as the halves 4j + 2 and 4j + 3; streams 3 and 4 =
//! R1 and R0, a value row's entries as BF16 values under their positions in the message. Every
//! row of an element sends the 16 probabilities and the factor: the openings receive them once
//! per row.
//!
//! Scope: the block FMA's, whose accumulator must be ±0, a normal number or ±inf: a rescaled
//! accumulator that is subnormal or NaN is rejected. (`fp32::eval_mul` takes every pair of
//! patterns but two NaNs; the factor times a NaN accumulator is rejected by the block FMA.)

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::air::{BlockFmaCols, NFMA, eval_block_fma};
use crate::cols::{view, view_mut};
use crate::decode::{OperandCols, OutOfScope};
use crate::epilogue::{self, EpilogueCols};
use crate::fp32::{self, MulCols};
use crate::hidden::{BUS, MIN_HEIGHT};
use crate::norm::BLOCK;
use crate::state::TILE;
use crate::witness::{self, BlockFmaInput};

const ONE: u32 = 0x3F80_0000;
/// The bus streams of R1 and R0.
pub const STREAM_R1: usize = 3;
pub const STREAM_R0: usize = 4;

/// One block: its keys (1..=16), the block processed before it (none for the first one), and
/// whether its accumulators are rescaled first (a tile's first block, but the last tile's).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub index: usize,
    pub keys: usize,
    pub prev: Option<usize>,
    pub rescale: bool,
    /// Per key, the stream of its value row (`STREAM_R1` or `STREAM_R0`) and the position of the
    /// row's first entry in it.
    pub rows: Vec<(usize, usize)>,
}

/// `prev_block` and the rescale of `fa2_row`, for block b of a token with `keys` keys; `rows`
/// are filled by the caller.
pub fn block(b: usize, keys: usize) -> Block {
    block_in::<TILE>(b, keys)
}

/// `block` for tiles of W keys, W / 16 blocks each.
pub fn block_in<const W: usize>(b: usize, keys: usize) -> Block {
    let per = W / BLOCK;
    let (blocks, tiles, tile) = (keys.div_ceil(BLOCK), keys.div_ceil(W), b / per);
    let prev = if b % per != 0 {
        Some(b - 1)
    } else if tile + 1 == tiles {
        None
    } else {
        Some((per * tile + 2 * per - 1).min(blocks - 1))
    };
    Block { index: b, keys: BLOCK.min(keys.saturating_sub(BLOCK * b)), prev, rescale: b % per == 0 && tile + 1 < tiles, rows: vec![] }
}

/// The inputs of one block: the accumulators before it, the factor, the keys' probabilities
/// and their value rows.
pub struct Inputs {
    pub acc: Option<Vec<u32>>,
    pub r: Option<u32>,
    pub p: Vec<u16>,
    pub v: Vec<Vec<u16>>,
}

/// The block FMA's operands for value d: the probabilities and the rows' entries d, zeros for
/// the keys the block does not have.
fn operands(x: &Inputs, d: usize) -> ([u16; NFMA], [u16; NFMA]) {
    (core::array::from_fn(|i| x.p.get(i).copied().unwrap_or(0)), core::array::from_fn(|i| x.v.get(i).map_or(0, |row| row[d])))
}

/// `fa2_value`: the accumulators after the block.
pub fn value(x: &Inputs, dim: usize) -> Result<Vec<u32>, OutOfScope> {
    (0..dim)
        .map(|d| {
            let o = x.acc.as_ref().map_or(0, |acc| acc[d]);
            let o = x.r.map_or(o, |r| (f32::from_bits(o) * f32::from_bits(r)).to_bits());
            let (a, b) = operands(x, d);
            Ok(witness::row::<crate::stark::Val>(&BlockFmaInput { acc: o, a, b })?.1)
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct ValueAir<const W: usize = TILE> {
    pub blocks: Vec<Block>,
    /// Values per head row.
    pub dim: usize,
}

#[repr(C)]
struct ScheduleCols<T> {
    /// 1 on a row of an element; 1 if it has accumulators before it; 1 if they are rescaled.
    active: T,
    chained: T,
    rescale: T,
    /// The positions of the low halves of the accumulator read and written (stream 0) and of
    /// the factor (stream 2).
    acc_in_at: T,
    acc_out_at: T,
    r_at: T,
    /// Per key of the block: 1 if it has it, the position of its probability (stream 1), and
    /// the stream and position of its value row's entry d.
    key: [T; NFMA],
    p_at: [T; NFMA],
    v_stream: [T; NFMA],
    v_at: [T; NFMA],
}

const NUM_SCHEDULE_COLS: usize = size_of::<ScheduleCols<u8>>();

#[repr(C)]
struct ValueCols<T> {
    /// O[d] · r, or · 1.
    scaled: MulCols<T>,
    fma: BlockFmaCols<T>,
    /// The split of the result's pattern into its halves.
    out: EpilogueCols<T>,
}

const NUM_COLS: usize = size_of::<ValueCols<u8>>();

impl<const W: usize> ValueAir<W> {
    pub fn height(&self) -> usize {
        (self.blocks.len() * self.dim).max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for every block's inputs, and the accumulators after each.
    pub fn trace<F: PrimeField64>(&self, inputs: &[Inputs]) -> Result<(RowMajorMatrix<F>, Vec<Vec<u32>>), OutOfScope> {
        assert_eq!(inputs.len(), self.blocks.len());
        let mut values = F::zero_vec(self.height() * NUM_COLS);
        let mut rows = values.chunks_mut(NUM_COLS);
        let mut out = Vec::with_capacity(inputs.len());
        for (block, x) in self.blocks.iter().zip(inputs) {
            assert!(x.acc.is_some() == block.prev.is_some() && x.r.is_some() == block.rescale && x.p.len() == block.keys && x.v.len() == block.keys);
            let at = |e: OutOfScope| OutOfScope(format!("block {}: {}", block.index, e.0));
            let mut after = Vec::with_capacity(self.dim);
            for d in 0..self.dim {
                let row: &mut ValueCols<F> = view_mut(rows.next().unwrap());
                let o = fp32::fill_mul(&mut row.scaled, x.acc.as_ref().map_or(0, |acc| acc[d]), x.r.unwrap_or(ONE)).map_err(at)?;
                let (a, b) = operands(x, d);
                let acc = witness::fill_row(&mut row.fma, &BlockFmaInput { acc: o, a, b }).map_err(at)?;
                epilogue::fill(&mut row.out, acc);
                after.push(acc);
            }
            out.push(after);
        }
        for row in rows {
            let row: &mut ValueCols<F> = view_mut(row);
            fp32::fill_mul(&mut row.scaled, 0, 0)?;
            witness::fill_row(&mut row.fma, &witness::zero_input())?;
            epilogue::fill(&mut row.out, 0);
        }
        Ok((RowMajorMatrix::new(values, NUM_COLS), out))
    }
}

impl<F: Field, const W: usize> BaseAir<F> for ValueAir<W> {
    fn width(&self) -> usize {
        NUM_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_SCHEDULE_COLS);
        let mut rows = values.chunks_mut(NUM_SCHEDULE_COLS);
        for block in &self.blocks {
            for d in 0..self.dim {
                let s: &mut ScheduleCols<F> = view_mut(rows.next().unwrap());
                (s.active, s.chained, s.rescale) = (F::ONE, F::from_bool(block.prev.is_some()), F::from_bool(block.rescale));
                s.acc_in_at = F::from_usize(block.prev.map_or(0, |b| 2 * (self.dim * b + d)));
                s.acc_out_at = F::from_usize(2 * (self.dim * block.index + d));
                s.r_at = if block.rescale { F::from_usize(4 * (block.index / (W / BLOCK)) + 2) } else { F::ZERO };
                for (i, &(stream, at)) in block.rows.iter().enumerate() {
                    (s.key[i], s.p_at[i]) = (F::ONE, F::from_usize(3 * (BLOCK * block.index + i)));
                    (s.v_stream[i], s.v_at[i]) = (F::from_usize(stream), F::from_usize(at + d));
                }
            }
        }
        Some(RowMajorMatrix::new(values, NUM_SCHEDULE_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

impl<AB: InteractionBuilder, const W: usize> Air<AB> for ValueAir<W>
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local: Vec<AB::Var> = main.current_slice().to_vec();
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let (row, s): (&ValueCols<AB::Var>, &ScheduleCols<AB::Var>) = (view(&local), view(&schedule));
        let k = |v: u64| AB::Expr::from_u64(v);
        let halves = |o: &OperandCols<AB::Var>| [AB::Expr::from(o.lo[0]), o.hi.pattern.into()];

        // O[d] · r: the accumulator before from the bus, or +0; the factor from the bus, or 1
        let (acc, factor, scaled) = fp32::eval_mul::<AB>(builder, &row.scaled);
        builder.when(AB::Expr::ONE - s.chained).assert_zero(acc);
        builder.when(AB::Expr::ONE - s.rescale).assert_eq(factor, k(u64::from(ONE)) * s.active);
        for (i, half) in halves(&row.scaled.a).into_iter().enumerate() {
            BUS.send(builder, [AB::Expr::ZERO, AB::Expr::from(s.acc_in_at) + k(i as u64), half], Count::bounded(s.chained.into(), 1));
        }
        for (i, half) in halves(&row.scaled.b).into_iter().enumerate() {
            BUS.send(builder, [AB::Expr::TWO, AB::Expr::from(s.r_at) + k(i as u64), half], Count::bounded(s.rescale.into(), 1));
        }

        // the block FMA of the keys' probabilities and their value rows' entries d
        let io = eval_block_fma::<AB>(builder, &row.fma);
        builder.assert_eq(io.acc_in, scaled);
        for i in 0..NFMA {
            builder.when(AB::Expr::ONE - s.key[i]).assert_zero(io.a[i].clone());
            builder.when(AB::Expr::ONE - s.key[i]).assert_zero(io.b[i].clone());
            BUS.send(builder, [AB::Expr::ONE, s.p_at[i].into(), io.a[i].clone()], Count::bounded(s.key[i].into(), 1));
            BUS.send(builder, [s.v_stream[i].into(), s.v_at[i].into(), io.b[i].clone()], Count::bounded(s.key[i].into(), 1));
        }

        // the result, as its halves
        let (_, hi, lo) = epilogue::eval_split::<AB>(builder, &row.out, io.acc_out);
        for (i, half) in [lo, hi].into_iter().enumerate() {
            BUS.send(builder, [AB::Expr::ZERO, AB::Expr::from(s.acc_out_at) + k(i as u64), half], Count::bounded(s.active.into(), 1));
        }
    }
}

#[cfg(test)]
mod tests {
    //! A witness per constraint that holds every other one (`faults.rs`).

    use std::collections::BTreeSet;

    use super::*;
    use crate::faults::breaks;
    use crate::stark::Val;

    const DIM: usize = 2;

    /// Of a token with 386 keys: block 24 (the first processed: 2 keys, nothing before it), block
    /// 20 (a tile's first: after block 24, rescaled) and block 21 (after block 20). Rows 0..2,
    /// 2..4 and 4..6; row 6 is the first padding row.
    fn air() -> ValueAir {
        let with_rows = |b: usize| {
            let block = block(b, 386);
            Block { rows: (0..block.keys).map(|i| (STREAM_R1, 1000 * b + 16 * i)).collect(), ..block }
        };
        let blocks: Vec<Block> = [24, 20, 21].map(with_rows).to_vec();
        assert_eq!(blocks.iter().map(|b| (b.keys, b.prev, b.rescale)).collect::<Vec<_>>(), vec![(2, None, false), (16, Some(24), true), (16, Some(20), false)]);
        ValueAir { blocks, dim: DIM }
    }

    /// BF16 patterns of small dyadic numbers.
    fn bf16(i: usize) -> u16 {
        [0x3F00, 0x3F80, 0x3E80, 0xBFC0, 0x4000, 0xBE00, 0x3FC0][i % 7]
    }

    fn inputs() -> Vec<Inputs> {
        let b = f32::to_bits;
        let block = |keys: usize, acc: Option<[f32; DIM]>, r: Option<f32>| Inputs {
            acc: acc.map(|a| a.map(b).to_vec()),
            r: r.map(b),
            p: (0..keys).map(|i| bf16(i) & 0x7FFF).collect(),
            v: (0..keys).map(|i| (0..DIM).map(|d| bf16(3 * i + d + 1)).collect()).collect(),
        };
        vec![block(2, None, None), block(16, Some([1.5, -0.25]), Some(0.75)), block(16, Some([2.5, 0.5]), None)]
    }

    fn honest() -> RowMajorMatrix<Val> {
        let t = air().trace(&inputs()).unwrap().0;
        assert!(breaks(&air(), &t).nothing());
        t
    }

    /// Fills row `r` from what a prover gives its gadgets: the accumulator read and the factor,
    /// the block FMA's accumulator (none: the product) and its operands.
    fn fill(t: &mut RowMajorMatrix<Val>, r: usize, acc: u32, factor: u32, start: Option<u32>, a: [u16; NFMA], b: [u16; NFMA]) {
        let row: &mut ValueCols<Val> = view_mut(&mut t.values[r * NUM_COLS..(r + 1) * NUM_COLS]);
        let o = fp32::fill_mul(&mut row.scaled, acc, factor).unwrap();
        let out = witness::fill_row(&mut row.fma, &BlockFmaInput { acc: start.unwrap_or(o), a, b }).unwrap();
        epilogue::fill(&mut row.out, out);
    }

    #[test]
    fn every_constraint_is_needed() {
        let (air, x, b) = (air(), inputs(), f32::to_bits);
        let mut hit = BTreeSet::new();
        // the honest operands of row r: (accumulator, factor, a, b)
        let own = |r: usize| {
            let (x, d) = (&x[r / DIM], r % DIM);
            let (a, b) = operands(x, d);
            (x.acc.as_ref().map_or(0, |acc| acc[d]), x.r.unwrap_or(ONE), a, b)
        };
        for r in 0..3 * DIM {
            let mut t = honest();
            let (acc, factor, a, b) = own(r);
            fill(&mut t, r, acc, factor, None, a, b);
            assert_eq!(t, honest());
        }
        let mut cheat = |r: usize, f: &dyn Fn(&mut RowMajorMatrix<Val>)| {
            let mut t = honest();
            f(&mut t);
            assert_ne!(t, honest());
            hit.insert(breaks(&air, &t).one_constraint(r));
        };
        // the first block from an accumulator that is not +0
        let (_, factor, pa, pb) = own(0);
        cheat(0, &|t| fill(t, 0, b(1.0), factor, None, pa, pb));
        // a factor other than 1 where the block does not rescale; and on a padding row, other
        // than 0 (harmless by itself: the row sends nothing)
        let (acc, _, pa, pb) = own(4);
        cheat(4, &|t| fill(t, 4, acc, b(2.0), None, pa, pb));
        cheat(6, &|t| fill(t, 6, 0, ONE, None, [0; NFMA], [0; NFMA]));
        // the block FMA from another accumulator than the rescaled one
        let (acc, factor, pa, pb) = own(2);
        cheat(2, &|t| fill(t, 2, acc, factor, Some(b(4.0)), pa, pb));
        // a probability, and a value, for a key the block does not have (alone they add
        // nothing: the other operand is zero)
        let (acc, factor, pa, pb) = own(0);
        let (mut qa, mut qb) = (pa, pb);
        (qa[5], qb[5]) = (0x3F00, 0x3F80);
        cheat(0, &|t| fill(t, 0, acc, factor, None, qa, pb));
        cheat(0, &|t| fill(t, 0, acc, factor, None, pa, qb));

        // 5 constraints, each broken alone by a witness above
        assert_eq!(hit.len(), 5, "{hit:?}");
    }
}
