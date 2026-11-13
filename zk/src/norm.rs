//! FlashAttention's division by the softmax sum: `fa2_norm` of the sampled-replay PoC
//! (`poc/slices.py`), for one head,
//!
//! ```text
//! total  = (l0 + l2) + (l1 + l3)          the four lanes' final sums, FP32 adds; 0 for a lane
//!                                         without keys
//! inv    = MUFU.RCP(total)
//! out[d] = BF16(acc[d] · inv)             the 128 output accumulators after the last block
//! ```
//!
//! One output value per row. An element's first row also adds the lanes (`fp32::eval_add`, three
//! times) and takes the reciprocal (`rcp.rs`); `inv` is a column with the same value on all of
//! the element's rows. Every row has the adds and the reciprocal; elsewhere they compute on
//! zeros and on 1.
//!
//! Bus (`hidden::BUS`), values under their positions in their tensors: stream 0 = the outputs
//! (BF16), per head k of the statement stream 1 + 2k = its accumulators, an FP32 value as its
//! halves 2n (low) and 2n + 1, and stream 2 + 2k = its entries, key n's sum as 3n + 1, 3n + 2.
//!
//! Scope: lane sums that are non-negative and not NaN (`fp32::eval_add`), a total that is a
//! positive normal number below 2^126 (`rcp.rs`): a zero total, for which the PoC takes inv = 1,
//! is rejected. The accumulators are any FP32 values: inv is never NaN, so `fp32::eval_mul` takes
//! each of them.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::cols::{view, view_mut};
use crate::decode::{OperandCols, OutOfScope};
use crate::epilogue::{self, EpilogueCols};
use crate::fp32::{self, AddCols, MulCols};
use crate::hidden::{BUS, MIN_HEIGHT};
use crate::rcp::{self, RcpCols};
use crate::state::TILE;

pub const LANES: usize = 4;
/// Keys per block of the output accumulation.
pub const BLOCK: usize = 16;
const ONE: u32 = 0x3F80_0000;

/// One head: its row of the outputs, the block whose accumulators are the final ones, and per
/// lane the key with its final sum (none for a lane without keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub head: usize,
    pub block: usize,
    pub lanes: [Option<usize>; LANES],
}

/// `final_block` and `lane_final_key` for a token with `keys` keys: tiles go last to first, so
/// the last block is the first tile's last one, and a lane's final sum is at its last key there.
pub fn head(head: usize, keys: usize) -> Head {
    let column = |t: usize, i: usize| 8 * (i / 2) + 2 * t + i % 2;
    let lanes = core::array::from_fn(|t| (0..16).rev().map(|i| column(t, i)).find(|&k| k < keys.min(TILE)));
    Head { head, block: 3.min(keys.div_ceil(BLOCK) - 1), lanes }
}

/// `fa2_norm`: the head's BF16 outputs from its final accumulators and lane sums.
pub fn norm(acc: &[u32], lanes: [Option<u32>; LANES]) -> Result<Vec<u16>, OutOfScope> {
    let l = lanes.map(|l| l.unwrap_or(0));
    if let Some(bad) = l.iter().find(|&&v| v >> 31 == 1 || v > 0x7F80_0000) {
        return Err(OutOfScope(format!("the lane sum {bad:#010x} is negative or NaN")));
    }
    let add = |a: u32, b: u32| (f32::from_bits(a) + f32::from_bits(b)).to_bits();
    let inv = rcp::rcp(add(add(l[0], l[2]), add(l[1], l[3])))?;
    Ok(acc.iter().map(|&a| epilogue::fp32_to_bf16_rne((f32::from_bits(a) * f32::from_bits(inv)).to_bits())).collect())
}

#[derive(Clone, Debug)]
pub struct NormAir {
    pub heads: Vec<Head>,
    /// Values per head row.
    pub dim: usize,
}

#[repr(C)]
struct ScheduleCols<T> {
    /// 1 on a row of an element; 1 on its first row; 1 if the next row continues it.
    active: T,
    first: T,
    link: T,
    /// On a first row, per lane: 1 if it has keys, and the position of its final sum's low half.
    lane: [T; LANES],
    lane_at: [T; LANES],
    /// The streams of the head's accumulators and entries, and the positions of the row's
    /// accumulator (its low half) and output.
    acc_stream: T,
    soft_stream: T,
    acc_at: T,
    out_at: T,
}

const NUM_SCHEDULE_COLS: usize = size_of::<ScheduleCols<u8>>();

#[repr(C)]
struct NormCols<T> {
    /// l0 + l2, l1 + l3 and their sum, on an element's first row; 0 + 0 elsewhere.
    sum02: AddCols<T>,
    sum13: AddCols<T>,
    total: AddCols<T>,
    /// MUFU.RCP of the total on a first row, of 1 elsewhere.
    rcp: RcpCols<T>,
    /// inv, the same on every row of an element; 0 on padding rows.
    inv: T,
    /// acc[d] · inv and its BF16 rounding.
    scaled: MulCols<T>,
    cast: EpilogueCols<T>,
}

const NUM_COLS: usize = size_of::<NormCols<u8>>();

impl NormAir {
    pub fn height(&self) -> usize {
        (self.heads.len() * self.dim).max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for every head's final accumulators and lane sums, and the outputs.
    pub fn trace<F: PrimeField64>(&self, inputs: &[(Vec<u32>, [Option<u32>; LANES])]) -> Result<(RowMajorMatrix<F>, Vec<Vec<u16>>), OutOfScope> {
        assert_eq!(inputs.len(), self.heads.len());
        let mut values = F::zero_vec(self.height() * NUM_COLS);
        let mut rows = values.chunks_mut(NUM_COLS);
        let mut out = Vec::with_capacity(inputs.len());
        // the adds and the reciprocal of a row: of the lanes on a first row, idle elsewhere
        let head_part = |row: &mut NormCols<F>, lanes: Option<[u32; LANES]>| -> Result<u32, OutOfScope> {
            let l = lanes.unwrap_or([0; LANES]);
            let a = fp32::fill_add(&mut row.sum02, l[0], l[2])?;
            let b = fp32::fill_add(&mut row.sum13, l[1], l[3])?;
            let total = fp32::fill_add(&mut row.total, a, b)?;
            rcp::fill(&mut row.rcp, if lanes.is_some() { total } else { ONE })
        };
        for (h, (acc, lanes)) in self.heads.iter().zip(inputs) {
            assert!(acc.len() == self.dim && lanes.map(|l| l.is_some()) == h.lanes.map(|l| l.is_some()));
            let at = |e: OutOfScope| OutOfScope(format!("head {}: {}", h.head, e.0));
            let y = norm(acc, *lanes).map_err(at)?;
            let mut inv = 0;
            for (d, &a) in acc.iter().enumerate() {
                let row: &mut NormCols<F> = view_mut(rows.next().unwrap());
                let r = head_part(row, (d == 0).then(|| lanes.map(|l| l.unwrap_or(0)))).map_err(at)?;
                if d == 0 {
                    inv = r;
                }
                row.inv = F::from_u32(inv);
                let product = fp32::fill_mul(&mut row.scaled, a, inv).map_err(at)?;
                let cast = epilogue::fill(&mut row.cast, product);
                debug_assert_eq!(cast, y[d]);
            }
            out.push(y);
        }
        for row in rows {
            let row: &mut NormCols<F> = view_mut(row);
            head_part(row, None)?;
            let product = fp32::fill_mul(&mut row.scaled, 0, 0)?;
            epilogue::fill(&mut row.cast, product);
        }
        Ok((RowMajorMatrix::new(values, NUM_COLS), out))
    }
}

impl<F: Field> BaseAir<F> for NormAir {
    fn width(&self) -> usize {
        NUM_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_SCHEDULE_COLS);
        let mut rows = values.chunks_mut(NUM_SCHEDULE_COLS);
        for (k, h) in self.heads.iter().enumerate() {
            for d in 0..self.dim {
                let s: &mut ScheduleCols<F> = view_mut(rows.next().unwrap());
                (s.active, s.first, s.link) = (F::ONE, F::from_bool(d == 0), F::from_bool(d + 1 < self.dim));
                if d == 0 {
                    s.lane = h.lanes.map(|l| F::from_bool(l.is_some()));
                    s.lane_at = h.lanes.map(|l| F::from_usize(l.map_or(0, |n| 3 * n + 1)));
                }
                (s.acc_stream, s.soft_stream) = (F::from_usize(1 + 2 * k), F::from_usize(2 + 2 * k));
                (s.acc_at, s.out_at) = (F::from_usize(2 * (self.dim * h.block + d)), F::from_usize(self.dim * h.head + d));
            }
        }
        Some(RowMajorMatrix::new(values, NUM_SCHEDULE_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        let idx: Vec<usize> = (0..NUM_COLS).collect();
        let row: &NormCols<usize> = view(&idx);
        vec![row.inv]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

impl<AB: InteractionBuilder> Air<AB> for NormAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local: Vec<AB::Var> = main.current_slice().to_vec();
        let next: Vec<AB::Var> = main.next_slice().to_vec();
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let (row, next, s): (&NormCols<AB::Var>, &NormCols<AB::Var>, &ScheduleCols<AB::Var>) = (view(&local), view(&next), view(&schedule));
        let k = |v: u64| AB::Expr::from_u64(v);
        let halves = |o: &OperandCols<AB::Var>| [AB::Expr::from(o.lo[0]), o.hi.pattern.into()];

        // total = (l0 + l2) + (l1 + l3): a lane's sum from the bus, 0 for a lane without keys and
        // off an element's first row
        let (l0, l2) = fp32::eval_add::<AB>(builder, &row.sum02);
        let (l1, l3) = fp32::eval_add::<AB>(builder, &row.sum13);
        let (a, b) = fp32::eval_add::<AB>(builder, &row.total);
        builder.assert_eq(a, row.sum02.out);
        builder.assert_eq(b, row.sum13.out);
        let lanes = [(l0, &row.sum02.a), (l1, &row.sum13.a), (l2, &row.sum02.b), (l3, &row.sum13.b)];
        for (t, (bits, operand)) in lanes.into_iter().enumerate() {
            builder.when(AB::Expr::ONE - s.lane[t]).assert_zero(bits);
            for (i, half) in halves(operand).into_iter().enumerate() {
                BUS.send(builder, [s.soft_stream.into(), AB::Expr::from(s.lane_at[t]) + k(i as u64), half], Count::bounded(s.lane[t].into(), 1));
            }
        }

        // inv = MUFU.RCP(total) on the first row (of 1 elsewhere), carried down the element
        let (v, r) = rcp::eval::<AB>(builder, &row.rcp);
        builder.assert_eq(v, AB::Expr::from(row.total.out) * s.first + k(u64::from(ONE)) * (AB::Expr::ONE - s.first));
        builder.when(s.first).assert_eq(row.inv, r);
        builder.when_transition().when(s.link).assert_eq(next.inv, row.inv);
        builder.when(AB::Expr::ONE - s.active).assert_zero(row.inv);

        // out[d] = BF16(acc[d] · inv)
        let (acc, mb, product) = fp32::eval_mul::<AB>(builder, &row.scaled);
        builder.assert_eq(mb, row.inv);
        builder.when(AB::Expr::ONE - s.active).assert_zero(acc);
        let out = epilogue::eval::<AB>(builder, &row.cast, product);
        for (i, half) in halves(&row.scaled.a).into_iter().enumerate() {
            BUS.send(builder, [s.acc_stream.into(), AB::Expr::from(s.acc_at) + k(i as u64), half], Count::bounded(s.active.into(), 1));
        }
        BUS.send(builder, [AB::Expr::ZERO, s.out_at.into(), out], Count::bounded(s.active.into(), 1));
    }
}

#[cfg(test)]
mod tests {
    //! A witness per constraint that holds every other one (`faults.rs`).

    use std::collections::BTreeSet;

    use p3_field::PrimeCharacteristicRing;

    use super::*;
    use crate::faults::breaks;
    use crate::stark::Val;

    const DIM: usize = 4;

    /// One head of a token with 3 keys: lanes 0 and 1 have keys, lanes 2 and 3 none. Rows 0..4
    /// are its outputs, row 4 is the first padding row.
    fn air() -> NormAir {
        let h = head(3, 3);
        assert_eq!(h.lanes.map(|l| l.is_some()), [true, true, false, false]);
        NormAir { heads: vec![h], dim: DIM }
    }

    const ACC: [f32; DIM] = [1.5, -0.75, 3.0, 0.125];
    const LANES: [f32; 4] = [0.5, 1.25, 0.0, 0.0];

    fn honest() -> RowMajorMatrix<Val> {
        let lanes = [Some(LANES[0].to_bits()), Some(LANES[1].to_bits()), None, None];
        let t = air().trace(&[(ACC.map(f32::to_bits).to_vec(), lanes)]).unwrap().0;
        assert!(breaks(&air(), &t).nothing());
        t
    }

    fn row(t: &mut RowMajorMatrix<Val>, r: usize) -> &mut NormCols<Val> {
        view_mut(&mut t.values[r * NUM_COLS..(r + 1) * NUM_COLS])
    }

    /// What a prover gives the head's gadgets; `None`: the honest operand for what the gadgets
    /// before it give.
    #[derive(Clone, Copy, Default)]
    struct Claim {
        /// The lane sums added on the first row.
        lanes: Option<[u32; 4]>,
        /// The operands of the last add, and the reciprocal's argument.
        total: Option<(u32, u32)>,
        rcp: Option<u32>,
        /// inv on the first row, and from a later row on.
        inv: Option<u32>,
        switch: Option<(usize, u32)>,
        /// The factor of a row's product.
        factor: Option<(usize, u32)>,
    }

    /// Fills the head's rows from the claim, every gadget on the results of those before it.
    fn fill(t: &mut RowMajorMatrix<Val>, claim: Claim) {
        let mut inv = 0;
        for d in 0..DIM {
            let row = row(t, d);
            let l = if d == 0 { claim.lanes.unwrap_or(LANES.map(f32::to_bits)) } else { [0; 4] };
            let a = fp32::fill_add(&mut row.sum02, l[0], l[2]).unwrap();
            let b = fp32::fill_add(&mut row.sum13, l[1], l[3]).unwrap();
            let (ta, tb) = if d == 0 { claim.total.unwrap_or((a, b)) } else { (a, b) };
            let total = fp32::fill_add(&mut row.total, ta, tb).unwrap();
            let r = rcp::fill(&mut row.rcp, if d == 0 { claim.rcp.unwrap_or(total) } else { ONE }).unwrap();
            if d == 0 {
                inv = claim.inv.unwrap_or(r);
            }
            if let Some((_, other)) = claim.switch.filter(|s| s.0 == d) {
                inv = other;
            }
            row.inv = Val::from_u32(inv);
            let factor = claim.factor.filter(|f| f.0 == d).map_or(inv, |f| f.1);
            let product = fp32::fill_mul(&mut row.scaled, ACC[d].to_bits(), factor).unwrap();
            epilogue::fill(&mut row.cast, product);
        }
    }

    #[test]
    fn every_constraint_is_needed() {
        let air = air();
        let b = f32::to_bits;
        let mut hit = BTreeSet::new();
        let mut t = honest();
        fill(&mut t, Claim::default());
        assert_eq!(t, honest());
        let mut cheat = |at: usize, claim: Claim| {
            let mut t = honest();
            fill(&mut t, claim);
            assert_ne!(t, honest());
            hit.insert(breaks(&air, &t).one_constraint(at));
        };
        // the last add on other operands than the two sums before it
        cheat(0, Claim { total: Some((b(2.0), b(LANES[1]))), ..Claim::default() });
        cheat(0, Claim { total: Some((b(LANES[0]), b(2.0))), ..Claim::default() });
        // a sum for a lane without keys
        cheat(0, Claim { lanes: Some([b(0.5), b(1.25), b(4.0), 0]), ..Claim::default() });
        // the reciprocal of another value than the total; another inv than the reciprocal;
        // another inv from the third row on; another factor than inv on one row
        cheat(0, Claim { rcp: Some(b(3.0)), ..Claim::default() });
        cheat(0, Claim { inv: Some(b(0.25)), ..Claim::default() });
        cheat(1, Claim { switch: Some((2, b(0.25))), ..Claim::default() });
        cheat(2, Claim { factor: Some((2, b(0.25))), ..Claim::default() });
        // a padding row: an inv, and an accumulator, that are not zero (its values are not
        // sent: harmless by themselves)
        let mut t = honest();
        let padding = row(&mut t, DIM);
        padding.inv = Val::from_u32(b(0.5));
        fp32::fill_mul(&mut padding.scaled, 0, b(0.5)).unwrap();
        hit.insert(breaks(&air, &t).one_constraint(DIM));
        let mut t = honest();
        fp32::fill_mul(&mut row(&mut t, DIM).scaled, b(1.0), 0).unwrap();
        hit.insert(breaks(&air, &t).one_constraint(DIM));

        // 9 constraints, each broken alone by a witness above
        assert_eq!(hit.len(), 9, "{hit:?}");
    }
}
