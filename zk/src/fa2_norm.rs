//! FlashAttention-2's final division for head h: `fa2_norm` of `poc/slices.py` (the element
//! ("fa2_norm", l, h)), with the accumulators, lane sums and outputs private (`hidden::BUS`):
//!
//! ```text
//! l_k    = lane k's sum: the record l of its last key (`lane_final_key`), +0 without one
//! total  = F32(F32(l_0 + l_2) + F32(l_1 + l_3))
//! inv    = 1.0 if total == 0 or isnan(total), else MUFU.RCP(total)
//! out[d] = BF16(O[d] · inv)              O = acc[final_block(m)], d = 0 .. D
//! ```
//!
//! with MUFU.RCP of `mufu_rcp.rs`. Which lanes have a key and their last keys are public, from
//! m (`Head`), and are preprocessed columns.
//!
//! Element c is block c of the trace, D + 1 rows, as in `rmsnorm.rs`: the dimension rows
//! d = 0 .. D, then the tail row. Every row has the same columns, and padding rows after the
//! last block, up to a power of two, go nowhere:
//!   * dimension row d: O[d] · inv (`fp32::eval_mul`, numpy's float32 product) and its BF16
//!     (the epilogue); it receives O[d] as value D·b + d of head h's accumulators and sends
//!     out[d] as value D·h + d of the outputs (`fa2::Tensor`).
//!   * the tail row: the three adds (`fp32::eval_signed_add`) on the lane sums, which it
//!     receives as the records' l of the lanes' last keys, +0 for a lane without one. `one` is
//!     1 iff total is ±0 (a finite sum whose exact value P is 0: the last add's `fin` and `nz`)
//!     or NaN (the default NaN of +inf − inf: its `invalid`; a NaN operand is out of scope),
//!     and then inv = 1.0, else inv = MUFU.RCP(total) (`mufu_rcp::eval`).
//!
//! inv is a column with the same value on every row of a block (a transition constraint),
//! bound to the block's tail row. The RCP ROM is a table in preprocessed columns of the first
//! 128 rows of the trace, with a count column that the tail rows with `one` = 0 count in
//! (`mufu_rcp::eval_rom`). Every row has an RCP instance; on a tail row it takes total unless
//! total is NaN, and its result is read only where it looks up the ROM.
//!
//! Scope: every pattern of O and of the lane sums but: a NaN lane sum, which the adds do not
//! take, and so a NaN partial sum (+inf − inf in l_0 + l_2 or l_1 + l_3), which the last add
//! meets; a subnormal total, or one of magnitude above 2^126 and finite, where MUFU.RCP's
//! model ends (`mufu_rcp.rs`); and a product O[d] · inv from the pattern 0xFFFF8000 on, a NaN
//! O[d] whose quieted pattern has bits 15..22 set: `f32_to_bf16` carries its conversion past
//! 0xFFFF, to 0x0000, which the epilogue does not take (`epilogue.rs`). The softmax sum of
//! an honest row is at least about 1, its accumulators finite.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::cols::{view, view_mut};
use crate::decode::OutOfScope;
use crate::epilogue::{self, EpilogueCols};
use crate::fa2::{Tensor, stream};
use crate::fp32::{self, MulCols, SignedAddCols};
use crate::gadgets::not;
use crate::hidden::{BUS, MIN_HEIGHT, send_fp32};
use crate::layout::{LANES, final_block, lane_final_key};
use crate::mufu::RomCols;
use crate::mufu_rcp::{self, RcpCols};

/// inv for a total of ±0 or NaN: 1.0.
pub const ONE: u32 = 0x3F80_0000;
/// Products from this pattern on are NaNs whose BF16 conversion wraps past 0xFFFF.
pub const WRAPS: u32 = 0xFFFF_8000;

/// The output row of head h as FlashAttention divides it (`fa2_row`), for a query row of m keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    /// The model's heads.
    pub heads: usize,
    pub h: usize,
    /// The block whose accumulators it divides (`final_block`).
    pub block: usize,
    /// Each lane's last key (`lane_final_key`), None if it has none.
    pub lanes: [Option<usize>; LANES],
}

impl Head {
    pub fn new(heads: usize, m: usize, h: usize) -> Self {
        Self { heads, h, block: final_block(m), lanes: std::array::from_fn(|k| lane_final_key(k, m)) }
    }

    /// The streams of head h's accumulators and lane sums, and of the outputs (`fa2::Tensor`).
    pub fn streams(&self) -> [usize; 3] {
        [stream(self.heads, Tensor::Acc, self.h), stream(self.heads, Tensor::L, self.h), stream(self.heads, Tensor::Out, 0)]
    }
}

/// Preprocessed columns of `NormAir`: the role of a row of a block.
#[repr(C)]
pub struct NormScheduleCols<T> {
    /// 1 on a dimension row: it receives O[d] and sends out[d], and the next row is of the
    /// same block, with the same inv.
    pub dim: T,
    /// 1 on the tail row.
    pub tail: T,
    /// Per lane: 1 on the tail row iff the lane has a key: its sum is received, else +0.
    pub lane: [T; LANES],
    /// The streams of head h's accumulators and lane sums, and of the outputs (`Head::streams`).
    pub acc_stream: T,
    pub l_stream: T,
    pub out_stream: T,
    /// The index of O[d] on dimension row d: D·b + d.
    pub acc: T,
    /// The index of out[d] on dimension row d: D·h + d.
    pub out: T,
    /// Per lane: the index of its sum, its last key; 0 without one.
    pub key: [T; LANES],
    /// The RCP ROM, in the first 128 rows.
    pub rom: RomCols<T>,
}

const NUM_SCHEDULE_COLS: usize = size_of::<NormScheduleCols<u8>>();

/// One row of `NormAir`.
#[repr(C)]
pub struct NormCols<T> {
    /// l_0 + l_2 (`F32(l[0] + l[2])`).
    pub sum02: SignedAddCols<T>,
    /// l_1 + l_3.
    pub sum13: SignedAddCols<T>,
    /// total, the sum of the two (`total` in `fa2_norm`).
    pub total: SignedAddCols<T>,
    /// 1 iff total is ±0 or NaN: inv = 1.0. **Proof helper**.
    pub one: T,
    /// MUFU.RCP(total).
    pub rcp: RcpCols<T>,
    /// Its result on the tail row. **Reference value** (`E.mufu.rcp`).
    pub recip: T,
    /// inv, the same on every row of the block. **Reference value** (`inv` in `fa2_norm`).
    pub inv: T,
    /// O[d] · inv.
    pub mul: MulCols<T>,
    /// out[d] = BF16(O[d] · inv).
    pub cast: EpilogueCols<T>,
    /// How often the tail rows look up this row's ROM entry. **Proof helper**.
    pub rom_count: T,
}

pub const NUM_NORM_COLS: usize = size_of::<NormCols<u8>>();

/// The opened inputs of a head: O (D values) and the lane sums, None for a lane without a
/// key.
pub struct NormInputs<'a> {
    pub o: &'a [u32],
    pub lanes: [Option<u32>; LANES],
}

/// `fa2_norm` of heads, a block of D + 1 rows each.
#[derive(Clone, Debug)]
pub struct NormAir {
    /// D, the head dimension.
    pub d: usize,
    pub heads: Vec<Head>,
}

fn is_nan(x: u32) -> bool {
    x & 0x7FFF_FFFF > fp32::INF
}

impl NormAir {
    pub fn height(&self) -> usize {
        (self.heads.len() * (self.d + 1)).max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for the inputs of every head, and the outputs of each (D BF16 values).
    pub fn trace<F: Field>(&self, inputs: &[NormInputs]) -> Result<(RowMajorMatrix<F>, Vec<Vec<u16>>), OutOfScope> {
        assert_eq!(inputs.len(), self.heads.len());
        let block = self.d + 1;
        let mut values = F::zero_vec(self.height() * NUM_NORM_COLS);
        let mut rows: Vec<&mut NormCols<F>> = values.chunks_mut(NUM_NORM_COLS).map(view_mut).collect();
        let mut out = vec![Vec::with_capacity(self.d); inputs.len()];
        let mut segments = vec![];
        for (c, chunk) in rows.chunks_mut(block).enumerate() {
            let Some((head, inp)) = self.heads.get(c).zip(inputs.get(c)) else {
                for row in chunk {
                    fill_tail(row, [0; LANES])?;
                    fill_dim(row, 0, 0)?;
                }
                continue;
            };
            let at = |e: OutOfScope| OutOfScope(format!("head {}: {}", head.h, e.0));
            // the tail row first: inv
            let (tail, dims) = chunk.split_last_mut().unwrap();
            let (inv, segment) = fill_tail(tail, inp.lanes.map(|l| l.unwrap_or(0))).map_err(at)?;
            segments.extend(segment);
            fill_dim(tail, 0, inv).map_err(at)?;
            for (d, row) in dims.iter_mut().enumerate() {
                fill_tail(row, [0; LANES])?;
                out[c].push(fill_dim(row, inp.o[d], inv).map_err(at)?);
            }
        }
        for s in segments {
            rows[s].rom_count += F::ONE;
        }
        Ok((RowMajorMatrix::new(values, NUM_NORM_COLS), out))
    }
}

/// Fills the columns of the tail row for the lane sums (idle on zeros elsewhere: `one` = 1)
/// and sets inv. Returns inv and the RCP ROM's segment where it looks it up.
pub fn fill_tail<F: Field>(row: &mut NormCols<F>, l: [u32; LANES]) -> Result<(u32, Option<usize>), OutOfScope> {
    let sum02 = fp32::fill_signed_add(&mut row.sum02, l[0], l[2])?;
    let sum13 = fp32::fill_signed_add(&mut row.sum13, l[1], l[3])?;
    let total = fp32::fill_signed_add(&mut row.total, sum02, sum13)?;
    let one = total & 0x7FFF_FFFF == 0 || is_nan(total);
    let (recip, segment) = mufu_rcp::fill(&mut row.rcp, if is_nan(total) { ONE } else { total })?;
    let inv = if one { ONE } else { recip };
    (row.one, row.recip, row.inv) = (F::from_bool(one), F::from_u32(recip), F::from_u32(inv));
    Ok((inv, (!one).then_some(segment)))
}

/// Fills the columns of dimension row d for O[d] and inv (the tail row's on 0), and returns
/// out[d].
pub fn fill_dim<F: Field>(row: &mut NormCols<F>, o: u32, inv: u32) -> Result<u16, OutOfScope> {
    row.inv = F::from_u32(inv);
    let product = fp32::fill_mul(&mut row.mul, o, inv)?;
    if product >= WRAPS {
        return Err(OutOfScope(format!("BF16 of the NaN {product:#010x} = {o:#010x} · {inv:#010x} wraps past 0xFFFF")));
    }
    Ok(epilogue::fill(&mut row.cast, product))
}

impl<F: Field> BaseAir<F> for NormAir {
    fn width(&self) -> usize {
        NUM_NORM_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let d = self.d;
        let mut values = F::zero_vec(self.height() * NUM_SCHEDULE_COLS);
        for (t, row) in values.chunks_mut(NUM_SCHEDULE_COLS).enumerate() {
            let s: &mut NormScheduleCols<F> = view_mut(row);
            s.rom = RomCols::of(t, mufu_rcp::SEGMENTS, mufu_rcp::rom_entry);
            let (c, i) = (t / (d + 1), t % (d + 1));
            let Some(head) = self.heads.get(c) else { continue };
            (s.dim, s.tail) = (F::from_bool(i < d), F::from_bool(i == d));
            let [acc, l, out] = head.streams().map(F::from_usize);
            (s.acc_stream, s.l_stream, s.out_stream) = (acc, l, out);
            if i < d {
                (s.acc, s.out) = (F::from_usize(d * head.block + i), F::from_usize(d * head.h + i));
                continue;
            }
            for (k, lane) in head.lanes.iter().enumerate() {
                (s.lane[k], s.key[k]) = (F::from_bool(lane.is_some()), F::from_usize(lane.unwrap_or(0)));
            }
        }
        Some(RowMajorMatrix::new(values, NUM_SCHEDULE_COLS))
    }

    /// The column read at the next row: inv.
    fn main_next_row_columns(&self) -> Vec<usize> {
        let idx: Vec<usize> = (0..NUM_NORM_COLS).collect();
        vec![view::<usize, NormCols<usize>>(&idx).inv]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: InteractionBuilder> Air<AB> for NormAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let (row, next): (&NormCols<AB::Var>, &NormCols<AB::Var>) = (view(main.current_slice()), view(main.next_slice()));
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &NormScheduleCols<AB::Var> = view(&schedule);

        // total = F32(F32(l_0 + l_2) + F32(l_1 + l_3)), +0 for a lane without a key
        let (l0, l2) = fp32::eval_signed_add::<AB>(builder, &row.sum02);
        let (l1, l3) = fp32::eval_signed_add::<AB>(builder, &row.sum13);
        let (a, b) = fp32::eval_signed_add::<AB>(builder, &row.total);
        builder.when(s.tail).assert_eq(a, row.sum02.out);
        builder.when(s.tail).assert_eq(b, row.sum13.out);
        for (k, l) in [l0, l1, l2, l3].into_iter().enumerate() {
            builder.when(AB::Expr::from(s.tail) - s.lane[k]).assert_zero(l);
        }

        // inv = 1.0 if total == 0 or isnan(total), else MUFU.RCP(total): a zero total is a
        // finite sum whose exact value is 0, a NaN one the default NaN of +inf − inf
        let t = &row.total;
        builder.assert_eq(row.one, AB::Expr::from(t.fin) * not::<AB>(t.nz) + t.invalid);
        let (v, recip) = mufu_rcp::eval::<AB>(builder, &row.rcp, AB::Expr::from(s.tail) * not::<AB>(row.one));
        builder.when(s.tail).assert_zero(not::<AB>(t.invalid) * (v - t.out));
        builder.when(s.tail).assert_eq(row.recip, recip);
        builder.when(s.tail).assert_eq(row.inv, AB::Expr::from(row.one) * AB::Expr::from_u32(ONE) + not::<AB>(row.one) * row.recip);
        builder.when_transition().when(s.dim).assert_eq(next.inv, row.inv);
        mufu_rcp::eval_rom::<AB>(builder, &s.rom, row.rom_count);

        // out[d] = BF16(O[d] · inv)
        let (_, inv, product) = fp32::eval_mul::<AB>(builder, &row.mul);
        builder.assert_eq(inv, row.inv);
        let out = epilogue::eval::<AB>(builder, &row.cast, product);

        // the lane sums, O[d] and out[d]
        let lanes = [&row.sum02.a, &row.sum13.a, &row.sum02.b, &row.sum13.b];
        for (k, operand) in lanes.into_iter().enumerate() {
            send_fp32::<AB>(builder, s.l_stream.into(), s.key[k].into(), operand.halves().map(Into::into), s.lane[k].into());
        }
        send_fp32::<AB>(builder, s.acc_stream.into(), s.acc.into(), row.mul.a.halves().map(Into::into), s.dim.into());
        BUS.send(builder, [s.out_stream.into(), s.out.into(), out], Count::bounded(s.dim.into(), 1));
    }
}
