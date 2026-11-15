//! FlashAttention-2's probability of a key and its add to the lane sum: `fa2_prob` and
//! `fa2_lane_add` of `poc/slices.py`, for key n of head h of a query row of m keys (the
//! element ("fa2_soft", l, h, n), `slices.Token.compute`), with the scores, states and soft
//! records private (`hidden::BUS`):
//!
//! ```text
//! mx, r = state[j], j = n // 64
//! p     = EX2(fma32(s, c, −F32(mx · c)))      `fa2_prob`
//! soft[n].p = BF16(p)                         `f32_to_bf16`
//! soft[n].l = p                    first: the lane adds no key before n
//!           = fma32(l_prev, r, p)  rescale: n is the lane's first key of a tile after the first
//!           = l_prev + p           add: any other key
//! ```
//!
//! with s the score of key n, l_prev the lane sum of the key its lane added just before
//! (`lane_prev_key`, tiles from the last to the first), c = `fa2::scale_log2`, EX2 MUFU.EX2
//! (`mufu_ex2.rs`) and fma32 one rounding (`fma32.rs`). The lane sum takes the FP32 p, not the
//! record's. The case and l_prev's key are public, from m and n (`Key`), and are
//! preprocessed columns.
//!
//! One row per element (`SoftAir`): mx · c (`fp32::eval_mul`), fma32 of s, c and −F32(mx · c)
//! (−F32(mx · c)'s pattern is the product's with bit 31 flipped, an expression of the
//! operand's sign as in `rope.rs`), MUFU.EX2 (`mufu_ex2::eval`), the epilogue, and an instance
//! of each case's step: fma32, and the add (`fp32::eval_signed_add`); l is the step of the
//! element's case, or p. Each instance takes its operands by gated equalities where its case
//! applies, and is unread elsewhere. The row sends s, mx, r (rescale) and l_prev (rescale,
//! add) from its operands, and the record's p and l, each under its tensor's stream and its
//! index in it (`fa2::Tensor`): l of a key that one element writes and the next key of its
//! lane reads, and mx and r that the keys of a tile read, are one value each of the openings.
//!
//! The EX2 ROM is a table in preprocessed columns of the first 64 rows of the trace, with a
//! count column that the elements' rows count in (`mufu_ex2::eval_rom`); a padding row's EX2
//! does not look it up, and its result is read nowhere.
//!
//! Scope: every pattern of s, mx, r and l_prev but NaN, which fma32, the add and MUFU.EX2 do
//! not take (`fma32.rs`, `fp32.rs`, `mufu_ex2.rs`), and s = mx = ±inf: s·c − mx·c is then
//! inf − inf, the default NaN, which MUFU.EX2 does not take. Infinite and NaN scores and
//! maxima arise from inputs without NaN only from a dot product that overflowed. r is read
//! only by the rescale case and l_prev only by the rescale and add cases.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::cols::{view, view_mut};
use crate::decode::OutOfScope;
use crate::epilogue::{self, EpilogueCols};
use crate::fa2::{Tensor, stream};
use crate::fma32::{self, Fma32Cols};
use crate::fp32::{self, MulCols, SignedAddCols};
use crate::hidden::{BUS, HalvesCols, MIN_HEIGHT, eval_halves, fill_halves, send_fp32};
use crate::layout::{TILE, lane_cols, lane_of, lane_prev_key};
use crate::mufu::RomCols;
use crate::mufu_ex2::{self, Ex2Cols};

/// How a key's lane sum is computed (`fa2_lane_add`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// The lane adds no key before it: l = p.
    First,
    /// The lane's first key of a tile after the first: l = fma32(l_prev, r, p).
    Rescale,
    /// l = l_prev + p.
    Add,
}

/// Key n of head h as FlashAttention adds it (`fa2_row`), for a query row of m keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    /// The model's heads.
    pub heads: usize,
    pub h: usize,
    pub n: usize,
    /// The key its lane added just before (`lane_prev_key`), None for the first.
    pub prev: Option<usize>,
    pub lane: Lane,
}

impl Key {
    pub fn new(heads: usize, m: usize, h: usize, n: usize) -> Self {
        let prev = lane_prev_key(n, m);
        let first_in_tile = lane_cols(lane_of(n))[0] == n % TILE;
        let lane = match prev {
            None => Lane::First,
            Some(_) if first_in_tile => Lane::Rescale,
            Some(_) => Lane::Add,
        };
        Self { heads, h, n, prev, lane }
    }

    /// The streams of head h's scores, states, probabilities and lane sums (`fa2::Tensor`).
    pub fn streams(&self) -> [usize; 4] {
        [Tensor::Score, Tensor::State, Tensor::P, Tensor::L].map(|t| stream(self.heads, t, self.h))
    }

    /// The index of mx in the states: 2j for its tile j (r's is 2j + 1).
    pub fn state(&self) -> usize {
        2 * (self.n / TILE)
    }
}

/// Preprocessed columns of `SoftAir`: the role of a row.
#[repr(C)]
pub struct SoftScheduleCols<T> {
    /// 1 iff the row is an element.
    pub active: T,
    /// 1 iff the element's lane case is `Lane::Rescale`: l = fma32(l_prev, r, p).
    pub rescale: T,
    /// 1 iff it is `Lane::Add`: l = l_prev + p. An element of neither is `Lane::First`: l = p.
    pub add: T,
    /// The streams of head h's scores, states, probabilities and lane sums (`Key::streams`).
    pub score_stream: T,
    pub state_stream: T,
    pub p_stream: T,
    pub l_stream: T,
    /// n: the index of s, of the record's p and of its l.
    pub key: T,
    /// The index of mx in the states, 2j (r's is 2j + 1).
    pub state: T,
    /// The index of l_prev, `lane_prev_key`; 0 for the first.
    pub prev: T,
    /// The EX2 ROM, in the first 64 rows.
    pub rom: RomCols<T>,
}

const NUM_SCHEDULE_COLS: usize = size_of::<SoftScheduleCols<u8>>();

/// One row of `SoftAir`: one key.
#[repr(C)]
pub struct SoftCols<T> {
    /// mx · c (`F32(mx * c)`).
    pub scale: MulCols<T>,
    /// fma32(s, c, −F32(mx · c)).
    pub arg: Fma32Cols<T>,
    /// MUFU.EX2 of it.
    pub ex2: Ex2Cols<T>,
    /// p, the EX2 result. **Reference value** (`fa2_prob`).
    pub p: T,
    /// The record's p, BF16(p).
    pub cast: EpilogueCols<T>,
    /// fma32(l_prev, r, p): the step of `Lane::Rescale`.
    pub rescaled: Fma32Cols<T>,
    /// l_prev + p: the step of `Lane::Add`.
    pub sum: SignedAddCols<T>,
    /// The record's l. **Reference value** (`fa2_lane_add`).
    pub l: T,
    /// l's halves.
    pub l_halves: HalvesCols<T>,
    /// How often the elements' rows look up this row's ROM entry. **Proof helper**.
    pub rom_count: T,
}

pub const NUM_SOFT_COLS: usize = size_of::<SoftCols<u8>>();

/// A soft record (`slices.SOFT`): the BF16 p and the FP32 lane sum l.
pub type Record = (u16, u32);

/// The opened inputs of a key: s, mx, r if it rescales, l_prev unless it is the first.
#[derive(Clone, Copy, Debug, Default)]
pub struct SoftInputs {
    pub s: u32,
    pub mx: u32,
    pub r: Option<u32>,
    pub l_prev: Option<u32>,
}

/// `fa2_prob` and `fa2_lane_add` of keys, one row each, with c = `fa2::scale_log2` of the head
/// dimension.
#[derive(Clone, Debug)]
pub struct SoftAir {
    /// c's pattern.
    pub c: u32,
    pub keys: Vec<Key>,
}

impl SoftAir {
    pub fn height(&self) -> usize {
        self.keys.len().max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for the inputs of every key, and the soft record of each, (p, l).
    pub fn trace<F: Field>(&self, inputs: &[SoftInputs]) -> Result<(RowMajorMatrix<F>, Vec<Record>), OutOfScope> {
        assert_eq!(inputs.len(), self.keys.len());
        let mut values = F::zero_vec(self.height() * NUM_SOFT_COLS);
        let mut rows: Vec<&mut SoftCols<F>> = values.chunks_mut(NUM_SOFT_COLS).map(view_mut).collect();
        let mut out = Vec::with_capacity(inputs.len());
        let mut segments = vec![];
        for (c, row) in rows.iter_mut().enumerate() {
            let Some((k, &inp)) = self.keys.get(c).zip(inputs.get(c)) else {
                self.fill_row(row, None, SoftInputs::default())?;
                continue;
            };
            let (record, segment) = self.fill_row(row, Some(k.lane), inp).map_err(|e| OutOfScope(format!("key {} of head {}: {}", k.n, k.h, e.0)))?;
            segments.push(segment);
            out.push(record);
        }
        for s in segments {
            rows[s].rom_count += F::ONE;
        }
        Ok((RowMajorMatrix::new(values, NUM_SOFT_COLS), out))
    }

    /// Fills the row of a key of the lane case `lane` (None for padding). Returns its record
    /// and the EX2 ROM's segment.
    pub fn fill_row<F: Field>(&self, row: &mut SoftCols<F>, lane: Option<Lane>, inp: SoftInputs) -> Result<(Record, usize), OutOfScope> {
        // p = EX2(fma32(s, c, −F32(mx · c)))
        let mc = fp32::fill_mul(&mut row.scale, inp.mx, self.c)?;
        let x = fma32::fill(&mut row.arg, inp.s, self.c, mc ^ (1 << 31))?;
        let (p, segment) = mufu_ex2::fill(&mut row.ex2, x)?;
        row.p = F::from_u32(p);
        let pb = epilogue::fill(&mut row.cast, p);
        // l = p, fma32(l_prev, r, p) or l_prev + p; the other cases' steps idle on zeros
        let (l_prev, r) = (inp.l_prev.unwrap_or(0), inp.r.unwrap_or(0));
        let on = |case: Lane, x: u32| if lane == Some(case) { x } else { 0 };
        let rescaled = fma32::fill(&mut row.rescaled, on(Lane::Rescale, l_prev), on(Lane::Rescale, r), on(Lane::Rescale, p))?;
        let sum = fp32::fill_signed_add(&mut row.sum, on(Lane::Add, l_prev), on(Lane::Add, p))?;
        let l = match lane {
            Some(Lane::First) => p,
            Some(Lane::Rescale) => rescaled,
            Some(Lane::Add) => sum,
            None => 0,
        };
        row.l = F::from_u32(l);
        fill_halves(&mut row.l_halves, l);
        Ok(((pb, l), segment))
    }
}

impl<F: Field> BaseAir<F> for SoftAir {
    fn width(&self) -> usize {
        NUM_SOFT_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_SCHEDULE_COLS);
        for (t, row) in values.chunks_mut(NUM_SCHEDULE_COLS).enumerate() {
            let s: &mut SoftScheduleCols<F> = view_mut(row);
            s.rom = RomCols::of(t, mufu_ex2::SEGMENTS, mufu_ex2::rom_entry);
            let Some(k) = self.keys.get(t) else { continue };
            s.active = F::ONE;
            (s.rescale, s.add) = (F::from_bool(k.lane == Lane::Rescale), F::from_bool(k.lane == Lane::Add));
            let [score, state, p, l] = k.streams().map(F::from_usize);
            (s.score_stream, s.state_stream, s.p_stream, s.l_stream) = (score, state, p, l);
            (s.key, s.state, s.prev) = (F::from_usize(k.n), F::from_usize(k.state()), F::from_usize(k.prev.unwrap_or(0)));
        }
        Some(RowMajorMatrix::new(values, NUM_SCHEDULE_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: InteractionBuilder> Air<AB> for SoftAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row: &SoftCols<AB::Var> = view(main.current_slice());
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &SoftScheduleCols<AB::Var> = view(&schedule);
        let c = AB::Expr::from_u32(self.c);

        // p = EX2(fma32(s, c, −F32(mx · c))), −F32(mx · c) with bit 31 flipped
        let (_, c_mul, mc) = fp32::eval_mul::<AB>(builder, &row.scale);
        builder.assert_eq(c_mul, c.clone());
        let ([_, c_fma, neg], x) = fma32::eval::<AB>(builder, &row.arg);
        builder.assert_eq(c_fma, c);
        let flipped = neg + AB::Expr::from_u64(1 << 31) - AB::Expr::from(row.arg.c.hi.sign) * AB::Expr::from_u64(1 << 32);
        builder.assert_eq(flipped, mc);
        let (y, p) = mufu_ex2::eval::<AB>(builder, &row.ex2, s.active.into());
        builder.assert_eq(y, x);
        builder.when(s.active).assert_eq(row.p, p);
        mufu_ex2::eval_rom::<AB>(builder, &s.rom, row.rom_count);

        // the record's p = BF16(p); its l from the FP32 p: p (the first case: an element of
        // neither other case), fma32(l_prev, r, p) or l_prev + p
        let first = AB::Expr::from(s.active) - s.rescale - s.add;
        let pb = epilogue::eval::<AB>(builder, &row.cast, row.p.into());
        let ([_, _, addend], rescaled) = fma32::eval::<AB>(builder, &row.rescaled);
        builder.when(s.rescale).assert_eq(addend, row.p);
        let (_, b) = fp32::eval_signed_add::<AB>(builder, &row.sum);
        builder.when(s.add).assert_eq(b, row.p);
        builder.assert_eq(row.l, first * row.p + AB::Expr::from(s.rescale) * rescaled + AB::Expr::from(s.add) * row.sum.out);
        let l = eval_halves::<AB>(builder, &row.l_halves, row.l.into());

        // s, mx, r and l_prev from the operands; the record
        let halves = |h: [AB::Var; 2]| h.map(Into::into);
        let r_index = AB::Expr::from(s.state) + AB::Expr::ONE;
        send_fp32::<AB>(builder, s.score_stream.into(), s.key.into(), halves(row.arg.a.halves()), s.active.into());
        send_fp32::<AB>(builder, s.state_stream.into(), s.state.into(), halves(row.scale.a.halves()), s.active.into());
        send_fp32::<AB>(builder, s.state_stream.into(), r_index, halves(row.rescaled.b.halves()), s.rescale.into());
        send_fp32::<AB>(builder, s.l_stream.into(), s.prev.into(), halves(row.rescaled.a.halves()), s.rescale.into());
        send_fp32::<AB>(builder, s.l_stream.into(), s.prev.into(), halves(row.sum.a.halves()), s.add.into());
        BUS.send(builder, [s.p_stream.into(), s.key.into(), pb], Count::bounded(s.active.into(), 1));
        send_fp32::<AB>(builder, s.l_stream.into(), s.key.into(), l, s.active.into());
    }
}
