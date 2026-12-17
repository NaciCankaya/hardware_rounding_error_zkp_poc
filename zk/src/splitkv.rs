//! FlashAttention 2.8.3's split-KV decode path as statements: the decode emulator's
//! `split_row` (`poc/decode.py` of the decode branch: `split_tiles`, `split_end`, `combine`),
//! which a decode step with a batch of at most 16 runs (`fa2_num_splits` > 1).
//!
//! # Design
//!
//! A query row of one head is split into NS splits. Split s takes the 128-key tiles
//! [s·nps, min((s+1)·nps, ceil(T/128))), nps = ceil(ceil(T_max/128) / NS), last tile first, from
//! scratch; a split without a tile is *empty* (o = 0, lse = -inf). Splits with keys are a prefix
//! 0..filled of the NS (`splits`). T, T_max and NS are public: so is every split's range, and with
//! it every schedule below.
//!
//! **The main loop** is the prefill kernel's on 128-key tiles, so its statements are the prefill
//! AIRs with the tile width as their parameter (`SplitStateAir`, `SplitSoftAir`,
//! `SplitValueAir`: `StateAir`, `SoftAir`, `ValueAir` at W = 128). A split is a prefill row whose
//! keys end at end = min(T, 128·hi) and whose last tile is its first processed: `soft::lane_in`
//! and `value::block_in` at `end` give a split's lane chains (32 keys per lane and tile, the first
//! add of a later tile fused with its rescale) and its blocks (rescaled every 8), and `Split::tile`
//! has no maximum before the tile hi - 1. Nothing is copied: the AIRs, their constraints and their
//! tests are the prefill ones. Their committed values are the prefill's, per head row, under
//! global key, tile and block positions: every tile and block lies in one split.
//!
//! **The split's end** (`SplitEndAir`, here) and **the combine** (`combine::CombineWeightsAir`,
//! `combine::CombineOutAir`) are new. The committed tensors, per head row (FP32 values as two
//! halves, the low one first, under the positions given):
//!
//! | tensor | values | written by |
//! |---|---|---|
//! | score | T: key n at 2n | the score K-walk (as prefill) |
//! | state | ceil(T/128) tiles: tile j's (mx, r) at 4j | `SplitStateAir` |
//! | soft | T: key n's (p16, l) at 3n | `SplitSoftAir` |
//! | acc | ceil(T/16) blocks × D: at 2(D·b + d) | `SplitValueAir` |
//! | o | NS × D: split s's o[d] at 2(D·s + d) | `SplitEndAir` |
//! | lse | NS: split s's at 2s | `SplitEndAir` |
//! | weight | NS: split s's combine weight at 2s | `CombineWeightsAir` |
//! | out | the layer's H × D BF16 outputs (prefill's `fa2_out`) | `CombineOutAir` |
//!
//! Empty splits' o, lse and weight are never read: each statement knows from the public
//! schedule which splits are empty, and treats them as the constants they are (below).
//!
//! The statements, each one AIR whose inputs and outputs are committed values on
//! `hidden::BUS`, so that each can be opened against commitments as a `poc.rs` element is:
//!
//! | statement | element | reads | writes | rows |
//! |---|---|---|---|---|
//! | `SplitStateAir` | tile j of a split | its scores, tile j + 1's max (not for the split's first tile) | state j | keys (+ 1) |
//! | `SplitSoftAir` | key n | score n, state n/128, the lane's sum before | soft n | 1 |
//! | `SplitValueAir` | block b | 16 entries' p16, 16 value rows, acc of the block before, r | acc b | D |
//! | `SplitEndAir` | split s with keys | acc of its last block, its 4 lane sums, its max (state of tile lo) | o[s], lse[s] | D |
//! | `CombineWeightsAir` | a head row | lse of the splits with keys | their weights | 2·filled + 1 |
//! | `CombineOutAir` | a head row | weights and o of the splits with keys | its D outputs | D·filled |
//!
//! Widths, main columns (and preprocessed): `SplitEndAir` 395 (15), `CombineWeightsAir` 297 (17),
//! `CombineOutAir` 94 (9); the prefill AIRs' as at W = 64: state 211 (9), soft 291 (7), value
//! 440 (70).
//!
//! **Split end** (one row per value d, like `norm.rs`): total = (l0 + l2) + (l1 + l3) (FP32 adds,
//! 0 for a lane without keys), inv = MUFU.RCP(total), o[d] = acc[d] · inv kept in FP32, and on the
//! first row lse = FFMA(mx, scale, FMUL(MUFU.LG2(total), ln 2)), two roundings, with scale the
//! softmax scale (not times log2 e). Every row has the adds, RCP, LG2, the FMUL and the FFMA; off
//! the first row they idle on zeros and 1.0.
//!
//! **Combine, one statement or two?** The combine is a few operations per split (the max, two
//! EX2 weights, a tree of adds, LG2 and one FFMA) and then D·filled fused multiply-adds, its
//! bulk. One AIR would carry the weights' gadgets beside the FMA (the compare, FMUL, EX2, the
//! add, LG2: 208 columns, with their lookups) on every one of those rows, about three times the
//! columns of the FMA and the BF16 rounding alone. So the combine is two AIRs: `CombineWeightsAir`
//! (wide, 2·filled + 1 rows: the 256-row minimum up to 127 splits) and `CombineOutAir` (one FMA
//! and the BF16 rounding, 94 columns). For NS = 33, D = 128: 4,224 + 67 rows, padded to 8,192
//! either way; 8,192 · 94 + 256 · 297 = 0.85 M main cells for two AIRs against
//! 8,192 · (297 + 5) = 2.5 M for one, at the price of one more AIR in a proof (estimated, not
//! measured: its columns and lookup columns at 114 queries, a few tenths of a MB). The weights
//! pass from one to the other as a committed tensor (`weight`), which makes each its own
//! statement with committed inputs and outputs (one AIR per bundle part, as `bundle.rs` has it).
//! With the weights not committed, the same messages could go over the wire bus instead, both
//! AIRs then in one part.
//!
//! Empty splits in the combine: their lse is -inf, so e = EX2(-inf) = +0 and weight = +0, and
//! their o = 0. Adding +0 to a non-negative sum leaves it unchanged, so the tree of adds skips
//! them (`combine::tree`), and fma(+0, +0, acc) = acc for acc ≠ -0: the chain starts from +0
//! and an FMA in scope (results ±0 or normal) only returns -0 for -0 + -0, so acc is never -0,
//! and the chain skips them too. Split 0 always has keys, so the max is never -inf and the sum
//! of the weights is at least 1 (the largest split's e is EX2(+0) = 1): LG2 takes it.
//!
//! Scope, rejected as out of scope: a lane total of 0, NaN anywhere, an FFMA, FADD or FMUL
//! through `fma.rs` with a subnormal or infinite operand or result, an LSE that is not finite.
//! None occurs for a real row.
//!
//! Zero knowledge: the heights and preprocessed schedules depend on T (the row's keys), T_max (the
//! step's longest row) and NS, all public: the verifier derives the schedule from the batch's
//! shape, so a sequence's proofs show the length of the batch's longest sequence, as the shape
//! does. The traces are proven with the hiding PCS, at least `MIN_HEIGHT` rows, with no public
//! values, and every AIR's LogUp terminal is masked (`decode_terminals_are_masked` in
//! `tests/decode.rs`).

use core::ops::Range;

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::cols::{view, view_mut};
use crate::decode::{OperandCols, OutOfScope};
use crate::fma::{self, FmaCols};
use crate::fp32::{self, AddCols, MulCols};
use crate::hidden::{BUS, MIN_HEIGHT};
use crate::lg2::{self, Lg2Cols};
use crate::norm::{BLOCK, LANES};
use crate::range::{self, checked_value};
use crate::rcp::{self, RcpCols};
use crate::soft::{self, Key, SoftAir};
use crate::state::{StateAir, Tile};
use crate::value::{self, Block, ValueAir};

/// Keys per tile of the split-KV kernel.
pub const SPLIT_TILE: usize = 128;
/// Blocks of 16 keys per tile.
pub const TILE_BLOCKS: usize = SPLIT_TILE / BLOCK;
/// ln 2 and log2 e in FP32, as the kernels have them.
pub const LN2: u32 = 0x3F31_7218;
pub const LOG2E: u32 = 0x3FB8_AA3B;
const ONE: u32 = 0x3F80_0000;

/// The split's main loop: the prefill AIRs on 128-key tiles.
pub type SplitStateAir = StateAir<SPLIT_TILE>;
pub type SplitSoftAir = SoftAir<SPLIT_TILE>;
pub type SplitValueAir = ValueAir<SPLIT_TILE>;

/// The streams of `SplitEndAir` on `hidden::BUS`, each a tensor of the head row.
pub const STREAM_ACC: usize = 0;
pub const STREAM_SOFT: usize = 1;
pub const STREAM_STATE: usize = 2;
pub const STREAM_O: usize = 3;
pub const STREAM_LSE: usize = 4;

/// One split of a head row with `keys` keys: its tiles [lo, hi), processed from hi - 1 down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    pub index: usize,
    pub tiles: Range<usize>,
    pub keys: usize,
}

/// `split_blocks`: the NS splits of a row of T = `keys` keys in a batch whose longest row has
/// `max_keys`.
pub fn splits(keys: usize, ns: usize, max_keys: usize) -> Vec<Split> {
    assert!(ns >= 1 && keys >= 1 && max_keys >= keys);
    let (nps, nb) = (max_keys.div_ceil(SPLIT_TILE).div_ceil(ns), keys.div_ceil(SPLIT_TILE));
    (0..ns).map(|s| Split { index: s, tiles: s * nps..((s + 1) * nps).min(nb).max(s * nps), keys }).collect()
}

/// The splits with keys: a prefix of the splits.
pub fn filled(splits: &[Split]) -> usize {
    let n = splits.iter().take_while(|s| !s.is_empty()).count();
    assert!(n >= 1 && splits[n..].iter().all(Split::is_empty));
    n
}

impl Split {
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// min(T, 128·hi): the split's keys are those below it from 128·lo.
    pub fn end(&self) -> usize {
        self.keys.min(SPLIT_TILE * self.tiles.end)
    }

    pub fn key_range(&self) -> Range<usize> {
        SPLIT_TILE * self.tiles.start..self.end()
    }

    pub fn block_range(&self) -> Range<usize> {
        TILE_BLOCKS * self.tiles.start..self.end().div_ceil(BLOCK)
    }

    /// Tile j: the split's first processed tile, hi - 1, has no maximum before it.
    pub fn tile(&self, j: usize) -> Tile {
        assert!(self.tiles.contains(&j));
        Tile { index: j, keys: SPLIT_TILE.min(self.end() - SPLIT_TILE * j), prev: j + 1 < self.tiles.end }
    }

    /// Key n's lane chain within the split.
    pub fn key(&self, n: usize) -> Key {
        assert!(self.key_range().contains(&n));
        soft::lane_in::<SPLIT_TILE>(n, self.end())
    }

    /// Block b within the split.
    pub fn block(&self, b: usize) -> Block {
        assert!(self.block_range().contains(&b));
        value::block_in::<SPLIT_TILE>(b, self.end())
    }

    /// The split's end: its last block (the last one of tile lo, processed last), the tile
    /// whose maximum is the split's (lo), and per lane the key with its final sum: its last
    /// column in tile lo. A lane has none only if the split is one tile of fewer than 8 keys.
    pub fn split_end(&self) -> SplitEnd {
        let lo = self.tiles.start;
        assert!(!self.is_empty());
        let (first, n) = (SPLIT_TILE * lo, self.end() - SPLIT_TILE * lo);
        let column = |t: usize, i: usize| 8 * (i / 2) + 2 * t + i % 2;
        let lanes = core::array::from_fn(|t| (0..SPLIT_TILE / 4).rev().map(|i| column(t, i)).find(|&c| c < n).map(|c| first + c));
        SplitEnd { split: self.index, block: (TILE_BLOCKS * lo + TILE_BLOCKS - 1).min(self.end().div_ceil(BLOCK) - 1), tile: lo, lanes }
    }
}

/// `split_end`: (o, lse) of a split from its final accumulators, its lane sums (none for a lane
/// without keys) and its max; `scale` is the softmax scale, an FP32 pattern.
pub fn split_end(acc: &[u32], lanes: [Option<u32>; LANES], mx: u32, scale: u32) -> Result<(Vec<u32>, u32), OutOfScope> {
    let l = lanes.map(|l| l.unwrap_or(0));
    if let Some(bad) = l.iter().find(|&&v| v >> 31 == 1 || v > 0x7F80_0000) {
        return Err(OutOfScope(format!("the lane sum {bad:#010x} is negative or NaN")));
    }
    let f = f32::from_bits;
    let add = |a: u32, b: u32| (f(a) + f(b)).to_bits();
    let total = add(add(l[0], l[2]), add(l[1], l[3]));
    let inv = rcp::rcp(total)?;
    let o = acc.iter().map(|&a| (f(a) * f(inv)).to_bits()).collect();
    let x = (f(lg2::lg2(total)?) * f(LN2)).to_bits();
    Ok((o, fma::fma(mx, scale, x)?))
}

/// The end of one split: where its inputs are in the head row's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitEnd {
    pub split: usize,
    pub block: usize,
    pub tile: usize,
    pub lanes: [Option<usize>; LANES],
}

/// The ends of splits of one head row (every split with keys, or some).
#[derive(Clone, Debug)]
pub struct SplitEndAir {
    pub ends: Vec<SplitEnd>,
    /// Values per head row.
    pub dim: usize,
    /// The softmax scale, an FP32 pattern.
    pub scale: u32,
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
    /// On a first row, the position of the split's max (stream `STREAM_STATE`) and of its lse.
    state_at: T,
    lse_at: T,
    /// The positions of the row's accumulator and of its output o[d].
    acc_at: T,
    o_at: T,
}

const NUM_SCHEDULE_COLS: usize = size_of::<ScheduleCols<u8>>();

#[repr(C)]
struct EndCols<T> {
    /// l0 + l2, l1 + l3 and their sum on an element's first row; 0 + 0 elsewhere.
    sum02: AddCols<T>,
    sum13: AddCols<T>,
    total: AddCols<T>,
    /// MUFU.RCP of the total on a first row, of 1.0 elsewhere.
    rcp: RcpCols<T>,
    /// inv, the same on every row of an element; 0 on padding rows.
    inv: T,
    /// acc[d] · inv, and its halves.
    scaled: MulCols<T>,
    o_lo: [T; 1],
    o_hi: [T; 1],
    /// MUFU.LG2 of the total (of 1.0 off a first row), its product with ln 2, and
    /// fma(mx, scale, that); the halves of the result, lse, on a first row (else 0).
    lg2: Lg2Cols<T>,
    lmul: MulCols<T>,
    lse: FmaCols<T>,
    lse_lo: [T; 1],
    lse_hi: [T; 1],
}

const NUM_COLS: usize = size_of::<EndCols<u8>>();

/// The inputs of one split's end: its final accumulators, its lane sums, its max.
pub type EndInputs = (Vec<u32>, [Option<u32>; LANES], u32);

impl SplitEndAir {
    pub fn height(&self) -> usize {
        (self.ends.len() * self.dim).max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for every split's inputs, and its (o, lse).
    pub fn trace<F: PrimeField64>(&self, inputs: &[EndInputs]) -> Result<(RowMajorMatrix<F>, Vec<(Vec<u32>, u32)>), OutOfScope> {
        assert_eq!(inputs.len(), self.ends.len());
        let mut values = F::zero_vec(self.height() * NUM_COLS);
        let mut rows = values.chunks_mut(NUM_COLS);
        let mut out = Vec::with_capacity(inputs.len());
        for (e, (acc, lanes, mx)) in self.ends.iter().zip(inputs) {
            assert!(acc.len() == self.dim && lanes.map(|l| l.is_some()) == e.lanes.map(|l| l.is_some()));
            let at = |x: OutOfScope| OutOfScope(format!("split {}: {}", e.split, x.0));
            let (o, lse) = split_end(acc, *lanes, *mx, self.scale).map_err(at)?;
            let mut inv = 0;
            for (d, &a) in acc.iter().enumerate() {
                let row: &mut EndCols<F> = view_mut(rows.next().unwrap());
                let (r, x) = fill_head(row, (d == 0).then(|| (lanes.map(|l| l.unwrap_or(0)), *mx, self.scale))).map_err(at)?;
                if d == 0 {
                    inv = r;
                    debug_assert_eq!(x, lse);
                }
                let y = fill_out(row, a, inv).map_err(at)?;
                debug_assert_eq!(y, o[d]);
            }
            out.push((o, lse));
        }
        for row in rows {
            let row: &mut EndCols<F> = view_mut(row);
            fill_head(row, None)?;
            fill_out(row, 0, 0)?;
        }
        Ok((RowMajorMatrix::new(values, NUM_COLS), out))
    }
}

/// Fills a row's adds, RCP, LG2, FMUL and FFMA: of the lanes, the max and the scale on a first
/// row, idle elsewhere. Returns (MUFU.RCP of the total or of 1.0, lse or 0).
fn fill_head<F: Field>(row: &mut EndCols<F>, x: Option<([u32; LANES], u32, u32)>) -> Result<(u32, u32), OutOfScope> {
    let (l, mx, scale) = x.unwrap_or(([0; LANES], 0, 0));
    let a = fp32::fill_add(&mut row.sum02, l[0], l[2])?;
    let b = fp32::fill_add(&mut row.sum13, l[1], l[3])?;
    let total = fp32::fill_add(&mut row.total, a, b)?;
    let v = if x.is_some() { total } else { ONE };
    let r = rcp::fill(&mut row.rcp, v)?;
    let lg = lg2::fill(&mut row.lg2, v)?;
    let lx = fp32::fill_mul(&mut row.lmul, lg, if x.is_some() { LN2 } else { 0 })?;
    let lse = fma::fill(&mut row.lse, mx, scale, lx)?;
    range::fill(&mut row.lse_lo, i64::from(lse & 0xFFFF));
    range::fill(&mut row.lse_hi, i64::from(lse >> 16));
    Ok((r, lse))
}

/// Fills a row's inv and o[d] = acc[d] · inv. Returns o[d].
fn fill_out<F: Field>(row: &mut EndCols<F>, acc: u32, inv: u32) -> Result<u32, OutOfScope> {
    row.inv = F::from_u32(inv);
    let o = fp32::fill_mul(&mut row.scaled, acc, inv)?;
    range::fill(&mut row.o_lo, i64::from(o & 0xFFFF));
    range::fill(&mut row.o_hi, i64::from(o >> 16));
    Ok(o)
}

impl<F: Field> BaseAir<F> for SplitEndAir {
    fn width(&self) -> usize {
        NUM_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_SCHEDULE_COLS);
        let mut rows = values.chunks_mut(NUM_SCHEDULE_COLS);
        for e in &self.ends {
            for d in 0..self.dim {
                let s: &mut ScheduleCols<F> = view_mut(rows.next().unwrap());
                (s.active, s.first, s.link) = (F::ONE, F::from_bool(d == 0), F::from_bool(d + 1 < self.dim));
                if d == 0 {
                    s.lane = e.lanes.map(|l| F::from_bool(l.is_some()));
                    s.lane_at = e.lanes.map(|l| F::from_usize(l.map_or(0, |n| 3 * n + 1)));
                    (s.state_at, s.lse_at) = (F::from_usize(4 * e.tile), F::from_usize(2 * e.split));
                }
                (s.acc_at, s.o_at) = (F::from_usize(2 * (self.dim * e.block + d)), F::from_usize(2 * (self.dim * e.split + d)));
            }
        }
        Some(RowMajorMatrix::new(values, NUM_SCHEDULE_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        let idx: Vec<usize> = (0..NUM_COLS).collect();
        let row: &EndCols<usize> = view(&idx);
        vec![row.inv]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

impl<AB: InteractionBuilder> Air<AB> for SplitEndAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local: Vec<AB::Var> = main.current_slice().to_vec();
        let next: Vec<AB::Var> = main.next_slice().to_vec();
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let (row, next, s): (&EndCols<AB::Var>, &EndCols<AB::Var>, &ScheduleCols<AB::Var>) = (view(&local), view(&next), view(&schedule));
        let k = |v: u64| AB::Expr::from_u64(v);
        let halves = |o: &OperandCols<AB::Var>| [AB::Expr::from(o.lo[0]), o.hi.pattern.into()];
        let first: AB::Expr = s.first.into();
        let on_first = |x: AB::Expr| x * first.clone() + k(u64::from(ONE)) * (AB::Expr::ONE - first.clone());

        // total = (l0 + l2) + (l1 + l3): the lane sums from the bus, 0 for a lane without keys
        // and off a first row
        let (l0, l2) = fp32::eval_add::<AB>(builder, &row.sum02);
        let (l1, l3) = fp32::eval_add::<AB>(builder, &row.sum13);
        let (a, b) = fp32::eval_add::<AB>(builder, &row.total);
        builder.assert_eq(a, row.sum02.out);
        builder.assert_eq(b, row.sum13.out);
        let lanes = [(l0, &row.sum02.a), (l1, &row.sum13.a), (l2, &row.sum02.b), (l3, &row.sum13.b)];
        for (t, (bits, operand)) in lanes.into_iter().enumerate() {
            builder.when(AB::Expr::ONE - s.lane[t]).assert_zero(bits);
            for (i, half) in halves(operand).into_iter().enumerate() {
                BUS.send(builder, [k(STREAM_SOFT as u64), AB::Expr::from(s.lane_at[t]) + k(i as u64), half], Count::bounded(s.lane[t].into(), 1));
            }
        }

        // inv = MUFU.RCP(total) on the first row (of 1.0 elsewhere), carried down the element
        let (v, r) = rcp::eval::<AB>(builder, &row.rcp);
        builder.assert_eq(v, on_first(row.total.out.into()));
        builder.when(s.first).assert_eq(row.inv, r);
        builder.when_transition().when(s.link).assert_eq(next.inv, row.inv);
        builder.when(AB::Expr::ONE - s.active).assert_zero(row.inv);

        // o[d] = acc[d] · inv, kept in FP32
        let (acc, mb, product) = fp32::eval_mul::<AB>(builder, &row.scaled);
        builder.assert_eq(mb, row.inv);
        builder.when(AB::Expr::ONE - s.active).assert_zero(acc);
        let (o_lo, o_hi) = (checked_value::<AB>(builder, &row.o_lo, 16), checked_value::<AB>(builder, &row.o_hi, 16));
        builder.assert_eq(o_hi.clone() * k(1 << 16) + o_lo.clone(), product);

        // lse = fma(mx, scale, MUFU.LG2(total) · ln 2) on the first row; the gadgets idle on 1.0
        // and zeros elsewhere
        let (x, lg) = lg2::eval::<AB>(builder, &row.lg2);
        builder.assert_eq(x, on_first(row.total.out.into()));
        let (ma, mb, lx) = fp32::eval_mul::<AB>(builder, &row.lmul);
        builder.assert_eq(ma, lg);
        builder.assert_eq(mb, k(u64::from(LN2)) * first.clone());
        let ([fa, fb, fc], lse) = fma::eval::<AB>(builder, &row.lse);
        builder.when(AB::Expr::ONE - first.clone()).assert_zero(fa);
        builder.assert_eq(fb, k(u64::from(self.scale)) * first.clone());
        builder.assert_eq(fc, lx);
        let (lse_lo, lse_hi) = (checked_value::<AB>(builder, &row.lse_lo, 16), checked_value::<AB>(builder, &row.lse_hi, 16));
        builder.assert_eq(lse_hi.clone() * k(1 << 16) + lse_lo.clone(), lse * first.clone());

        // the values read and written
        let send = |builder: &mut AB, stream: usize, base: AB::Var, values: [AB::Expr; 2], count: AB::Var| {
            for (i, value) in values.into_iter().enumerate() {
                BUS.send(builder, [k(stream as u64), AB::Expr::from(base) + k(i as u64), value], Count::bounded(count.into(), 1));
            }
        };
        send(builder, STREAM_STATE, s.state_at, halves(&row.lse.a), s.first);
        send(builder, STREAM_ACC, s.acc_at, halves(&row.scaled.a), s.active);
        send(builder, STREAM_O, s.o_at, [o_lo, o_hi], s.active);
        send(builder, STREAM_LSE, s.lse_at, [lse_lo, lse_hi], s.first);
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
    /// The softmax scale 1/sqrt(128).
    const SCALE: u32 = 0x3DB5_04F3;
    /// Rows 0..4: the end of a one-key split (the last of a row of 4097 keys and 33 splits),
    /// lanes 1..3 without keys; rows 4..8: a split of a full tile; row 8: the first padding row.
    const A: usize = 0;
    const PAD: usize = 2 * DIM;
    const ACC: [[f32; DIM]; 2] = [[1.5, -0.75, 3.0, 0.125], [-2.0, 0.5, 6.25, -0.375]];
    const LANES: [[f32; 4]; 2] = [[1.5, 0.0, 0.0, 0.0], [0.5, 1.25, 2.0, 0.75]];
    const MAX: [f32; 2] = [2.5, -1.0];

    fn air() -> SplitEndAir {
        let a = splits(4097, 33, 4097)[32].split_end();
        assert_eq!(a.lanes.map(|l| l.is_some()), [true, false, false, false]);
        SplitEndAir { ends: vec![a, splits(4200, 33, 4200)[3].split_end()], dim: DIM, scale: SCALE }
    }

    fn inputs() -> Vec<EndInputs> {
        (0..2).map(|k| (ACC[k].map(f32::to_bits).to_vec(), core::array::from_fn(|t| (k == 1 || t == 0).then(|| LANES[k][t].to_bits())), MAX[k].to_bits())).collect()
    }

    fn honest() -> RowMajorMatrix<Val> {
        let t = air().trace(&inputs()).unwrap().0;
        assert!(breaks(&air(), &t).nothing());
        t
    }

    fn row(t: &mut RowMajorMatrix<Val>, r: usize) -> &mut EndCols<Val> {
        view_mut(&mut t.values[r * NUM_COLS..(r + 1) * NUM_COLS])
    }

    /// What a prover gives split A's gadgets; `None`: the honest operand for what the gadgets
    /// before it give.
    #[derive(Clone, Copy, Default)]
    struct Claim {
        /// The lane sums added on the first row, and the last add's operands.
        lanes: Option<[u32; 4]>,
        total: Option<(u32, u32)>,
        /// The arguments of the reciprocal and of LG2.
        rcp: Option<u32>,
        lg2: Option<u32>,
        /// inv on the first row, and from a later row on; the factor of a row's product.
        inv: Option<u32>,
        switch: Option<(usize, u32)>,
        factor: Option<(usize, u32)>,
        /// The operands of the FMUL and of the FFMA on the first row.
        lmul: Option<(u32, u32)>,
        ffma: Option<(u32, u32, u32)>,
    }

    /// Fills split A's rows from the claim, every gadget on the results of those before it.
    fn fill(t: &mut RowMajorMatrix<Val>, claim: Claim) {
        let b = f32::to_bits;
        let mut inv = 0;
        for d in 0..DIM {
            let first = d == 0;
            let row = row(t, A + d);
            let l = if first { claim.lanes.unwrap_or(LANES[0].map(b)) } else { [0; 4] };
            let s02 = fp32::fill_add(&mut row.sum02, l[0], l[2]).unwrap();
            let s13 = fp32::fill_add(&mut row.sum13, l[1], l[3]).unwrap();
            let (ta, tb) = if first { claim.total.unwrap_or((s02, s13)) } else { (s02, s13) };
            let total = fp32::fill_add(&mut row.total, ta, tb).unwrap();
            let v = if first { total } else { ONE };
            let r = rcp::fill(&mut row.rcp, if first { claim.rcp.unwrap_or(v) } else { ONE }).unwrap();
            if first {
                inv = claim.inv.unwrap_or(r);
            }
            if let Some((_, other)) = claim.switch.filter(|s| s.0 == d) {
                inv = other;
            }
            row.inv = Val::from_u32(inv);
            let factor = claim.factor.filter(|f| f.0 == d).map_or(inv, |f| f.1);
            let o = fp32::fill_mul(&mut row.scaled, b(ACC[0][d]), factor).unwrap();
            (row.o_lo[0], row.o_hi[0]) = (Val::from_u32(o & 0xFFFF), Val::from_u32(o >> 16));
            let lg = lg2::fill(&mut row.lg2, if first { claim.lg2.unwrap_or(v) } else { ONE }).unwrap();
            let (ma, mb) = if first { claim.lmul.unwrap_or((lg, LN2)) } else { (lg, 0) };
            let lx = fp32::fill_mul(&mut row.lmul, ma, mb).unwrap();
            let (fa, fb, fc) = if first { claim.ffma.unwrap_or((b(MAX[0]), SCALE, lx)) } else { (0, 0, lx) };
            let lse = fma::fill(&mut row.lse, fa, fb, fc).unwrap();
            (row.lse_lo[0], row.lse_hi[0]) = (Val::from_u32(lse & 0xFFFF), Val::from_u32(lse >> 16));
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
        // the last add on other operands than the two sums before it (l0 + l2 = 1.5, l1 + l3 = 0)
        cheat(0, Claim { total: Some((b(2.0), 0)), ..Claim::default() });
        cheat(0, Claim { total: Some((b(1.5), b(2.0))), ..Claim::default() });
        // a sum for a lane without keys, in each of lanes 1, 2 and 3 (load-bearing: a split of one
        // tile of at most 4 keys has keys in lane 0 only)
        cheat(0, Claim { lanes: Some([b(1.5), b(4.0), 0, 0]), ..Claim::default() });
        cheat(0, Claim { lanes: Some([b(1.5), 0, b(4.0), 0]), ..Claim::default() });
        cheat(0, Claim { lanes: Some([b(1.5), 0, 0, b(4.0)]), ..Claim::default() });
        // the reciprocal of another value than the total; another inv than the reciprocal;
        // another inv from the third row on; another factor than inv on one row
        cheat(0, Claim { rcp: Some(b(3.0)), ..Claim::default() });
        cheat(0, Claim { inv: Some(b(0.25)), ..Claim::default() });
        cheat(1, Claim { switch: Some((2, b(0.25))), ..Claim::default() });
        cheat(2, Claim { factor: Some((2, b(0.25))), ..Claim::default() });
        // LG2 of another value than the total; the FMUL of another value than its result, by
        // another constant than ln 2; the FFMA with another scale, of another product
        cheat(0, Claim { lg2: Some(b(3.0)), ..Claim::default() });
        cheat(0, Claim { lmul: Some((b(2.0), LN2)), ..Claim::default() });
        let lg = lg2::lg2(b(1.5)).unwrap();
        cheat(0, Claim { lmul: Some((lg, b(0.5))), ..Claim::default() });
        let lx = (f32::from_bits(lg) * f32::from_bits(LN2)).to_bits();
        cheat(0, Claim { ffma: Some((b(MAX[0]), b(0.25), lx)), ..Claim::default() });
        cheat(0, Claim { ffma: Some((b(MAX[0]), SCALE, b(0.5))), ..Claim::default() });
        // a sum in lane 0 off the first row (on a first row it always has keys), its total refitted
        let mut t = honest();
        let r = row(&mut t, A + 1);
        let s02 = fp32::fill_add(&mut r.sum02, b(1.0), 0).unwrap();
        fp32::fill_add(&mut r.total, s02, 0).unwrap();
        hit.insert(breaks(&air, &t).one_constraint(A + 1));
        // a max off the first row (its FFMA idles on another value: harmless by itself)
        let mut t = honest();
        fma::fill(&mut row(&mut t, A + 1).lse, b(1.0), 0, 0).unwrap();
        hit.insert(breaks(&air, &t).one_constraint(A + 1));
        // a padding row: an inv, and an accumulator, that are not zero (its values are not
        // sent: harmless by themselves)
        let mut t = honest();
        let padding = row(&mut t, PAD);
        padding.inv = Val::from_u32(b(0.5));
        fp32::fill_mul(&mut padding.scaled, 0, b(0.5)).unwrap();
        hit.insert(breaks(&air, &t).one_constraint(PAD));
        let mut t = honest();
        fp32::fill_mul(&mut row(&mut t, PAD).scaled, b(1.0), 0).unwrap();
        hit.insert(breaks(&air, &t).one_constraint(PAD));
        // the halves of o and of lse: 2^16 more in the low one with one less in the high one; a
        // low half one off with the high half the field element that fits; another value
        for (r, of_o) in [(A + 1, true), (A, false)] {
            let halves = |t: &mut RowMajorMatrix<Val>| -> (Val, Val) {
                let x = row(t, r);
                if of_o { (x.o_lo[0], x.o_hi[0]) } else { (x.lse_lo[0], x.lse_hi[0]) }
            };
            let set = |t: &mut RowMajorMatrix<Val>, lo: Val, hi: Val| {
                let x = row(t, r);
                if of_o {
                    (x.o_lo[0], x.o_hi[0]) = (lo, hi);
                } else {
                    (x.lse_lo[0], x.lse_hi[0]) = (lo, hi);
                }
            };
            let mut t = honest();
            let (lo, hi) = halves(&mut t);
            set(&mut t, lo + Val::from_u32(1 << 16), hi - Val::ONE);
            breaks(&air, &t).one_range_check(r, 1);
            let mut t = honest();
            set(&mut t, lo + Val::ONE, hi - Val::from_u32(1 << 16).inverse());
            breaks(&air, &t).one_range_check(r, 1);
            let mut t = honest();
            set(&mut t, lo, hi + Val::ONE);
            hit.insert(breaks(&air, &t).one_constraint(r));
        }

        // 20 constraints, each broken alone by a witness above, and 4 range checks
        assert_eq!(hit.len(), 20, "{hit:?}");
    }
}
