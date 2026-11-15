//! FlashAttention-2's running state after a tile: `fa2_state` of `poc/slices.py`, for tile j
//! of head h of a query row of m keys (the element ("fa2_state", l, h, j)), with the scores
//! and the states private (`hidden::BUS`):
//!
//! ```text
//! mx = F32(scores.max())               the tile's k = min(64, m − 64j) scores
//! the first tile FlashAttention processes (the last, j = n_tiles − 1):
//!     state[j] = (mx, +0)
//! every later one:
//!     mx = max(mx, prev_max)           Python's max: prev_max if prev_max > mx, else mx
//!     r  = EX2(F32(F32(prev_max − mx) · c))
//!     state[j] = (mx, r)
//! ```
//!
//! with prev_max the running max of tile j + 1 (the first value of `state[j + 1]`), c =
//! `fa2::scale_log2` and EX2 MUFU.EX2 (`mufu_ex2.rs`). Whether the tile is the first and its
//! k are public, from m and j (`Tile`), and are preprocessed columns.
//!
//! Element c is block c of the trace, 65 rows: the score rows i = 0 .. 64, then the tail row.
//! Every row has the same columns, and padding rows after the last block, up to a power of
//! two, go nowhere:
//!   * score row i < k: s_i (`fp32::OrderCols`), sent as value 64j + i of head h's scores
//!     (`fa2::Tensor`), and s_i <= the tile's max (`fp32::eval_at_most`). The rows i >= k hold
//!     the tile's max in place of a score.
//!   * the tile's max is the first operand of the max (`fp32::eval_max`) on every row, the
//!     same on every row of the block (a transition constraint). It is one of the tile's
//!     scores: `pick` is nonzero only on score rows whose s_i it equals, and the picks of a
//!     block, summed in `picks` from its first row, are 1 on its tail row, so one of them is
//!     nonzero (a pick need not be 0 or 1). Being at least every score and attained by one,
//!     it is their maximum; zeros of both signs do not compare in `eval_at_most`, so it is
//!     numpy's.
//!   * the tail row: mx = the tile's max (the first tile), or the max with prev_max, which it
//!     receives as value 2(j + 1) of h's states; prev_max + (−mx) (`fp32::eval_signed_add`,
//!     −mx's pattern mx's with bit 31 flipped, an expression of the operand's sign as in
//!     `rope.rs`), its product with c (`fp32::eval_mul`), and MUFU.EX2 (`mufu_ex2::eval`). It
//!     sends mx and r, as their halves, as values 2j and 2j + 1 of h's states.
//!
//! The EX2 ROM is a table in preprocessed columns of the first 64 rows of the trace, with a
//! count column that the tail rows of later tiles count in (`mufu_ex2::eval_rom`). Every row
//! has an EX2 instance; it looks up the ROM on those tail rows only, and only there r is its
//! result. On the first tile's tail r = +0.
//!
//! Scope: every pattern of the scores and of prev_max but: NaN, which has no order; a tile
//! whose maximum is a zero attained with both signs (numpy's `max` returns either by the
//! zeros' places); and prev_max infinite and equal to mx (prev_max = +inf, or both −inf),
//! where prev_max − mx is inf − inf, the default NaN, which MUFU.EX2 does not take. Infinite
//! and NaN scores arise from inputs without NaN only from a dot product that overflowed.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;
use p3_matrix::dense::RowMajorMatrix;

use crate::cols::{view, view_mut};
use crate::decode::OutOfScope;
use crate::fa2::{Tensor, stream};
use crate::fp32::{self, MaxCols, MulCols, OrderCols, SignedAddCols, order_halves};
use crate::gadgets::not;
use crate::hidden::{HalvesCols, MIN_HEIGHT, eval_halves, fill_halves, send_fp32};
use crate::layout::{TILE, n_tiles};
use crate::mufu::RomCols;
use crate::mufu_ex2::{self, Ex2Cols};

/// Rows per element: the score rows and the tail row.
pub const BLOCK_ROWS: usize = TILE + 1;

/// Tile j of head h as FlashAttention processes it (`fa2_row`), for a query row of m keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    /// The model's heads.
    pub heads: usize,
    pub h: usize,
    pub j: usize,
    /// Its keys below m: 64, fewer in a partial last tile.
    pub keys: usize,
    /// It is not the first FlashAttention processes: it reads prev_max and rescales.
    pub rescale: bool,
}

impl Tile {
    pub fn new(heads: usize, m: usize, h: usize, j: usize) -> Self {
        Self { heads, h, j, keys: (TILE * j + TILE).min(m) - TILE * j, rescale: j + 1 < n_tiles(m) }
    }

    /// The streams of head h's scores and states (`fa2::Tensor`).
    pub fn streams(&self) -> [usize; 2] {
        [stream(self.heads, Tensor::Score, self.h), stream(self.heads, Tensor::State, self.h)]
    }
}

/// Preprocessed columns of `StateAir`: the role of a row of a block.
#[repr(C)]
pub struct StateScheduleCols<T> {
    /// 1 iff the row is score i < k of a tile: it sends s_i.
    pub key: T,
    /// 1 on the first row of a block: the picks start.
    pub start: T,
    /// 1 if the next row is of the same block: the same tile's max, the picks go on.
    pub same: T,
    /// 1 on the tail row.
    pub tail: T,
    /// 1 on the tail row of a tile after the first: it reads prev_max, rescales, and its EX2
    /// looks up the ROM.
    pub rescale: T,
    /// The stream of head h's scores (`Tile::streams`).
    pub score_stream: T,
    /// The stream of head h's states.
    pub state_stream: T,
    /// The index of s_i on a score row of a key: 64j + i.
    pub score: T,
    /// The index of mx in the states: 2j (r's is 2j + 1, prev_max's 2j + 2).
    pub state: T,
    /// The EX2 ROM, in the first 64 rows.
    pub rom: RomCols<T>,
}

const NUM_SCHEDULE_COLS: usize = size_of::<StateScheduleCols<u8>>();

/// One row of `StateAir`.
#[repr(C)]
pub struct StateCols<T> {
    /// s_i on a score row of a key, the tile's max elsewhere. **Reference value**
    /// (`scores[i]`).
    pub score: OrderCols<T>,
    /// key(the tile's max) − key(s_i) − (the signs differ), two limbs. **Proof helper**:
    /// s_i <= the tile's max (`fp32::eval_at_most`).
    pub at_most: [T; 2],
    /// Nonzero only if s_i is the tile's max; 1 on one such row. **Proof helper**.
    pub pick: T,
    /// The picks of the block up to this row. **Proof helper**: 1 on the tail row.
    pub picks: T,
    /// max(the tile's max, prev_max) (`max(mx, F32(prev_max))`): its first operand is the
    /// tile's max (`F32(scores.max())`) on every row of the block, its second prev_max on the
    /// tail row of a later tile.
    pub max: MaxCols<T>,
    /// mx on the tail row. **Reference value** (`mx` that `fa2_state` returns).
    pub mx: T,
    /// mx's halves.
    pub mx_halves: HalvesCols<T>,
    /// prev_max + (−mx) (`F32(prev_max - mx)`).
    pub diff: SignedAddCols<T>,
    /// F32(prev_max − mx) · c.
    pub scale: MulCols<T>,
    /// MUFU.EX2 of the product.
    pub ex2: Ex2Cols<T>,
    /// r on the tail row: the EX2 result, +0 for the first tile. **Reference value** (`r`
    /// that `fa2_state` returns).
    pub r: T,
    /// r's halves.
    pub r_halves: HalvesCols<T>,
    /// How often the tail rows look up this row's ROM entry. **Proof helper**.
    pub rom_count: T,
}

pub const NUM_STATE_COLS: usize = size_of::<StateCols<u8>>();

/// The opened inputs of a tile: its k scores, and prev_max if it rescales.
pub struct StateInputs<'a> {
    pub scores: &'a [u32],
    pub prev_max: Option<u32>,
}

/// `fa2_state` of tiles, a block of 65 rows each, with c = `fa2::scale_log2` of the head
/// dimension.
#[derive(Clone, Debug)]
pub struct StateAir {
    /// c's pattern.
    pub c: u32,
    pub tiles: Vec<Tile>,
}

/// The pattern of the columns' value (`fp32::eval_order` constrains them).
fn order_pattern<AB: AirBuilder>(c: &OrderCols<AB::Var>) -> AB::Expr {
    let [lo, hi] = order_halves::<AB>(c);
    hi * AB::Expr::from_u64(1 << 16) + lo
}

impl StateAir {
    pub fn height(&self) -> usize {
        (self.tiles.len() * BLOCK_ROWS).max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for the inputs of every tile, and the state of each, (mx, r).
    pub fn trace<F: Field>(&self, inputs: &[StateInputs]) -> Result<(RowMajorMatrix<F>, Vec<[u32; 2]>), OutOfScope> {
        assert_eq!(inputs.len(), self.tiles.len());
        let mut values = F::zero_vec(self.height() * NUM_STATE_COLS);
        let mut rows: Vec<&mut StateCols<F>> = values.chunks_mut(NUM_STATE_COLS).map(view_mut).collect();
        let mut out = Vec::with_capacity(inputs.len());
        let mut segments = vec![];
        for (c, block) in rows.chunks_mut(BLOCK_ROWS).enumerate() {
            let Some((tile, inp)) = self.tiles.get(c).zip(inputs.get(c)) else {
                for row in block {
                    self.fill_row(row, 0, 0, None)?;
                }
                continue;
            };
            let at = |e: OutOfScope| OutOfScope(format!("tile {} of head {}: {}", tile.j, tile.h, e.0));
            // F32(scores.max()), picked at the first score that attains it
            let tile_max = fp32::tile_max(inp.scores).map_err(at)?;
            let picked = inp.scores.iter().position(|&s| s == tile_max).unwrap();
            let (tail, scores) = block.split_last_mut().unwrap();
            for (i, row) in scores.iter_mut().enumerate() {
                (row.pick, row.picks) = (F::from_bool(i == picked), F::from_bool(i >= picked));
                self.fill_row(row, inp.scores.get(i).copied().unwrap_or(tile_max), tile_max, None).map_err(at)?;
            }
            // the tail row: (mx, +0), or (max(mx, prev_max), r)
            tail.picks = F::ONE;
            let (state, segment) = self.fill_row(tail, tile_max, tile_max, inp.prev_max.filter(|_| tile.rescale)).map_err(at)?;
            segments.extend(segment);
            out.push(state);
        }
        for s in segments {
            rows[s].rom_count += F::ONE;
        }
        Ok((RowMajorMatrix::new(values, NUM_STATE_COLS), out))
    }

    /// Fills a row with s_i (or the max), the tile's max, and on the tail row of a later tile
    /// prev_max. Returns (mx, r) as the tail row computes them (the first tile's: (the max,
    /// +0)), and the EX2 ROM's segment where it looks it up.
    pub fn fill_row<F: Field>(&self, row: &mut StateCols<F>, score: u32, tile_max: u32, prev_max: Option<u32>) -> Result<([u32; 2], Option<usize>), OutOfScope> {
        fp32::fill_order(&mut row.score, score)?;
        fp32::fill_at_most(&mut row.at_most, score, tile_max)?;
        let mx = fp32::fill_max(&mut row.max, tile_max, prev_max.unwrap_or(tile_max))?;
        // r = EX2(F32(F32(prev_max − mx) · c)), idle on 0 elsewhere
        let diff = fp32::fill_signed_add(&mut row.diff, prev_max.unwrap_or(0), if prev_max.is_some() { mx ^ (1 << 31) } else { 0 })?;
        let scaled = fp32::fill_mul(&mut row.scale, diff, self.c)?;
        let (r, segment) = mufu_ex2::fill(&mut row.ex2, scaled)?;
        let r = if prev_max.is_some() { r } else { 0 };
        (row.mx, row.r) = (F::from_u32(mx), F::from_u32(r));
        fill_halves(&mut row.mx_halves, mx);
        fill_halves(&mut row.r_halves, r);
        Ok(([mx, r], prev_max.map(|_| segment)))
    }
}

impl<F: Field> BaseAir<F> for StateAir {
    fn width(&self) -> usize {
        NUM_STATE_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_SCHEDULE_COLS);
        for (t, row) in values.chunks_mut(NUM_SCHEDULE_COLS).enumerate() {
            let s: &mut StateScheduleCols<F> = view_mut(row);
            s.rom = RomCols::of(t, mufu_ex2::SEGMENTS, mufu_ex2::rom_entry);
            let (c, i) = (t / BLOCK_ROWS, t % BLOCK_ROWS);
            let Some(tile) = self.tiles.get(c) else { continue };
            s.key = F::from_bool(i < tile.keys);
            s.start = F::from_bool(i == 0);
            s.same = F::from_bool(i < TILE);
            s.tail = F::from_bool(i == TILE);
            s.rescale = F::from_bool(i == TILE && tile.rescale);
            let [score, state] = tile.streams();
            (s.score_stream, s.state_stream) = (F::from_usize(score), F::from_usize(state));
            s.score = F::from_usize(if i < tile.keys { TILE * tile.j + i } else { 0 });
            s.state = F::from_usize(2 * tile.j);
        }
        Some(RowMajorMatrix::new(values, NUM_SCHEDULE_COLS))
    }

    /// The columns read at the next row: the tile's max and the picks.
    fn main_next_row_columns(&self) -> Vec<usize> {
        let idx: Vec<usize> = (0..NUM_STATE_COLS).collect();
        let row: &StateCols<usize> = view(&idx);
        vec![row.max.a.sign, row.max.a.mag[0], row.max.a.mag[1], row.pick, row.picks]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: InteractionBuilder> Air<AB> for StateAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let (row, next): (&StateCols<AB::Var>, &StateCols<AB::Var>) = (view(main.current_slice()), view(main.next_slice()));
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &StateScheduleCols<AB::Var> = view(&schedule);

        // F32(scores.max()), the max's first operand: at least s_i, the same on every row of
        // the block
        let tile_max = &row.max.a;
        let (score, _) = fp32::eval_order::<AB>(builder, &row.score);
        let (t, prev_max, max) = fp32::eval_max::<AB>(builder, &row.max);
        fp32::eval_at_most::<AB>(builder, &row.score, tile_max, &row.at_most);
        builder.when_transition().when(s.same).assert_eq(order_pattern::<AB>(&next.max.a), t.clone());
        // ... and one of the tile's scores: a picked s_i is it, the picks of a tile sum to 1
        builder.when(not::<AB>(s.key)).assert_zero(row.pick);
        builder.when(row.pick).assert_eq(score, t.clone());
        builder.when(s.start).assert_eq(row.picks, row.pick);
        builder.when_transition().when(s.same).assert_eq(next.picks, AB::Expr::from(row.picks) + next.pick);
        builder.when(s.tail).assert_one(row.picks);

        // the first tile (a tail that does not rescale) returns its max; a later one
        // max(mx, prev_max)
        let first = AB::Expr::from(s.tail) - s.rescale;
        builder.when(first.clone()).assert_eq(row.mx, t);
        builder.when(s.rescale).assert_eq(row.mx, max);
        let mx = eval_halves::<AB>(builder, &row.mx_halves, row.mx.into());

        // r = EX2(F32(F32(prev_max − mx) · c)): prev_max + (−mx), −mx with bit 31 flipped
        let (a, neg) = fp32::eval_signed_add::<AB>(builder, &row.diff);
        builder.when(s.rescale).assert_eq(a, prev_max);
        let flipped = neg + AB::Expr::from_u64(1 << 31) - AB::Expr::from(row.diff.b.hi.sign) * AB::Expr::from_u64(1 << 32);
        builder.when(s.rescale).assert_eq(flipped, row.mx);
        let (diff, c, scaled) = fp32::eval_mul::<AB>(builder, &row.scale);
        builder.when(s.rescale).assert_eq(diff, row.diff.out);
        builder.assert_eq(c, AB::Expr::from_u32(self.c));
        let (x, r) = mufu_ex2::eval::<AB>(builder, &row.ex2, s.rescale.into());
        builder.when(s.rescale).assert_eq(x, scaled);
        builder.when(s.rescale).assert_eq(row.r, r);
        builder.when(first).assert_zero(row.r);
        let r = eval_halves::<AB>(builder, &row.r_halves, row.r.into());
        mufu_ex2::eval_rom::<AB>(builder, &s.rom, row.rom_count);

        // s_i, prev_max, and the state (mx, r)
        let state = |i: usize| AB::Expr::from(s.state) + AB::Expr::from_usize(i);
        send_fp32::<AB>(builder, s.score_stream.into(), s.score.into(), order_halves::<AB>(&row.score), s.key.into());
        send_fp32::<AB>(builder, s.state_stream.into(), state(2), order_halves::<AB>(&row.max.b), s.rescale.into());
        send_fp32::<AB>(builder, s.state_stream.into(), state(0), mx, s.tail.into());
        send_fp32::<AB>(builder, s.state_stream.into(), state(1), r, s.tail.into());
    }
}
