//! FlashAttention's running maximum and rescale factor after one 64-key tile: `fa2_state` of the
//! sampled-replay PoC (`poc/slices.py`),
//!
//! ```text
//! mx = max(the tile's scores)                    np.max, FP32
//! if a tile was processed before (its maximum prev):
//!     mx = max(mx, prev)                         prev only if it is greater
//!     r  = MUFU.EX2((prev - mx) · c)             FP32 subtract, FP32 multiply
//! else r = 0
//! ```
//!
//! with c = softmax scale · log2(e), a public constant. The state is (mx, r).
//!
//! One candidate per row, the tile's scores in order, then prev: the row keeps the larger of the
//! running maximum before it and its candidate v, the candidate only if it is strictly greater.
//! Values are compared as integers: ord(x) = ±(x's pattern without its sign), which orders every
//! finite FP32 value as the reals, with -0 = +0. A candidate that is infinite or NaN is rejected.
//! If the maximum is a zero and zeros of both signs attain it, the first is kept; `np.max` may
//! return the other.
//!
//! The last row of an element with a tile before it also computes r: d = fma(prev, 1, -mx)
//! (`fma.rs`: the subtraction), d · c (`fp32::eval_mul`) and MUFU.EX2 (`ex2.rs`). Every row has
//! these three gadgets; elsewhere they compute on zeros.
//!
//! Bus (`hidden::BUS`), values under their positions in the head's tensors (several elements
//! may read or write one value: the openings receive it as often): stream 0 = the scores, an FP32
//! value as its halves 2n (low) and 2n + 1; stream 1 = the states, tile j's as the halves
//! 4j .. 4j + 3 of (mx, r). A score row sends its candidate, the row of prev tile j + 1's mx, and
//! the last row the state.
//!
//! Constraints per row:
//!   * v = sign·2^31 + hi·2^16 + lo with lo and hi one limb each (hi 15 bits) and hi <= 0x7F7F
//!     (finite); the same fields for the maximum before the row (`prev`) and after it (`cur`);
//!   * `take` = 1 iff ord(v) > ord(prev): one of ord(v) - ord(prev) - 1 and ord(prev) - ord(v) is
//!     range-checked in 3 limbs, and |ord| < 2^31; cur = v if take, else prev;
//!   * on an element's first row prev is the pattern 0xFFFFFFFF, below every finite value; on the
//!     others it is the row before's cur (a transition constraint);
//!   * on a rescaling row the gadgets' operands are (v, 1, -cur), (d, c) and d · c, and the factor
//!     written is the EX2's result; elsewhere the operands are zeros and the factor is 0.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::cols::{view, view_mut};
use crate::decode::OutOfScope;
use crate::ex2::{self, Ex2Cols};
use crate::fma::{self, FmaCols};
use crate::fp32::{self, MulCols};
use crate::hidden::{BUS, MIN_HEIGHT};
use crate::range::{self, checked_value, range_check};

/// Keys per tile.
pub const TILE: usize = 64;
const ONE: u32 = 0x3F80_0000;
/// The largest high half of a finite FP32 pattern without its sign.
const FINITE_HI: u64 = 0x7F7F;

/// One tile: its keys (1..=64), its position among the head's tiles, and whether a tile was
/// processed before it (the tile after it: tiles go last to first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub index: usize,
    pub keys: usize,
    pub prev: bool,
}

#[derive(Clone, Debug)]
pub struct StateAir {
    pub tiles: Vec<Tile>,
    /// c, an FP32 pattern.
    pub scale: u32,
}

/// An FP32 pattern as its sign and the two halves of the rest.
#[repr(C)]
struct Parts<T> {
    sign: T,
    lo: [T; 1],
    hi: [T; 1],
}

#[repr(C)]
struct ScheduleCols<T> {
    /// 1 on an element's first row; 1 if the next row continues the element.
    start: T,
    link: T,
    /// 1 on a score row, with the position of the score's low half in stream 0.
    score: T,
    score_at: T,
    /// 1 on the row of prev; 1 on an element's last row; 1 if that row rescales (both).
    prev: T,
    last: T,
    rescale: T,
    /// The position of prev's low half in stream 1, and of the state written.
    prev_at: T,
    state_at: T,
}

const NUM_SCHEDULE_COLS: usize = size_of::<ScheduleCols<u8>>();

#[repr(C)]
struct StateCols<T> {
    /// The maximum before the row, the candidate, the maximum after it.
    prev: Parts<T>,
    v: Parts<T>,
    cur: Parts<T>,
    /// 0x7F7F - v.hi, one limb. **Proof helper**: v is finite.
    finite: [T; 1],
    /// 1 iff the candidate is strictly greater, and the slack of that, 3 limbs.
    take: T,
    slack: [T; 3],
    /// prev - mx, (prev - mx) · c and its EX2 on a rescaling row.
    sub: FmaCols<T>,
    mul: MulCols<T>,
    ex2: Ex2Cols<T>,
    /// The halves of the factor written.
    r_lo: [T; 1],
    r_hi: [T; 1],
}

const NUM_COLS: usize = size_of::<StateCols<u8>>();

/// ord(x) of a finite pattern: its magnitude bits, negated if the sign is set.
fn ord(bits: u32) -> i64 {
    let mag = i64::from(bits & 0x7FFF_FFFF);
    if bits >> 31 == 1 { -mag } else { mag }
}

/// `fa2_state`: (mx, r) for a tile's scores and the maximum of the tile before it.
pub fn state(scores: &[u32], prev: Option<u32>, scale: u32) -> Result<(u32, u32), OutOfScope> {
    let finite = |v: u32| if v & 0x7F80_0000 == 0x7F80_0000 { Err(OutOfScope(format!("the candidate {v:#010x} of a maximum is infinite or NaN"))) } else { Ok(v) };
    let mut mx = finite(scores[0])?;
    for &s in scores[1..].iter().chain(prev.iter()) {
        if ord(finite(s)?) > ord(mx) {
            mx = s;
        }
    }
    let Some(prev) = prev else { return Ok((mx, 0)) };
    let d = fma::fma(prev, ONE, mx ^ 1 << 31)?;
    let dc = (f32::from_bits(d) * f32::from_bits(scale)).to_bits();
    Ok((mx, ex2::ex2(dc)?))
}

fn fill_parts<F: Field>(p: &mut Parts<F>, bits: u32) {
    p.sign = F::from_u32(bits >> 31);
    range::fill(&mut p.lo, i64::from(bits & 0xFFFF));
    range::fill(&mut p.hi, i64::from((bits >> 16) & 0x7FFF));
}

impl StateAir {
    pub fn num_rows(&self) -> usize {
        self.tiles.iter().map(|t| t.keys + usize::from(t.prev)).sum()
    }

    pub fn height(&self) -> usize {
        self.num_rows().max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for every tile's scores and the maximum before it, and the states.
    pub fn trace<F: PrimeField64>(&self, inputs: &[(Vec<u32>, Option<u32>)]) -> Result<(RowMajorMatrix<F>, Vec<(u32, u32)>), OutOfScope> {
        assert_eq!(inputs.len(), self.tiles.len());
        let mut values = F::zero_vec(self.height() * NUM_COLS);
        let mut rows = values.chunks_mut(NUM_COLS);
        let mut out = Vec::with_capacity(inputs.len());
        let idle = |row: &mut StateCols<F>, rescale: Option<(u32, u32)>| -> Result<u32, OutOfScope> {
            // the gadgets: on (prev, mx) if the row rescales, else on zeros
            let (a, b, c) = rescale.map_or((0, 0, 0), |(prev, mx)| (prev, ONE, mx ^ 1 << 31));
            let d = fma::fill(&mut row.sub, a, b, c)?;
            let dc = fp32::fill_mul(&mut row.mul, d, if rescale.is_some() { self.scale } else { 0 })?;
            let r = ex2::fill(&mut row.ex2, dc)?;
            let r = if rescale.is_some() { r } else { 0 };
            range::fill(&mut row.r_lo, i64::from(r & 0xFFFF));
            range::fill(&mut row.r_hi, i64::from(r >> 16));
            Ok(r)
        };
        for (tile, (scores, prev)) in self.tiles.iter().zip(inputs) {
            assert!(scores.len() == tile.keys && prev.is_some() == tile.prev && (1..=TILE).contains(&tile.keys));
            let (mx, r) = state(scores, *prev, self.scale).map_err(|e| OutOfScope(format!("tile {}: {}", tile.index, e.0)))?;
            let mut cur = u32::MAX; // below every finite value
            let n = scores.len() + usize::from(tile.prev);
            for (i, &v) in scores.iter().chain(prev.iter()).enumerate() {
                let row: &mut StateCols<F> = view_mut(rows.next().unwrap());
                fill_parts(&mut row.prev, cur);
                fill_parts(&mut row.v, v);
                range::fill(&mut row.finite, FINITE_HI as i64 - i64::from((v >> 16) & 0x7FFF));
                let take = ord(v) > ord(cur);
                row.take = F::from_bool(take);
                let slack = if take { ord(v) - ord(cur) - 1 } else { ord(cur) - ord(v) };
                for (k, limb) in row.slack.iter_mut().enumerate() {
                    *limb = F::from_u64((slack as u64 >> (16 * k)) & 0xFFFF);
                }
                if take {
                    cur = v;
                }
                fill_parts(&mut row.cur, cur);
                let last = i + 1 == n;
                let written = idle(row, (last && tile.prev).then(|| (v, cur)))?;
                debug_assert!(!last || (cur, written) == (mx, r));
            }
            out.push((mx, r));
        }
        // padding: an element's first row on the candidate +0
        for row in rows {
            let row: &mut StateCols<F> = view_mut(row);
            fill_parts(&mut row.prev, 0);
            fill_parts(&mut row.v, 0);
            fill_parts(&mut row.cur, 0);
            range::fill(&mut row.finite, FINITE_HI as i64);
            idle(row, None)?;
        }
        Ok((RowMajorMatrix::new(values, NUM_COLS), out))
    }
}

impl<F: Field> BaseAir<F> for StateAir {
    fn width(&self) -> usize {
        NUM_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_SCHEDULE_COLS);
        let mut rows = values.chunks_mut(NUM_SCHEDULE_COLS);
        for tile in &self.tiles {
            let n = tile.keys + usize::from(tile.prev);
            for i in 0..n {
                let s: &mut ScheduleCols<F> = view_mut(rows.next().unwrap());
                let (score, last) = (i < tile.keys, i + 1 == n);
                (s.start, s.link) = (F::from_bool(i == 0), F::from_bool(!last));
                (s.score, s.score_at) = (F::from_bool(score), if score { F::from_usize(2 * (TILE * tile.index + i)) } else { F::ZERO });
                (s.prev, s.last, s.rescale) = (F::from_bool(!score), F::from_bool(last), F::from_bool(last && tile.prev));
                s.prev_at = if score { F::ZERO } else { F::from_usize(4 * (tile.index + 1)) };
                s.state_at = if last { F::from_usize(4 * tile.index) } else { F::ZERO };
            }
        }
        Some(RowMajorMatrix::new(values, NUM_SCHEDULE_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        let idx: Vec<usize> = (0..NUM_COLS).collect();
        let row: &StateCols<usize> = view(&idx);
        vec![row.prev.sign, row.prev.lo[0], row.prev.hi[0]]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

/// The fields of an FP32 pattern as expressions: (sign, low half, high half without the sign).
type Fields<E> = [E; 3];

impl<AB: InteractionBuilder> Air<AB> for StateAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local: Vec<AB::Var> = main.current_slice().to_vec();
        let next: Vec<AB::Var> = main.next_slice().to_vec();
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let (row, next, s): (&StateCols<AB::Var>, &StateCols<AB::Var>, &ScheduleCols<AB::Var>) = (view(&local), view(&next), view(&schedule));
        let k = |v: u64| AB::Expr::from_u64(v);

        // the three values' fields; v is finite
        let fields = |builder: &mut AB, p: &Parts<AB::Var>| -> Fields<AB::Expr> {
            builder.assert_bool(p.sign);
            [p.sign.into(), checked_value::<AB>(builder, &p.lo, 16), checked_value::<AB>(builder, &p.hi, 15)]
        };
        let (prev, v, cur) = (fields(builder, &row.prev), fields(builder, &row.v), fields(builder, &row.cur));
        range_check::<AB>(builder, k(FINITE_HI) - v[2].clone(), &row.finite, 16);
        let mag = |f: &Fields<AB::Expr>| f[2].clone() * k(1 << 16) + f[1].clone();
        let ord = |f: &Fields<AB::Expr>| (AB::Expr::ONE - f[0].clone() * AB::Expr::TWO) * mag(f);
        let pattern = |f: &Fields<AB::Expr>| f[0].clone() * k(1 << 31) + mag(f);
        let high = |f: &Fields<AB::Expr>| f[0].clone() * k(1 << 15) + f[2].clone();

        // an element's first row starts below every finite value; the others from the row before
        builder.when(s.start).assert_one(prev[0].clone());
        builder.when(s.start).assert_eq(prev[1].clone(), k(0xFFFF));
        builder.when(s.start).assert_eq(prev[2].clone(), k(0x7FFF));
        for (n, c) in [(next.prev.sign, row.cur.sign), (next.prev.lo[0], row.cur.lo[0]), (next.prev.hi[0], row.cur.hi[0])] {
            builder.when_transition().when(s.link).assert_eq(n, c);
        }

        // take = 1 iff ord(v) > ord(prev), and cur is the larger
        builder.assert_bool(row.take);
        let gap = ord(&v) - ord(&prev);
        let slack = (gap.clone() - AB::Expr::ONE) * row.take - gap * (AB::Expr::ONE - row.take);
        range_check::<AB>(builder, slack, &row.slack, 33);
        for i in 0..3 {
            builder.assert_eq(cur[i].clone(), prev[i].clone() + (v[i].clone() - prev[i].clone()) * row.take);
        }

        // r = MUFU.EX2((prev - mx) · c) on a rescaling row; the gadgets idle on zeros elsewhere
        let ([a, b, c], d) = fma::eval::<AB>(builder, &row.sub);
        let (ma, mb, dc) = fp32::eval_mul::<AB>(builder, &row.mul);
        let (x, r) = ex2::eval::<AB>(builder, &row.ex2);
        let negated = (AB::Expr::ONE - cur[0].clone()) * k(1 << 31) + mag(&cur);
        builder.assert_eq(a, pattern(&v) * s.rescale);
        builder.assert_eq(b, k(u64::from(ONE)) * s.rescale);
        builder.assert_eq(c, negated * s.rescale);
        builder.assert_eq(ma, d);
        builder.assert_eq(mb, k(u64::from(self.scale)) * s.rescale);
        builder.assert_eq(x, dc);
        let (r_lo, r_hi) = (checked_value::<AB>(builder, &row.r_lo, 16), checked_value::<AB>(builder, &row.r_hi, 16));
        builder.assert_eq(r_hi.clone() * k(1 << 16) + r_lo.clone(), r * s.rescale);

        // the candidates read, and the state written
        let at = |base: AB::Var, i: u64| AB::Expr::from(base) + k(i);
        for (count, stream, base) in [(s.score, 0, s.score_at), (s.prev, 1, s.prev_at)] {
            BUS.send(builder, [k(stream), at(base, 0), v[1].clone()], Count::bounded(count.into(), 1));
            BUS.send(builder, [k(stream), at(base, 1), high(&v)], Count::bounded(count.into(), 1));
        }
        for (i, half) in [cur[1].clone(), high(&cur), r_lo, r_hi].into_iter().enumerate() {
            BUS.send(builder, [k(1), at(s.state_at, i as u64), half], Count::bounded(s.last.into(), 1));
        }
    }
}
