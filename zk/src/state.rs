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

/// Keys per tile. The AIR takes the tile width W as a parameter, this by default; the split-KV
/// decode kernel's tiles are 128 keys (`splitkv.rs`).
pub const TILE: usize = 64;
const ONE: u32 = 0x3F80_0000;
/// The largest high half of a finite FP32 pattern without its sign.
const FINITE_HI: u64 = 0x7F7F;

/// One tile: its keys (1..=W), its position among the head's tiles, and whether a tile was
/// processed before it (the tile after it: tiles go last to first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub index: usize,
    pub keys: usize,
    pub prev: bool,
}

#[derive(Clone, Debug)]
pub struct StateAir<const W: usize = TILE> {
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

/// Fills a row's gadgets, d = fma(a, b, c), d · scale and the MUFU.EX2 of that, for
/// `operands` (a, b, c, scale), and the factor written: the EX2's result. Without operands the
/// gadgets compute on zeros and the factor is 0.
fn fill_gadgets<F: PrimeField64>(row: &mut StateCols<F>, operands: Option<(u32, u32, u32, u32)>) -> Result<u32, OutOfScope> {
    let (a, b, c, scale) = operands.unwrap_or((0, 0, 0, 0));
    let d = fma::fill(&mut row.sub, a, b, c)?;
    let dc = fp32::fill_mul(&mut row.mul, d, scale)?;
    let r = ex2::fill(&mut row.ex2, dc)?;
    let r = if operands.is_some() { r } else { 0 };
    range::fill(&mut row.r_lo, i64::from(r & 0xFFFF));
    range::fill(&mut row.r_hi, i64::from(r >> 16));
    Ok(r)
}

fn fill_parts<F: Field>(p: &mut Parts<F>, bits: u32) {
    p.sign = F::from_u32(bits >> 31);
    range::fill(&mut p.lo, i64::from(bits & 0xFFFF));
    range::fill(&mut p.hi, i64::from((bits >> 16) & 0x7FFF));
}

impl<const W: usize> StateAir<W> {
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
        // the gadgets: on (prev, 1, -mx) and c if the row rescales, else on zeros
        let idle = |row: &mut StateCols<F>, rescale: Option<(u32, u32)>| fill_gadgets(row, rescale.map(|(prev, mx)| (prev, ONE, mx ^ 1 << 31, self.scale)));
        for (tile, (scores, prev)) in self.tiles.iter().zip(inputs) {
            assert!(scores.len() == tile.keys && prev.is_some() == tile.prev && (1..=W).contains(&tile.keys));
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

impl<F: Field, const W: usize> BaseAir<F> for StateAir<W> {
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
                (s.score, s.score_at) = (F::from_bool(score), if score { F::from_usize(2 * (W * tile.index + i)) } else { F::ZERO });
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

impl<AB: InteractionBuilder, const W: usize> Air<AB> for StateAir<W>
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

#[cfg(test)]
mod tests {
    //! A witness per constraint that holds every other one (`faults.rs`).

    use std::collections::BTreeSet;

    use p3_field::PrimeCharacteristicRing;

    use super::*;
    use crate::faults::breaks;
    use crate::poc::QWEN3_4B;
    use crate::stark::Val;

    /// The first rows of tile X (4 scores, no tile before it) and of tile Y (2 scores, then the
    /// maximum of the tile before it; its last row, Y + 2, rescales).
    const X: usize = 0;
    const Y: usize = 4;
    const SCORES: [f32; 4] = [1.0, 3.0, -2.0, 2.5];
    /// The maximum before an element's first row.
    const START: u32 = u32::MAX;

    fn air() -> StateAir {
        StateAir { tiles: vec![Tile { index: 2, keys: 4, prev: false }, Tile { index: 5, keys: 2, prev: true }], scale: QWEN3_4B.scale_log2() }
    }

    /// The honest trace with the scores `x` in tile X; tile Y has the scores 0.5 and 3 and the
    /// maximum 2.75 before it: its state is (3, EX2((2.75 - 3) · c)).
    fn honest(x: [f32; 4]) -> RowMajorMatrix<Val> {
        let t = air().trace(&[(x.map(f32::to_bits).to_vec(), None), (vec![0.5f32.to_bits(), 3f32.to_bits()], Some(2.75f32.to_bits()))]).unwrap().0;
        assert!(breaks(&air(), &t).nothing());
        t
    }

    fn row(t: &mut RowMajorMatrix<Val>, r: usize) -> &mut StateCols<Val> {
        view_mut(&mut t.values[r * NUM_COLS..(r + 1) * NUM_COLS])
    }

    fn f(v: u64) -> Val {
        Val::from_u64(v)
    }

    /// (sign, low half, high half without the sign) of a pattern.
    fn fields(bits: u32) -> [Val; 3] {
        [f(u64::from(bits >> 31)), f(u64::from(bits & 0xFFFF)), f(u64::from((bits >> 16) & 0x7FFF))]
    }

    fn fields_of(x: f32) -> [Val; 3] {
        fields(x.to_bits())
    }

    fn set(p: &mut Parts<Val>, x: [Val; 3]) {
        (p.sign, p.lo[0], p.hi[0]) = (x[0], x[1], x[2]);
    }

    /// ord of fields, as the constraints compute it.
    fn ord_of(x: [Val; 3]) -> Val {
        (Val::ONE - x[0].double()) * (x[2] * f(1 << 16) + x[1])
    }

    /// The limbs of a value below 2^(16 N); any other value goes whole into the first limb,
    /// which is then no entry of `Range`.
    fn limbs<const N: usize>(x: Val) -> [Val; N] {
        let v = x.as_canonical_u64();
        core::array::from_fn(|k| if v >> (16 * N).min(63) == 0 { f((v >> (16 * k)) & 0xFFFF) } else if k == 0 { x } else { Val::ZERO })
    }

    /// Fills a row's comparison from what a prover claims: the maximum before the row, the
    /// candidate and `take`, any field elements. The slacks and the maximum after the row are
    /// what the constraints then force. Returns the maximum after the row.
    fn claim(row: &mut StateCols<Val>, prev: [Val; 3], v: [Val; 3], take: Val) -> [Val; 3] {
        set(&mut row.prev, prev);
        set(&mut row.v, v);
        row.finite = limbs(f(FINITE_HI) - v[2]);
        row.take = take;
        let gap = ord_of(v) - ord_of(prev);
        row.slack = limbs((gap - Val::ONE) * take - gap * (Val::ONE - take));
        let cur = core::array::from_fn(|i| prev[i] + (v[i] - prev[i]) * take);
        set(&mut row.cur, cur);
        cur
    }

    /// `claim` on consecutive rows from row `first`, the first from the maximum `start`.
    fn chain(t: &mut RowMajorMatrix<Val>, first: usize, start: [Val; 3], rows: &[([Val; 3], Val)]) -> [Val; 3] {
        rows.iter().enumerate().fold(start, |cur, (i, &(v, take))| claim(row(t, first + i), cur, v, take))
    }

    /// The candidates with the `take` an honest prover has for each, from the maximum `start`.
    fn takes(start: u32, candidates: &[f32]) -> Vec<([Val; 3], Val)> {
        let mut cur = start;
        let mut out = vec![];
        for v in candidates.iter().map(|v| v.to_bits()) {
            let take = ord(v) > ord(cur);
            out.push((fields(v), Val::from_bool(take)));
            if take {
                cur = v;
            }
        }
        out
    }

    #[test]
    fn every_constraint_is_needed() {
        let air = air();
        let (zero, one, two) = (Val::ZERO, Val::ONE, Val::TWO);
        let mut hit = BTreeSet::new();

        // --- the candidate's fields
        // sign = 1/2 for the candidate 3.0, with 2^14 less in its high half: the same pattern
        // (the halves sent are 3.0's), but ord = 0, so the maximum passes it by
        let mut t = honest(SCORES);
        let hidden = [two.inverse(), zero, f(0x4040 - 0x4000)];
        assert_eq!(hidden[0] * f(1 << 15) + hidden[2], f(0x4040));
        let cur = chain(&mut t, X, fields(START), &[(fields_of(1.0), one), (hidden, zero), (fields_of(-2.0), zero), (fields_of(2.5), one)]);
        assert_eq!(cur, fields_of(2.5));
        hit.insert(breaks(&air, &t).one_constraint(X + 1));
        // -2.0 with 2^16 more in its low half and one less in the high one: the range of lo
        let mut t = honest(SCORES);
        let mut rows = takes(START, &SCORES);
        rows[2].0 = [one, f(1 << 16), f(0x4000 - 1)];
        let _ = chain(&mut t, X, fields(START), &rows);
        breaks(&air, &t).one_range_check(X + 2, 1);
        // the NaN 0x7FFF1234 as the sign bit with the high half -1: finite by its bound, and
        // a small positive number in the comparison: the range of hi
        let mut t = honest(SCORES);
        let mut rows = takes(START, &SCORES);
        rows[2].0 = [one, f(0x1234), -one];
        assert_eq!(rows[2].0[0] * f(1 << 15) + rows[2].0[2], f(0x7FFF));
        let _ = chain(&mut t, X, fields(START), &rows);
        breaks(&air, &t).one_range_check(X + 2, 2);
        // +inf as the last candidate: the state is then (+inf, 0): the bound of a finite value
        let mut t = honest(SCORES);
        let mut rows = takes(START, &SCORES);
        rows[3] = (fields(0x7F80_0000), one);
        let _ = chain(&mut t, X, fields(START), &rows);
        breaks(&air, &t).one_range_check(X + 3, 1);

        // --- where the maximum starts, and that it continues
        // from the largest positive pattern: no candidate is taken
        let mut t = honest(SCORES);
        let high = [zero, f(0xFFFF), f(0x7FFF)];
        assert_eq!(chain(&mut t, X, high, &SCORES.map(|v| (fields_of(v), zero))), high);
        hit.insert(breaks(&air, &t).one_constraint(X));
        // from other low and high halves (still below every candidate here)
        for start in [0xFFFF_1234u32, 0xFFFE_FFFF] {
            let mut t = honest(SCORES);
            let _ = chain(&mut t, X, fields(start), &takes(start, &SCORES));
            hit.insert(breaks(&air, &t).one_constraint(X));
        }
        // the second row starts from another maximum than the first row's: one unit more
        let mut t = honest(SCORES);
        let other = 1f32.to_bits() + 1;
        let _ = chain(&mut t, X + 1, fields(other), &takes(other, &SCORES[1..]));
        hit.insert(breaks(&air, &t).one_constraint(X));

        // --- the comparison
        // take = 2 on 1.5 after 1.0: the maximum after it is 2·1.5 - 1.0 in every field, 2.0
        let mut t = honest([1.0, 1.5, -2.0, 2.5]);
        let cur = chain(&mut t, X, fields(START), &[(fields_of(1.0), one), (fields_of(1.5), two)]);
        assert_eq!(cur, fields_of(2.0));
        let _ = chain(&mut t, X + 2, cur, &takes(2f32.to_bits(), &[-2.0, 2.5]));
        hit.insert(breaks(&air, &t).one_constraint(X + 1));
        // -2.0 taken after 3.0: the maximum is then 2.5, and the slack of the comparison negative
        let mut t = honest(SCORES);
        let cur = chain(&mut t, X, fields(START), &[(fields_of(1.0), one), (fields_of(3.0), one), (fields_of(-2.0), one), (fields_of(2.5), one)]);
        assert_eq!(cur, fields_of(2.5));
        breaks(&air, &t).one_range_check(X + 2, 1);
        // a candidate that is not taken, 6 units below the maximum, becomes the maximum after
        // its row all the same (its low half; the other fields are equal)
        let near = [f32::from_bits(0x4040_0009), f32::from_bits(0x4040_0003), -2.0, 2.5];
        let mut t = honest(near);
        let _ = chain(&mut t, X, fields(START), &takes(START, &near[..2]));
        row(&mut t, X + 1).cur.lo[0] = f(3);
        let _ = chain(&mut t, X + 2, fields(0x4040_0003), &takes(0x4040_0003, &near[2..]));
        hit.insert(breaks(&air, &t).one_constraint(X + 1));

        // --- the rescale factor, on row Y + 2: the candidate 2.75, the maximum 3
        let (v, mx, scale) = (2.75f32.to_bits(), 3f32.to_bits(), air.scale);
        let operands = (v, ONE, mx ^ 1 << 31, scale);
        // the subtraction on another minuend, another factor than 1, another subtrahend; the
        // product with another constant than c
        let mut t = honest(SCORES);
        let factor = fill_gadgets(row(&mut t, Y + 2), Some(operands)).unwrap();
        assert!(breaks(&air, &t).nothing());
        for other in [(2.5f32.to_bits(), ONE, operands.2, scale), (v, 2f32.to_bits(), operands.2, scale), (v, ONE, (-2f32).to_bits(), scale), (v, ONE, operands.2, 0.25f32.to_bits())] {
            let mut t = honest(SCORES);
            assert_ne!(fill_gadgets(row(&mut t, Y + 2), Some(other)).unwrap(), factor);
            hit.insert(breaks(&air, &t).one_constraint(Y + 2));
        }
        // the product of another difference, and the EX2 of another product
        let mut t = honest(SCORES);
        let r = row(&mut t, Y + 2);
        let dc = fp32::fill_mul(&mut r.mul, (-0.5f32).to_bits(), scale).unwrap();
        let out = ex2::fill(&mut r.ex2, dc).unwrap();
        (r.r_lo[0], r.r_hi[0]) = (f(u64::from(out & 0xFFFF)), f(u64::from(out >> 16)));
        hit.insert(breaks(&air, &t).one_constraint(Y + 2));
        let mut t = honest(SCORES);
        let r = row(&mut t, Y + 2);
        let out = ex2::fill(&mut r.ex2, (-0.1f32).to_bits()).unwrap();
        (r.r_lo[0], r.r_hi[0]) = (f(u64::from(out & 0xFFFF)), f(u64::from(out >> 16)));
        hit.insert(breaks(&air, &t).one_constraint(Y + 2));
        // the factor written: 2^16 more in the low half with one less in the high one; a low
        // half one off with the high half the field element that fits; another factor
        let mut t = honest(SCORES);
        let r = row(&mut t, Y + 2);
        let (lo, hi) = (r.r_lo[0], r.r_hi[0]);
        (r.r_lo[0], r.r_hi[0]) = (lo + f(1 << 16), hi - one);
        breaks(&air, &t).one_range_check(Y + 2, 1);
        let mut t = honest(SCORES);
        let r = row(&mut t, Y + 2);
        (r.r_lo[0], r.r_hi[0]) = (lo + one, hi - f(1 << 16).inverse());
        breaks(&air, &t).one_range_check(Y + 2, 1);
        let mut t = honest(SCORES);
        row(&mut t, Y + 2).r_hi[0] = hi + one;
        let written = breaks(&air, &t).one_constraint(Y + 2);
        // and a factor other than 0 where the row does not rescale: the same constraint
        let mut t = honest(SCORES);
        row(&mut t, X + 3).r_lo[0] = f(5);
        assert_eq!(breaks(&air, &t).one_constraint(X + 3), written);
        hit.insert(written);

        // 14 constraints, each broken alone by a witness above, and 6 range checks
        assert_eq!(hit.len(), 14, "{hit:?}");
    }
}
