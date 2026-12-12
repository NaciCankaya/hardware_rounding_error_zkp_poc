//! FlashAttention's probability of one key and its lane's running sum: `fa2_soft` of the
//! sampled-replay PoC (`poc/slices.py`: `fa2_prob`, `fa2_lane_add`),
//!
//! ```text
//! p   = MUFU.EX2(fma(score, c, -(mx · c)))       FP32; mx: the tile's running maximum
//! p16 = BF16(p)
//! l   = p                                        the lane's first key overall
//!     = fma(l_prev, r, p)                        the lane's first key of a later tile: the sum so
//!                                                far is rescaled by the tile's factor r
//!     = l_prev + p                               otherwise
//! ```
//!
//! with c = softmax scale · log2(e), a public constant. A key's entry is (p16, l). Tiles of 64
//! keys are processed last to first; within a tile, lane t of 4 adds the keys 8a + 2t and
//! 8a + 2t + 1 for a = 0..8 in order (`lane`).
//!
//! One key per row: mx · c (`fp32::eval_mul`), the fused multiply-add of the exponent
//! (`fma.rs`), MUFU.EX2 (`ex2.rs`), the BF16 rounding (`epilogue.rs`), and one more fused
//! multiply-add for the lane sum, fma(l_prev, r or 1, p): the plain add is the one with the
//! factor 1. On a lane's first key that gadget idles on zeros.
//!
//! Bus (`hidden::BUS`), values under their positions in the head's tensors (several keys read
//! one state, and a key's sum is the next key's `l_prev`: the openings receive a value as often
//! as rows send it): stream 0 = the scores, an FP32 value as its halves 2n (low) and 2n + 1;
//! stream 1 = the states, tile j's (mx, r) as the halves 4j .. 4j + 3; stream 2 = the entries,
//! key n's as 3n (p16), 3n + 1 and 3n + 2 (the halves of l).
//!
//! Scope: the fused multiply-add's (operands and results ±0 or normal) and MUFU.EX2's (no NaN).

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::cols::{view, view_mut};
use crate::decode::{OperandCols, OutOfScope};
use crate::epilogue::{self, EpilogueCols, fp32_to_bf16_rne};
use crate::ex2::{self, Ex2Cols};
use crate::fma::{self, FmaCols};
use crate::fp32::{self, MulCols};
use crate::hidden::{BUS, MIN_HEIGHT};
use crate::range::{self, checked_value};
use crate::state::TILE;

const ONE: u32 = 0x3F80_0000;

/// How a key's lane sum continues: from which key's (none: the lane's first key), and whether
/// that add is fused with the tile's rescale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub index: usize,
    pub prev: Option<usize>,
    pub fused: bool,
}

/// `lane_prev_key` and the fusing of `fa2_row`: key n of `keys`. Within a tile a lane's keys are
/// its columns 8a + 2t + s in the order of 2a + s; the first one continues from the lane's last
/// key of the tile after it, fused with the rescale.
pub fn lane(n: usize, keys: usize) -> Key {
    lane_in::<TILE>(n, keys)
}

/// `lane` for tiles of W keys: a lane's columns are 8a + 2t + s for a < W / 8.
pub fn lane_in<const W: usize>(n: usize, keys: usize) -> Key {
    let (tile, col) = (n / W, n % W);
    let (t, i) = (col % 8 / 2, 2 * (col / 8) + col % 2);
    let column = |i: usize| 8 * (i / 2) + 2 * t + i % 2;
    if i > 0 {
        return Key { index: n, prev: Some(W * tile + column(i - 1)), fused: false };
    }
    let prev = (0..W / 4).rev().map(|i| W * (tile + 1) + column(i)).find(|&k| k < keys);
    Key { index: n, prev, fused: prev.is_some() }
}

/// `fa2_soft` of one key: (p16, l) from its score, its tile's (mx, r) and the lane's sum before
/// it; r is read only for a fused add.
pub fn soft(score: u32, mx: u32, r: u32, l_prev: Option<u32>, fused: bool, scale: u32) -> Result<(u16, u32), OutOfScope> {
    let mc = (f32::from_bits(mx) * f32::from_bits(scale)).to_bits();
    let p = ex2::ex2(fma::fma(score, scale, mc ^ 1 << 31)?)?;
    let l = match l_prev {
        None => p,
        Some(l) => fma::fma(l, if fused { r } else { ONE }, p)?,
    };
    Ok((fp32_to_bf16_rne(p), l))
}

#[derive(Clone, Debug)]
pub struct SoftAir<const W: usize = TILE> {
    pub keys: Vec<Key>,
    /// c, an FP32 pattern.
    pub scale: u32,
}

#[repr(C)]
struct ScheduleCols<T> {
    /// 1 iff the row is a key; 1 iff its lane sum continues one; 1 iff that add is fused.
    active: T,
    chained: T,
    fused: T,
    /// The positions of the score's low half (stream 0), of the tile's state (stream 1), of the
    /// entry before (stream 2) and of the entry written.
    score_at: T,
    state_at: T,
    prev_at: T,
    entry_at: T,
}

const NUM_SCHEDULE_COLS: usize = size_of::<ScheduleCols<u8>>();

#[repr(C)]
struct SoftCols<T> {
    /// mx · c; fma(score, c, -(mx · c)); its EX2, p; BF16(p).
    scaled: MulCols<T>,
    exponent: FmaCols<T>,
    ex2: Ex2Cols<T>,
    cast: EpilogueCols<T>,
    /// fma(l_prev, r or 1, p), on zeros for a lane's first key.
    sum: FmaCols<T>,
    /// The halves of l.
    l_lo: [T; 1],
    l_hi: [T; 1],
}

const NUM_COLS: usize = size_of::<SoftCols<u8>>();

/// The inputs of one key: its score, its tile's (mx, r), the lane's sum before it.
pub type Inputs = (u32, u32, u32, Option<u32>);

impl<const W: usize> SoftAir<W> {
    pub fn height(&self) -> usize {
        self.keys.len().max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for every key's inputs, and the entries (p16, l).
    pub fn trace<F: PrimeField64>(&self, inputs: &[Inputs]) -> Result<(RowMajorMatrix<F>, Vec<(u16, u32)>), OutOfScope> {
        assert_eq!(inputs.len(), self.keys.len());
        let mut values = F::zero_vec(self.height() * NUM_COLS);
        let mut out = Vec::with_capacity(inputs.len());
        for (i, row) in values.chunks_mut(NUM_COLS).enumerate() {
            let row: &mut SoftCols<F> = view_mut(row);
            // padding: a key of score 0 under the maximum 0, the constant 0 and no sum before it
            let (key, (score, mx, r, l_prev), scale) = match self.keys.get(i) {
                Some(key) => (*key, inputs[i], self.scale),
                None => (Key { index: 0, prev: None, fused: false }, (0, 0, 0, None), 0),
            };
            assert_eq!(l_prev.is_some(), key.prev.is_some());
            let at = |e: OutOfScope| OutOfScope(format!("key {}: {}", key.index, e.0));
            let mc = fp32::fill_mul(&mut row.scaled, mx, scale).map_err(at)?;
            let e = fma::fill(&mut row.exponent, score, scale, mc ^ 1 << 31).map_err(at)?;
            let p = ex2::fill(&mut row.ex2, e).map_err(at)?;
            let p16 = epilogue::fill(&mut row.cast, p);
            let l = match l_prev {
                None => {
                    fma::fill(&mut row.sum, 0, 0, 0)?;
                    p
                }
                Some(l) => fma::fill(&mut row.sum, l, if key.fused { r } else { ONE }, p).map_err(at)?,
            };
            range::fill(&mut row.l_lo, i64::from(l & 0xFFFF));
            range::fill(&mut row.l_hi, i64::from(l >> 16));
            if i < inputs.len() {
                debug_assert_eq!(soft(score, mx, r, l_prev, key.fused, scale), Ok((p16, l)));
                out.push((p16, l));
            }
        }
        Ok((RowMajorMatrix::new(values, NUM_COLS), out))
    }
}

impl<F: Field, const W: usize> BaseAir<F> for SoftAir<W> {
    fn width(&self) -> usize {
        NUM_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_SCHEDULE_COLS);
        for (row, key) in values.chunks_mut(NUM_SCHEDULE_COLS).zip(&self.keys) {
            let s: &mut ScheduleCols<F> = view_mut(row);
            (s.active, s.chained, s.fused) = (F::ONE, F::from_bool(key.prev.is_some()), F::from_bool(key.fused));
            (s.score_at, s.state_at) = (F::from_usize(2 * key.index), F::from_usize(4 * (key.index / W)));
            (s.prev_at, s.entry_at) = (F::from_usize(3 * key.prev.unwrap_or(0)), F::from_usize(3 * key.index));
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

impl<AB: InteractionBuilder, const W: usize> Air<AB> for SoftAir<W>
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local: Vec<AB::Var> = main.current_slice().to_vec();
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let (row, s): (&SoftCols<AB::Var>, &ScheduleCols<AB::Var>) = (view(&local), view(&schedule));
        let k = |v: u64| AB::Expr::from_u64(v);
        let scale = k(u64::from(self.scale)) * s.active;

        // p = MUFU.EX2(fma(score, c, -(mx · c))); the negated addend has the other sign bit
        let (_, mb, mc) = fp32::eval_mul::<AB>(builder, &row.scaled);
        builder.assert_eq(mb, scale.clone());
        let ([_, eb, ec], e) = fma::eval::<AB>(builder, &row.exponent);
        builder.assert_eq(eb, scale);
        builder.assert_eq(ec - mc, (AB::Expr::from(row.exponent.c.hi.sign) * AB::Expr::TWO - AB::Expr::ONE) * k(1 << 31));
        let (x, p) = ex2::eval::<AB>(builder, &row.ex2);
        builder.assert_eq(x, e);
        let p16 = epilogue::eval::<AB>(builder, &row.cast, p.clone());

        // l = p, or fma(l_prev, r or 1, p); the gadget idles on zeros for a lane's first key
        let ([la, lb, lc], sum) = fma::eval::<AB>(builder, &row.sum);
        builder.when(AB::Expr::ONE - s.chained).assert_zero(la);
        builder.when(AB::Expr::ONE - s.fused).assert_eq(lb, k(u64::from(ONE)) * s.chained);
        builder.assert_eq(lc, p.clone() * s.chained);
        let (l_lo, l_hi) = (checked_value::<AB>(builder, &row.l_lo, 16), checked_value::<AB>(builder, &row.l_hi, 16));
        builder.assert_eq(l_hi.clone() * k(1 << 16) + l_lo.clone(), sum * s.chained + p * (AB::Expr::ONE - s.chained));

        // the values read and the entry written
        let halves = |o: &OperandCols<AB::Var>| [AB::Expr::from(o.lo[0]), o.hi.pattern.into()];
        let at = |base: AB::Var, i: u64| AB::Expr::from(base) + k(i);
        let send = |builder: &mut AB, stream: u64, base: AB::Var, first: u64, values: Vec<AB::Expr>, count: AB::Var| {
            for (i, value) in values.into_iter().enumerate() {
                BUS.send(builder, [k(stream), at(base, first + i as u64), value], Count::bounded(count.into(), 1));
            }
        };
        send(builder, 0, s.score_at, 0, halves(&row.exponent.a).into(), s.active);
        send(builder, 1, s.state_at, 0, halves(&row.scaled.a).into(), s.active);
        send(builder, 1, s.state_at, 2, halves(&row.sum.b).into(), s.fused);
        send(builder, 2, s.prev_at, 1, halves(&row.sum.a).into(), s.chained);
        send(builder, 2, s.entry_at, 0, vec![p16, l_lo, l_hi], s.active);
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

    /// Token 385's keys 384 (a lane's first key overall), 385 (the next of that lane) and 320 (a
    /// lane's first key of the tile before: fused with the rescale): rows 0, 1, 2.
    fn air() -> SoftAir {
        SoftAir { keys: [384, 385, 320].map(|n| lane(n, 386)).to_vec(), scale: QWEN3_4B.scale_log2() }
    }

    /// (score, mx, r, the lane's sum before) per key.
    fn inputs() -> [Inputs; 3] {
        let b = f32::to_bits;
        [(b(1.5), b(2.0), 0, None), (b(1.25), b(2.0), 0, Some(b(0.75))), (b(-0.5), b(1.0), b(0.875), Some(b(3.5)))]
    }

    /// The operands a prover gives the gadgets of a row; `None`: the honest operand for what the
    /// gadgets before it give.
    #[derive(Clone, Copy, Default)]
    struct Claim {
        /// The constant of mx · c and of the exponent's fused multiply-add, and its addend.
        c_mul: Option<u32>,
        c_fma: Option<u32>,
        addend: Option<u32>,
        /// The EX2's argument.
        x: Option<u32>,
        /// The operands of the lane sum.
        sum: Option<[u32; 3]>,
    }

    /// Fills row `i` from the claim, every gadget on the results of those before it. Returns p.
    fn fill(t: &mut RowMajorMatrix<Val>, i: usize, claim: Claim) -> u32 {
        let (air, (score, mx, r, l_prev)) = (air(), inputs()[i]);
        let row: &mut SoftCols<Val> = view_mut(&mut t.values[i * NUM_COLS..(i + 1) * NUM_COLS]);
        let mc = fp32::fill_mul(&mut row.scaled, mx, claim.c_mul.unwrap_or(air.scale)).unwrap();
        let e = fma::fill(&mut row.exponent, score, claim.c_fma.unwrap_or(air.scale), claim.addend.unwrap_or(mc ^ 1 << 31)).unwrap();
        let p = ex2::fill(&mut row.ex2, claim.x.unwrap_or(e)).unwrap();
        epilogue::fill(&mut row.cast, p);
        let honest = l_prev.map_or([0, 0, 0], |l| [l, if air.keys[i].fused { r } else { ONE }, p]);
        let [a, b, c] = claim.sum.unwrap_or(honest);
        let sum = fma::fill(&mut row.sum, a, b, c).unwrap();
        let l = if l_prev.is_some() { sum } else { p };
        (row.l_lo[0], row.l_hi[0]) = (Val::from_u32(l & 0xFFFF), Val::from_u32(l >> 16));
        p
    }

    fn honest() -> RowMajorMatrix<Val> {
        let t = air().trace(&inputs()).unwrap().0;
        assert!(breaks(&air(), &t).nothing());
        t
    }

    #[test]
    fn every_constraint_is_needed() {
        let air = air();
        let b = f32::to_bits;
        let mut hit = BTreeSet::new();
        // the honest claim is the honest row
        for i in 0..3 {
            let mut t = honest();
            fill(&mut t, i, Claim::default());
            assert_eq!(t, honest());
        }
        let mut cheat = |i: usize, claim: Claim| {
            let mut t = honest();
            let p = fill(&mut t, i, claim);
            assert_ne!(t, honest());
            hit.insert(breaks(&air, &t).one_constraint(i));
            p
        };
        // the maximum times another constant than c; the score times another constant; an addend
        // that is not the negated product (one unit off, and the product itself); the EX2 of
        // another exponent
        cheat(1, Claim { c_mul: Some(b(0.25)), ..Claim::default() });
        cheat(1, Claim { c_fma: Some(b(0.25)), ..Claim::default() });
        let mc = (2f32 * f32::from_bits(air.scale)).to_bits();
        cheat(1, Claim { addend: Some((mc ^ 1 << 31) + 1), ..Claim::default() });
        cheat(1, Claim { addend: Some(mc), ..Claim::default() });
        cheat(1, Claim { x: Some(b(-0.25)), ..Claim::default() });
        // the lane sum: another factor than 1 where the add is not fused; another addend than p
        let p = fill(&mut honest(), 1, Claim::default());
        cheat(1, Claim { sum: Some([b(0.75), b(2.0), p]), ..Claim::default() });
        cheat(1, Claim { sum: Some([b(0.75), ONE, p + 1]), ..Claim::default() });
        // a lane's first key: the idle gadget on other operands than zeros (its result is not
        // read: harmless by themselves)
        cheat(0, Claim { sum: Some([b(1.0), 0, 0]), ..Claim::default() });
        cheat(0, Claim { sum: Some([0, ONE, 0]), ..Claim::default() });
        let p = fill(&mut honest(), 0, Claim::default());
        cheat(0, Claim { sum: Some([0, 0, p]), ..Claim::default() });
        // the sum written: another one, on a chained key and on a lane's first
        for i in [1, 0] {
            let mut t = honest();
            let row: &mut SoftCols<Val> = view_mut(&mut t.values[i * NUM_COLS..(i + 1) * NUM_COLS]);
            row.l_hi[0] += Val::ONE;
            hit.insert(breaks(&air, &t).one_constraint(i));
        }
        // its halves: 2^16 more in the low one with one less in the high one; a low half one
        // off with the high half the field element that fits
        let mut t = honest();
        let row: &mut SoftCols<Val> = view_mut(&mut t.values[NUM_COLS..2 * NUM_COLS]);
        let (lo, hi) = (row.l_lo[0], row.l_hi[0]);
        (row.l_lo[0], row.l_hi[0]) = (lo + Val::from_u32(1 << 16), hi - Val::ONE);
        breaks(&air, &t).one_range_check(1, 1);
        let mut t = honest();
        let row: &mut SoftCols<Val> = view_mut(&mut t.values[NUM_COLS..2 * NUM_COLS]);
        (row.l_lo[0], row.l_hi[0]) = (lo + Val::ONE, hi - Val::from_u32(1 << 16).inverse());
        breaks(&air, &t).one_range_check(1, 1);

        // 8 constraints, each broken alone by a witness above, and 2 range checks
        assert_eq!(hit.len(), 8, "{hit:?}");
    }
}
