//! FlashAttention 2.8.3's split-KV combine (`flash_fwd_splitkv_combine_kernel`, kBlockM 4): the
//! decode emulator's `combine` (`poc/decode.py` of the decode branch), for one head row whose
//! splits 0..filled have keys and filled..NS are empty (`splitkv.rs`, which has the design):
//!
//! ```text
//! kmax   = the least power of two >= NS, at least 2; R = min(32, kmax) lanes
//! max    = the largest lse (np.max of the splits', -inf as 0: never, split 0 has keys)
//! e_s    = MUFU.EX2(FMUL(FADD(lse_s, -max), log2 e))           +0 for an empty split
//! lane t = e_t + e_(t+R) + ...                                   FP32 adds, in that order
//! sum    = the butterfly over the R lanes, xor R/2 .. 1: lane t + lane (t xor k); lane 0's
//! logsum = FFMA(MUFU.LG2(sum), ln 2, max)                        one rounding
//! w_s    = MUFU.EX2(FMUL(FADD(lse_s, -logsum), log2 e))        the split's weight
//! out[d] = BF16(acc), acc = fma(w_s, o_s[d], acc) for s = 0..NS-1 from +0
//! ```
//!
//! Two statements: `CombineWeightsAir` writes the weights of the splits with keys,
//! `CombineOutAir` the outputs from them (`splitkv.rs`: why two).
//!
//! # `CombineWeightsAir`, per head row 2·filled + 1 rows
//!
//!   * e-rows, one per split with keys: the candidate lse_s of the running maximum (compared as
//!     `state.rs` compares: ord(x) = ±(x's pattern without its sign), the candidate taken only
//!     if strictly greater, so the first of equal ones is kept, as `max` keeps it); and
//!     e_s = EX2((lse_s - max) · log2 e): fma(lse_s, 1, -max) (`fma.rs`, the FADD), the FP32
//!     multiply (`fp32::eval_mul`) and EX2 (`ex2.rs`). max is a column with the same value on
//!     every row of the head row, bound to the running maximum after the last e-row.
//!   * the l-row: the sum of the weights from the wire bus, LG2 (`lg2.rs`), and
//!     logsum = fma(lg, ln 2, max) through the row's FMA. logsum is a column like max, bound here.
//!   * s-rows, one per split with keys: w_s = EX2((lse_s - logsum) · log2 e) through the same
//!     three gadgets, written as the weight.
//!   * the tree: the adds of the lanes and the butterfly that are not of +0 (`tree`; an add of
//!     +0 to a non-negative sum is that sum, +0 + +0 = +0), filled - 1 of them, one on each of the
//!     first e-rows (`fp32::eval_add`, non-negative operands). Operands and results go over
//!     `rmsnorm::BUS` (wire, value): an e-row sends e_s as wire s, an add receives its operands
//!     under their wires and sends its sum under its own, the l-row receives the total. Each wire
//!     is sent once and received once; bundles name the bus per part (`bundle.rs`).
//!   * padding rows: every gadget on zeros (EX2 of +0, LG2 of 1.0).
//!
//! FADD as fma(a, 1, c): the product is exact and the sum rounds once, as the FADD; the
//! negation of an addend is its pattern with the other sign bit, so c - x = ±2^31 with the sign
//! of c (the addend's own sign bit, from its decoding) tells it is -x. FADD and FMUL have the
//! scope of `fma.rs` and `fp32.rs`: an LSE that is ±inf or NaN, and a difference or product that
//! is subnormal, are rejected.
//!
//! Bus `hidden::BUS`, per head row k of the statement: stream 2k = its lse tensor (split s at 2s,
//! two halves), stream 2k + 1 = its weights (split s at 2s). An e-row and an s-row both send
//! lse_s: the openings receive it twice.
//!
//! # `CombineOutAir`, per head row D·filled rows
//!
//! One FMA per row: row (d, s) is fma(w_s, o_s[d], acc) with acc = +0 for s = 0 (a constraint)
//! and the result of row (d, s - 1) otherwise (a transition constraint); the last row of a
//! chain rounds it to BF16 (`epilogue.rs`) and writes out[d]. Empty splits are skipped
//! (`splitkv.rs`: acc is never -0). Bus: stream 0 = the outputs (the layer's H × D BF16 values,
//! head h's row at D·h); per head row k, stream 1 + 2k = its o tensor (split s's o[d] at
//! 2(D·s + d)), stream 2 + 2k = its weights.

use std::collections::HashMap;

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::cols::{view, view_mut};
use crate::decode::{OperandCols, OutOfScope};
use crate::epilogue::{self, EpilogueCols, fp32_to_bf16_rne};
use crate::ex2::{self, Ex2Cols};
use crate::fma::{self, FmaCols};
use crate::fp32::{self, AddCols, MulCols};
use crate::hidden::{BUS, MIN_HEIGHT};
use crate::lg2::{self, Lg2Cols};
use crate::range::{self, checked_value, range_check};
use crate::rmsnorm;
use crate::splitkv::{LN2, LOG2E};

const ONE: u32 = 0x3F80_0000;
/// The most splits FlashAttention takes (`max_splits`).
pub const MAX_SPLITS: usize = 128;
/// Wires per head row on `rmsnorm::BUS`: the leaves (below kMaxSplits ≤ 128) and the adds.
pub const WIRES: usize = 2 * MAX_SPLITS;
/// The largest high half of a finite FP32 pattern without its sign.
const FINITE_HI: u64 = 0x7F7F;

/// kMaxSplits: the least power of two >= NS, at least 2.
pub fn max_splits(ns: usize) -> usize {
    ns.next_power_of_two().max(2)
}

/// The adds of the weights' sum that are not of +0: per add its operands' wires and its own,
/// in an order where every operand is a leaf or an earlier add; and the wire of the sum. Wire s
/// is e_s (s < filled), the i-th add is wire kmax + i.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tree {
    pub adds: Vec<[usize; 3]>,
    pub root: usize,
}

/// The lanes and the butterfly of `combine` for NS splits, the first `filled` with keys.
pub fn tree(ns: usize, filled: usize) -> Tree {
    assert!((1..=ns).contains(&filled) && ns <= MAX_SPLITS);
    let kmax = max_splits(ns);
    let (r, per_lane) = (kmax.min(32), (4 * kmax).div_ceil(128));
    let mut adds: Vec<[usize; 3]> = vec![];
    let mut seen: HashMap<(usize, usize), usize> = HashMap::new();
    // None: +0 (an empty split, or a sum of them); an add of +0 is its other operand
    let mut add = |a: Option<usize>, b: Option<usize>| match (a, b) {
        (None, x) | (x, None) => x,
        (Some(a), Some(b)) => Some(*seen.entry((a.min(b), a.max(b))).or_insert_with(|| {
            adds.push([a, b, kmax + adds.len()]);
            kmax + adds.len() - 1
        })),
    };
    let leaf = |s: usize| (s < filled).then_some(s);
    let mut lanes: Vec<Option<usize>> = (0..r).map(|t| (0..per_lane).fold(None, |acc, l| add(acc, leaf(l * r + t)))).collect();
    let mut k = r / 2;
    while k >= 1 {
        lanes = (0..r).map(|t| add(lanes[t], lanes[t ^ k])).collect();
        k /= 2;
    }
    // butterfly lanes t and t xor k give the same sum (the add commutes): one add each
    let root = lanes[0].unwrap();
    assert!(lanes.iter().all(|&l| l == Some(root)) && adds.len() == filled - 1);
    Tree { adds, root }
}

/// ord(x) of a finite pattern: its magnitude bits, negated if the sign is set.
fn ord(bits: u32) -> i64 {
    let mag = i64::from(bits & 0x7FFF_FFFF);
    if bits >> 31 == 1 { -mag } else { mag }
}

fn mul(a: u32, b: u32) -> u32 {
    (f32::from_bits(a) * f32::from_bits(b)).to_bits()
}

/// EX2((x - y) · log2 e), the FADD as fma(x, 1, -y).
fn weight(x: u32, y: u32) -> Result<u32, OutOfScope> {
    ex2::ex2(mul(fma::fma(x, ONE, y ^ 1 << 31)?, LOG2E))
}

/// The combine's values for one head row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Weights {
    pub max: u32,
    /// e_s and the weights w_s of the splits with keys.
    pub e: Vec<u32>,
    pub total: u32,
    pub logsum: u32,
    pub w: Vec<u32>,
}

/// The weights of NS splits from the LSEs of those with keys, `lse.len()` of them.
pub fn combine_weights(lse: &[u32], ns: usize) -> Result<Weights, OutOfScope> {
    if let Some(bad) = lse.iter().find(|&&v| v & 0x7F80_0000 == 0x7F80_0000) {
        return Err(OutOfScope(format!("the LSE {bad:#010x} of a split with keys is not finite")));
    }
    let mut max = lse[0];
    for &v in &lse[1..] {
        if ord(v) > ord(max) {
            max = v;
        }
    }
    let e = lse.iter().map(|&v| weight(v, max)).collect::<Result<Vec<u32>, OutOfScope>>()?;
    let t = tree(ns, lse.len());
    let mut wires: HashMap<usize, u32> = e.iter().copied().enumerate().collect();
    for &[a, b, out] in &t.adds {
        wires.insert(out, (f32::from_bits(wires[&a]) + f32::from_bits(wires[&b])).to_bits());
    }
    let total = wires[&t.root];
    let logsum = fma::fma(lg2::lg2(total)?, LN2, max)?;
    let w = lse.iter().map(|&v| weight(v, logsum)).collect::<Result<Vec<u32>, OutOfScope>>()?;
    Ok(Weights { max, e, total, logsum, w })
}

/// The BF16 outputs from the weights and the outputs o_s of the splits with keys.
pub fn combine_out(w: &[u32], o: &[Vec<u32>]) -> Result<Vec<u16>, OutOfScope> {
    assert_eq!(w.len(), o.len());
    (0..o[0].len())
        .map(|d| {
            let mut acc = 0;
            for (&ws, os) in w.iter().zip(o) {
                acc = fma::fma(ws, os[d], acc)?;
            }
            Ok(fp32_to_bf16_rne(acc))
        })
        .collect()
}

// ---------------------------------------------------------------- the weights

/// One head row of a combine: its splits, the first `filled` with keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadRow {
    pub splits: usize,
    pub filled: usize,
}

#[derive(Clone, Debug)]
pub struct CombineWeightsAir {
    pub rows: Vec<HeadRow>,
}

#[repr(C)]
struct WeightsSchedule<T> {
    /// The row's part: an e-row, the l-row, an s-row (at most one of them).
    erow: T,
    lrow: T,
    srow: T,
    /// 1 on a head row's first e-row; 1 if the next row continues the maximum; 1 on its last
    /// e-row; 1 if the next row is of the same head row.
    start: T,
    link: T,
    last: T,
    carry: T,
    /// On e- and s-rows, the stream and position of lse_s; on s-rows those of w_s.
    lse_stream: T,
    lse_at: T,
    w_stream: T,
    w_at: T,
    /// On e-rows, the wire of e_s; on the l-row, the wire of the sum.
    leaf: T,
    root: T,
    /// 1 if the row adds two wires, their wires and the sum's.
    add: T,
    wire_a: T,
    wire_b: T,
    wire_out: T,
}

const NUM_WEIGHTS_SCHEDULE: usize = size_of::<WeightsSchedule<u8>>();

/// An FP32 pattern as its sign and the two halves of the rest.
#[repr(C)]
struct Parts<T> {
    sign: T,
    lo: [T; 1],
    hi: [T; 1],
}

#[repr(C)]
struct WeightsCols<T> {
    /// The maximum before the row, the candidate, the maximum after it.
    prev: Parts<T>,
    v: Parts<T>,
    cur: Parts<T>,
    /// 0x7F7F - v.hi, one limb. **Proof helper**: v is finite.
    finite: [T; 1],
    /// 1 iff the candidate is strictly greater, and the slack of that, 3 limbs.
    take: T,
    slack: [T; 3],
    /// max and logsum, the same on every row of a head row.
    max: T,
    logsum: T,
    /// e- and s-rows: fma(lse_s, 1, -max or -logsum), its product with log2 e and its EX2;
    /// the l-row: fma(lg, ln 2, max), the product and EX2 idle on zeros.
    fma: FmaCols<T>,
    mul: MulCols<T>,
    ex2: Ex2Cols<T>,
    /// The halves of w_s on an s-row, else 0.
    w_lo: [T; 1],
    w_hi: [T; 1],
    /// A tree add, on zeros if the row has none.
    add: AddCols<T>,
    /// MUFU.LG2 of the sum on the l-row, of 1.0 elsewhere.
    lg2: Lg2Cols<T>,
}

const NUM_WEIGHTS_COLS: usize = size_of::<WeightsCols<u8>>();

/// What a row computes: the l-row's sum, or an e- or s-row's (lse_s, max or logsum).
#[derive(Clone, Copy)]
enum Part {
    E(u32, u32),
    L(u32, u32),
    S(u32, u32),
    Idle,
}

impl CombineWeightsAir {
    pub fn num_rows(&self) -> usize {
        self.rows.iter().map(|r| 2 * r.filled + 1).sum()
    }

    pub fn height(&self) -> usize {
        self.num_rows().max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for every head row's LSEs (of its splits with keys), and the combine's values.
    pub fn trace<F: PrimeField64>(&self, inputs: &[Vec<u32>]) -> Result<(RowMajorMatrix<F>, Vec<Weights>), OutOfScope> {
        assert_eq!(inputs.len(), self.rows.len());
        let mut values = F::zero_vec(self.height() * NUM_WEIGHTS_COLS);
        let mut rows = values.chunks_mut(NUM_WEIGHTS_COLS);
        let mut out = Vec::with_capacity(inputs.len());
        for (k, (h, lse)) in self.rows.iter().zip(inputs).enumerate() {
            assert_eq!(lse.len(), h.filled);
            let at = |e: OutOfScope| OutOfScope(format!("head row {k}: {}", e.0));
            let w = combine_weights(lse, h.splits).map_err(at)?;
            let t = tree(h.splits, h.filled);
            let mut wires: HashMap<usize, u32> = w.e.iter().copied().enumerate().collect();
            for &[a, b, o] in &t.adds {
                wires.insert(o, (f32::from_bits(wires[&a]) + f32::from_bits(wires[&b])).to_bits());
            }
            let mut cur = u32::MAX; // below every finite value
            let n = 2 * h.filled + 1;
            for i in 0..n {
                let row: &mut WeightsCols<F> = view_mut(rows.next().unwrap());
                // the maximum, over the e-rows; the comparison idles on +0 elsewhere
                if i < h.filled {
                    cur = fill_compare(row, cur, lse[i]);
                } else {
                    fill_compare(row, 0, 0);
                }
                let part = if i < h.filled {
                    Part::E(lse[i], w.max)
                } else if i == h.filled {
                    Part::L(w.total, w.max)
                } else {
                    Part::S(lse[i - h.filled - 1], w.logsum)
                };
                (row.max, row.logsum) = (F::from_u32(w.max), F::from_u32(w.logsum));
                let y = fill_gadgets(row, part).map_err(at)?;
                match part {
                    Part::E(..) => debug_assert_eq!(y, w.e[i]),
                    Part::L(..) => debug_assert_eq!(y, w.logsum),
                    Part::S(..) => debug_assert_eq!(y, w.w[i - h.filled - 1]),
                    Part::Idle => {}
                }
                let add = t.adds.get(i).map_or((0, 0), |&[a, b, _]| (wires[&a], wires[&b]));
                fp32::fill_add(&mut row.add, add.0, add.1).map_err(at)?;
            }
            debug_assert_eq!(cur, w.max);
            out.push(w);
        }
        for row in rows {
            let row: &mut WeightsCols<F> = view_mut(row);
            fill_compare(row, 0, 0);
            fill_gadgets(row, Part::Idle)?;
            fp32::fill_add(&mut row.add, 0, 0)?;
        }
        Ok((RowMajorMatrix::new(values, NUM_WEIGHTS_COLS), out))
    }
}

fn fill_parts<F: Field>(p: &mut Parts<F>, bits: u32) {
    p.sign = F::from_u32(bits >> 31);
    range::fill(&mut p.lo, i64::from(bits & 0xFFFF));
    range::fill(&mut p.hi, i64::from((bits >> 16) & 0x7FFF));
}

/// Fills a row's comparison of the candidate v with the maximum `prev` before it. Returns the
/// maximum after it.
fn fill_compare<F: Field>(row: &mut WeightsCols<F>, prev: u32, v: u32) -> u32 {
    fill_parts(&mut row.prev, prev);
    fill_parts(&mut row.v, v);
    range::fill(&mut row.finite, FINITE_HI as i64 - i64::from((v >> 16) & 0x7FFF));
    let take = ord(v) > ord(prev);
    row.take = F::from_bool(take);
    let slack = if take { ord(v) - ord(prev) - 1 } else { ord(prev) - ord(v) };
    for (k, limb) in row.slack.iter_mut().enumerate() {
        *limb = F::from_u64((slack as u64 >> (16 * k)) & 0xFFFF);
    }
    let cur = if take { v } else { prev };
    fill_parts(&mut row.cur, cur);
    cur
}

/// Fills a row's FMA, product, EX2 and LG2 for its part, and the halves of a weight. Returns
/// e_s, logsum or w_s.
fn fill_gadgets<F: Field>(row: &mut WeightsCols<F>, part: Part) -> Result<u32, OutOfScope> {
    let (operands, lg_of) = match part {
        Part::E(v, m) | Part::S(v, m) => ((v, ONE, m ^ 1 << 31), ONE),
        Part::L(total, m) => ((0, LN2, m), total),
        Part::Idle => ((0, 0, 0), ONE),
    };
    let lg = lg2::fill(&mut row.lg2, lg_of)?;
    let (a, b, c) = if let Part::L(..) = part { (lg, operands.1, operands.2) } else { operands };
    let y = fma::fill(&mut row.fma, a, b, c)?;
    let weighted = matches!(part, Part::E(..) | Part::S(..));
    let x = fp32::fill_mul(&mut row.mul, if weighted { y } else { 0 }, if weighted { LOG2E } else { 0 })?;
    let e = ex2::fill(&mut row.ex2, x)?;
    let w = if let Part::S(..) = part { e } else { 0 };
    range::fill(&mut row.w_lo, i64::from(w & 0xFFFF));
    range::fill(&mut row.w_hi, i64::from(w >> 16));
    Ok(match part {
        Part::L(..) => y,
        _ => e,
    })
}

impl<F: Field> BaseAir<F> for CombineWeightsAir {
    fn width(&self) -> usize {
        NUM_WEIGHTS_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_WEIGHTS_SCHEDULE
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_WEIGHTS_SCHEDULE);
        let mut rows = values.chunks_mut(NUM_WEIGHTS_SCHEDULE);
        for (k, h) in self.rows.iter().enumerate() {
            let t = tree(h.splits, h.filled);
            let (n, base) = (2 * h.filled + 1, WIRES * k);
            for i in 0..n {
                let s: &mut WeightsSchedule<F> = view_mut(rows.next().unwrap());
                let (e, l) = (i < h.filled, i == h.filled);
                (s.erow, s.lrow, s.srow) = (F::from_bool(e), F::from_bool(l), F::from_bool(i > h.filled));
                (s.start, s.link, s.last, s.carry) = (F::from_bool(i == 0), F::from_bool(i + 1 < h.filled), F::from_bool(i + 1 == h.filled), F::from_bool(i + 1 < n));
                let split = if e { Some(i) } else if l { None } else { Some(i - h.filled - 1) };
                if let Some(sp) = split {
                    (s.lse_stream, s.lse_at) = (F::from_usize(2 * k), F::from_usize(2 * sp));
                }
                if i > h.filled {
                    (s.w_stream, s.w_at) = (F::from_usize(2 * k + 1), F::from_usize(2 * (i - h.filled - 1)));
                }
                if e {
                    s.leaf = F::from_usize(base + i);
                }
                if l {
                    s.root = F::from_usize(base + t.root);
                }
                if let Some(&[a, b, o]) = t.adds.get(i) {
                    (s.add, s.wire_a, s.wire_b, s.wire_out) = (F::ONE, F::from_usize(base + a), F::from_usize(base + b), F::from_usize(base + o));
                }
            }
        }
        Some(RowMajorMatrix::new(values, NUM_WEIGHTS_SCHEDULE))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        let idx: Vec<usize> = (0..NUM_WEIGHTS_COLS).collect();
        let row: &WeightsCols<usize> = view(&idx);
        vec![row.prev.sign, row.prev.lo[0], row.prev.hi[0], row.max, row.logsum]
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

impl<AB: InteractionBuilder> Air<AB> for CombineWeightsAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local: Vec<AB::Var> = main.current_slice().to_vec();
        let next: Vec<AB::Var> = main.next_slice().to_vec();
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let (row, next, s): (&WeightsCols<AB::Var>, &WeightsCols<AB::Var>, &WeightsSchedule<AB::Var>) = (view(&local), view(&next), view(&schedule));
        let k = |v: u64| AB::Expr::from_u64(v);
        let halves = |o: &OperandCols<AB::Var>| [AB::Expr::from(o.lo[0]), o.hi.pattern.into()];
        let (erow, lrow, srow): (AB::Expr, AB::Expr, AB::Expr) = (s.erow.into(), s.lrow.into(), s.srow.into());
        let weighted = erow.clone() + srow.clone();

        // the running maximum over the e-rows' candidates, as `state.rs` has it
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
        builder.when(s.start).assert_one(prev[0].clone());
        builder.when(s.start).assert_eq(prev[1].clone(), k(0xFFFF));
        builder.when(s.start).assert_eq(prev[2].clone(), k(0x7FFF));
        for (n, c) in [(next.prev.sign, row.cur.sign), (next.prev.lo[0], row.cur.lo[0]), (next.prev.hi[0], row.cur.hi[0])] {
            builder.when_transition().when(s.link).assert_eq(n, c);
        }
        builder.assert_bool(row.take);
        let gap = ord(&v) - ord(&prev);
        let slack = (gap.clone() - AB::Expr::ONE) * row.take - gap * (AB::Expr::ONE - row.take);
        range_check::<AB>(builder, slack, &row.slack, 33);
        for i in 0..3 {
            builder.assert_eq(cur[i].clone(), prev[i].clone() + (v[i].clone() - prev[i].clone()) * row.take);
        }

        // max and logsum: the same on every row of a head row, bound after the last e-row and
        // on the l-row
        builder.when(s.last).assert_eq(row.max, pattern(&cur));
        builder.when_transition().when(s.carry).assert_eq(next.max, row.max);
        builder.when_transition().when(s.carry).assert_eq(next.logsum, row.logsum);

        // e-rows: fma(lse_s, 1, -max); s-rows: fma(lse_s, 1, -logsum); the l-row:
        // fma(lg, ln 2, max); padding: fma(0, 0, 0). The negated addend has the other sign bit.
        let ([fa, fb, fc], y) = fma::eval::<AB>(builder, &row.fma);
        let (lx, lg) = lg2::eval::<AB>(builder, &row.lg2);
        let negated = AB::Expr::from(row.fma.c.hi.sign) * AB::Expr::TWO - AB::Expr::ONE;
        builder.assert_eq(fa * (AB::Expr::ONE - srow.clone()), pattern(&v) * erow.clone() + lg * lrow.clone());
        builder.assert_eq(fb, k(u64::from(ONE)) * weighted.clone() + k(u64::from(LN2)) * lrow.clone());
        builder.when(weighted.clone()).assert_eq(fc.clone() - AB::Expr::from(row.max) * erow.clone() - AB::Expr::from(row.logsum) * srow.clone(), negated * k(1 << 31));
        builder.assert_eq(fc * (AB::Expr::ONE - weighted.clone()), AB::Expr::from(row.max) * lrow.clone());
        builder.when(s.lrow).assert_eq(row.logsum, y.clone());

        // · log2 e and MUFU.EX2: e_s on an e-row, w_s on an s-row
        let (ma, mb, x) = fp32::eval_mul::<AB>(builder, &row.mul);
        builder.assert_eq(ma, y * weighted.clone());
        builder.assert_eq(mb, k(u64::from(LOG2E)) * weighted);
        let (ex, e) = ex2::eval::<AB>(builder, &row.ex2);
        builder.assert_eq(ex, x);
        let (w_lo, w_hi) = (checked_value::<AB>(builder, &row.w_lo, 16), checked_value::<AB>(builder, &row.w_hi, 16));
        builder.assert_eq(w_hi.clone() * k(1 << 16) + w_lo.clone(), e.clone() * srow);

        // the tree: e_s sent as its wire, the adds' operands and sums, the sum into LG2 (of 1.0
        // off the l-row)
        let (aa, ab) = fp32::eval_add::<AB>(builder, &row.add);
        builder.when(AB::Expr::ONE - s.add).assert_zero(aa.clone());
        builder.when(AB::Expr::ONE - s.add).assert_zero(ab.clone());
        builder.when(AB::Expr::ONE - lrow).assert_eq(lx.clone(), k(u64::from(ONE)));
        let wires = rmsnorm::BUS;
        wires.send(builder, [s.leaf.into(), e], Count::bounded(s.erow.into(), 1));
        wires.receive(builder, [s.wire_a.into(), aa], Count::bounded(s.add.into(), 1));
        wires.receive(builder, [s.wire_b.into(), ab], Count::bounded(s.add.into(), 1));
        wires.send(builder, [s.wire_out.into(), row.add.out.into()], Count::bounded(s.add.into(), 1));
        wires.receive(builder, [s.root.into(), lx], Count::bounded(s.lrow.into(), 1));

        // the values read and written: lse_s on e-rows (the candidate) and s-rows (the FMA's
        // operand), w_s on s-rows
        let at = |base: AB::Var, i: u64| AB::Expr::from(base) + k(i);
        BUS.send(builder, [s.lse_stream.into(), at(s.lse_at, 0), v[1].clone()], Count::bounded(s.erow.into(), 1));
        BUS.send(builder, [s.lse_stream.into(), at(s.lse_at, 1), high(&v)], Count::bounded(s.erow.into(), 1));
        for (i, half) in halves(&row.fma.a).into_iter().enumerate() {
            BUS.send(builder, [s.lse_stream.into(), at(s.lse_at, i as u64), half], Count::bounded(s.srow.into(), 1));
        }
        for (i, half) in [w_lo, w_hi].into_iter().enumerate() {
            BUS.send(builder, [s.w_stream.into(), at(s.w_at, i as u64), half], Count::bounded(s.srow.into(), 1));
        }
    }
}

// ---------------------------------------------------------------- the outputs

/// One head row of the outputs: its row of the output tensor, and its splits with keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutRow {
    pub head: usize,
    pub filled: usize,
}

#[derive(Clone, Debug)]
pub struct CombineOutAir {
    pub rows: Vec<OutRow>,
    /// Values per head row.
    pub dim: usize,
}

#[repr(C)]
struct OutSchedule<T> {
    /// 1 on a row of an element; 1 on a chain's first row; 1 if the next row continues the
    /// chain; 1 on its last row.
    active: T,
    first: T,
    link: T,
    last: T,
    /// The streams and positions of w_s and o_s[d], and the position of out[d].
    w_stream: T,
    w_at: T,
    o_stream: T,
    o_at: T,
    out_at: T,
}

const NUM_OUT_SCHEDULE: usize = size_of::<OutSchedule<u8>>();

#[repr(C)]
struct OutCols<T> {
    /// fma(w_s, o_s[d], acc) and its BF16 rounding (written on a chain's last row).
    fma: FmaCols<T>,
    cast: EpilogueCols<T>,
}

const NUM_OUT_COLS: usize = size_of::<OutCols<u8>>();

impl CombineOutAir {
    pub fn height(&self) -> usize {
        (self.rows.iter().map(|r| r.filled).sum::<usize>() * self.dim).max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for every head row's weights and split outputs (`filled` each), and its BF16
    /// outputs.
    pub fn trace<F: PrimeField64>(&self, inputs: &[(Vec<u32>, Vec<Vec<u32>>)]) -> Result<(RowMajorMatrix<F>, Vec<Vec<u16>>), OutOfScope> {
        assert_eq!(inputs.len(), self.rows.len());
        let mut values = F::zero_vec(self.height() * NUM_OUT_COLS);
        let mut rows = values.chunks_mut(NUM_OUT_COLS);
        let mut out = Vec::with_capacity(inputs.len());
        for (h, (w, o)) in self.rows.iter().zip(inputs) {
            assert!(w.len() == h.filled && o.len() == h.filled && o.iter().all(|x| x.len() == self.dim));
            let at = |e: OutOfScope| OutOfScope(format!("head {}: {}", h.head, e.0));
            let mut y = Vec::with_capacity(self.dim);
            for d in 0..self.dim {
                let mut acc = 0;
                for s in 0..h.filled {
                    let row: &mut OutCols<F> = view_mut(rows.next().unwrap());
                    acc = fma::fill(&mut row.fma, w[s], o[s][d], acc).map_err(at)?;
                    let cast = epilogue::fill(&mut row.cast, acc);
                    if s + 1 == h.filled {
                        y.push(cast);
                    }
                }
            }
            debug_assert_eq!(Ok(&y), combine_out(w, o).as_ref());
            out.push(y);
        }
        for row in rows {
            let row: &mut OutCols<F> = view_mut(row);
            fma::fill(&mut row.fma, 0, 0, 0)?;
            epilogue::fill(&mut row.cast, 0);
        }
        Ok((RowMajorMatrix::new(values, NUM_OUT_COLS), out))
    }
}

impl<F: Field> BaseAir<F> for CombineOutAir {
    fn width(&self) -> usize {
        NUM_OUT_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_OUT_SCHEDULE
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_OUT_SCHEDULE);
        let mut rows = values.chunks_mut(NUM_OUT_SCHEDULE);
        for (k, h) in self.rows.iter().enumerate() {
            for d in 0..self.dim {
                for sp in 0..h.filled {
                    let s: &mut OutSchedule<F> = view_mut(rows.next().unwrap());
                    (s.active, s.first, s.link, s.last) = (F::ONE, F::from_bool(sp == 0), F::from_bool(sp + 1 < h.filled), F::from_bool(sp + 1 == h.filled));
                    (s.w_stream, s.w_at) = (F::from_usize(2 + 2 * k), F::from_usize(2 * sp));
                    (s.o_stream, s.o_at) = (F::from_usize(1 + 2 * k), F::from_usize(2 * (self.dim * sp + d)));
                    s.out_at = F::from_usize(self.dim * h.head + d);
                }
            }
        }
        Some(RowMajorMatrix::new(values, NUM_OUT_SCHEDULE))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        let idx: Vec<usize> = (0..NUM_OUT_COLS).collect();
        let row: &OutCols<usize> = view(&idx);
        vec![row.fma.c.hi.pattern, row.fma.c.lo[0]]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

impl<AB: InteractionBuilder> Air<AB> for CombineOutAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local: Vec<AB::Var> = main.current_slice().to_vec();
        let next: Vec<AB::Var> = main.next_slice().to_vec();
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let (row, next, s): (&OutCols<AB::Var>, &OutCols<AB::Var>, &OutSchedule<AB::Var>) = (view(&local), view(&next), view(&schedule));
        let k = |v: u64| AB::Expr::from_u64(v);
        let halves = |o: &OperandCols<AB::Var>| [AB::Expr::from(o.lo[0]), o.hi.pattern.into()];
        let idle = AB::Expr::ONE - s.active;

        // acc = fma(w_s, o_s[d], acc): from +0 on a chain's first row, from the row before
        // otherwise; zeros on padding rows
        let ([a, b, c], y) = fma::eval::<AB>(builder, &row.fma);
        builder.when(idle.clone()).assert_zero(a);
        builder.when(idle.clone()).assert_zero(b);
        builder.when(idle + s.first).assert_zero(c);
        let next_c = AB::Expr::from(next.fma.c.hi.pattern) * k(1 << 16) + next.fma.c.lo[0];
        builder.when_transition().when(s.link).assert_eq(next_c, y.clone());
        let out = epilogue::eval::<AB>(builder, &row.cast, y);

        // the values read and written
        for (i, half) in halves(&row.fma.a).into_iter().enumerate() {
            BUS.send(builder, [s.w_stream.into(), AB::Expr::from(s.w_at) + k(i as u64), half], Count::bounded(s.active.into(), 1));
        }
        for (i, half) in halves(&row.fma.b).into_iter().enumerate() {
            BUS.send(builder, [s.o_stream.into(), AB::Expr::from(s.o_at) + k(i as u64), half], Count::bounded(s.active.into(), 1));
        }
        BUS.send(builder, [AB::Expr::ZERO, s.out_at.into(), out], Count::bounded(s.last.into(), 1));
    }
}
