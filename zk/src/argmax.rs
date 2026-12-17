//! Greedy decoding's next token: the index t that HF's `generate(do_sample=False)` picks from
//! a row of the LM head's BF16 logits.
//!
//! On the H100, generate widens the logits to FP32 (exact) and calls `torch.argmax`
//! (`reduce_kernel` with `ArgMaxOps`, which compares by `GreaterOrNan`): a NaN is above
//! every other value, otherwise the greater value wins, and of two equal values (+0 = -0, or
//! two NaNs) the lower index wins. That is a total order on the indices, so the result does
//! not depend on the order in which the GPU's threads combine: t is the **first index of the
//! maximum**, NaN above +inf. Subnormal values compare by their value (no flush to zero).
//!
//! The order as integers (`order_key`): with m = p & 0x7FFF the magnitude bits of a pattern p,
//!
//! ```text
//! NaN (m > 0x7F80)       0xFF81                 above +inf; every NaN alike
//! sign 0                 0x8000 + m             +0 -> 0x8000, +inf -> 0xFF80
//! sign 1                 0x8000 - m             -0 -> 0x8000, -inf -> 0x0080
//! ```
//!
//! For non-NaN BF16 values, x < y iff key(x) < key(y), and x = y iff the keys are equal (the
//! patterns are equal, or both are zeros). So t is the first index of the maximum iff
//!
//! ```text
//! key(v_i) <  key(v_t)   for i < t
//! key(v_i) <= key(v_t)   for i > t
//! ```
//!
//! Scope: every BF16 pattern, every vocabulary of 1 .. 2^32 values.
//!
//! The AIR (`ArgmaxAir`) has one row per logit, padded to a power of two (at least
//! `hidden::MIN_HEIGHT`); for Qwen3-4B's 151,936 logits 2^18 rows. Row i:
//!   * sends v_i (the pattern) on `hidden::BUS` as value i of `LOGIT_STREAM`, which the
//!     openings receive;
//!   * decodes it: (pattern, sign, exp + 127, sig) is an entry of the `Bf16` table
//!     (`decode::eval_parts`), and its class (`decode::eval_class`) says whether it is finite
//!     and whether its significand is 0. NaN is not finite with a non-zero significand, as in
//!     `fp32.rs`; key is the table above, with m = pattern - 0x8000 · sign;
//!   * `at` is 1 on row t only, `after` 1 on the rows after it: after = 0 on the first row,
//!     after' = after + at from row to row, and after + at = 1 on the last row. With
//!     at · (index - id) = 0 (`index` is the row's preprocessed index) at most one row has
//!     at != 0, so exactly one has at = 1: `at` is a bit by the others too. It lies on a
//!     logit's row (at · (1 - real) = 0). before = 1 - after - at is then [i < t];
//!   * `top` = key(v_t) and the token id's 16-bit halves `lo`, `hi` are columns with the same
//!     value on every row (transition constraints), and on row t: key = top and
//!     index = lo + 2^16 · hi;
//!   * the comparison: (top - key - before) · real is range-checked in one 16-bit limb (`gap`).
//!     Every key lies in [0x80, 0xFF81], so the value lies in (-2^16, 2^16), and a negative one
//!     is p minus a small number modulo the Goldilocks prime p: no limb holds it.
//! The first row sends lo and hi as values 0 and 1 of `ID_STREAM`, which the openings receive
//! as the 16-bit halves of the committed token id (as `embed.rs` sends its token id).
//!
//! Soundness: the logits are the committed ones (the bus), each key is key(v_i) (the table
//! and the class), t is a logit's index with top = key(v_t), the committed id is t, and the
//! range checks are the two inequalities above: t is the first index of the maximum.
//! Completeness: every row has such a t, and the honest prover's gaps are in [0, 2^16).
//! Zero knowledge: the rows and preprocessed columns depend on the vocabulary only; which row
//! is t is in the hidden trace.
//!
//! The degree is 3 (the key: (1 - nan) · (1 - 2 sign) · m).

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::cols::{view, view_mut};
use crate::decode::{self, Bf16Cols, ClassCols, OutOfScope};
use crate::gadgets::fill::fe;
use crate::gadgets::{not, signed};
use crate::hidden::{BUS, MIN_HEIGHT};
use crate::range::{self, range_check};

/// The streams on `hidden::BUS`: the logits (value i: logit i), the token id (values 0 and 1:
/// its low and high 16 bits).
pub const LOGIT_STREAM: usize = 0;
pub const ID_STREAM: usize = 1;

/// The key of ±0, the middle of the order.
pub const ZERO_KEY: u64 = 0x8000;
/// The key of every NaN: one above +inf's, 0x8000 + 0x7F80.
pub const NAN_KEY: u64 = 0xFF81;
/// The sign bit of a BF16 pattern, and the largest magnitude that is no NaN (inf).
const SIGN: u64 = 0x8000;
const INF_MAG: u16 = 0x7F80;
/// The comparison's slack: one 16-bit limb.
pub const GAP_BITS: usize = 16;
/// The radix of the token id's halves: id = lo + ID_RADIX · hi.
pub const ID_RADIX: u64 = 1 << 16;
/// The largest vocabulary: a token id in two 16-bit halves.
pub const MAX_VOCAB: u64 = 1 << 32;

/// The order of `torch.argmax` on BF16 values widened to FP32, as integers below 2^16: NaN
/// above everything, -0 = +0.
pub fn order_key(bits: u16) -> u64 {
    let mag = bits & 0x7FFF;
    if mag > INF_MAG {
        NAN_KEY
    } else if bits & 0x8000 == 0 {
        ZERO_KEY + u64::from(mag)
    } else {
        ZERO_KEY - u64::from(mag)
    }
}

/// The first index of the maximum (NaN above everything), or None for an empty row: what
/// `torch.argmax` returns on the widened logits.
pub fn argmax(logits: &[u16]) -> Option<usize> {
    let mut best: Option<(usize, u64)> = None;
    for (i, &bits) in logits.iter().enumerate() {
        let key = order_key(bits);
        if best.is_none_or(|(_, top)| key > top) {
            best = Some((i, key));
        }
    }
    best.map(|(i, _)| i)
}

/// Preprocessed columns of a row.
#[repr(C)]
pub struct ArgmaxScheduleCols<T> {
    /// i, the row's index.
    pub index: T,
    /// 1 on the rows of the logits (i < V), 0 on the padding.
    pub real: T,
    /// 1 on the first row: after = 0, and it sends the token id.
    pub first: T,
    /// 1 on the last row: one row has at = 1.
    pub last: T,
}

pub const NUM_SCHEDULE_COLS: usize = size_of::<ArgmaxScheduleCols<u8>>();

/// The columns of a row.
#[repr(C)]
pub struct ArgmaxCols<T> {
    /// v_i, an entry of `Bf16`. **Reference value** (the logit).
    pub logit: Bf16Cols<T>,
    /// Whether v_i is finite, whether its significand is 0. **Proof helper**.
    pub class: ClassCols<T>,
    /// 1 iff v_i is NaN. **Proof helper**.
    pub nan: T,
    /// key(v_i) (`order_key`). **Proof helper**.
    pub key: T,
    /// 1 on row t. **Proof helper**.
    pub at: T,
    /// 1 on the rows after t. **Proof helper**.
    pub after: T,
    /// key(v_t), on every row. **Proof helper**.
    pub top: T,
    /// t's low and high 16 bits, on every row. **Reference value** (the token id).
    pub lo: T,
    pub hi: T,
    /// top - key(v_i) - [i < t] on a logit's row, else 0; one limb. **Proof helper**.
    pub gap: [T; 1],
}

pub const NUM_COLS: usize = size_of::<ArgmaxCols<u8>>();

/// The AIR of the next token of one row of `vocab` logits. Its trace is `trace(logits)`.
#[derive(Clone, Debug)]
pub struct ArgmaxAir {
    pub vocab: usize,
}

impl ArgmaxAir {
    pub fn new(vocab: usize) -> Result<Self, OutOfScope> {
        if vocab == 0 || vocab as u64 > MAX_VOCAB {
            return Err(OutOfScope(format!("a row of {vocab} logits: the token id is a value of 1 .. 2^32 indices")));
        }
        Ok(Self { vocab })
    }

    pub fn height(&self) -> usize {
        height(self.vocab)
    }
}

fn height(vocab: usize) -> usize {
    vocab.max(MIN_HEIGHT).next_power_of_two()
}

/// Indices of the columns read at the next row.
pub fn next_row_columns() -> Vec<usize> {
    let idx: Vec<usize> = (0..NUM_COLS).collect();
    let row: &ArgmaxCols<usize> = view(&idx);
    vec![row.after, row.top, row.lo, row.hi]
}

impl<F: Field> BaseAir<F> for ArgmaxAir {
    fn width(&self) -> usize {
        NUM_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let n = self.height();
        let values = (0..n).flat_map(|i| [F::from_usize(i), F::from_bool(i < self.vocab), F::from_bool(i == 0), F::from_bool(i + 1 == n)]).collect();
        Some(RowMajorMatrix::new(values, NUM_SCHEDULE_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        next_row_columns()
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

impl<AB: InteractionBuilder> Air<AB> for ArgmaxAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row: &ArgmaxCols<AB::Var> = view(main.current_slice());
        let next: &ArgmaxCols<AB::Var> = view(main.next_slice());
        let pre: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &ArgmaxScheduleCols<AB::Var> = view(&pre);

        // v_i, every pattern, and its class
        let (pattern, v) = decode::eval_parts::<AB>(builder, &row.logit);
        decode::eval_class::<AB>(builder, &row.class, row.logit.biased.into(), row.logit.sig.into());
        // NaN: not finite, a non-zero significand
        builder.assert_eq(row.nan, not::<AB>(row.class.fin) * row.class.snz);
        // key: NaN above everything, 0x8000 ± the magnitude
        let mag = pattern.clone() - AB::Expr::from_u64(SIGN) * v.sign.clone();
        let ordered = AB::Expr::from_u64(ZERO_KEY) + signed::<AB>(v.sign, mag);
        builder.assert_eq(row.key, AB::Expr::from_u64(NAN_KEY) * row.nan + not::<AB>(row.nan) * ordered);

        // t: at = 1 on one row of a logit, after = [i > t]
        builder.assert_bool(row.at);
        builder.assert_zero(AB::Expr::from(row.at) * not::<AB>(s.real));
        builder.when(s.first).assert_zero(row.after);
        builder.when_transition().assert_eq(next.after, AB::Expr::from(row.after) + row.at);
        builder.when(s.last).assert_one(AB::Expr::from(row.after) + row.at);

        // its key and index, the same on every row
        builder.when_transition().assert_eq(next.top, row.top);
        builder.when_transition().assert_eq(next.lo, row.lo);
        builder.when_transition().assert_eq(next.hi, row.hi);
        builder.assert_zero(AB::Expr::from(row.at) * (AB::Expr::from(row.key) - row.top));
        builder.assert_zero(AB::Expr::from(row.at) * (AB::Expr::from(s.index) - row.lo - AB::Expr::from_u64(ID_RADIX) * row.hi));

        // key < top before t, key <= top after it
        let before = AB::Expr::ONE - row.after - row.at;
        range_check::<AB>(builder, (AB::Expr::from(row.top) - row.key - before) * s.real, &row.gap, GAP_BITS);

        // the logits and the token id, to the openings
        BUS.send(builder, [AB::Expr::from_usize(LOGIT_STREAM), s.index.into(), pattern], Count::bounded(s.real.into(), 1));
        for (h, half) in [row.lo, row.hi].into_iter().enumerate() {
            BUS.send(builder, [AB::Expr::from_usize(ID_STREAM), AB::Expr::from_usize(h), half.into()], Count::bounded(s.first.into(), 1));
        }
    }
}

// ---------------------------------------------------------------- witness

/// The witness of a row of logits: the trace and the token id.
pub struct ArgmaxWitness<F> {
    pub trace: RowMajorMatrix<F>,
    pub token: usize,
}

/// The witness for the logits: the first index of the maximum.
pub fn trace<F: Field>(logits: &[u16]) -> Result<ArgmaxWitness<F>, OutOfScope> {
    ArgmaxAir::new(logits.len())?;
    let token = argmax(logits).expect("a row of at least one logit");
    Ok(ArgmaxWitness { trace: trace_claiming(logits, token), token })
}

/// The trace that claims the token `t` (any index below the trace's height), every column
/// filled as for the true one: for another t, the gap of a row that is above v_t (or equal
/// to it, before t) is negative and goes whole into its limb, which is then no entry of the
/// range table. `trace` with the true t.
pub fn trace_claiming<F: Field>(logits: &[u16], t: usize) -> RowMajorMatrix<F> {
    let (vocab, n) = (logits.len(), height(logits.len()));
    assert!(t < n, "token {t} past the trace's {n} rows");
    let bits = |i: usize| logits.get(i).copied().unwrap_or(0);
    let top = order_key(bits(t));
    let mut values = vec![F::ZERO; n * NUM_COLS];
    for (i, row) in values.chunks_mut(NUM_COLS).enumerate() {
        let c: &mut ArgmaxCols<F> = view_mut(row);
        let p = bits(i);
        let (_, exp, sig) = decode::fill_parts(&mut c.logit, p);
        decode::fill_class(&mut c.class, exp + 127, sig);
        c.nan = F::from_bool(p & 0x7FFF > INF_MAG);
        let key = order_key(p);
        c.key = F::from_u64(key);
        c.at = F::from_bool(i == t);
        c.after = F::from_bool(i > t);
        c.top = F::from_u64(top);
        (c.lo, c.hi) = (F::from_u64(t as u64 % ID_RADIX), F::from_u64(t as u64 / ID_RADIX));
        let gap = if i < vocab { top as i64 - key as i64 - i64::from(i < t) } else { 0 };
        if (0..1 << GAP_BITS).contains(&gap) {
            range::fill(&mut c.gap, gap);
        } else {
            c.gap[0] = fe(gap);
        }
    }
    RowMajorMatrix::new(values, NUM_COLS)
}

#[cfg(test)]
mod tests {
    //! The order, the rejection of every other index on small rows, and a witness per
    //! constraint that holds every other one (`faults.rs`).

    use std::collections::BTreeSet;

    use super::*;
    use crate::faults::{Broken, breaks, f, limbs};
    use crate::stark::Val;
    use crate::table::Table;

    fn is_nan(p: u16) -> bool {
        p & 0x7FFF > INF_MAG
    }

    /// The order of the keys is the order of the values widened to FP32, NaN on top: every
    /// pattern, sorted by value, has non-decreasing keys, equal exactly for equal values.
    #[test]
    fn keys_are_the_fp32_order() {
        let mut patterns: Vec<u16> = (0..=u16::MAX).filter(|&p| !is_nan(p)).collect();
        let value = |p: u16| f32::from_bits(u32::from(p) << 16);
        patterns.sort_by(|&a, &b| value(a).partial_cmp(&value(b)).unwrap());
        for w in patterns.windows(2) {
            let (a, b) = (w[0], w[1]);
            assert!(order_key(a) <= order_key(b), "{a:#06x} {b:#06x}");
            assert_eq!(order_key(a) == order_key(b), value(a) == value(b), "{a:#06x} {b:#06x}");
        }
        assert_eq!((order_key(0xFF80), order_key(0x7F80), order_key(0x0000), order_key(0x8000)), (0x80, 0xFF80, ZERO_KEY, ZERO_KEY));
        for p in (0..=u16::MAX).filter(|&p| is_nan(p)) {
            assert_eq!(order_key(p), NAN_KEY);
        }
        assert!((0..=u16::MAX).all(|p| (0x80..=NAN_KEY).contains(&order_key(p))));
    }

    fn air(logits: &[u16]) -> ArgmaxAir {
        ArgmaxAir::new(logits.len()).unwrap()
    }

    /// Small rows with ties at the maximum, at both ends, NaN of both signs, ±inf, ±0 and
    /// subnormals: the honest trace breaks nothing, and the trace claiming any other index
    /// breaks a range check (or, past the vocabulary, the constraint that t is a logit's).
    #[test]
    fn every_other_index_rejected() {
        let rows: [(&[u16], usize); 12] = [
            (&[0x3F80], 0),
            (&[0x8000, 0x0000], 0),
            (&[0x0000, 0x8000, 0x8001, 0x0000], 0),
            (&[0x8001, 0x8000, 0x0001, 0x0000, 0x0001], 2),
            (&[0x4000, 0x3F80, 0x4000, 0x4000], 0),
            (&[0x3F80, 0x4000, 0x3F80, 0x4000], 1),
            (&[0x3F80, 0xBF80, 0x0080, 0x4000], 3),
            (&[0x7F80, 0x3F80, 0x7FC0, 0x7F80], 2),
            (&[0x7F80, 0xFF81, 0x7FC0, 0xFFFF], 1),
            (&[0xFF80, 0xFF80, 0xFF80], 0),
            (&[0xFF80, 0xFF7F, 0x8000, 0x807F, 0x0080, 0x007F], 4),
            (&[0x0001, 0x0000, 0x007F, 0x0080, 0x007F], 3),
        ];
        for (logits, want) in rows {
            assert_eq!(argmax(logits), Some(want), "{logits:x?}");
            let air = air(logits);
            assert!(breaks(&air, &trace::<Val>(logits).unwrap().trace).nothing(), "{logits:x?}");
            for t in (0..air.height()).filter(|&t| t != want) {
                let broken = breaks(&air, &trace_claiming(logits, t));
                if t < logits.len() {
                    assert!(broken.constraints.is_empty() && !broken.lookups.is_empty() && broken.lookups.iter().all(|&(table, _)| table == Table::Range), "{logits:x?}: {t}: {broken:?}");
                } else {
                    assert!(!broken.nothing(), "{logits:x?}: {t}");
                }
            }
        }
    }

    // ------------------------------------------------------------ every constraint

    /// The rows of a trace, as columns.
    fn rows_mut(trace: &mut RowMajorMatrix<Val>) -> Vec<&mut ArgmaxCols<Val>> {
        trace.values.chunks_mut(NUM_COLS).map(view_mut).collect()
    }

    /// Recomputes every logit row's gap from its columns, as the constraints derive it.
    fn regap(trace: &mut RowMajorMatrix<Val>, vocab: usize) {
        for (i, c) in rows_mut(trace).into_iter().enumerate() {
            let before = Val::ONE - c.after - c.at;
            c.gap = limbs(if i < vocab { c.top - c.key - before } else { Val::ZERO });
        }
    }

    /// The trace claiming t, changed by `edit`; with `fit`, top is row t's key on every row
    /// and the gaps follow.
    fn forged(logits: &[u16], t: usize, fit: bool, edit: impl Fn(&mut [&mut ArgmaxCols<Val>])) -> Broken {
        let mut trace = trace_claiming::<Val>(logits, t);
        let mut rows = rows_mut(&mut trace);
        edit(&mut rows);
        if fit {
            let top = rows[t].key;
            rows.iter_mut().for_each(|c| c.top = top);
            drop(rows);
            regap(&mut trace, logits.len());
        }
        breaks(&air(logits), &trace)
    }

    const ONE_F: u16 = 0x3F80;
    const TWO_F: u16 = 0x4000;
    const THREE_F: u16 = 0x4040;

    /// Each witness breaks one constraint and nothing else (or one lookup): without the
    /// constraint, a prover could claim another token. Returns the constraints hit.
    #[test]
    fn every_constraint_is_needed() {
        let nan_key = f(NAN_KEY);
        let found: Vec<(&str, Broken)> = vec![
            // 1.0 passed off as a NaN: above 2.0
            ("finite", forged(&[ONE_F, TWO_F], 0, true, |r| {
                (r[0].class.fin, r[0].nan, r[0].key) = (Val::ZERO, Val::ONE, nan_key);
            })),
            // -NaN passed off as finite: -0x7FC0 · 2^... below 1.0
            ("not finite", forged(&[0xFFC0, ONE_F], 1, true, |r| {
                (r[0].class.fin, r[0].nan, r[0].key) = (Val::ONE, Val::ZERO, f(ZERO_KEY - 0x7FC0));
            })),
            // -NaN with its significand claimed 0: a finite key
            ("sig is not 0", forged(&[0xFFC0, ONE_F], 1, true, |r| {
                (r[0].class.snz, r[0].nan, r[0].key) = (Val::ZERO, Val::ZERO, f(ZERO_KEY - 0x7FC0));
            })),
            // -inf with a significand claimed: a NaN, above 1.0
            ("sig is 0", forged(&[ONE_F, 0xFF80], 1, true, |r| {
                (r[1].class.snz, r[1].nan, r[1].key) = (Val::ONE, Val::ONE, nan_key);
            })),
            ("nan", forged(&[TWO_F, ONE_F], 1, true, |r| (r[1].nan, r[1].key) = (Val::ONE, nan_key))),
            ("key", forged(&[TWO_F, ONE_F], 1, true, |r| r[1].key = f(order_key(TWO_F) + 1))),
            // a token past the vocabulary, a NaN in the padding
            ("t is a logit's", {
                let logits = [ONE_F];
                let mut trace = trace_claiming::<Val>(&logits, 5);
                decode::fill_parts(&mut rows_mut(&mut trace)[5].logit, 0x7FC0);
                let mut rows = rows_mut(&mut trace);
                decode::fill_class(&mut rows[5].class, 255, 0x40);
                (rows[5].nan, rows[5].key) = (Val::ONE, nan_key);
                rows.iter_mut().for_each(|c| c.top = nan_key);
                drop(rows);
                regap(&mut trace, 1);
                breaks(&air(&logits), &trace)
            }),
            // no t: after = 1 from the first row, any id
            ("after starts at 0", forged(&[ONE_F, TWO_F], 0, false, |r| {
                r.iter_mut().for_each(|c| (c.at, c.after, c.top, c.lo) = (Val::ZERO, Val::ONE, f(order_key(TWO_F)), f(7)));
                let gap = r[0].top - r[0].key;
                r[0].gap = limbs(gap);
                r[1].gap = limbs(Val::ZERO);
            })),
            // no t: after jumps to 1 on row 1, any id
            ("after follows at", forged(&[ONE_F, TWO_F], 0, false, |r| {
                r.iter_mut().enumerate().for_each(|(i, c)| (c.at, c.after, c.top, c.lo) = (Val::ZERO, Val::from_bool(i > 0), f(order_key(TWO_F)), f(7)));
                let gap = r[0].top - r[0].key - Val::ONE;
                (r[0].gap, r[1].gap) = (limbs(gap), limbs(Val::ZERO));
            })),
            // no t: every row before it, top above the maximum, any id
            ("one t", forged(&[ONE_F, TWO_F], 0, false, |r| {
                let top = f(order_key(TWO_F) + 1);
                r.iter_mut().for_each(|c| (c.at, c.after, c.top, c.lo) = (Val::ZERO, Val::ZERO, top, f(7)));
                let (g0, g1) = (top - r[0].key - Val::ONE, top - r[1].key - Val::ONE);
                (r[0].gap, r[1].gap) = (limbs(g0), limbs(g1));
            })),
            // a later index, with top above 3.0 before it
            ("top is constant", forged(&[ONE_F, THREE_F, TWO_F], 2, false, |r| {
                let high = f(order_key(THREE_F) + 1);
                (r[0].top, r[1].top) = (high, high);
                let (g0, g1) = (high - r[0].key - Val::ONE, high - r[1].key - Val::ONE);
                (r[0].gap, r[1].gap) = (limbs(g0), limbs(g1));
            })),
            // the first row sends id 0, row t = 1 has its own
            ("lo is constant", forged(&[ONE_F, TWO_F], 1, false, |r| r[0].lo = Val::ZERO)),
            ("hi is constant", forged(&[ONE_F, TWO_F], 1, false, |r| r[0].hi = Val::ONE)),
            // t = 0 with top above both keys
            ("top is t's key", forged(&[ONE_F, TWO_F], 0, false, |r| {
                let top = f(order_key(TWO_F) + 1);
                r.iter_mut().for_each(|c| c.top = top);
                let (g0, g1) = (top - r[0].key, top - r[1].key);
                (r[0].gap, r[1].gap) = (limbs(g0), limbs(g1));
            })),
            ("the id is t", forged(&[ONE_F, TWO_F], 1, false, |r| r.iter_mut().for_each(|c| c.lo = Val::ZERO))),
            ("the gap", forged(&[ONE_F, TWO_F], 1, false, |r| r[0].gap = limbs(r[0].gap[0] + Val::ONE))),
        ];
        let mut hit = BTreeSet::new();
        let mut wrong = vec![];
        for (name, broken) in &found {
            if broken.lookups.is_empty() && broken.constraints.len() == 1 {
                hit.insert(broken.constraints[0].1);
            } else {
                wrong.push(format!("{name}: {broken:?}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));

        // the lookups: a sign claimed for 1.0, below 2.0, makes it above; 2.0 claimed first
        let sign = forged(&[TWO_F, ONE_F], 1, true, |r| {
            r[1].logit.sign = Val::ONE;
            r[1].key = f(ZERO_KEY) - (f(u64::from(ONE_F)) - f(SIGN));
        });
        assert_eq!(sign, Broken { constraints: vec![], lookups: vec![(Table::Bf16, 1)] });
        let gap = breaks(&air(&[TWO_F, ONE_F]), &trace_claiming(&[TWO_F, ONE_F], 1));
        assert_eq!(gap, Broken { constraints: vec![], lookups: vec![(Table::Range, 0)] });

        // by their place in `eval`: 0..6 the class (`decode::eval_class`), 6 nan, 7 the key, 8 at
        // is a bit, 9 at on a logit's row, 10 after starts at 0, 11 after' = after + at, 12 one
        // t, 13..16 top, lo, hi constant, 16 top = key(v_t), 17 the id is t, 18 the gap.
        // These follow from the rest:
        //   0, 3 (fin and snz are bits): from the two others of `is_nonzero`.
        //   8 (at is a bit): at · (index - id) = 0 leaves at != 0 on one row at most, and the
        //     sum of at, after on the last row plus at there, is 1.
        assert_eq!(hit, BTreeSet::from([1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]));
    }
}
