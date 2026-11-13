//! RoPE on one value of a head row: `rope` of the sampled-replay PoC (`poc/slices.py`),
//!
//! ```text
//! out = bf16_add(bf16_mul(x, cos), bf16_mul(rot, sin))
//! ```
//!
//! for value j of a head row of D values: x = row[j], and rot = -row[j + D/2] in the first
//! half, row[j - D/2] in the second (rotate-half). cos and sin are the public RoPE tables of
//! the token's position, BF16 patterns.
//!
//! The sign of the rotated value goes into the public sine: bf16_mul(-y, s) = bf16_mul(y, -s)
//! for every pair of patterns, as the product's sign is the XOR of the operands' and its
//! magnitude does not depend on them (`fp32::eval_mul`: also for zeros and infinities; with a
//! NaN operand the two differ in the NaN's sign, and a NaN in a head row is out of scope). So
//! a row takes y = row[j ± D/2] as committed, and the sine with its sign flipped in the first
//! half (`sine`).
//!
//! One element per row: two products (`fp32::eval_mul`, `epilogue::eval`: `bf16_mul`) and the
//! sum of their BF16 results (`bf16_add::eval`). The row sends x and y under their positions in
//! the tensor of head rows (stream 0; several elements may read one value, which the openings
//! then receive as often), and the result as value c of stream 1. Padding rows compute on
//! zeros and send nothing.

use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::bf16_add::{self, Bf16AddCols};
use crate::cols::{view, view_mut};
use crate::decode::OutOfScope;
use crate::epilogue::{self, EpilogueCols};
use crate::fp32::{self, MulCols};
use crate::hidden::{BUS, MIN_HEIGHT};

/// The quiet bit of a BF16 NaN is set by every operation; a NaN input is out of scope here.
fn is_nan(x: u16) -> bool {
    x & 0x7F80 == 0x7F80 && x & 0x7F != 0
}

/// The public constants and the positions of one element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeRow {
    /// cos[j] and the sine the row multiplies y with: -sin[j] in the first half, sin[j] in the
    /// second (`sine`).
    pub cos: u16,
    pub sin: u16,
    /// The positions of x and y in the tensor of head rows: their indices in stream 0.
    pub x: usize,
    pub y: usize,
}

/// The sine a row multiplies the other half's value with: value j of a head row of `d` values.
pub fn sine(sin: u16, j: usize, d: usize) -> u16 {
    if j < d / 2 { sin ^ 0x8000 } else { sin }
}

/// The position in the head row of the value that value j is rotated with.
pub fn partner(j: usize, d: usize) -> usize {
    if j < d / 2 { j + d / 2 } else { j - d / 2 }
}

#[derive(Clone, Debug)]
pub struct RopeAir {
    pub rows: Vec<RopeRow>,
}

#[repr(C)]
struct ScheduleCols<T> {
    /// 1 iff the row is an element.
    active: T,
    /// c: the index of the result in stream 1.
    index: T,
    x: T,
    y: T,
    cos: T,
    sin: T,
}

const NUM_SCHEDULE_COLS: usize = size_of::<ScheduleCols<u8>>();

#[repr(C)]
struct RopeCols<T> {
    /// x and y, BF16 patterns. **Reference values** (`x_bits[j]` of `rope` and the rotated value
    /// before its sign).
    x: T,
    y: T,
    /// fp32_mul(x << 16, cos << 16) and its BF16 rounding: `bf16_mul(x, cos)`.
    mul_cos: MulCols<T>,
    cast_cos: EpilogueCols<T>,
    /// fp32_mul(y << 16, sin << 16) and its BF16 rounding.
    mul_sin: MulCols<T>,
    cast_sin: EpilogueCols<T>,
    /// The sum of the two products.
    add: Bf16AddCols<T>,
}

const NUM_COLS: usize = size_of::<RopeCols<u8>>();

impl RopeAir {
    pub fn height(&self) -> usize {
        self.rows.len().max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for the inputs (x, y) of every element, and the outputs. A NaN input is out of
    /// scope.
    pub fn trace<F: Field>(&self, inputs: &[(u16, u16)]) -> Result<(RowMajorMatrix<F>, Vec<u16>), OutOfScope> {
        if let Some((c, (x, y))) = inputs.iter().enumerate().find(|(_, v)| is_nan(v.0) || is_nan(v.1)) {
            return Err(OutOfScope(format!("element {c}: a NaN in the head row ({x:#06x}, {y:#06x})")));
        }
        self.trace_any(inputs)
    }

    /// `trace` without its scope check: what a prover that ignores it could fill. The AIR
    /// rejects it for a NaN input.
    pub fn trace_any<F: Field>(&self, inputs: &[(u16, u16)]) -> Result<(RowMajorMatrix<F>, Vec<u16>), OutOfScope> {
        assert_eq!(inputs.len(), self.rows.len());
        let mut values = F::zero_vec(self.height() * NUM_COLS);
        let mut out = Vec::with_capacity(inputs.len());
        for (c, row) in values.chunks_mut(NUM_COLS).enumerate() {
            let (x, y) = inputs.get(c).copied().unwrap_or((0, 0));
            let (cos, sin) = self.rows.get(c).map_or((0, 0), |r| (r.cos, r.sin));
            let at = |what: &str, e: OutOfScope| OutOfScope(format!("element {c}: {what}: {}", e.0));
            let r: &mut RopeCols<F> = view_mut(row);
            (r.x, r.y) = (F::from_u16(x), F::from_u16(y));
            let p = fp32::fill_mul(&mut r.mul_cos, u32::from(x) << 16, u32::from(cos) << 16).map_err(|e| at("x · cos", e))?;
            let p = epilogue::fill(&mut r.cast_cos, p);
            let q = fp32::fill_mul(&mut r.mul_sin, u32::from(y) << 16, u32::from(sin) << 16).map_err(|e| at("y · sin", e))?;
            let q = epilogue::fill(&mut r.cast_sin, q);
            let sum = bf16_add::fill(&mut r.add, p, q).map_err(|e| at("the sum", e))?;
            if c < inputs.len() {
                out.push(sum);
            }
        }
        Ok((RowMajorMatrix::new(values, NUM_COLS), out))
    }
}

/// For tests of the constraints: element c's row with other values in the columns it sends as x
/// and y, its products unchanged.
pub fn set_sent<F: Field>(trace: &mut RowMajorMatrix<F>, c: usize, x: u16, y: u16) {
    let r: &mut RopeCols<F> = view_mut(&mut trace.values[NUM_COLS * c..NUM_COLS * (c + 1)]);
    (r.x, r.y) = (F::from_u16(x), F::from_u16(y));
}

/// For tests of the constraints: element c's row with the sum of p and q in place of its
/// products' sum.
pub fn set_sum<F: Field>(trace: &mut RowMajorMatrix<F>, c: usize, p: u16, q: u16) {
    let r: &mut RopeCols<F> = view_mut(&mut trace.values[NUM_COLS * c..NUM_COLS * (c + 1)]);
    bf16_add::fill(&mut r.add, p, q).unwrap();
}

impl<F: Field> BaseAir<F> for RopeAir {
    fn width(&self) -> usize {
        NUM_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_SCHEDULE_COLS);
        for (c, (row, r)) in values.chunks_mut(NUM_SCHEDULE_COLS).zip(&self.rows).enumerate() {
            let s: &mut ScheduleCols<F> = view_mut(row);
            (s.active, s.index) = (F::ONE, F::from_usize(c));
            (s.x, s.y) = (F::from_usize(r.x), F::from_usize(r.y));
            (s.cos, s.sin) = (F::from_u16(r.cos), F::from_u16(r.sin));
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

impl<AB: InteractionBuilder> Air<AB> for RopeAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row: Vec<AB::Var> = main.current_slice().to_vec();
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let (r, s): (&RopeCols<AB::Var>, &ScheduleCols<AB::Var>) = (view(&row), view(&schedule));
        let widen = |bf16: AB::Var| AB::Expr::from(bf16) * AB::Expr::from_u32(1 << 16);

        // bf16_mul(x, cos) and bf16_mul(y, sin): the operands' patterns are x and y widened, which
        // makes them BF16 patterns (the high half of an operand is a table entry, its low half 0)
        let (a, b, product) = fp32::eval_mul::<AB>(builder, &r.mul_cos);
        builder.assert_eq(a, widen(r.x));
        builder.assert_eq(b, widen(s.cos));
        // x and y are not NaN: with one, moving the sign into the sine would change the result's
        builder.assert_zero(r.mul_cos.nan_a);
        builder.assert_zero(r.mul_sin.nan_a);
        let p = epilogue::eval::<AB>(builder, &r.cast_cos, product);
        let (a, b, product) = fp32::eval_mul::<AB>(builder, &r.mul_sin);
        builder.assert_eq(a, widen(r.y));
        builder.assert_eq(b, widen(s.sin));
        let q = epilogue::eval::<AB>(builder, &r.cast_sin, product);

        // out = bf16_add(p, q)
        let (a, b, sum) = bf16_add::eval::<AB>(builder, &r.add);
        builder.assert_eq(a, p);
        builder.assert_eq(b, q);

        let active = || Count::bounded(s.active.into(), 1);
        BUS.send(builder, [AB::Expr::ZERO, s.x.into(), r.x.into()], active());
        BUS.send(builder, [AB::Expr::ZERO, s.y.into(), r.y.into()], active());
        BUS.send(builder, [AB::Expr::ONE, s.index.into(), sum], active());
    }
}

#[cfg(test)]
mod tests {
    //! A witness per constraint that holds every other one (`faults.rs`).

    use std::collections::BTreeSet;

    use super::*;
    use crate::faults::breaks;
    use crate::stark::Val;

    /// 1.5 and -0.5 rotated with the cosine 0.75 and the sine 0.5.
    const X: u16 = 0x3FC0;
    const Y: u16 = 0xBF00;
    const COS: u16 = 0x3F40;
    const SIN: u16 = 0x3F00;
    const NAN: u16 = 0x7FC1;

    fn air() -> RopeAir {
        RopeAir { rows: vec![RopeRow { cos: COS, sin: SIN, x: 3, y: 67 }] }
    }

    fn honest() -> RowMajorMatrix<Val> {
        let t = air().trace(&[(X, Y)]).unwrap().0;
        assert!(breaks(&air(), &t).nothing());
        t
    }

    /// What a prover gives the gadgets of the row; `None`: the honest operand.
    #[derive(Clone, Copy, Default)]
    struct Claim {
        /// The values sent as x and y.
        sent: Option<(u16, u16)>,
        /// The operands of the two products.
        x: Option<u16>,
        cos: Option<u16>,
        y: Option<u16>,
        sin: Option<u16>,
        /// The operands of the sum.
        p: Option<u16>,
        q: Option<u16>,
    }

    fn fill(t: &mut RowMajorMatrix<Val>, claim: Claim) {
        let r: &mut RopeCols<Val> = view_mut(&mut t.values[..NUM_COLS]);
        let (x, y) = claim.sent.unwrap_or((X, Y));
        (r.x, r.y) = (Val::from_u16(x), Val::from_u16(y));
        let wide = |v: u16| u32::from(v) << 16;
        let p = fp32::fill_mul(&mut r.mul_cos, wide(claim.x.unwrap_or(x)), wide(claim.cos.unwrap_or(COS))).unwrap();
        let p = epilogue::fill(&mut r.cast_cos, p);
        let q = fp32::fill_mul(&mut r.mul_sin, wide(claim.y.unwrap_or(y)), wide(claim.sin.unwrap_or(SIN))).unwrap();
        let q = epilogue::fill(&mut r.cast_sin, q);
        bf16_add::fill(&mut r.add, claim.p.unwrap_or(p), claim.q.unwrap_or(q)).unwrap();
    }

    #[test]
    fn every_constraint_is_needed() {
        let air = air();
        let mut hit = BTreeSet::new();
        let mut t = honest();
        fill(&mut t, Claim::default());
        assert_eq!(t, honest());
        let claims = [
            // a product of another value than the one sent, or with another constant
            Claim { x: Some(0x4000), ..Claim::default() },
            Claim { cos: Some(0x3F00), ..Claim::default() },
            Claim { y: Some(0x4000), ..Claim::default() },
            Claim { sin: Some(0x3F40), ..Claim::default() },
            // a NaN in the head row, as x and as y
            Claim { sent: Some((NAN, Y)), ..Claim::default() },
            Claim { sent: Some((X, NAN)), ..Claim::default() },
            // the sum of other values than the two products
            Claim { p: Some(0x3F80), ..Claim::default() },
            Claim { q: Some(0x3F80), ..Claim::default() },
        ];
        for claim in claims {
            let mut t = honest();
            fill(&mut t, claim);
            assert_ne!(t, honest());
            hit.insert(breaks(&air, &t).one_constraint(0));
        }
        // 8 constraints, each broken alone by a witness above
        assert_eq!(hit.len(), 8, "{hit:?}");
    }
}
