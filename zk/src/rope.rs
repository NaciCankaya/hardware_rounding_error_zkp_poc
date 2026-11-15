//! RoPE of one output value: `rope` of `poc/slices.py`, rotate-half on a head row x of D
//! values at the token's position, with its cos and sin from the tables the prover publishes
//! (`public/rope.npz`, as the GPU computed them), which the verifier accepts if they are its
//! own (`poc/rope.py`'s `check` in `poc/protocol.py`: float64 cos/sin rounded to BF16, either
//! neighbour where the value lies within 4 FP32 ulps of a rounding midpoint):
//!
//! ```text
//! rot = x[j + D/2] ^ 0x8000   if j < D/2        (-x2, x1)
//!       x[j - D/2]            otherwise
//! y   = bf16_add(bf16_mul(x[j], cos[j]), bf16_mul(rot, sin[j]))
//! ```
//!
//! One row per element (`RopeAir`): `bf16_mul` twice, each `fp32::eval_mul` on the widened
//! operands (exact unless the product underflows or overflows) and the epilogue, then
//! `bf16_add` (`bf16_add.rs`). cos[j] and sin[j] are preprocessed columns, which the
//! verifier builds from the statement's tables (`poc::Token`, the accepted tables at the
//! token's position): a proof holds for those tables only.
//!
//! Element c sends y as value c of stream 0 of `hidden::BUS`, and the two values of its head
//! row it reads, x[j] and x[j ± D/2], as values j and j ± D/2 of the head row's stream
//! (`stream`): elements j and j ± D/2 of one head read the same two values. x[j] and the
//! other value are BF16 patterns, as the openings receive them; x[j] · 2^16 and rot · 2^16
//! are the products' first operands, whose low halves are then 0. The sign flip is an
//! expression: x[j + D/2] = rot ^ 0x8000 = rot + 2^15 - 2^16 · sign(rot), rot's sign bit
//! being that of its entry of the `Bf16` table (`decode::eval_parts`).
//!
//! Scope: every pattern of x and of the tables but two NaN operands of a product or of the
//! add, whose result numpy takes from the first operand in some code paths and from the
//! second in others. cos and sin are never NaN; a NaN or infinite x[j] and rot make NaN
//! products (inf · 0 included), which the add can meet as two.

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

/// The stream of a head row of `q_norm` (which = 0) or `k_norm` (which = 1) of a model with
/// `heads` query heads: 1 + h for q's head h, 1 + heads + g for k's head g.
pub fn stream(heads: usize, which: usize, head: usize) -> usize {
    1 + which * heads + head
}

/// For value j of a head row of D values: j ± D/2, the value rot is made from, and whether
/// its sign is flipped (j < D/2).
pub fn partner(d: usize, j: usize) -> (usize, bool) {
    let half = d / 2;
    if j < half { (j + half, true) } else { (j - half, false) }
}

/// Preprocessed columns: an element's role and the tables at j.
#[repr(C)]
pub struct RopeScheduleCols<T> {
    /// 1 iff the row is an element.
    pub active: T,
    /// c.
    pub index: T,
    /// The stream of the element's head row.
    pub stream: T,
    /// j: the head row's value x[j].
    pub at: T,
    /// j ± D/2: the head row's value that rot is made from.
    pub partner: T,
    /// 1 iff j < D/2: rot is x[j + D/2] with its sign flipped.
    pub flip: T,
    /// cos[j] of the statement's table.
    pub cos: T,
    /// sin[j] of the statement's table.
    pub sin: T,
}

const NUM_SCHEDULE_COLS: usize = size_of::<RopeScheduleCols<u8>>();

#[repr(C)]
pub struct RopeCols<T> {
    /// x[j]. **Reference value** (`x_bits[j]` in `rope`).
    pub x: T,
    /// rot. **Reference value** (`rot` in `rope`).
    pub rot: T,
    /// fp32_mul(x[j] << 16, cos[j] << 16): exact, unless it underflows or overflows.
    pub mul_cos: MulCols<T>,
    /// bf16_mul(x[j], cos[j]).
    pub cast_cos: EpilogueCols<T>,
    /// fp32_mul(rot << 16, sin[j] << 16).
    pub mul_sin: MulCols<T>,
    /// bf16_mul(rot, sin[j]).
    pub cast_sin: EpilogueCols<T>,
    /// y = bf16_add of the two products. **Reference value** (`rope`'s return value, its
    /// column `out`).
    pub add: Bf16AddCols<T>,
}

pub const NUM_COLS: usize = size_of::<RopeCols<u8>>();

/// An element: value j of a head row, the row's stream, and cos[j] and sin[j].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeElement {
    pub stream: usize,
    pub j: usize,
    pub cos: u16,
    pub sin: u16,
}

/// RoPE on elements of head rows of D values, one per row. Padding rows compute on zeros
/// and send nothing.
#[derive(Clone, Debug)]
pub struct RopeAir {
    pub d: usize,
    pub elements: Vec<RopeElement>,
}

impl RopeAir {
    pub fn height(&self) -> usize {
        self.elements.len().max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for the values (x[j], x[j ± D/2]) of every element, and the outputs.
    pub fn trace<F: Field>(&self, inputs: &[(u16, u16)]) -> Result<(RowMajorMatrix<F>, Vec<u16>), OutOfScope> {
        assert_eq!(inputs.len(), self.elements.len());
        let mut values = F::zero_vec(self.height() * NUM_COLS);
        let mut out = Vec::with_capacity(inputs.len());
        for (c, row) in values.chunks_mut(NUM_COLS).enumerate() {
            let r: &mut RopeCols<F> = view_mut(row);
            let (x, other) = inputs.get(c).copied().unwrap_or((0, 0));
            let (cos, sin, flip) = self.elements.get(c).map_or((0, 0, false), |e| (e.cos, e.sin, partner(self.d, e.j).1));
            let rot = if flip { other ^ 0x8000 } else { other };
            (r.x, r.rot) = (F::from_u16(x), F::from_u16(rot));
            let at = |e: OutOfScope| OutOfScope(format!("element {c}: x[j] = {x:#06x}, rot = {rot:#06x}: {}", e.0));
            let xc = epilogue::fill(&mut r.cast_cos, fp32::fill_mul(&mut r.mul_cos, u32::from(x) << 16, u32::from(cos) << 16).map_err(at)?);
            let rs = epilogue::fill(&mut r.cast_sin, fp32::fill_mul(&mut r.mul_sin, u32::from(rot) << 16, u32::from(sin) << 16).map_err(at)?);
            let y = bf16_add::fill(&mut r.add, xc, rs).map_err(at)?;
            if c < inputs.len() {
                out.push(y);
            }
        }
        Ok((RowMajorMatrix::new(values, NUM_COLS), out))
    }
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
        for (c, (row, e)) in values.chunks_mut(NUM_SCHEDULE_COLS).zip(&self.elements).enumerate() {
            let s: &mut RopeScheduleCols<F> = view_mut(row);
            let (other, flip) = partner(self.d, e.j);
            (s.active, s.index, s.stream) = (F::ONE, F::from_usize(c), F::from_usize(e.stream));
            (s.at, s.partner, s.flip) = (F::from_usize(e.j), F::from_usize(other), F::from_bool(flip));
            (s.cos, s.sin) = (F::from_u16(e.cos), F::from_u16(e.sin));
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
        let r: &RopeCols<AB::Var> = view(main.current_slice());
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &RopeScheduleCols<AB::Var> = view(&schedule);
        let widen = |bf16: AB::Var| AB::Expr::from(bf16) * AB::Expr::from_u32(1 << 16);

        // bf16_mul(x[j], cos[j])
        let (a, b, product) = fp32::eval_mul::<AB>(builder, &r.mul_cos);
        builder.assert_eq(a, widen(r.x));
        builder.assert_eq(b, widen(s.cos));
        let x_cos = epilogue::eval::<AB>(builder, &r.cast_cos, product);

        // bf16_mul(rot, sin[j])
        let (a, b, product) = fp32::eval_mul::<AB>(builder, &r.mul_sin);
        builder.assert_eq(a, widen(r.rot));
        builder.assert_eq(b, widen(s.sin));
        let rot_sin = epilogue::eval::<AB>(builder, &r.cast_sin, product);

        // y = bf16_add(x[j] · cos[j], rot · sin[j])
        let (a, b, y) = bf16_add::eval::<AB>(builder, &r.add);
        builder.assert_eq(a, x_cos);
        builder.assert_eq(b, rot_sin);

        // rot = x[j - D/2], or x[j + D/2] ^ 0x8000 for j < D/2
        let flipped = AB::Expr::from_u32(1 << 15) - AB::Expr::from(r.mul_sin.a.hi.sign) * AB::Expr::from_u32(1 << 16);
        let other = AB::Expr::from(r.rot) + AB::Expr::from(s.flip) * flipped;
        for (stream, index, value) in [(AB::Expr::ZERO, s.index, y), (s.stream.into(), s.at, r.x.into()), (s.stream.into(), s.partner, other)] {
            BUS.send(builder, [stream, index.into(), value], Count::bounded(s.active.into(), 1));
        }
    }
}
