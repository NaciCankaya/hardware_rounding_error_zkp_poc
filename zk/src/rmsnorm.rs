//! RMSNorm of one row: `rmsnorm` of `poc/slices.py`.
//!
//! It computes sumsq = the sum of the squares x_j^2 in the order of PyTorch's reduce_kernel
//! (`tree_sum`, `poc/emu.py`); var = sumsq · fp32(1/H); v = var + eps; r = MUFU.RSQ(v); and
//! y_j = BF16(BF16(x_j · r) · w_j). Every add and multiply is FP32, round to nearest even.
//!
//! Scope: every x_j and w_j that is not NaN; NaN is rejected in both (a NaN x_j would reach
//! the sum, whose adds `fp32::eval_add` does not take with NaN, and MUFU.RSQ, whose emulator
//! adds its correction to a NaN's bits; with x_j = ±inf, nb_j is NaN, and a NaN w_j would
//! give the last multiply two NaN operands, whose result numpy takes from either one by its
//! code path). Every stage then stays within its gadget, as numpy and the emulator compute it:
//!   * x_j^2 (`fp32::eval_mul`): +0 (also an underflow), subnormal (rounded at 2^-149),
//!     normal, or +inf (an overflow, or x_j = ±inf); never negative or NaN, so the adds
//!     (`fp32::eval_add`, non-negative operands but NaN) take the squares and their sums, which
//!     are of the same classes; +inf (2^128 there) absorbs every later add.
//!   * var = sumsq · fp32(1/H): non-negative, not NaN, and +inf iff sumsq is.
//!   * v = var + eps: eps is a positive normal number, so v is one too, or +inf iff var is;
//!     never 0, subnormal or NaN. `mufu::eval` takes both; MUFU.RSQ(+inf) = +0.
//!   * r: a positive normal number, or +0. An infinite x_j makes its square, its chain,
//!     sumsq, var and v +inf, so r = +0: x_j · r is never ±inf · r with r > 0, but the
//!     default NaN 0xFFC00000 (inf · 0); with r = +0 every other x_j · r is ±0. Else
//!     x_j · r is any product of `fp32::eval_mul` (subnormal, underflow to ±0, ...).
//!   * nb_j = BF16(x_j · r): x_j · r is at most the pattern 0xFFC00000 (its only NaN is the
//!     default one), so the epilogue's `& 0xFFFF` is a no-op; nb_j is NaN only as 0xFFC0.
//!   * nb_j · w_j: never two NaN operands (w_j is not NaN); a NaN nb_j propagates as
//!     0xFFC00000, ±0 · ±inf is the default NaN, and the rest is `fp32::eval_mul`'s, again
//!     at most 0xFFC00000 for the last epilogue.
//!
//! The AIR (`HiddenRmsNormAir`) proves one row of H BF16 values, H a positive multiple
//! of 128, with x, w and y private: a chain row sends x_j, w_j and y_j on the commitment
//! bus `hidden::BUS` as value j of the streams `STREAM_X`, `STREAM_W` and `STREAM_Y`, which
//! the openings (`blake3_open.rs`) receive.
//!
//! Rows, each with the same columns; preprocessed columns, which the verifier commits to
//! itself, give every row its role:
//!   * chain rows, H of them. reduce_kernel's thread t keeps 4 accumulators; accumulator
//!     i, the chain c = 4t + i, adds x_j^2 for j = 128k + c, k = 0 .. H/128 - 1, one row
//!     per element in this order. Each row squares x_j (`fp32::eval_mul`) and adds the
//!     square to the chain (`fp32::eval_add`): to +0 on the chain's first row, else to the
//!     previous row's result. The row also computes y_j from x_j, r and w_j.
//!   * combine rows, 127 of them: thread t's ((a0 + a1) + a2) + a3, then the 31 adds of
//!     the warp shuffles at offsets 16, 8, 4, 2, 1. Their operands come over a permutation
//!     bus of wires (wire, value): the last row of each chain and every combine row send
//!     their result under their wire, and each operand is received under the wire that
//!     produced it. Every wire is sent once and received once, so each received value is
//!     the sent one.
//!   * the tail row: receives sumsq (the last wire), multiplies it by fp32(1/H), with the
//!     columns that compute x_j · r on the chain rows, adds eps (v), and computes
//!     r = MUFU.RSQ(v) (`mufu::eval`, which looks up the ROM).
//!   * padding rows, up to a power of two (at least `hidden::MIN_HEIGHT`): their results go
//!     nowhere.
//!
//! r is a column with the same value on every row (a transition constraint), bound to the
//! tail row's MUFU.RSQ. The ROM is a table in preprocessed columns of the first 128 rows,
//! with a count column (`mufu::eval_rom`). Every row has a MUFU.RSQ instance; outside the
//! tail row it is unread and does not look up the ROM.
//!
//! x_j and w_j are entries of the `Bf16` table (every pattern) and not NaN: the square's
//! first operand and the weight's second are not (their `nan_a` and `nan_b`, which
//! `fp32::eval_mul` pins to the class of the pattern, are 0). x_j widened is
//! x_j · 2^16 < 2^32 and equals the operand's pattern, so its low half is 0.
//!
//! The degree stays 3: the preprocessed flags select between operands by gated equalities,
//! never by gating a gadget's own constraints.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder, PermutationCheckBus};
use p3_matrix::dense::RowMajorMatrix;

use crate::cols::{view, view_mut};
use crate::decode::{self, Bf16Cols, OutOfScope, operand_pattern};
use crate::epilogue::{self, EpilogueCols};
use crate::fp32::{self, AddCols, MulCols};
use crate::gadgets::not;
use crate::hidden::{self, MIN_HEIGHT};
use crate::mufu::{self, RsqCols};

pub const BUS: PermutationCheckBus<'static> = PermutationCheckBus::new("rmsnorm wires");

/// reduce_kernel's vector width (the emulator's `INPUT_VEC_SIZE`), the threads of the warp,
/// the values one sweep of the warp loads, and the shuffle offsets (`warp_reduce`).
pub const VEC: usize = 4;
pub const LANES: usize = 32;
pub const ROW_CHUNK: usize = LANES * VEC;
pub const WARP_OFFSETS: [usize; 5] = [16, 8, 4, 2, 1];
/// The chains: VEC accumulators per thread.
pub const NUM_CHAINS: usize = ROW_CHUNK;
/// The adds that combine the chains: 3 per thread and 31 for the warp.
pub const NUM_COMBINES: usize = LANES * (VEC - 1) + LANES - 1;
/// Rows besides the chain rows: the combine rows and the tail row.
pub const EXTRA_ROWS: usize = NUM_COMBINES + 1;
/// eps: fp32(1e-6) (`Dims.eps` of `poc/slices.py`).
pub const EPS: u32 = 0x3586_37BD;
/// The MUFU.RSQ instance of the rows other than the tail row: rsq(1.0), unread.
const IDLE_RSQ: u32 = 0x3F80_0000;

/// fp32(1/H), the factor of the mean (`F32(1.0 / x.size)` in `rmsnorm`).
pub fn mean_factor(h: usize) -> u32 {
    (1.0f32 / h as f32).to_bits()
}

/// Preprocessed columns that give a row its role.
#[repr(C)]
pub struct RmsNormScheduleCols<T> {
    /// 1 on the first row of a chain: the add starts from +0.
    pub start: T,
    /// 1 if the next row continues this row's chain.
    pub link: T,
    /// 1 on chain rows: the add's second operand is x_j^2.
    pub chain: T,
    /// 1 on combine rows: both operands come from the bus.
    pub combine: T,
    /// 1 if the add's result is sent on the bus (the last row of a chain, combine rows).
    pub send: T,
    /// 1 on the tail row.
    pub tail: T,
    /// The wire of the add's result.
    pub wire_out: T,
    /// The wire of the add's first operand on a combine row, of sumsq on the tail row.
    pub wire_lhs: T,
    /// The wire of the add's second operand on a combine row.
    pub wire_rhs: T,
    /// 1 on the first 128 rows, which hold the MUFU.RSQ ROM.
    pub rom: T,
    /// The ROM entry of row s < 128: (s, C0, |C1|, C2) (`mufu::rom_entry`), else 0.
    pub rom_entry: [T; 4],
}

pub const NUM_SCHEDULE_COLS: usize = size_of::<RmsNormScheduleCols<u8>>();

/// The columns of a row.
#[repr(C)]
pub struct RmsNormCols<T> {
    /// acc = fp32_add(acc, square) on a chain row, a combine row's add, or v = var + eps.
    pub add: AddCols<T>,
    /// r = MUFU.RSQ(v), on every row. **Reference value** (`r` in `rmsnorm`).
    pub r: T,
    /// x_j, an entry of `Bf16`, not NaN.
    pub x: Bf16Cols<T>,
    /// w_j, an entry of `Bf16`, not NaN.
    pub w: Bf16Cols<T>,
    /// x_j^2 = fp32_mul(x_j << 16, x_j << 16).
    pub square: MulCols<T>,
    /// n_j = fp32_mul(x_j << 16, r), or var = fp32_mul(sumsq, fp32(1/H)) on the tail row.
    pub scale: MulCols<T>,
    /// nb_j = BF16(n_j).
    pub cast: EpilogueCols<T>,
    /// nb_j · w_j, exact in FP32 unless it underflows or overflows.
    pub weight: MulCols<T>,
    /// y_j = BF16(nb_j · w_j).
    pub cast_out: EpilogueCols<T>,
    /// MUFU.RSQ(v) on the tail row; rsq(1.0), unread, elsewhere.
    pub rsq: RsqCols<T>,
    /// How often the tail row looks up this row's ROM entry. **Proof helper**.
    pub rom_count: T,
}

pub const NUM_COLS: usize = size_of::<RmsNormCols<u8>>();

/// The role of a row (`roles`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Role {
    /// The element of a chain row.
    pub element: Option<usize>,
    pub start: bool,
    pub link: bool,
    pub combine: bool,
    pub send: bool,
    pub tail: bool,
    pub wire_out: usize,
    pub wire_lhs: usize,
    pub wire_rhs: usize,
}

/// The roles of the H + 128 rows before the padding: the chains, wires 0 .. 128; the
/// combine rows in the emulator's order, each sending the next wire; the tail row.
pub fn roles(h: usize) -> Vec<Role> {
    let steps = h / ROW_CHUNK;
    let mut roles = Vec::with_capacity(h + EXTRA_ROWS);
    for c in 0..NUM_CHAINS {
        for k in 0..steps {
            let (start, send) = (k == 0, k + 1 == steps);
            roles.push(Role { element: Some(ROW_CHUNK * k + c), start, link: !send, send, wire_out: c, ..Default::default() });
        }
    }
    let mut combine = |wire_lhs: usize, wire_rhs: usize| {
        let wire_out = NUM_CHAINS + roles.len() - h;
        roles.push(Role { combine: true, send: true, wire_out, wire_lhs, wire_rhs, ..Default::default() });
        wire_out
    };
    // ((a0 + a1) + a2) + a3 for each thread, then the warp's shuffles
    let mut p: Vec<usize> = (0..LANES).map(|t| (1..VEC).fold(VEC * t, |acc, i| combine(acc, VEC * t + i))).collect();
    for offset in WARP_OFFSETS {
        p = (0..offset).map(|t| combine(p[t], p[t + offset])).collect();
    }
    roles.push(Role { tail: true, wire_lhs: p[0], ..Default::default() });
    roles
}

fn check_shape(h: usize, w: usize) -> Result<(), OutOfScope> {
    if w != h || h == 0 || !h.is_multiple_of(ROW_CHUNK) {
        return Err(OutOfScope(format!("H = {h} (w: {w}) is not a positive multiple of {ROW_CHUNK}")));
    }
    Ok(())
}

/// The trace height for H: H + 128 rows, padded; at least 256, which holds the ROM.
fn height(h: usize) -> usize {
    (h + EXTRA_ROWS).max(MIN_HEIGHT).next_power_of_two()
}

/// The schedule columns of row t for H (zero after the roles).
fn schedule_row<F: Field>(roles: &[Role], t: usize) -> [F; NUM_SCHEDULE_COLS] {
    let r = roles.get(t).copied().unwrap_or_default();
    let mut values = Vec::with_capacity(NUM_SCHEDULE_COLS);
    let flags = [r.start, r.link, r.element.is_some(), r.combine, r.send, r.tail];
    values.extend(flags.map(F::from_bool));
    values.extend([r.wire_out, r.wire_lhs, r.wire_rhs].map(F::from_usize));
    let rom = t < mufu::SEGMENTS;
    values.push(F::from_bool(rom));
    values.extend((if rom { mufu::rom_entry(t) } else { [0; 4] }).map(F::from_u64));
    values.try_into().unwrap()
}

/// Indices of the columns read at the next row: the add's first operand and r.
pub fn next_row_columns() -> Vec<usize> {
    let idx: Vec<usize> = (0..NUM_COLS).collect();
    let row: &RmsNormCols<usize> = view(&idx);
    let mut cols = row.add.a.pattern_columns();
    cols.push(row.r);
    cols
}

/// The constraints of a row with the role `pre`. Returns x_j, w_j and y_j, which the
/// caller sends on chain rows (elsewhere they are unread).
fn eval_row<AB: InteractionBuilder>(builder: &mut AB, h: usize, pre: &RmsNormScheduleCols<AB::Var>) -> [AB::Expr; 3]
where
    AB::F: Field,
{
    let main = builder.main();
    let row: &RmsNormCols<AB::Var> = view(main.current_slice());
    let next: &RmsNormCols<AB::Var> = view(main.next_slice());
    let widen = |bf16: AB::Expr| bf16 * AB::Expr::from_u32(1 << 16);

    // x_j and w_j, every pattern; NaN is rejected below
    let (x, _) = decode::eval_parts::<AB>(builder, &row.x);
    let (w, _) = decode::eval_parts::<AB>(builder, &row.w);

    // square(x_j) = fp32_mul(x_j << 16, x_j << 16), x_j not NaN
    let (sa, sb, square) = fp32::eval_mul::<AB>(builder, &row.square);
    builder.assert_eq(sa, widen(x.clone()));
    builder.assert_eq(sb, widen(x.clone()));
    builder.assert_zero(row.square.nan_a);

    // acc = fp32_add(acc, square): from +0 at the start of a chain, else from the row before
    let (a, b) = fp32::eval_add::<AB>(builder, &row.add);
    let out: AB::Expr = row.add.out.into();
    builder.when(pre.chain).assert_eq(b.clone(), square);
    builder.when(pre.start).assert_zero(a.clone());
    builder.when_transition().when(pre.link).assert_eq(operand_pattern::<AB>(&next.add.a), out.clone());
    // ((a0 + a1) + a2) + a3, p[t] + p[t + offset]: operands from the wires
    BUS.receive(builder, [pre.wire_lhs.into(), a.clone()], Count::bounded(pre.combine.into(), 1));
    BUS.receive(builder, [pre.wire_rhs.into(), b.clone()], Count::bounded(pre.combine.into(), 1));
    BUS.send(builder, [pre.wire_out.into(), out.clone()], Count::bounded(pre.send.into(), 1));

    // n_j = fp32_mul(x_j << 16, r); on the tail row var = fp32_mul(sumsq, fp32(1/H))
    let (ma, mb, scaled) = fp32::eval_mul::<AB>(builder, &row.scale);
    builder.when(not::<AB>(pre.tail)).assert_eq(ma.clone(), widen(x.clone()));
    builder.when(not::<AB>(pre.tail)).assert_eq(mb.clone(), row.r);
    BUS.receive(builder, [pre.wire_lhs.into(), ma], Count::bounded(pre.tail.into(), 1));
    builder.when(pre.tail).assert_eq(mb, AB::Expr::from_u32(mean_factor(h)));
    // v = fp32_add(var, eps): a positive normal number or +inf
    builder.when(pre.tail).assert_eq(a, scaled.clone());
    builder.when(pre.tail).assert_eq(b, AB::Expr::from_u32(EPS));

    // r = MUFU.RSQ(v), the same on every row: +0 for v = +inf
    let (v, rsq) = mufu::eval::<AB>(builder, &row.rsq, pre.tail.into());
    builder.when(pre.tail).assert_eq(v, out);
    builder.when(pre.tail).assert_eq(row.r, rsq);
    builder.when_transition().assert_eq(next.r, row.r);
    mufu::eval_rom::<AB>(builder, pre.rom, pre.rom_entry, row.rom_count);

    // nb_j = BF16(n_j); y_j = BF16(nb_j * w_j), w_j not NaN
    let nb = epilogue::eval::<AB>(builder, &row.cast, scaled);
    let (wa, wb, weighted) = fp32::eval_mul::<AB>(builder, &row.weight);
    builder.assert_eq(wa, widen(nb));
    builder.assert_eq(wb, widen(w.clone()));
    builder.assert_zero(row.weight.nan_b);
    let y = epilogue::eval::<AB>(builder, &row.cast_out, weighted);
    [x, w, y]
}

// ---------------------------------------------------------------- hidden

/// The streams of x, w and y on `hidden::BUS`.
pub const STREAM_X: usize = 0;
pub const STREAM_W: usize = 1;
pub const STREAM_Y: usize = 2;

/// Preprocessed columns of a row: its role and its element's index.
#[repr(C)]
pub struct HiddenRmsNormInputCols<T> {
    pub schedule: RmsNormScheduleCols<T>,
    /// j on the chain row of element j, else 0.
    pub element: T,
}

pub const NUM_HIDDEN_INPUT_COLS: usize = size_of::<HiddenRmsNormInputCols<u8>>();

/// The RMSNorm AIR of one row with x, w and y private: they leave on the bus. Its trace is
/// `trace(x, w)`.
#[derive(Clone, Debug)]
pub struct HiddenRmsNormAir {
    pub h: usize,
}

impl HiddenRmsNormAir {
    pub fn new(h: usize) -> Result<Self, OutOfScope> {
        check_shape(h, h)?;
        Ok(Self { h })
    }

    pub fn height(&self) -> usize {
        height(self.h)
    }
}

impl<F: Field> BaseAir<F> for HiddenRmsNormAir {
    fn width(&self) -> usize {
        NUM_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_HIDDEN_INPUT_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let roles = roles(self.h);
        let mut values = Vec::with_capacity(self.height() * NUM_HIDDEN_INPUT_COLS);
        for t in 0..self.height() {
            values.extend(schedule_row::<F>(&roles, t));
            values.push(F::from_usize(roles.get(t).and_then(|r| r.element).unwrap_or(0)));
        }
        Some(RowMajorMatrix::new(values, NUM_HIDDEN_INPUT_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        next_row_columns()
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: InteractionBuilder> Air<AB> for HiddenRmsNormAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let inputs: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let pre: &HiddenRmsNormInputCols<AB::Var> = view(&inputs);
        let [x, w, y] = eval_row::<AB>(builder, self.h, &pre.schedule);
        // value j of x, w and y, once each
        for (stream, value) in [(STREAM_X, x), (STREAM_W, w), (STREAM_Y, y)] {
            let fields = [AB::Expr::from_usize(stream), pre.element.into(), value];
            hidden::BUS.send(builder, fields, Count::bounded(pre.schedule.chain.into(), 1));
        }
    }
}

// ---------------------------------------------------------------- witness

/// The witness of an RMSNorm row: the trace, y, and the sum of squares of x.
pub struct RmsNormWitness<F> {
    pub trace: RowMajorMatrix<F>,
    pub y: Vec<u16>,
    pub sumsq: u32,
}

fn is_nan(bits: u16) -> bool {
    bits & 0x7F80 == 0x7F80 && bits & 0x7F != 0
}

/// The witness for x and w; NaN in either is out of scope.
pub fn trace<F: Field>(x: &[u16], w: &[u16]) -> Result<RmsNormWitness<F>, OutOfScope> {
    trace_from(x, w, None)
}

/// `trace` with the sum of squares the tail row takes: its own, or `foreign`, as a prover
/// would try who feeds the row from the wires of another RMSNorm in the same proof (the
/// tests of `bundle.rs`). Every row constraint holds either way; with a foreign sum the
/// wires do not balance.
pub fn trace_from<F: Field>(x: &[u16], w: &[u16], foreign: Option<u32>) -> Result<RmsNormWitness<F>, OutOfScope> {
    check_shape(x.len(), w.len())?;
    let h = x.len();
    if let Some(j) = (0..h).find(|&j| is_nan(x[j]) || is_nan(w[j])) {
        return Err(OutOfScope(format!("NaN input of RMSNorm: x[{j}] = {:#06x}, w[{j}] = {:#06x}", x[j], w[j])));
    }
    let roles = roles(h);
    let mut values = vec![F::ZERO; height(h) * NUM_COLS];
    let mut rows: Vec<&mut RmsNormCols<F>> = values.chunks_mut(NUM_COLS).map(view_mut).collect();

    // the sum of squares: the chains, then the combine rows
    let mut wires = vec![0u32; NUM_CHAINS + NUM_COMBINES];
    let mut acc = 0;
    for (role, row) in roles.iter().zip(rows.iter_mut()) {
        if let Some(j) = role.element {
            let wide = u32::from(x[j]) << 16;
            let square = fp32::fill_mul(&mut row.square, wide, wide)?;
            acc = fp32::fill_add(&mut row.add, if role.start { 0 } else { acc }, square)?;
            wires[role.wire_out] = acc;
        } else if role.combine {
            wires[role.wire_out] = fp32::fill_add(&mut row.add, wires[role.wire_lhs], wires[role.wire_rhs])?;
        }
    }

    // the tail: var, v, r and its ROM entry
    let tail = roles.len() - 1;
    let own = wires[roles[tail].wire_lhs];
    let sumsq = foreign.unwrap_or(own);
    let var = fp32::fill_mul(&mut rows[tail].scale, sumsq, mean_factor(h))?;
    let v = fp32::fill_add(&mut rows[tail].add, var, EPS)?;
    let (r, segment) = mufu::fill(&mut rows[tail].rsq, v)?;
    rows[segment].rom_count = F::ONE;

    // every row: r, and the elementwise part (zeros outside the chain rows)
    let mut y = vec![0; h];
    for (t, row) in rows.iter_mut().enumerate() {
        let role = roles.get(t).copied().unwrap_or_default();
        let (xj, wj) = role.element.map_or((0, 0), |j| (x[j], w[j]));
        row.r = F::from_u32(r);
        decode::fill_parts(&mut row.x, xj);
        decode::fill_parts(&mut row.w, wj);
        if role.element.is_none() {
            fp32::fill_mul(&mut row.square, 0, 0)?;
            if !role.combine && !role.tail {
                fp32::fill_add(&mut row.add, 0, 0)?;
            }
        }
        if !role.tail {
            mufu::fill(&mut row.rsq, IDLE_RSQ)?;
        }
        let scaled = if role.tail { var } else { fp32::fill_mul(&mut row.scale, u32::from(xj) << 16, r)? };
        let cast = epilogue::fill(&mut row.cast, scaled);
        let weighted = fp32::fill_mul(&mut row.weight, u32::from(cast) << 16, u32::from(wj) << 16)?;
        let out = epilogue::fill(&mut row.cast_out, weighted);
        if let Some(j) = role.element {
            y[j] = out;
        }
    }
    Ok(RmsNormWitness { trace: RowMajorMatrix::new(values, NUM_COLS), y, sumsq: own })
}

#[cfg(test)]
mod tests {
    //! A witness per constraint that holds every other one (`faults.rs`).
    //!
    //! One constraint of `eval_row` has none: the square's `nan_a` = 0. The square's operands
    //! are both x_j (the two constraints before it), and `fp32::eval_mul` refuses two NaN
    //! operands (`nan_a · nan_b` = 0), so a NaN x_j breaks the gadget whatever this constraint
    //! says. It states the scope; removing it admits no other witness.

    use std::collections::BTreeSet;

    use p3_field::PrimeField64;

    use super::*;
    use crate::faults::breaks;
    use crate::stark::Val;

    /// H = 256: two rows per chain, so that a chain row links to the next.
    const H: usize = 256;

    fn bf16(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    /// x_j from -4 to 4 in steps of 1/64, w_j from 0.5 up.
    fn inputs() -> (Vec<u16>, Vec<u16>) {
        let x = (0..H).map(|j| bf16((j as f32 - 128.0) / 64.0)).collect();
        let w = (0..H).map(|j| bf16(0.5 + j as f32 / 512.0)).collect();
        (x, w)
    }

    /// What a prover puts in the gadgets instead of what the constraints tie them to; `None`:
    /// the honest operand for what the gadgets before it give. Element j's chain row, unless
    /// named otherwise.
    #[derive(Clone, Copy, Default)]
    struct Lie {
        /// The square's operands (BF16 patterns, widened) instead of x_j.
        square: Option<(usize, Option<u16>, Option<u16>)>,
        /// The add's first operand: instead of +0 on a chain's first row, else of the row
        /// before's result.
        add_a: Option<(usize, u32)>,
        /// The add's second operand instead of the square.
        add_b: Option<(usize, u32)>,
        /// The operands of x_j · r.
        scale: Option<(usize, Option<u32>, Option<u32>)>,
        /// The tail: the factor of the mean, v's operands, MUFU.RSQ's argument, and the r every
        /// row holds.
        mean: Option<u32>,
        var: Option<u32>,
        eps: Option<u32>,
        rsq_in: Option<u32>,
        r: Option<u32>,
        /// Another r on rows 0 ..= k.
        r_before: Option<(usize, u32)>,
        /// The operands of nb_j · w_j (FP32 patterns).
        weight: Option<(usize, Option<u32>, Option<u32>)>,
    }

    /// `trace_from` with the lie, every gadget on the results of those before it; w may hold a
    /// NaN.
    fn forge(x: &[u16], w: &[u16], lie: Lie) -> RowMajorMatrix<Val> {
        let at = |o: Option<(usize, Option<u32>, Option<u32>)>, j: Option<usize>| o.filter(|o| Some(o.0) == j).map_or((None, None), |o| (o.1, o.2));
        let roles = roles(H);
        let mut values = Val::zero_vec(height(H) * NUM_COLS);
        let mut rows: Vec<&mut RmsNormCols<Val>> = values.chunks_mut(NUM_COLS).map(view_mut).collect();

        let mut wires = vec![0u32; NUM_CHAINS + NUM_COMBINES];
        let mut acc = 0;
        for (role, row) in roles.iter().zip(rows.iter_mut()) {
            if let Some(j) = role.element {
                let wide = u32::from(x[j]) << 16;
                let (sa, sb) = lie.square.filter(|s| s.0 == j).map_or((None, None), |s| (s.1, s.2));
                let widen = |p: Option<u16>| p.map_or(wide, |p| u32::from(p) << 16);
                let square = fp32::fill_mul(&mut row.square, widen(sa), widen(sb)).unwrap();
                let a = lie.add_a.filter(|l| l.0 == j).map_or(if role.start { 0 } else { acc }, |l| l.1);
                let b = lie.add_b.filter(|l| l.0 == j).map_or(square, |l| l.1);
                acc = fp32::fill_add(&mut row.add, a, b).unwrap();
                wires[role.wire_out] = acc;
            } else if role.combine {
                wires[role.wire_out] = fp32::fill_add(&mut row.add, wires[role.wire_lhs], wires[role.wire_rhs]).unwrap();
            }
        }

        let tail = roles.len() - 1;
        let var = fp32::fill_mul(&mut rows[tail].scale, wires[roles[tail].wire_lhs], lie.mean.unwrap_or(mean_factor(H))).unwrap();
        let v = fp32::fill_add(&mut rows[tail].add, lie.var.unwrap_or(var), lie.eps.unwrap_or(EPS)).unwrap();
        let (rsq, segment) = mufu::fill(&mut rows[tail].rsq, lie.rsq_in.unwrap_or(v)).unwrap();
        rows[segment].rom_count = Val::ONE;
        let r = lie.r.unwrap_or(rsq);

        for (t, row) in rows.iter_mut().enumerate() {
            let role = roles.get(t).copied().unwrap_or_default();
            let (xj, wj) = role.element.map_or((0, 0), |j| (x[j], w[j]));
            let r = lie.r_before.filter(|l| t <= l.0).map_or(r, |l| l.1);
            row.r = Val::from_u32(r);
            decode::fill_parts(&mut row.x, xj);
            decode::fill_parts(&mut row.w, wj);
            if role.element.is_none() {
                fp32::fill_mul(&mut row.square, 0, 0).unwrap();
                if !role.combine && !role.tail {
                    fp32::fill_add(&mut row.add, 0, 0).unwrap();
                }
            }
            if !role.tail {
                mufu::fill(&mut row.rsq, IDLE_RSQ).unwrap();
            }
            let scaled = if role.tail {
                var
            } else {
                let (ma, mb) = at(lie.scale, role.element);
                fp32::fill_mul(&mut row.scale, ma.unwrap_or(u32::from(xj) << 16), mb.unwrap_or(r)).unwrap()
            };
            let cast = epilogue::fill(&mut row.cast, scaled);
            let (wa, wb) = at(lie.weight, role.element);
            let weighted = fp32::fill_mul(&mut row.weight, wa.unwrap_or(u32::from(cast) << 16), wb.unwrap_or(u32::from(wj) << 16)).unwrap();
            epilogue::fill(&mut row.cast_out, weighted);
        }
        RowMajorMatrix::new(values, NUM_COLS)
    }

    /// The row of element j.
    fn row_of(j: usize) -> usize {
        roles(H).iter().position(|r| r.element == Some(j)).unwrap()
    }

    #[test]
    fn every_constraint_is_needed() {
        let air = HiddenRmsNormAir::new(H).unwrap();
        let (x, w) = inputs();
        let honest = trace::<Val>(&x, &w).unwrap().trace;
        assert!(breaks(&air, &honest).nothing());
        // the honest lie is the honest trace
        assert_eq!(forge(&x, &w, Lie::default()), honest);
        let r = view::<Val, RmsNormCols<Val>>(&honest.values[..NUM_COLS]).r.as_canonical_u64() as u32;
        let tail = roles(H).len() - 1;
        let one = 1f32.to_bits();

        let mut hit = BTreeSet::new();
        let mut cheat = |w: &[u16], row: usize, lie: Lie| {
            let t = forge(&x, w, lie);
            assert_ne!(t, honest);
            hit.insert(breaks(&air, &t).one_constraint(row));
        };
        // element 200 (x = 1.125, a chain's last row) and 60 (x = -1.0625, a chain's first,
        // linked to element 188)
        let (j, first, second) = (200, 60, 188);
        // the square of another x_j, in either operand
        cheat(&w, row_of(j), Lie { square: Some((j, Some(x[j] + 1), None)), ..Lie::default() });
        cheat(&w, row_of(j), Lie { square: Some((j, None, Some(x[j] + 1))), ..Lie::default() });
        // the chain adds another value than the square; starts from 1.0, not +0; continues from
        // 1.0, not from the row before (broken on that row)
        cheat(&w, row_of(j), Lie { add_b: Some((j, one)), ..Lie::default() });
        cheat(&w, row_of(first), Lie { add_a: Some((first, one)), ..Lie::default() });
        cheat(&w, row_of(first), Lie { add_a: Some((second, one)), ..Lie::default() });
        // x_j · r of another x_j, and of another r
        cheat(&w, row_of(j), Lie { scale: Some((j, Some(u32::from(x[j] + 1) << 16), None)), ..Lie::default() });
        cheat(&w, row_of(j), Lie { scale: Some((j, None, Some(r + 1))), ..Lie::default() });
        // the tail: another mean factor; v of another var, or of another eps; MUFU.RSQ of
        // another v; another r than its result
        cheat(&w, tail, Lie { mean: Some(mean_factor(H) + 1), ..Lie::default() });
        cheat(&w, tail, Lie { var: Some(one), ..Lie::default() });
        cheat(&w, tail, Lie { eps: Some(EPS + 1), ..Lie::default() });
        cheat(&w, tail, Lie { rsq_in: Some(one), ..Lie::default() });
        cheat(&w, tail, Lie { r: Some(one), ..Lie::default() });
        // r changes between rows 7 and 8 (broken on row 7)
        cheat(&w, 7, Lie { r_before: Some((7, one)), ..Lie::default() });
        // nb_j · w_j of another nb_j, of another w_j; a NaN w_j
        cheat(&w, row_of(j), Lie { weight: Some((j, Some(3f32.to_bits()), None)), ..Lie::default() });
        cheat(&w, row_of(j), Lie { weight: Some((j, None, Some(u32::from(w[j] + 1) << 16))), ..Lie::default() });
        let mut nan = w.clone();
        nan[j] = 0x7FC1;
        cheat(&nan, row_of(j), Lie::default());

        // 16 of the row's 17 constraints, each broken alone (the square's nan_a: above)
        assert_eq!(hit.len(), 16, "{hit:?}");
    }
}
