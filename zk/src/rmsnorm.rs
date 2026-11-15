//! RMSNorm of rows: `rmsnorm` of `poc/slices.py`, on a hidden-state row (H = 2560) or on a
//! head row of QK-norm (H = 128).
//!
//! It computes sumsq = the sum of the squares x_j^2 in the order of PyTorch's reduce_kernel
//! (`tree_sum`, `poc/emu.py`); var = sumsq · fp32(1/H); v = var + eps; r = MUFU.RSQ(v); and
//! y_j = BF16(BF16(x_j · r) · w_j). Every add and multiply is FP32, round to nearest even.
//!
//! The tree is reduce_kernel's for at least 16 rows to normalise (`compute_block_shape` of
//! `emulator/emulate_pytorch_reduce.py`): blocks of 32 threads for each of 16 rows, every
//! thread with 4 accumulators fed by vector loads of 4 values, for every H that is a
//! multiple of 128 (the vectorised path); for H = 128 each accumulator adds one square.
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
//! The AIR (`HiddenRmsNormAir`) proves rows of H BF16 values, H a positive multiple of
//! 128, with x, w and y private. Row b to normalise is block b of the trace, H + 128 rows,
//! the blocks one after the other: the chain row of x_j of block b sends x_j and y_j on the
//! commitment bus `hidden::BUS` as value bH + j of the streams `STREAM_X` and `STREAM_Y`, and
//! w_j as value kH + j of `STREAM_W` for the block's weight vector k (QK-norm's q and k rows
//! have two), which the openings (`blake3_open.rs`) receive.
//!
//! Every row of the trace has the same columns; preprocessed columns, which the verifier
//! commits to itself, give each its role, a block's wires coming after those of the blocks
//! before it:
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
//!   * padding rows after the last block, up to a power of two (at least
//!     `hidden::MIN_HEIGHT`): their results go nowhere.
//!
//! r is a column with the same value on every row of a block (a transition constraint),
//! bound to the block's tail row's MUFU.RSQ. The ROM is a table in preprocessed columns of
//! the first 128 rows of the trace, with a count column (`mufu::eval_rom`) that every tail
//! row's lookup counts in. Every row has a MUFU.RSQ instance; outside the tail rows it is
//! unread and does not look up the ROM.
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
use crate::mufu::{self, RomCols, RsqCols};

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
    /// 1 if the next row is of the same block: it has the same r.
    pub same: T,
    /// The wire of the add's result.
    pub wire_out: T,
    /// The wire of the add's first operand on a combine row, of sumsq on the tail row.
    pub wire_lhs: T,
    /// The wire of the add's second operand on a combine row.
    pub wire_rhs: T,
    /// The MUFU.RSQ ROM, in the first 128 rows: (s, C0, |C1|, C2).
    pub rom: RomCols<T>,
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
    pub same: bool,
    pub wire_out: usize,
    pub wire_lhs: usize,
    pub wire_rhs: usize,
}

/// The wires of a block: one per chain and per combine row.
pub const WIRES: usize = NUM_CHAINS + NUM_COMBINES;

/// The roles of the H + 128 rows of a block: the chains, wires 0 .. 128; the combine rows in
/// the emulator's order, each sending the next wire; the tail row.
pub fn roles(h: usize) -> Vec<Role> {
    let steps = h / ROW_CHUNK;
    let mut roles = Vec::with_capacity(h + EXTRA_ROWS);
    for c in 0..NUM_CHAINS {
        for k in 0..steps {
            let (start, send) = (k == 0, k + 1 == steps);
            roles.push(Role { element: Some(ROW_CHUNK * k + c), start, link: !send, send, same: true, wire_out: c, ..Default::default() });
        }
    }
    let mut combine = |wire_lhs: usize, wire_rhs: usize| {
        let wire_out = NUM_CHAINS + roles.len() - h;
        roles.push(Role { combine: true, send: true, same: true, wire_out, wire_lhs, wire_rhs, ..Default::default() });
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

/// The trace height for n blocks of H: n · (H + 128) rows, padded; at least 256, which
/// holds the ROM.
fn height(h: usize, n: usize) -> usize {
    (n * (h + EXTRA_ROWS)).max(MIN_HEIGHT).next_power_of_two()
}

/// Row t of the trace of n blocks with the roles of a block: its block, and its role, the
/// wires after those of the blocks before it (zero after the blocks).
fn block_role(roles: &[Role], n: usize, t: usize) -> (usize, Role) {
    let (c, i) = (t / roles.len(), t % roles.len());
    if c >= n {
        return (c, Role::default());
    }
    let (r, w) = (roles[i], WIRES * c);
    (c, Role { wire_out: r.wire_out + w, wire_lhs: r.wire_lhs + w, wire_rhs: r.wire_rhs + w, ..r })
}

/// The schedule columns of row t with the role r.
fn schedule_row<F: Field>(r: Role, t: usize) -> [F; NUM_SCHEDULE_COLS] {
    let mut values = Vec::with_capacity(NUM_SCHEDULE_COLS);
    let flags = [r.start, r.link, r.element.is_some(), r.combine, r.send, r.tail, r.same];
    values.extend(flags.map(F::from_bool));
    values.extend([r.wire_out, r.wire_lhs, r.wire_rhs].map(F::from_usize));
    let rom = RomCols::<F>::of(t, mufu::SEGMENTS, mufu::rom_entry);
    values.push(rom.rom);
    values.extend(rom.entry);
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

    // r = MUFU.RSQ(v), the same on every row of the block: +0 for v = +inf
    let (v, rsq) = mufu::eval::<AB>(builder, &row.rsq, pre.tail.into());
    builder.when(pre.tail).assert_eq(v, out);
    builder.when(pre.tail).assert_eq(row.r, rsq);
    builder.when_transition().when(pre.same).assert_eq(next.r, row.r);
    mufu::eval_rom::<AB>(builder, &pre.rom, row.rom_count);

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

/// Preprocessed columns of a row: its role and its element's indices.
#[repr(C)]
pub struct HiddenRmsNormInputCols<T> {
    pub schedule: RmsNormScheduleCols<T>,
    /// bH + j on the chain row of x_j of block b, else 0: x_j and y_j.
    pub element: T,
    /// kH + j on that row for the block's weight vector k, else 0: w_j.
    pub weight: T,
}

pub const NUM_HIDDEN_INPUT_COLS: usize = size_of::<HiddenRmsNormInputCols<u8>>();

/// The RMSNorm AIR of rows with x, w and y private: they leave on the bus. Its trace is
/// `trace` of the rows.
#[derive(Clone, Debug)]
pub struct HiddenRmsNormAir {
    pub h: usize,
    /// The weight vector of each row, in order: one block per row.
    pub weights: Vec<usize>,
}

impl HiddenRmsNormAir {
    pub fn new(h: usize, weights: Vec<usize>) -> Result<Self, OutOfScope> {
        check_shape(h, h)?;
        Ok(Self { h, weights })
    }

    pub fn height(&self) -> usize {
        height(self.h, self.weights.len())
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
            let (c, r) = block_role(&roles, self.weights.len(), t);
            values.extend(schedule_row::<F>(r, t));
            values.push(F::from_usize(r.element.map_or(0, |j| self.h * c + j)));
            values.push(F::from_usize(r.element.map_or(0, |j| self.h * self.weights[c] + j)));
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
        // x_j, w_j and y_j of the block, once each
        for (stream, index, value) in [(STREAM_X, pre.element, x), (STREAM_W, pre.weight, w), (STREAM_Y, pre.element, y)] {
            let fields = [AB::Expr::from_usize(stream), index.into(), value];
            hidden::BUS.send(builder, fields, Count::bounded(pre.schedule.chain.into(), 1));
        }
    }
}

// ---------------------------------------------------------------- witness

/// The witness of RMSNorm rows: the trace and y, y_j of row b at bH + j.
pub struct RmsNormWitness<F> {
    pub trace: RowMajorMatrix<F>,
    pub y: Vec<u16>,
}

fn is_nan(bits: u16) -> bool {
    bits & 0x7F80 == 0x7F80 && bits & 0x7F != 0
}

/// The witness for the rows (x, w), one block each; NaN in x or w is out of scope.
pub fn trace<F: Field>(rows: &[(&[u16], &[u16])]) -> Result<RmsNormWitness<F>, OutOfScope> {
    let h = rows.first().map_or(0, |(x, _)| x.len());
    check_shape(h, h)?;
    for (c, &(x, w)) in rows.iter().enumerate() {
        check_shape(h, x.len())?;
        check_shape(h, w.len())?;
        if let Some(j) = (0..h).find(|&j| is_nan(x[j]) || is_nan(w[j])) {
            return Err(OutOfScope(format!("NaN input of RMSNorm: row {c}: x[{j}] = {:#06x}, w[{j}] = {:#06x}", x[j], w[j])));
        }
    }
    let (roles, n) = (roles(h), rows.len());
    let mut values = vec![F::ZERO; height(h, n) * NUM_COLS];
    let mut trace: Vec<&mut RmsNormCols<F>> = values.chunks_mut(NUM_COLS).map(view_mut).collect();

    // per block: the sum of squares (the chains, then the combine rows), and the tail: var,
    // v, r and its ROM entry
    let tail = roles.len() - 1;
    let (mut var, mut r) = (vec![0; n], vec![0; n]);
    for (c, &(x, _)) in rows.iter().enumerate() {
        let block = &mut trace[roles.len() * c..roles.len() * (c + 1)];
        let mut wires = vec![0u32; WIRES];
        let mut acc = 0;
        for (role, row) in roles.iter().zip(block.iter_mut()) {
            if let Some(j) = role.element {
                let wide = u32::from(x[j]) << 16;
                let square = fp32::fill_mul(&mut row.square, wide, wide)?;
                acc = fp32::fill_add(&mut row.add, if role.start { 0 } else { acc }, square)?;
                wires[role.wire_out] = acc;
            } else if role.combine {
                wires[role.wire_out] = fp32::fill_add(&mut row.add, wires[role.wire_lhs], wires[role.wire_rhs])?;
            }
        }
        let sumsq = wires[roles[tail].wire_lhs];
        var[c] = fp32::fill_mul(&mut block[tail].scale, sumsq, mean_factor(h))?;
        let v = fp32::fill_add(&mut block[tail].add, var[c], EPS)?;
        let segment;
        (r[c], segment) = mufu::fill(&mut block[tail].rsq, v)?;
        trace[segment].rom_count += F::ONE;
    }

    // every row: r, and the elementwise part (zeros outside the chain rows)
    let mut y = vec![0; n * h];
    for (t, row) in trace.iter_mut().enumerate() {
        let (c, role) = block_role(&roles, n, t);
        let (xj, wj) = role.element.map_or((0, 0), |j| (rows[c].0[j], rows[c].1[j]));
        let r = r.get(c).copied().unwrap_or(0);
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
        let scaled = if role.tail { var[c] } else { fp32::fill_mul(&mut row.scale, u32::from(xj) << 16, r)? };
        let cast = epilogue::fill(&mut row.cast, scaled);
        let weighted = fp32::fill_mul(&mut row.weight, u32::from(cast) << 16, u32::from(wj) << 16)?;
        let out = epilogue::fill(&mut row.cast_out, weighted);
        if let Some(j) = role.element {
            y[h * c + j] = out;
        }
    }
    Ok(RmsNormWitness { trace: RowMajorMatrix::new(values, NUM_COLS), y })
}
