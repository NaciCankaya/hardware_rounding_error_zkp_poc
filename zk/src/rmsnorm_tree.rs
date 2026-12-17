//! RMSNorm of one row for every number of rows the tensor has: `rmsnorm` of `poc/slices.py`
//! with `n_outputs` below 16 too, as decode needs it (batch sizes 1 .. 15 for the hidden
//! size, and k_norm's 8 head rows at batch 1).
//!
//! `rmsnorm.rs` proves the row with the tree PyTorch's reduce_kernel uses from 16 rows on:
//! one warp of 32 threads per row. With fewer rows, `set_block_dimension` gives a row more
//! threads (the emulator's `compute_block_shape`, `block_width` here), and the block adds
//! their sums in shared memory before the warp's shuffles (`warp_reduce`):
//!
//! ```text
//! rows      1     2-3    4-7    8-15   16+      threads of a row, H >= 512
//! threads   512   256    128    64     32       (H = 128: min(128, 512 / rows'), rows' the
//!                                               largest power of two <= rows)
//! ```
//!
//! The emulator's tree for T threads (`reduce_row` with `vectorize=True`), the same as
//! `rmsnorm.rs`'s for T = 32:
//!   * thread t keeps 4 accumulators; accumulator i, the chain c = 4t + i, adds x_j^2 for
//!     j = c, c + 4T, c + 8T, ... below H, from +0. For H = 2560 and T = 256 a chain has 3 or 2
//!     elements, for T = 512 2 or 1.
//!   * thread t's ((a0 + a1) + a2) + a3;
//!   * shared memory, while the offset o = T/2, T/4, ... is at least 32: s[t] = s[t] + s[t + o]
//!     for t < o;
//!   * the warp's shuffles at offsets 16, 8, 4, 2, 1 (lane t adds lane t + o).
//!
//! A thread whose first vector lies past the row (4t >= H: H = 128 has 32 vectors) loads
//! nothing, and its sum is +0. Every value of the tree is a sum of squares, never -0 or NaN
//! (`fp32::eval_add` takes non-negative operands only), so an add of such a +0 returns the
//! other operand bit for bit: s + (+0) = s and +0 + s = s for every s >= 0, +0 and +inf
//! included. The schedule leaves these adds out and passes the other operand's wire on. With
//! H a positive multiple of 128 every lane of the warp has a thread with work, so every add
//! of the warp's shuffles is kept. For H = 128 and 64 or 128 threads the tree is then
//! `rmsnorm.rs`'s: k_norm at batch 1 (8 rows) is the same for the emulator's block shape
//! (64, 8) and the H100's (32, 8).
//!
//! The AIR is `rmsnorm.rs`'s with another schedule: the same columns, the same constraints
//! (`RmsNormTreeAir::eval` is `HiddenRmsNormAir::eval`), and the preprocessed columns of the
//! tree above (`roles`). Its soundness argument is `rmsnorm.rs`'s: the chains are linked
//! row to row, every combine row's operands are received under the wires that produced them,
//! and every wire is sent once and received once. Copied from `rmsnorm.rs`, with the roles
//! as a parameter: the schedule's preprocessed row (`schedule_row`) and the witness
//! (`trace`).
//!
//! Rows: H chain rows, 4·T' - 1 combine rows (T' threads with work: 3 per thread, T' - 32 in
//! shared memory, 31 in the warp), the tail row, padded to a power of two. For H = 2560:
//! 4,608 rows padded to 8,192 for one row (T = 512), 3,584 / 3,072 / 2,816 padded to 4,096
//! for 2-3, 4-7 and 8-15 rows, and 2,688 (4,096) from 16 rows on, as `rmsnorm.rs`.

use p3_air::{Air, BaseAir};
use p3_field::Field;
use p3_lookup::InteractionBuilder;
use p3_matrix::dense::RowMajorMatrix;

use crate::cols::view_mut;
use crate::decode::{self, OutOfScope};
use crate::epilogue;
use crate::fp32;
use crate::hidden::MIN_HEIGHT;
use crate::mufu;
use crate::rmsnorm::{self, EPS, HiddenRmsNormAir, LANES, NUM_COLS, NUM_HIDDEN_INPUT_COLS, NUM_SCHEDULE_COLS, RmsNormCols, RmsNormWitness, Role, VEC, WARP_OFFSETS};

/// reduce_kernel's threads per block (`MAX_NUM_THREADS` of the emulator, `mnt_wrapper<float>`).
pub const MAX_THREADS: usize = 512;

/// The MUFU.RSQ instance of the rows other than the tail row: rsq(1.0), unread
/// (`rmsnorm.rs`).
const IDLE_RSQ: u32 = 0x3F80_0000;

/// The largest power of two <= n, and 1 for n = 0 (the emulator's `last_pow2`).
fn last_pow2(n: usize) -> usize {
    if n == 0 { 1 } else { 1 << (usize::BITS - 1 - n.leading_zeros()) }
}

/// The threads of a row: the block width of PyTorch's `set_block_dimension` for a reduction
/// of H values per output and `rows` outputs (the emulator's `compute_block_shape`).
pub fn block_width(h: usize, rows: usize) -> usize {
    let dim0 = if h < MAX_THREADS { last_pow2(h) } else { MAX_THREADS };
    let dim1 = if rows < MAX_THREADS { last_pow2(rows) } else { MAX_THREADS };
    let width = dim0.min(LANES);
    let height = dim1.min(MAX_THREADS / width);
    dim0.min(MAX_THREADS / height)
}

/// The roles of the rows before the padding, for H values and T threads: the chains, wires
/// 0 .. 4T' (chain c's), then the combine rows in the emulator's order, each sending the next
/// wire, then the tail row. For T = 32 these are `rmsnorm::roles(h)`.
pub fn roles(h: usize, threads: usize) -> Vec<Role> {
    let busy = threads.min(h / VEC);
    let stride = VEC * threads;
    let mut roles = Vec::with_capacity(h + VEC * busy);
    for c in 0..VEC * busy {
        let n = (h - c).div_ceil(stride);
        for k in 0..n {
            let (start, send) = (k == 0, k + 1 == n);
            roles.push(Role { element: Some(c + stride * k), start, link: !send, send, wire_out: c, ..Default::default() });
        }
    }
    // the adds that combine the chains: a new wire each; an operand of None is a thread's +0
    let first = VEC * busy;
    let combine = |roles: &mut Vec<Role>, lhs: Option<usize>, rhs: Option<usize>| match (lhs, rhs) {
        (Some(wire_lhs), Some(wire_rhs)) => {
            let wire_out = first + roles.len() - h;
            roles.push(Role { combine: true, send: true, wire_out, wire_lhs, wire_rhs, ..Default::default() });
            Some(wire_out)
        }
        (one, None) | (None, one) => one,
    };
    // ((a0 + a1) + a2) + a3 for each thread with work
    let mut p: Vec<Option<usize>> = (0..threads)
        .map(|t| (t < busy).then(|| (1..VEC).fold(Some(VEC * t), |acc, i| combine(&mut roles, acc, Some(VEC * t + i)))).flatten())
        .collect();
    // shared memory, then the warp's shuffles
    let mut offset = threads / 2;
    while offset >= LANES {
        p = (0..offset).map(|t| combine(&mut roles, p[t], p[t + offset])).collect();
        offset /= 2;
    }
    for offset in WARP_OFFSETS {
        p = (0..offset).map(|t| combine(&mut roles, p[t], p[t + offset])).collect();
    }
    roles.push(Role { tail: true, wire_lhs: p[0].expect("a row of H > 0 values"), ..Default::default() });
    roles
}

fn check_shape(h: usize, w: usize, rows: usize) -> Result<(), OutOfScope> {
    if w != h || h == 0 || !h.is_multiple_of(rmsnorm::ROW_CHUNK) {
        return Err(OutOfScope(format!("H = {h} (w: {w}) is not a positive multiple of {}", rmsnorm::ROW_CHUNK)));
    }
    if rows == 0 {
        return Err(OutOfScope("a tensor of 0 rows".into()));
    }
    Ok(())
}

/// The trace height for these roles: padded to a power of two, at least `MIN_HEIGHT`, which
/// holds MUFU.RSQ's ROM.
fn height(roles: &[Role]) -> usize {
    roles.len().max(MIN_HEIGHT).next_power_of_two()
}

/// The schedule columns of row t (zero after the roles). Copied from `rmsnorm.rs`.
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

/// The RMSNorm AIR of one row of H values in a tensor whose rows are reduced by `threads`
/// threads each, with x, w and y private: they leave on `hidden::BUS` as `rmsnorm.rs`'s do
/// (streams `rmsnorm::STREAM_X`, `STREAM_W`, `STREAM_Y`). Its trace is `trace(x, w, rows)`.
#[derive(Clone, Debug)]
pub struct RmsNormTreeAir {
    pub h: usize,
    pub threads: usize,
}

impl RmsNormTreeAir {
    /// The AIR for a row of a tensor of `rows` rows of H values.
    pub fn new(h: usize, rows: usize) -> Result<Self, OutOfScope> {
        check_shape(h, h, rows)?;
        Ok(Self { h, threads: block_width(h, rows) })
    }

    pub fn roles(&self) -> Vec<Role> {
        roles(self.h, self.threads)
    }

    pub fn height(&self) -> usize {
        height(&self.roles())
    }
}

impl<F: Field> BaseAir<F> for RmsNormTreeAir {
    fn width(&self) -> usize {
        NUM_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_HIDDEN_INPUT_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let roles = self.roles();
        let n = height(&roles);
        let mut values = Vec::with_capacity(n * NUM_HIDDEN_INPUT_COLS);
        for t in 0..n {
            values.extend(schedule_row::<F>(&roles, t));
            values.push(F::from_usize(roles.get(t).and_then(|r| r.element).unwrap_or(0)));
        }
        Some(RowMajorMatrix::new(values, NUM_HIDDEN_INPUT_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        rmsnorm::next_row_columns()
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

/// `rmsnorm.rs`'s constraints; the schedule in the preprocessed columns makes the tree.
impl<AB: InteractionBuilder> Air<AB> for RmsNormTreeAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        HiddenRmsNormAir { h: self.h }.eval(builder);
    }
}

// ---------------------------------------------------------------- witness

fn is_nan(bits: u16) -> bool {
    bits & 0x7F80 == 0x7F80 && bits & 0x7F != 0
}

/// The witness of a row of x and w in a tensor of `rows` rows; NaN in either is out of scope.
pub fn trace<F: Field>(x: &[u16], w: &[u16], rows: usize) -> Result<RmsNormWitness<F>, OutOfScope> {
    check_shape(x.len(), w.len(), rows)?;
    trace_with(x, w, &roles(x.len(), block_width(x.len(), rows)), None)
}

/// The witness of x and w on the schedule `roles` (`roles(h, threads)` for any number of
/// threads), with the sum of squares the tail row takes: its own, or `foreign`, as a prover
/// would try who offers another tree's sum (the tests). Every row constraint holds either way;
/// with a foreign sum the wires do not balance. Copied from `rmsnorm::trace_from`, with the
/// roles as a parameter.
pub fn trace_with<F: Field>(x: &[u16], w: &[u16], roles: &[Role], foreign: Option<u32>) -> Result<RmsNormWitness<F>, OutOfScope> {
    check_shape(x.len(), w.len(), 1)?;
    let h = x.len();
    assert!(roles.iter().all(|r| r.element.is_none_or(|j| j < h)), "roles of another H");
    if let Some(j) = (0..h).find(|&j| is_nan(x[j]) || is_nan(w[j])) {
        return Err(OutOfScope(format!("NaN input of RMSNorm: x[{j}] = {:#06x}, w[{j}] = {:#06x}", x[j], w[j])));
    }
    let mut values = vec![F::ZERO; height(roles) * NUM_COLS];
    let mut trace_rows: Vec<&mut RmsNormCols<F>> = values.chunks_mut(NUM_COLS).map(view_mut).collect();

    // the sum of squares: the chains, then the combine rows
    let wire_count = roles.iter().filter(|r| r.send).map(|r| r.wire_out + 1).max().unwrap_or(0);
    let mut wires = vec![0u32; wire_count];
    let mut acc = 0;
    for (role, row) in roles.iter().zip(trace_rows.iter_mut()) {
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
    let var = fp32::fill_mul(&mut trace_rows[tail].scale, foreign.unwrap_or(own), rmsnorm::mean_factor(h))?;
    let v = fp32::fill_add(&mut trace_rows[tail].add, var, EPS)?;
    let (r, segment) = mufu::fill(&mut trace_rows[tail].rsq, v)?;
    trace_rows[segment].rom_count = F::ONE;

    // every row: r, and the elementwise part (zeros outside the chain rows)
    let mut y = vec![0; h];
    for (t, row) in trace_rows.iter_mut().enumerate() {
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
    use super::*;
    use crate::stark::Val;

    /// `block_width` is the emulator's `compute_block_shape` at the shapes of decode, and
    /// `rmsnorm.rs`'s 32 threads from 16 rows on.
    #[test]
    fn block_widths() {
        for (rows, want) in [(1, 512), (2, 256), (3, 256), (4, 128), (7, 128), (8, 64), (15, 64), (16, 32), (500, 32), (4096, 32)] {
            assert_eq!(block_width(2560, rows), want, "H = 2560, {rows} rows");
        }
        for (rows, want) in [(1, 128), (3, 128), (4, 128), (8, 64), (15, 64), (16, 32), (32, 32)] {
            assert_eq!(block_width(128, rows), want, "H = 128, {rows} rows");
        }
    }

    /// From 16 rows on, and for H = 128 at every number of rows, the schedule is
    /// `rmsnorm.rs`'s: its roles and its preprocessed columns.
    #[test]
    fn rmsnorm_rs_schedule() {
        for h in [128, 256, 384, 2560] {
            assert_eq!(roles(h, 32), rmsnorm::roles(h), "H = {h}");
            let ours = BaseAir::<Val>::preprocessed_trace(&RmsNormTreeAir { h, threads: 32 }).unwrap();
            let theirs = BaseAir::<Val>::preprocessed_trace(&HiddenRmsNormAir { h }).unwrap();
            assert!(ours == theirs, "H = {h}");
        }
        for threads in [64, 128] {
            assert_eq!(roles(128, threads), rmsnorm::roles(128), "{threads} threads");
        }
    }

    /// Every wire is sent once and received once (the tail receives the last), every element
    /// is on one chain row, and the sizes are those of the module's comment.
    #[test]
    fn wires_balance() {
        for (h, threads, rows) in [(2560, 512, 4608), (2560, 256, 3584), (2560, 128, 3072), (2560, 64, 2816), (2560, 32, 2688), (128, 64, 256), (384, 128, 384 + 4 * 96)] {
            let roles = roles(h, threads);
            assert_eq!(roles.len(), rows, "H = {h}, {threads} threads");
            let mut sent = vec![0; roles.len()];
            let mut received = vec![0; roles.len()];
            let mut elements = vec![0; h];
            for r in &roles {
                if let Some(j) = r.element {
                    elements[j] += 1;
                }
                if r.send {
                    sent[r.wire_out] += 1;
                }
                if r.combine {
                    received[r.wire_lhs] += 1;
                    received[r.wire_rhs] += 1;
                }
                if r.tail {
                    received[r.wire_lhs] += 1;
                }
            }
            assert!(elements.iter().all(|&n| n == 1));
            assert!(sent.iter().all(|&n| n <= 1));
            assert_eq!(sent, received, "H = {h}, {threads} threads");
            let wires = sent.iter().filter(|&&n| n == 1).count();
            assert_eq!(wires, roles.len() - h + roles.iter().filter(|r| r.send && r.element.is_some()).count() - 1);
        }
    }
}
