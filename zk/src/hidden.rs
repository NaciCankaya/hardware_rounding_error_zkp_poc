//! K-walks with private operands and results: the PoC's `dot` (`poc/emu.py`), one per
//! output element of a GEMM, followed by the epilogue `fp32_to_bf16_rne`.
//!
//! A K-walk, as the emulator's `tc_matmul_opt` runs it: start from a zero accumulator and
//! apply one MMA (on H100: one block FMA, `air::eval_block_fma`) per 16-wide slice of K, in
//! K order. The state after the last MMA is the result.
//!
//! A run is M rows of A against N columns of B: M·N chains (r, c), each K/16 rows, one
//! after another. The operands and the BF16 results leave on the permutation bus `BUS`,
//! which carries the data of the opened messages as (stream, index, value), with streams
//! r = row r of A, M + c = column c of B, M + N + r = the results of row r:
//!   * MMA t of chain (r, c) sends the 8 data words its operands `a_rows[r][16t..16t+16]`
//!     and `b_cols[c][16t..16t+16]` pack into, under their indices 8t .. 8t+8 (a word
//!     holds two BF16 values, the first in the high half);
//!   * the last MMA of the chain converts the result to BF16 (`epilogue.rs`) and sends it
//!     as value c of the results of row r.
//!
//! The receiving side (`blake3_open::OpenAir`) receives every operand word as often as
//! chains send it, N times for a row of A and M times for a column of B, and every result
//! once. The bus is a multiset equality, so every received value equals every value sent
//! under the same pair.
//!
//! Constraints, with row q·K/16 + t = MMA t of chain q = r·N + c: `acc_in` of a chain's
//! first row is +0, and `acc_in` of MMA t + 1 is `acc_out` of MMA t. Rows after the last
//! chain are padding (block FMAs of zeros) and send nothing.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder, PermutationCheckBus};
use p3_matrix::dense::RowMajorMatrix;

use crate::air::{BlockFmaCols, NFMA, NUM_COLS, eval_block_fma};
use crate::cols::{view, view_mut};
use crate::decode::{OutOfScope, fp32_pattern};
use crate::epilogue::{self, EpilogueCols};
use crate::stark::{HIDDEN_FRI, NUM_RANDOM_CODEWORDS};
use crate::witness::{self, BlockFmaInput};

pub const BUS: PermutationCheckBus<'static> = PermutationCheckBus::new("commitment data words");

/// Smallest trace height. The hiding PCS masks each committed trace with random rows and
/// needs 2·(5·2 + queries) = 248 of them (extension degree 5, two opening points).
pub const MIN_HEIGHT: usize = (2 * (NUM_RANDOM_CODEWORDS * 2 + HIDDEN_FRI.num_queries)).next_power_of_two();

/// K must be a multiple of the threadblock K-tile.
pub const CTA_K: usize = 64;

/// Data words per MMA and input stream: 16 BF16 values, 2 per word.
const WORDS_PER_MMA: usize = NFMA / 2;

/// The size of a run: K, the number of rows M and the number of output columns N.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub k: usize,
    pub m: usize,
    pub n: usize,
}

impl Shape {
    pub fn new(k: usize, m: usize, n: usize) -> Result<Self, OutOfScope> {
        if k == 0 || !k.is_multiple_of(CTA_K) {
            return Err(OutOfScope(format!("K = {k} is not a positive multiple of {CTA_K}")));
        }
        if m == 0 || n == 0 {
            return Err(OutOfScope(format!("M = {m}, N = {n}: a run needs M >= 1 and N >= 1")));
        }
        Ok(Self { k, m, n })
    }

    pub fn num_mmas(&self) -> usize {
        self.k / NFMA
    }

    pub fn num_chains(&self) -> usize {
        self.m * self.n
    }

    pub fn stream_a(&self, r: usize) -> usize {
        r
    }

    pub fn stream_b(&self, c: usize) -> usize {
        self.m + c
    }

    pub fn stream_c(&self, r: usize) -> usize {
        self.m + self.n + r
    }
}

/// Preprocessed columns of the K-walk AIR. Chain (r, c) is chain q = r·N + c, on rows
/// q·K/16 .. (q+1)·K/16, its MMA t on row q·K/16 + t; rows after the last chain are
/// padding.
#[repr(C)]
pub struct KWalkScheduleCols<T> {
    /// 8t: the index of the first data word the row sends, in each input stream.
    pub base: T,
    /// r: the stream of `a_rows[r]`. The outputs of row r are stream M + N + r.
    pub a_stream: T,
    /// M + c: the stream of `b_cols[c]`.
    pub b_stream: T,
    /// c: the index of the BF16 result in the outputs of row r.
    pub c_index: T,
    /// 1 iff the row is an MMA, not padding: it sends its operands.
    pub active: T,
    /// 1 iff t = 0: the chain starts from +0.
    pub start: T,
    /// 1 iff the next row is MMA t + 1 of the same chain: it starts from this result.
    pub link: T,
    /// 1 iff t = K/16 − 1: the row sends the BF16 result of chain c.
    pub end: T,
}

const NUM_KWALK_SCHEDULE_COLS: usize = size_of::<KWalkScheduleCols<u8>>();

/// One row of the K-walk AIR: a block FMA, and the BF16 conversion of its result.
#[repr(C)]
pub struct HiddenKWalkCols<T> {
    pub fma: BlockFmaCols<T>,
    /// `fp32_to_bf16_rne(acc_out)`, used on the last MMA of a chain.
    pub epilogue: EpilogueCols<T>,
}

pub const NUM_HIDDEN_KWALK_COLS: usize = size_of::<HiddenKWalkCols<u8>>();

/// The M·N K-walks of a run, without public operands: they leave on the bus instead.
#[derive(Clone, Debug)]
pub struct HiddenKWalkAir {
    pub shape: Shape,
    /// The results leave as FP32 patterns, not rounded to BF16: result c of row r as values 2c
    /// (the low half of the pattern) and 2c + 1 (the high half) of the results of row r, which
    /// is how a commitment holds a little-endian FP32 value (FlashAttention's scores).
    pub fp32: bool,
}

impl HiddenKWalkAir {
    pub fn num_rows(&self) -> usize {
        self.shape.num_chains() * self.shape.num_mmas()
    }

    pub fn height(&self) -> usize {
        self.num_rows().max(MIN_HEIGHT).next_power_of_two()
    }
}

/// Indices of the columns of the `acc_in` pattern, the only ones read at the next row.
fn acc_in_pattern_columns() -> Vec<usize> {
    let idx: Vec<usize> = (0..NUM_COLS).collect();
    let row: &BlockFmaCols<usize> = view(&idx);
    row.acc_in.fp32.pattern_columns()
}

impl<F: Field> BaseAir<F> for HiddenKWalkAir {
    fn width(&self) -> usize {
        NUM_HIDDEN_KWALK_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_KWALK_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mmas = self.shape.num_mmas();
        let mut values = F::zero_vec(self.height() * NUM_KWALK_SCHEDULE_COLS);
        for (q, row) in values.chunks_mut(NUM_KWALK_SCHEDULE_COLS).take(self.num_rows()).enumerate() {
            let (chain, t) = (q / mmas, q % mmas);
            let (r, c) = (chain / self.shape.n, chain % self.shape.n);
            let s: &mut KWalkScheduleCols<F> = view_mut(row);
            s.base = F::from_usize(WORDS_PER_MMA * t);
            s.a_stream = F::from_usize(self.shape.stream_a(r));
            s.b_stream = F::from_usize(self.shape.stream_b(c));
            s.c_index = F::from_usize(c);
            s.active = F::ONE;
            s.start = F::from_bool(t == 0);
            s.link = F::from_bool(t + 1 < mmas);
            s.end = F::from_bool(t + 1 == mmas);
        }
        Some(RowMajorMatrix::new(values, NUM_KWALK_SCHEDULE_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        acc_in_pattern_columns()
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

/// The 8 data words of 16 BF16 values: value 2w in the high half of word w.
fn pack<E: PrimeCharacteristicRing + Clone>(values: &[E]) -> Vec<E> {
    values.chunks(2).map(|v| v[0].clone() * E::from_u32(1 << 16) + v[1].clone()).collect()
}

impl<AB: InteractionBuilder> Air<AB> for HiddenKWalkAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row: &HiddenKWalkCols<AB::Var> = view(main.current_slice());
        let next: &HiddenKWalkCols<AB::Var> = view(main.next_slice());
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &KWalkScheduleCols<AB::Var> = view(&schedule);

        // acc = mma(acc, a_row[k:k+16], b_col[k:k+16]), per chain
        let io = eval_block_fma::<AB>(builder, &row.fma);
        builder.when(s.start).assert_zero(io.acc_in);
        builder.when_transition().when(s.link).assert_eq(fp32_pattern::<AB>(&next.fma.acc_in.fp32), io.acc_out.clone());

        // the operands are the data words base .. base+8 of a_rows[r] and of b_cols[c]
        for (stream, operands) in [(s.a_stream.into(), &io.a), (s.b_stream.into(), &io.b)] {
            for (w, word) in pack(operands).into_iter().enumerate() {
                let fields = [stream.clone(), s.base.into() + AB::Expr::from_usize(w), word];
                BUS.send(builder, fields, Count::bounded(s.active.into(), 1));
            }
        }
        // fp32_to_bf16_rne of the result of chain (r, c) is value c of the outputs of row r; or
        // the result itself, as its two halves
        let (out, hi, lo) = epilogue::eval_split::<AB>(builder, &row.epilogue, io.acc_out);
        let stream_c = s.a_stream.into() + AB::Expr::from_usize(self.shape.stream_c(0));
        if self.fp32 {
            let index = AB::Expr::from(s.c_index) * AB::Expr::TWO;
            BUS.send(builder, [stream_c.clone(), index.clone(), lo], Count::bounded(s.end.into(), 1));
            BUS.send(builder, [stream_c, index + AB::Expr::ONE, hi], Count::bounded(s.end.into(), 1));
        } else {
            BUS.send(builder, [stream_c, s.c_index.into(), out], Count::bounded(s.end.into(), 1));
        }
    }
}

// ---------------------------------------------------------------- witness

/// One K-walk row: the block FMA of `input` and the BF16 conversion of its result.
/// Returns the row and the FP32 result.
pub fn kwalk_row<F: PrimeField64>(input: &BlockFmaInput) -> Result<(Vec<F>, u32), OutOfScope> {
    let (fma, acc_out) = witness::row::<F>(input)?;
    let mut row = F::zero_vec(NUM_HIDDEN_KWALK_COLS);
    row[..NUM_COLS].copy_from_slice(&fma);
    let cols: &mut HiddenKWalkCols<F> = view_mut(&mut row);
    epilogue::fill(&mut cols.epilogue, acc_out);
    Ok((row, acc_out))
}

/// The K-walk rows of chains on the given operands: each chain from +0, MMA t on
/// operands [16t, 16t+16), then padding rows (zero operands, from +0) up to `height`.
/// Returns the trace and the FP32 result of every chain.
pub fn kwalk_trace<F: PrimeField64>(
    a_rows: &[&[u16]],
    b_cols: &[&[u16]],
    height: usize,
) -> Result<(RowMajorMatrix<F>, Vec<u32>), OutOfScope> {
    let mut values = Vec::with_capacity(height * NUM_HIDDEN_KWALK_COLS);
    let mut results = Vec::with_capacity(b_cols.len());
    for (a, b) in a_rows.iter().zip(b_cols) {
        let mut acc = 0;
        for t in 0..a.len() / NFMA {
            let k = t * NFMA;
            let input = BlockFmaInput { acc, a: a[k..k + NFMA].try_into().unwrap(), b: b[k..k + NFMA].try_into().unwrap() };
            let (row, acc_out) = kwalk_row::<F>(&input)?;
            values.extend(row);
            acc = acc_out;
        }
        results.push(acc);
    }
    let (pad, _) = kwalk_row::<F>(&witness::zero_input())?;
    while values.len() < height * NUM_HIDDEN_KWALK_COLS {
        values.extend_from_slice(&pad);
    }
    Ok((RowMajorMatrix::new(values, NUM_HIDDEN_KWALK_COLS), results))
}
