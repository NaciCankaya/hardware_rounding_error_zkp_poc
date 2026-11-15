//! K-walks with private operands and results: the PoC's `dot` (`poc/emu.py`), one per
//! output element of a GEMM, followed by the epilogue `fp32_to_bf16_rne`, or one per score of
//! FlashAttention (`fa2.rs`), whose FP32 result is the output.
//!
//! A K-walk, as the emulator's `tc_matmul_opt` runs it: start from a zero accumulator and
//! apply one MMA (on H100: one block FMA, `air::eval_block_fma`) per 16-wide slice of K, in
//! K order. The state after the last MMA is the result.
//!
//! The AIR runs chains, each K/16 rows, one after another (`Chain`). The operands and the
//! results leave on the permutation bus `BUS`, which carries the data of the opened messages
//! as (stream, index, value):
//!   * MMA t of a chain sends the 8 data words its operands `a[16t..16t+16]` and
//!     `b[16t..16t+16]` pack into, under their indices 8t .. 8t+8 of the chain's streams of a
//!     and b (a word holds two BF16 values, the first in the high half);
//!   * the last MMA of the chain sends the result as value `index` of the stream `out`
//!     (`Output`): converted to BF16 (`epilogue.rs`), or as FP32, its two halves.
//!
//! A GEMM run (`HiddenKWalkAir::gemm`) is M rows of A against N columns of B: M·N chains
//! (r, c), with streams r = row r of A, M + c = column c of B, M + N + r = the results of
//! row r, value c the chain's. The receiving side (`blake3_open::OpenAir`) receives every
//! operand word as often as chains send it, N times for a row of A and M times for a column
//! of B, and every result once. The bus is a multiset equality, so every received value
//! equals every value sent under the same pair.
//!
//! Constraints, with row q·K/16 + t = MMA t of chain q: `acc_in` of a chain's first row is
//! +0, and `acc_in` of MMA t + 1 is `acc_out` of MMA t. Rows after the last chain are
//! padding (block FMAs of zeros) and send nothing.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder, PermutationCheckBus};
use p3_matrix::dense::RowMajorMatrix;

use crate::air::{BlockFmaCols, NFMA, NUM_COLS, eval_block_fma};
use crate::cols::{view, view_mut};
use crate::decode::{OutOfScope, fp32_pattern};
use crate::epilogue::{self, EpilogueCols};
use crate::range::{self, checked_value};
use crate::stark::{HIDDEN_FRI, NUM_RANDOM_CODEWORDS};
use crate::witness::{self, BlockFmaInput};

/// The data of the opened messages, (stream, index, value), the streams and indices of a
/// statement's operation (`poc::Statement::uses`); the openings receive each message as
/// often as the operation's AIR sends it (`plan.rs`). A value is
///   * a word of two BF16 values, as a K-walk operand: the first in the high half (above);
///   * or 16-bit halves, little-endian: value i of a stream with w halves is the w messages
///     (stream, w·i + h, half h). A BF16 value is one, (stream, i, value); an FP32 value
///     two, its low half under 2i and its high half under 2i + 1, which an FP32 operand
///     (`decode::OperandCols`) has as `lo` and `hi.pattern`, and an FP32 result as its
///     `HalvesCols` (`send_fp32`); a soft record (`slices.SOFT`) is two values
///     (`plan::Part`), its BF16 probability p and its FP32 lane sum l.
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

/// A K-walk: the streams of its operands a and b, and the stream and index of its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chain {
    pub a: usize,
    pub b: usize,
    pub out: usize,
    pub index: usize,
}

/// What the last MMA of a chain sends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// `fp32_to_bf16_rne` of the result (`EpilogueCols`), one value: a GEMM's output.
    Bf16,
    /// The FP32 result as its two halves (`HalvesCols`, `send_fp32`): FlashAttention's score.
    Fp32,
}

/// Preprocessed columns of the K-walk AIR. Chain q is on rows q·K/16 .. (q+1)·K/16, its MMA
/// t on row q·K/16 + t; rows after the last chain are padding.
#[repr(C)]
pub struct KWalkScheduleCols<T> {
    /// 8t: the index of the first data word the row sends, in each input stream.
    pub base: T,
    /// The stream of the chain's a.
    pub a_stream: T,
    /// The stream of the chain's b.
    pub b_stream: T,
    /// The stream of the chain's result.
    pub out_stream: T,
    /// The index of the chain's result in its stream.
    pub out_index: T,
    /// 1 iff the row is an MMA, not padding: it sends its operands.
    pub active: T,
    /// 1 iff t = 0: the chain starts from +0.
    pub start: T,
    /// 1 iff the next row is MMA t + 1 of the same chain: it starts from this result.
    pub link: T,
    /// 1 iff t = K/16 − 1: the row sends the chain's result.
    pub end: T,
}

const NUM_KWALK_SCHEDULE_COLS: usize = size_of::<KWalkScheduleCols<u8>>();

/// One row of the K-walk AIR: a block FMA, and the conversion of its result for the bus
/// (`Output`), used on the last MMA of a chain.
#[repr(C)]
pub struct KWalkCols<T, O> {
    pub fma: BlockFmaCols<T>,
    pub out: O,
}

/// A row of a GEMM's K-walks: `fp32_to_bf16_rne(acc_out)`.
pub type HiddenKWalkCols<T> = KWalkCols<T, EpilogueCols<T>>;
/// A row of FlashAttention's scores: the FP32 result's halves.
pub type ScoreCols<T> = KWalkCols<T, HalvesCols<T>>;

pub const NUM_HIDDEN_KWALK_COLS: usize = size_of::<HiddenKWalkCols<u8>>();
pub const NUM_SCORE_COLS: usize = size_of::<ScoreCols<u8>>();

/// K-walks without public operands: they leave on the bus instead.
#[derive(Clone, Debug)]
pub struct HiddenKWalkAir {
    /// K.
    pub k: usize,
    pub chains: Vec<Chain>,
    pub output: Output,
}

impl HiddenKWalkAir {
    /// The M·N K-walks of a GEMM run, chain (r, c) as chain r·N + c.
    pub fn gemm(shape: Shape) -> Self {
        let chains = (0..shape.m)
            .flat_map(|r| (0..shape.n).map(move |c| Chain { a: shape.stream_a(r), b: shape.stream_b(c), out: shape.stream_c(r), index: c }))
            .collect();
        Self { k: shape.k, chains, output: Output::Bf16 }
    }

    pub fn num_mmas(&self) -> usize {
        self.k / NFMA
    }

    pub fn num_rows(&self) -> usize {
        self.chains.len() * self.num_mmas()
    }

    pub fn height(&self) -> usize {
        self.num_rows().max(MIN_HEIGHT).next_power_of_two()
    }

    fn width(&self) -> usize {
        match self.output {
            Output::Bf16 => NUM_HIDDEN_KWALK_COLS,
            Output::Fp32 => NUM_SCORE_COLS,
        }
    }

    /// One row: the block FMA of `input` and the conversion of its result. Returns the
    /// result.
    fn fill_row<F: PrimeField64>(&self, row: &mut [F], input: &BlockFmaInput) -> u32 {
        let (fma, acc_out) = witness::row::<F>(input);
        row[..NUM_COLS].copy_from_slice(&fma);
        match self.output {
            Output::Bf16 => {
                epilogue::fill(&mut view_mut::<F, HiddenKWalkCols<F>>(row).out, acc_out);
            }
            Output::Fp32 => fill_halves(&mut view_mut::<F, ScoreCols<F>>(row).out, acc_out),
        }
        acc_out
    }

    /// The trace of the chains on their operands a and b, each from +0, MMA t on operands
    /// [16t, 16t+16), then padding rows (zero operands, from +0). Returns the trace and the
    /// FP32 result of every chain.
    pub fn trace<F: PrimeField64>(&self, a: &[&[u16]], b: &[&[u16]]) -> (RowMajorMatrix<F>, Vec<u32>) {
        let w = self.width();
        let mut values = F::zero_vec(self.height() * w);
        let mut rows = values.chunks_mut(w);
        let mut results = Vec::with_capacity(a.len());
        for (a, b) in a.iter().zip(b) {
            let mut acc = 0;
            for t in 0..self.num_mmas() {
                let k = NFMA * t..NFMA * (t + 1);
                acc = self.fill_row(rows.next().unwrap(), &BlockFmaInput { acc, a: a[k.clone()].try_into().unwrap(), b: b[k].try_into().unwrap() });
            }
            results.push(acc);
        }
        for row in rows {
            self.fill_row(row, &witness::zero_input());
        }
        (RowMajorMatrix::new(values, w), results)
    }
}

/// Indices of the columns of the `acc_in` pattern, the only ones read at the next row.
pub fn acc_in_pattern_columns() -> Vec<usize> {
    let idx: Vec<usize> = (0..NUM_COLS).collect();
    let row: &BlockFmaCols<usize> = view(&idx);
    row.acc_in.fp32.pattern_columns()
}

impl<F: Field> BaseAir<F> for HiddenKWalkAir {
    fn width(&self) -> usize {
        HiddenKWalkAir::width(self)
    }

    fn preprocessed_width(&self) -> usize {
        NUM_KWALK_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mmas = self.num_mmas();
        let mut values = F::zero_vec(self.height() * NUM_KWALK_SCHEDULE_COLS);
        for (q, row) in values.chunks_mut(NUM_KWALK_SCHEDULE_COLS).take(self.num_rows()).enumerate() {
            let (chain, t) = (self.chains[q / mmas], q % mmas);
            let s: &mut KWalkScheduleCols<F> = view_mut(row);
            s.base = F::from_usize(WORDS_PER_MMA * t);
            (s.a_stream, s.b_stream) = (F::from_usize(chain.a), F::from_usize(chain.b));
            (s.out_stream, s.out_index) = (F::from_usize(chain.out), F::from_usize(chain.index));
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
pub fn pack<E: PrimeCharacteristicRing + Clone>(values: &[E]) -> Vec<E> {
    values.chunks(2).map(|v| v[0].clone() * E::from_u32(1 << 16) + v[1].clone()).collect()
}

impl<AB: InteractionBuilder> Air<AB> for HiddenKWalkAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let (row, next) = (main.current_slice(), main.next_slice());
        let (fma, next): (&BlockFmaCols<AB::Var>, &BlockFmaCols<AB::Var>) = (view(&row[..NUM_COLS]), view(&next[..NUM_COLS]));
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &KWalkScheduleCols<AB::Var> = view(&schedule);

        // acc = mma(acc, a[k:k+16], b[k:k+16]), per chain
        let io = eval_block_fma::<AB>(builder, fma);
        builder.when(s.start).assert_zero(io.acc_in);
        builder.when_transition().when(s.link).assert_eq(fp32_pattern::<AB>(&next.acc_in.fp32), io.acc_out.clone());

        // the operands are the data words base .. base+8 of a and of b
        for (stream, operands) in [(s.a_stream, &io.a), (s.b_stream, &io.b)] {
            for (w, word) in pack(operands).into_iter().enumerate() {
                let fields = [stream.into(), s.base.into() + AB::Expr::from_usize(w), word];
                BUS.send(builder, fields, Count::bounded(s.active.into(), 1));
            }
        }
        // the chain's result: fp32_to_bf16_rne of it, or its FP32 halves
        match self.output {
            Output::Bf16 => {
                let out = epilogue::eval::<AB>(builder, view(&row[NUM_COLS..]), io.acc_out);
                let fields = [s.out_stream.into(), s.out_index.into(), out];
                BUS.send(builder, fields, Count::bounded(s.end.into(), 1));
            }
            Output::Fp32 => {
                let halves = eval_halves::<AB>(builder, view(&row[NUM_COLS..]), io.acc_out);
                send_fp32::<AB>(builder, s.out_stream.into(), s.out_index.into(), halves, s.end.into());
            }
        }
    }
}

// ---------------------------------------------------------------- FP32 values on the bus

/// An FP32 value as `BUS` carries it: its two halves.
#[repr(C)]
pub struct HalvesCols<T> {
    /// Bits 0..16 of the pattern, one limb. **Proof helper**.
    pub lo: [T; 1],
    /// Bits 16..32 of the pattern, one limb. **Proof helper**.
    pub hi: [T; 1],
}

/// The halves [lo, hi] of an FP32 pattern `bits` < 2^32.
///
/// No wrap-around: hi · 2^16 + lo < 2^32.
pub fn eval_halves<AB: InteractionBuilder>(builder: &mut AB, c: &HalvesCols<AB::Var>, bits: AB::Expr) -> [AB::Expr; 2] {
    let lo = checked_value::<AB>(builder, &c.lo, 16);
    let hi = checked_value::<AB>(builder, &c.hi, 16);
    builder.assert_eq(bits, hi.clone() * AB::Expr::from_u32(1 << 16) + lo.clone());
    [lo, hi]
}

/// Sends an FP32 value, given as its halves [lo, hi], as value `index` of `stream`: half h
/// as (stream, 2·index + h), `count` times.
pub fn send_fp32<AB: InteractionBuilder>(builder: &mut AB, stream: AB::Expr, index: AB::Expr, halves: [AB::Expr; 2], count: AB::Expr) {
    for (h, half) in halves.into_iter().enumerate() {
        let fields = [stream.clone(), index.clone() * AB::Expr::TWO + AB::Expr::from_usize(h), half];
        BUS.send(builder, fields, Count::bounded(count.clone(), 1));
    }
}

pub fn fill_halves<F: Field>(c: &mut HalvesCols<F>, bits: u32) {
    range::fill(&mut c.lo, i64::from(bits & 0xFFFF));
    range::fill(&mut c.hi, i64::from(bits >> 16));
}
