//! Split-K GEMM outputs: a projection's output as cuBLAS computes it when it splits K, as it
//! does for `o_proj` (K = 4096) and `down_proj` (K = 9728) of Qwen3-4B at decode's small batch
//! sizes. On the H100 (0 of 1,622,458 sampled outputs of those runs differ; the test vectors,
//! `tests/gen_splitk_vectors.py`, recheck the outputs of 12 of them):
//!
//! ```text
//! chunks   c = ceil(ceil(K / s) / 64) · 64; chunk j = [j·c, min(j·c + c, K)), j = 0 .. s-1
//! partial  P_j = the K-walk over chunk j, from +0 (`hidden.rs`: block FMAs, truncating)
//! sum      S = ((P_0 + P_1) + P_2) ...           FP32 adds, round to nearest even, in chunk order
//! output   y[n] = fp32_to_bf16_rne(S)
//! ```
//!
//! s = 1 is today's GEMM element: one chain over all of K.
//!
//! **One statement per output, covering all its chunks** (and, as for every GEMM, a batch of
//! outputs of one projection per statement: `Op::Gemm`). The partials live in cuBLAS's split-K
//! workspace and are committed nowhere: R2 holds the BF16 output only. Chunk statements and a
//! reduction statement would need the partials in a commitment (a change of R2 and of the
//! prover's work on the GPU), or a private link between two statements' AIRs in one proof, which
//! bundles do not have (`bundle.rs`: each statement's AIR receives only from its own openings).
//! In one statement the partials never leave the AIR, and the openings are the GEMM's.
//!
//! **Openings: the GEMM's, unchanged** (`poc.rs`, `Statement::plan` of `Op::Gemm`): the input row
//! from its tensor of R2 (every data word received once per output), each weight row from W (row
//! -> tensor -> model), each output from its tensor of R2. Only the operation's AIR differs:
//! `SplitKAir` in place of `HiddenKWalkAir`, on the same bus streams (0 = the input row, 1 + c =
//! weight row c, 1 + N = the outputs). A job names a split-K batch as the GEMM batch it is, with
//! `"splits": s` (`job.rs`).
//!
//! **s and the chunk bounds are public.** s is a field of the statement (`Statement::splits`),
//! which the verifier takes from a public table per (shape, batch size), as it takes the
//! operation: the prover does not choose it. The bounds follow from K and s (`chunks`), and the
//! AIR has them in its preprocessed columns: where a chain starts from +0, where it ends, which
//! rows add. The verifier builds those columns from the statement, so a proof made with other
//! bounds or another s is one of other preprocessed columns and fails. A statement whose s
//! does not give s chunks of K (`chunks`) is malformed.
//!
//! **The AIR.** One row per MMA, as the K-walk's: output c's rows are its MMAs t = 0 .. K/16 - 1
//! in K order, each the block FMA of `air.rs`, unchanged, sending its operands as the K-walk
//! does. Only where a chain starts and ends differs from one chain over K. Each row also has
//! the partials' running sum before and after it (`sum_in`, `sum_out`), one FP32 add (`fma.rs`
//! with b = 1: fma(a, 1, c) = a + c, rounded once to nearest even), and the BF16 epilogue of
//! `sum_out` (`epilogue.rs`). The schedule's flags, per row:
//!
//! ```text
//! start   acc_in = +0                                  a chunk's first MMA
//! link    the next row's acc_in = acc_out              within a chunk
//! close   sum_out = acc_out                            chunk 0's last MMA:  S_0 = P_0
//! reduce  sum_out = fma(sum_in, 1, acc_out)            chunk j's last, j >= 1: S_j = S_(j-1) + P_j
//! pass    sum_out = sum_in                             chunk j's others, j >= 1
//! carry   the next row's sum_in = sum_out              the next row is in chunk >= 1 of the output
//! end     sends fp32_to_bf16_rne(sum_out) as output c  the output's last MMA
//! ```
//!
//! Off `reduce` the add idles on zeros, and `sum_in` and `sum_out` are 0 where nothing reads
//! them (`sum_in` is the row before's `sum_out` times `carry`, and 0 on the first row).
//!
//! **Cost against today's GEMM element** (`HiddenKWalkAir`, one chain over K): the same rows,
//! K/16 per output (256 for `o_proj`, 608 for `down_proj`), as the s - 1 adds sit on rows that
//! exist anyway; the same openings, so the same BLAKE3 compressions (1,786 for 4 `down_proj`
//! outputs); and on every row the add's columns and the two sums: 477 main columns in place of
//! 386 (+24%), 11 preprocessed in place of 8, 239 lookups in place of 193. The openings dominate
//! a proof: on 4 `down_proj` outputs (4,096 rows; 64 threads of an AMD EPYC 9654) a proof is
//! 11.54 MB in place of 11.36 (+1.6%) and takes 1.9-2.1 s, as one chain's does (1.9-2.5 s);
//! it verifies in 0.24 s, as one chain's (`tests/splitk.rs`: `cost`, `bench`). A narrower AIR
//! would put the adds in an AIR of their own, of s - 1 rows per output; a bundle has one
//! operation AIR per statement (`bundle.rs`), so that would change how bundles are built.
//!
//! Scope: the block FMA's (every BF16 input), and the add's: partials and their sums ±0 or
//! normal numbers. A chunk whose chain ends in ±inf (an overflow in its last block FMA: the
//! block FMA takes an infinite accumulator as zero), or a sum that overflows or is subnormal, is
//! out of scope (`OutOfScope`).

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::air::{BlockFmaCols, NFMA, eval_block_fma};
use crate::cols::{view, view_mut};
use crate::decode::{OutOfScope, fp32_pattern};
use crate::epilogue::{self, EpilogueCols};
use crate::fma::{self, FmaCols};
use crate::hidden::{BUS, CTA_K, MIN_HEIGHT};
use crate::witness::{self, BlockFmaInput};

/// 1.0 as an FP32 pattern: the add's factor.
pub const ONE: u32 = 0x3F80_0000;

/// Data words per MMA and operand: 16 BF16 values, 2 per word.
const WORDS_PER_MMA: usize = NFMA / 2;

/// The chunks of K for s splits, as cuBLAS cuts it (`splitk_check.py`'s `chunks`): ceil(K / s)
/// rounded up to a multiple of 64, the last chunk the rest. Fails unless that gives s chunks of
/// a K that is a positive multiple of 64.
pub fn chunks(k: usize, s: usize) -> Result<Vec<(usize, usize)>, String> {
    if s == 0 || k == 0 || !k.is_multiple_of(CTA_K) {
        return Err(format!("split-K over {s} chunks of K = {k}"));
    }
    let c = k.div_ceil(s).div_ceil(CTA_K) * CTA_K;
    let bounds: Vec<(usize, usize)> = (0..k).step_by(c).map(|lo| (lo, (lo + c).min(k))).collect();
    if bounds.len() != s {
        return Err(format!("K = {k} in chunks of {c} is {} chunks, not s = {s}", bounds.len()));
    }
    Ok(bounds)
}

/// One output: the FP32 partials of its chunks, their sum, and the sum in BF16.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    pub partials: Vec<u32>,
    pub sum: u32,
    pub bf16: u16,
}

/// N outputs of a split-K GEMM over K: each its chunks' chains from +0, the partials' adds in
/// chunk order, the BF16 rounding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitKAir {
    pub k: usize,
    pub n: usize,
    /// The chunks of K, in order: [lo, hi), multiples of 16, from 0 to K.
    pub chunks: Vec<(usize, usize)>,
}

/// Preprocessed columns. Output c's MMA t is row c·K/16 + t; rows after the last output are
/// padding (all 0).
#[repr(C)]
pub struct SplitKScheduleCols<T> {
    /// 8t: the index of the first data word the row sends, of the input row and of the weight row.
    pub base: T,
    /// 1 + c: the stream of weight row c.
    pub b_stream: T,
    /// c: the index of the output in the outputs' stream.
    pub c_index: T,
    /// 1 iff the row is an MMA: it sends its operands.
    pub active: T,
    pub start: T,
    pub link: T,
    pub close: T,
    pub reduce: T,
    pub pass: T,
    pub carry: T,
    pub end: T,
}

pub const NUM_SPLITK_SCHEDULE_COLS: usize = size_of::<SplitKScheduleCols<u8>>();

/// One row: an MMA of a chunk's chain, the partials' running sum, the add, the BF16 epilogue.
#[repr(C)]
pub struct SplitKCols<T> {
    /// The block FMA (`air.rs`).
    pub fma: BlockFmaCols<T>,
    /// The sum of the partials of the output's chunks before and after this row.
    pub sum_in: T,
    pub sum_out: T,
    /// fma(sum_in, 1, acc_out) on a `reduce` row, fma(0, 0, 0) elsewhere.
    pub add: FmaCols<T>,
    /// fp32_to_bf16_rne(sum_out), sent on the output's last row.
    pub epilogue: EpilogueCols<T>,
}

pub const NUM_SPLITK_COLS: usize = size_of::<SplitKCols<u8>>();

/// The row's flags (`SplitKScheduleCols`), from the chunks: output's MMA t.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Flags {
    start: bool,
    link: bool,
    close: bool,
    reduce: bool,
    pass: bool,
    carry: bool,
    end: bool,
}

impl SplitKAir {
    /// N outputs over K in the chunks of s splits (`chunks`).
    pub fn new(k: usize, n: usize, s: usize) -> Result<Self, String> {
        Self::with_chunks(k, n, chunks(k, s)?)
    }

    /// N outputs over K in the given chunks: contiguous from 0 to K, each a positive multiple of
    /// 16 values. Any such chunks: a prover's that are not the statement's give a proof of other
    /// preprocessed columns.
    pub fn with_chunks(k: usize, n: usize, chunks: Vec<(usize, usize)>) -> Result<Self, String> {
        let contiguous = chunks.first().is_some_and(|c| c.0 == 0) && chunks.last().is_some_and(|c| c.1 == k) && chunks.windows(2).all(|w| w[0].1 == w[1].0);
        if n == 0 || !contiguous || chunks.iter().any(|&(lo, hi)| hi <= lo || !lo.is_multiple_of(NFMA) || !hi.is_multiple_of(NFMA)) {
            return Err(format!("{n} outputs over K = {k} in chunks {chunks:?}"));
        }
        Ok(Self { k, n, chunks })
    }

    pub fn mmas(&self) -> usize {
        self.k / NFMA
    }

    pub fn num_rows(&self) -> usize {
        self.n * self.mmas()
    }

    pub fn height(&self) -> usize {
        self.num_rows().max(MIN_HEIGHT).next_power_of_two()
    }

    /// The stream of the outputs.
    pub fn stream_out(&self) -> usize {
        1 + self.n
    }

    /// The chunk of MMA t.
    fn chunk(&self, t: usize) -> usize {
        self.chunks.iter().position(|&(_, hi)| NFMA * t < hi).expect("an MMA of K")
    }

    /// The flags of MMA t of an output.
    fn flags(&self, t: usize) -> Flags {
        let (j, (lo, hi)) = (self.chunk(t), self.chunks[self.chunk(t)]);
        let last = NFMA * (t + 1) == hi;
        Flags {
            start: NFMA * t == lo,
            link: !last,
            close: j == 0 && last,
            reduce: j > 0 && last,
            pass: j > 0 && !last,
            carry: t + 1 < self.mmas() && self.chunk(t + 1) > 0,
            end: t + 1 == self.mmas(),
        }
    }

    /// The rows the flag of `pick` is set on, for every output: (row, output, MMA).
    pub fn rows_where(&self, pick: fn(&SplitKScheduleCols<bool>) -> bool) -> Vec<usize> {
        let mut out = vec![];
        for row in 0..self.num_rows() {
            let f = self.flags(row % self.mmas());
            let s = SplitKScheduleCols { base: false, b_stream: false, c_index: false, active: true, start: f.start, link: f.link, close: f.close, reduce: f.reduce, pass: f.pass, carry: f.carry, end: f.end };
            if pick(&s) {
                out.push(row);
            }
        }
        out
    }

    /// The trace on the input row `x` and the weight rows `rows` (one per output, K values each),
    /// and every output's partials, sum and BF16 value. Padding rows: a block FMA of zeros, sums
    /// 0, the add on zeros.
    pub fn trace<F: PrimeField64>(&self, x: &[u16], rows: &[&[u16]]) -> Result<(RowMajorMatrix<F>, Vec<Output>), OutOfScope> {
        assert!(x.len() == self.k && rows.len() == self.n && rows.iter().all(|r| r.len() == self.k), "{} weight rows of K = {}", rows.len(), self.k);
        let mut values = F::zero_vec(self.height() * NUM_SPLITK_COLS);
        let mut cells = values.chunks_mut(NUM_SPLITK_COLS);
        let mut outputs = Vec::with_capacity(self.n);
        for (c, w) in rows.iter().enumerate() {
            let (mut acc, mut sum, mut partials) = (0u32, 0u32, Vec::with_capacity(self.chunks.len()));
            for t in 0..self.mmas() {
                let f = self.flags(t);
                let row: &mut SplitKCols<F> = view_mut(cells.next().unwrap());
                let k = NFMA * t..NFMA * (t + 1);
                let input = BlockFmaInput { acc: if f.start { 0 } else { acc }, a: x[k.clone()].try_into().unwrap(), b: w[k].try_into().unwrap() };
                acc = witness::fill_row(&mut row.fma, &input)?;
                // the running sum: what the row before carries in (in chunks 1..), and what this
                // row makes of it
                let sum_in = if self.chunk(t) > 0 { sum } else { 0 };
                let at = |e: OutOfScope| OutOfScope(format!("output {c}, the partials' sum after chunk {}: {}", self.chunk(t), e.0));
                let added = fma::fill(&mut row.add, if f.reduce { sum_in } else { 0 }, if f.reduce { ONE } else { 0 }, if f.reduce { acc } else { 0 }).map_err(at)?;
                sum = if f.close { acc } else if f.reduce { added } else if f.pass { sum_in } else { 0 };
                (row.sum_in, row.sum_out) = (F::from_u32(sum_in), F::from_u32(sum));
                let bf16 = epilogue::fill(&mut row.epilogue, sum);
                if f.close || f.reduce {
                    partials.push(acc);
                }
                if f.end {
                    outputs.push(Output { partials: std::mem::take(&mut partials), sum, bf16 });
                }
            }
        }
        for cells in cells {
            let row: &mut SplitKCols<F> = view_mut(cells);
            witness::fill_row(&mut row.fma, &witness::zero_input())?;
            fma::fill(&mut row.add, 0, 0, 0)?;
            epilogue::fill(&mut row.epilogue, 0);
        }
        Ok((RowMajorMatrix::new(values, NUM_SPLITK_COLS), outputs))
    }
}

/// The columns read at the next row: the block FMA's `acc_in` pattern and `sum_in`.
fn next_row_columns() -> Vec<usize> {
    let idx: Vec<usize> = (0..NUM_SPLITK_COLS).collect();
    let row: &SplitKCols<usize> = view(&idx);
    let mut cols = row.fma.acc_in.fp32.pattern_columns();
    cols.push(row.sum_in);
    cols
}

impl<F: Field> BaseAir<F> for SplitKAir {
    fn width(&self) -> usize {
        NUM_SPLITK_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SPLITK_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_SPLITK_SCHEDULE_COLS);
        for (q, row) in values.chunks_mut(NUM_SPLITK_SCHEDULE_COLS).take(self.num_rows()).enumerate() {
            let (c, t) = (q / self.mmas(), q % self.mmas());
            let f = self.flags(t);
            let s: &mut SplitKScheduleCols<F> = view_mut(row);
            (s.base, s.b_stream, s.c_index, s.active) = (F::from_usize(WORDS_PER_MMA * t), F::from_usize(1 + c), F::from_usize(c), F::ONE);
            (s.start, s.link, s.close, s.reduce) = (F::from_bool(f.start), F::from_bool(f.link), F::from_bool(f.close), F::from_bool(f.reduce));
            (s.pass, s.carry, s.end) = (F::from_bool(f.pass), F::from_bool(f.carry), F::from_bool(f.end));
        }
        Some(RowMajorMatrix::new(values, NUM_SPLITK_SCHEDULE_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        next_row_columns()
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

/// The 8 data words of 16 BF16 values: value 2w in the high half of word w (as `hidden.rs`).
fn pack<E: PrimeCharacteristicRing + Clone>(values: &[E]) -> Vec<E> {
    values.chunks(2).map(|v| v[0].clone() * E::from_u32(1 << 16) + v[1].clone()).collect()
}

impl<AB: InteractionBuilder> Air<AB> for SplitKAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row: &SplitKCols<AB::Var> = view(main.current_slice());
        let next: &SplitKCols<AB::Var> = view(main.next_slice());
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &SplitKScheduleCols<AB::Var> = view(&schedule);

        // the chains: acc = mma(acc, x[k:k+16], w[k:k+16]), from +0 at every chunk's start
        let io = eval_block_fma::<AB>(builder, &row.fma);
        builder.when(s.start).assert_zero(io.acc_in);
        builder.when_transition().when(s.link).assert_eq(fp32_pattern::<AB>(&next.fma.acc_in.fp32), io.acc_out.clone());

        // the operands are the data words base .. base+8 of the input row and of weight row c
        for (stream, operands) in [(AB::Expr::ZERO, &io.a), (s.b_stream.into(), &io.b)] {
            for (w, word) in pack(operands).into_iter().enumerate() {
                let fields = [stream.clone(), s.base.into() + AB::Expr::from_usize(w), word];
                BUS.send(builder, fields, Count::bounded(s.active.into(), 1));
            }
        }

        // the partials' sum: S_0 = P_0 at chunk 0's end, S_j = fma(S_(j-1), 1, P_j) at chunk j's
        let ([a, b, c], added) = fma::eval::<AB>(builder, &row.add);
        builder.assert_eq(a, AB::Expr::from(row.sum_in) * s.reduce);
        builder.assert_eq(b, AB::Expr::from_u32(ONE) * s.reduce);
        builder.assert_eq(c, io.acc_out.clone() * s.reduce);
        let sum = io.acc_out * s.close + added * s.reduce + AB::Expr::from(row.sum_in) * s.pass;
        builder.assert_eq(row.sum_out, sum);
        builder.when_transition().assert_eq(next.sum_in, AB::Expr::from(row.sum_out) * s.carry);
        builder.when_first_row().assert_zero(row.sum_in);

        // fp32_to_bf16_rne of the sum is output c
        let out = epilogue::eval::<AB>(builder, &row.epilogue, row.sum_out.into());
        BUS.send(builder, [AB::Expr::from_usize(self.stream_out()), s.c_index.into(), out], Count::bounded(s.end.into(), 1));
    }
}

#[cfg(test)]
mod tests {
    //! The chunks, the schedule, an honest trace, and a witness per constraint of this AIR's own
    //! that holds every other one (`faults.rs`; the gadgets' constraints have their modules' tests).

    use std::collections::BTreeSet;

    use super::*;
    use crate::faults::breaks;
    use crate::stark::Val;

    #[test]
    fn chunks_of_the_model() {
        // splitk_check.py's chunks on the shapes and splits the H100 runs
        assert_eq!(chunks(4096, 2), Ok(vec![(0, 2048), (2048, 4096)]));
        assert_eq!(chunks(9728, 2), Ok(vec![(0, 4864), (4864, 9728)]));
        assert_eq!(chunks(9728, 3), Ok(vec![(0, 3264), (3264, 6528), (6528, 9728)]));
        assert_eq!(chunks(4096, 3), Ok(vec![(0, 1408), (1408, 2816), (2816, 4096)]));
        assert_eq!(chunks(4096, 1), Ok(vec![(0, 4096)]));
        // a last chunk of one K-tile, and of less than the others
        assert_eq!(chunks(320, 3), Ok(vec![(0, 128), (128, 256), (256, 320)]));
        assert_eq!(chunks(192, 3), Ok(vec![(0, 64), (64, 128), (128, 192)]));
        // too few chunks after the rounding, no chunk, a K that is no multiple of 64
        for (k, s) in [(64, 2), (128, 3), (256, 5), (4096, 0), (0, 1), (4000, 2)] {
            assert!(chunks(k, s).is_err(), "K = {k}, s = {s}");
        }
    }

    #[test]
    fn flags() {
        let air = SplitKAir::new(320, 2, 3).unwrap();
        assert_eq!((air.mmas(), air.num_rows()), (20, 40));
        // chunks of 8, 8 and 4 MMAs
        assert_eq!(air.rows_where(|s| s.start), vec![0, 8, 16, 20, 28, 36]);
        assert_eq!(air.rows_where(|s| s.close), vec![7, 27]);
        assert_eq!(air.rows_where(|s| s.reduce), vec![15, 19, 35, 39]);
        assert_eq!(air.rows_where(|s| s.end), vec![19, 39]);
        assert_eq!(air.rows_where(|s| s.carry).len(), 2 * 12);
        assert_eq!(air.rows_where(|s| s.pass).len(), 2 * 10);
        assert!(air.rows_where(|s| s.link).iter().all(|r| !air.rows_where(|s| s.close || s.reduce).contains(r)));
        assert!(SplitKAir::with_chunks(320, 1, vec![(0, 120), (120, 320)]).is_err());
        assert!(SplitKAir::with_chunks(320, 1, vec![(0, 128), (144, 320)]).is_err());
        assert!(SplitKAir::with_chunks(320, 0, vec![(0, 320)]).is_err());
    }

    /// The trace of small values holds every constraint, and its results are the chains' partials
    /// added in f32.
    #[test]
    fn honest_trace() {
        let air = SplitKAir::new(320, 2, 3).unwrap();
        let bf = |i: usize| [0x3F00u16, 0x3F80, 0xBE80, 0x3FC0, 0x4000, 0xBE00, 0x3E40][i % 7];
        let x: Vec<u16> = (0..320).map(bf).collect();
        let w: Vec<Vec<u16>> = (0..2).map(|c| (0..320).map(|i| bf(3 * i + c + 1)).collect()).collect();
        let (t, out) = air.trace::<Val>(&x, &w.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        assert!(breaks(&air, &t).nothing());
        for (o, w) in out.iter().zip(&w) {
            let p: Vec<u32> = air.chunks.iter().map(|&(lo, hi)| crate::hidden::kwalk_trace::<Val>(&[&x[lo..hi]], &[&w[lo..hi]], 1).unwrap().1[0]).collect();
            let sum = p.iter().skip(1).fold(f32::from_bits(p[0]), |s, &q| s + f32::from_bits(q));
            assert_eq!((&o.partials, o.sum, o.bf16), (&p, sum.to_bits(), epilogue::fp32_to_bf16_rne(sum.to_bits())));
        }
    }

    /// What a prover claims in place of a derived value, on one row each: the block FMA's
    /// accumulator, `sum_in`, the add's operands, `sum_out`.
    #[derive(Clone, Copy, Default)]
    struct Over {
        acc_in: Option<(usize, u32)>,
        sum_in: Option<(usize, u32)>,
        add: Option<(usize, [u32; 3])>,
        sum_out: Option<(usize, u32)>,
    }

    /// One output's rows as the constraints derive them, from the operands and the claims: one
    /// false value, everything after it fitted to it. With no claim it is `trace`.
    fn fill_over(air: &SplitKAir, x: &[u16], w: &[u16], o: &Over) -> RowMajorMatrix<Val> {
        let at = |c: Option<(usize, u32)>, t: usize| c.filter(|c| c.0 == t).map(|c| c.1);
        let mut values = Val::zero_vec(air.height() * NUM_SPLITK_COLS);
        let (mut acc, mut sum) = (0, 0);
        for (t, cells) in values.chunks_mut(NUM_SPLITK_COLS).enumerate() {
            let row: &mut SplitKCols<Val> = view_mut(cells);
            if t >= air.mmas() {
                witness::fill_row(&mut row.fma, &witness::zero_input()).unwrap();
                fma::fill(&mut row.add, 0, 0, 0).unwrap();
                epilogue::fill(&mut row.epilogue, 0);
                continue;
            }
            let f = air.flags(t);
            let k = NFMA * t..NFMA * (t + 1);
            let acc_in = at(o.acc_in, t).unwrap_or(if f.start { 0 } else { acc });
            acc = witness::fill_row(&mut row.fma, &BlockFmaInput { acc: acc_in, a: x[k.clone()].try_into().unwrap(), b: w[k].try_into().unwrap() }).unwrap();
            let sum_in = at(o.sum_in, t).unwrap_or(if air.chunk(t) > 0 { sum } else { 0 });
            let ops = o.add.filter(|c| c.0 == t).map(|c| c.1).unwrap_or(if f.reduce { [sum_in, ONE, acc] } else { [0; 3] });
            let added = fma::fill(&mut row.add, ops[0], ops[1], ops[2]).unwrap();
            sum = at(o.sum_out, t).unwrap_or(if f.close { acc } else if f.reduce { added } else if f.pass { sum_in } else { 0 });
            (row.sum_in, row.sum_out) = (Val::from_u32(sum_in), Val::from_u32(sum));
            epilogue::fill(&mut row.epilogue, sum);
        }
        RowMajorMatrix::new(values, NUM_SPLITK_COLS)
    }

    /// One output over K = 320 in chunks of 8, 8 and 4 MMAs: rows 0..8, 8..16, 16..20; chunk 0
    /// closes on row 7, chunks 1 and 2 add on rows 15 and 19.
    #[test]
    fn every_constraint_is_needed() {
        let air = SplitKAir::new(320, 1, 3).unwrap();
        let bf = |i: usize| [0x3F00u16, 0x3F80, 0xBE80, 0x3FC0, 0x4000, 0xBE00, 0x3E40][i % 7];
        let x: Vec<u16> = (0..320).map(bf).collect();
        let w: Vec<u16> = (0..320).map(|i| bf(3 * i + 1)).collect();
        let honest = fill_over(&air, &x, &w, &Over::default());
        let (trace, out) = air.trace::<Val>(&x, &[&w]).unwrap();
        assert_eq!(honest, trace);
        assert!(breaks(&air, &honest).nothing());
        let sum_in = |r: usize| view::<Val, SplitKCols<Val>>(&honest.values[r * NUM_SPLITK_COLS..(r + 1) * NUM_SPLITK_COLS]).sum_in.as_canonical_u64() as u32;
        let p = &out[0].partials;
        let d = Over::default();
        let cheats = [
            // chunk 1 continues chunk 0's chain: the single chain
            ("start", 8, Over { acc_in: Some((8, p[0])), ..d }),
            // a chain restarted inside a chunk
            ("link", 9, Over { acc_in: Some((10, 0)), ..d }),
            // the add on another running sum, factor, partial
            ("the add's a", 15, Over { add: Some((15, [p[0] ^ 1, ONE, p[1]])), ..d }),
            ("the add's b", 15, Over { add: Some((15, [p[0], 0x4000_0000, p[1]])), ..d }),
            ("the add's c", 15, Over { add: Some((15, [p[0], ONE, p[1] ^ 1])), ..d }),
            // a running sum changed inside a chunk, and on its way to the next row
            ("sum_out", 10, Over { sum_out: Some((10, sum_in(10) ^ 1)), ..d }),
            ("the carry", 11, Over { sum_in: Some((12, sum_in(12) ^ 1)), ..d }),
            ("the first sum_in", 0, Over { sum_in: Some((0, ONE)), ..d }),
        ];
        assert_eq!((sum_in(10), sum_in(15)), (p[0], p[0]));
        let mut hit = BTreeSet::new();
        for (name, row, over) in &cheats {
            let b = breaks(&air, &fill_over(&air, &x, &w, over));
            println!("{name}: {b:?}");
            hit.insert(b.one_constraint(*row));
        }
        assert_eq!(hit.len(), cheats.len(), "each cheat breaks a constraint of its own");
    }
}
