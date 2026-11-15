//! FlashAttention-2's block FMAs for one query row (`fa2_row` of `poc/slices.py`), with
//! private operands and results (`hidden::BUS`): the scores and the value blocks.
//!
//! `fa2_score` (`score_air`), the score of key n for head h:
//!
//! ```text
//! s_n = dot(q_h, k_n)                  (`E.dot`: K = D = 128, 8 block FMAs from +0)
//! ```
//!
//! is the K-walk of `hidden.rs` with the FP32 result as its output: chain c, element c's, on
//! rows 8c .. 8c + 8, sends the data words of its query row and its key row as the GEMM's
//! K-walk sends a row of A and a column of B, each row under its own stream
//! (`score_streams`), and the last MMA sends the FP32 score, as its two halves, as value c
//! of stream 0.
//!
//! `fa2_value` (`ValueAir`), block b of head h: the contribution of its 16 keys to the D = 128
//! output accumulators, one row per dimension d (`fa2_value`, `tc.block_fma_batch`):
//!
//! ```text
//! O[d]      = O_in[d] · r      the block rescales: the first of a tile after the first
//!           = O_in[d]          it continues
//!           = +0               it is the first FlashAttention processes
//! acc[b][d] = block_fma(O[d], p[0..16], v[0..16][d])
//! ```
//!
//! with O_in = acc[prev_block(b)], r the rescale factor of tile b / 4 (`state`), p the
//! block's BF16 probabilities (`soft`'s p) and v the value rows of its keys. Tiles of 64 keys
//! are processed from the last to the first, the blocks of a tile in order (`slices.TILE`,
//! `BLOCK`, `prev_block`); the block's role and its keys are public, from m and b
//! (`ValueBlock`), and are preprocessed columns. A partial last block has fewer than 16
//! keys, whose products the emulator leaves out: the other operands are +0, zero terms.
//! The multiply is `fp32::eval_mul`, numpy's float32 product of `fa2_value`; the block FMA
//! `air::eval_block_fma` on the live accumulator O[d].
//!
//! Element c is rows Dc .. Dc + D. Each row sends the 16 p, which all D rows consume, and
//! its v[:, d], one value of each key's row; O_in[d] and r from the multiply's operands; and
//! acc[b][d], as halves. Every value goes under its stream and its index in its tensor
//! (`ValueBlock::streams`): a value row that the heads of a KV head read, and acc[b] that one
//! element writes and the next reads, is one value of the openings.
//!
//! Scope: every pattern of O_in, r, p and v. The block FMA takes every operand and every
//! accumulator (`decode::eval_acc`): a committed O_in is any pattern, O_in · r can be
//! subnormal or the default NaN (inf · 0). Out of scope: O_in[d] and r both NaN at a
//! rescaling block, whose product numpy takes from either one by its code path.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::air::{BlockFmaCols, NFMA, eval_block_fma};
use crate::cols::{view, view_mut};
use crate::decode::OutOfScope;
use crate::fp32::{self, MulCols};
use crate::gadgets::not;
use crate::hidden::{BUS, Chain, HalvesCols, HiddenKWalkAir, MIN_HEIGHT, Output, eval_halves, fill_halves, send_fp32};
use crate::layout::{BLOCK, TILE_BLOCKS, prev_block};
use crate::witness::{self, BlockFmaInput};

// ---------------------------------------------------------------- scores

/// The streams of the query row of head h and of the key row of position n for `fa2_score`
/// on a model with `heads` heads and `kv_heads` KV heads: 1 + h, and 1 + heads + kv_heads · n
/// + g for h's KV head g. The scores are stream 0.
pub fn score_streams(heads: usize, kv_heads: usize, h: usize, n: usize) -> (usize, usize) {
    (1 + h, 1 + heads + kv_heads * n + h / (heads / kv_heads))
}

/// `fa2_score` of elements, one K-walk each, from the streams of each one's query row and key
/// row (`score_streams`): the score of element c is value c of stream 0.
pub fn score_air(k: usize, streams: &[(usize, usize)]) -> HiddenKWalkAir {
    let chains = streams.iter().enumerate().map(|(c, &(a, b))| Chain { a, b, out: 0, index: c }).collect();
    HiddenKWalkAir { k, chains, output: Output::Fp32 }
}

// ---------------------------------------------------------------- the tensors

/// FlashAttention's tensors on `hidden::BUS`, for the value blocks and the softmax
/// (`fa2_state.rs`, `fa2_soft.rs`, `fa2_norm.rs`): a stream per tensor, every value under its
/// index in it, so that a value one element writes and another reads has one name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tensor {
    /// Head h's accumulators (`acc`): value d of block b under Db + d.
    Acc,
    /// Head h's probabilities (`soft`'s p): key n's under n.
    P,
    /// Head h's states (`state`): tile j's running max under 2j, its rescale factor under 2j + 1.
    State,
    /// KV head g's value rows: value d of position n under Dn + d.
    V,
    /// Head h's scores: key n's under n.
    Score,
    /// Head h's lane sums (`soft`'s l): key n's under n.
    L,
    /// The heads' outputs (`fa2_out`), one tensor: value d of head h under Dh + d.
    Out,
}

/// The stream of a tensor of head h (of KV head h for `V`; h = 0 for `Out`) on a model with
/// `heads` heads.
pub fn stream(heads: usize, tensor: Tensor, h: usize) -> usize {
    heads * tensor as usize + h
}

/// The softmax's factor c = softmax_scale · log2(e) for the head dimension d
/// (`slices.Dims.scale_log2`): fp32(1/sqrt(d)) times M_LOG2E in double, stored as float. Its
/// pattern, a public constant of `fa2_state.rs` and `fa2_soft.rs`.
pub fn scale_log2(d: usize) -> u32 {
    ((f64::from((1.0 / (d as f64).sqrt()) as f32) * std::f64::consts::LOG2_E) as f32).to_bits()
}

// ---------------------------------------------------------------- value blocks

/// A block of keys is one block FMA.
const _: () = assert!(BLOCK == NFMA);

/// Block b of head h as FlashAttention processes it (`fa2_row`), for a query row of m keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueBlock {
    /// The model's heads.
    pub heads: usize,
    pub h: usize,
    /// h's KV head.
    pub g: usize,
    pub b: usize,
    /// Its keys below m: 16, fewer in a partial last block.
    pub keys: usize,
    /// The block processed before it (`prev_block`), whose accumulators it continues; None
    /// for the first, which starts from +0.
    pub prev: Option<usize>,
    /// It is the first block of a tile after the first: it rescales the accumulators.
    pub rescale: bool,
}

impl ValueBlock {
    pub fn new(heads: usize, kv_heads: usize, m: usize, h: usize, b: usize) -> Self {
        let prev = prev_block(b, m);
        let rescale = prev.is_some() && b.is_multiple_of(TILE_BLOCKS);
        Self { heads, h, g: h / (heads / kv_heads), b, keys: (BLOCK * b + BLOCK).min(m) - BLOCK * b, prev, rescale }
    }

    /// The streams of head h's accumulators (`acc`), probabilities (`soft`'s p) and rescale
    /// factors (`state`), and of KV head g's value rows (`Tensor`).
    pub fn streams(&self) -> [usize; 4] {
        let s = |t, h| stream(self.heads, t, h);
        [s(Tensor::Acc, self.h), s(Tensor::P, self.h), s(Tensor::State, self.h), s(Tensor::V, self.g)]
    }

    /// The index of r in `state`: value 1 of tile b / 4 (`slices.fa2_state`).
    pub fn r_index(&self) -> usize {
        2 * (self.b / TILE_BLOCKS) + 1
    }
}

/// Preprocessed columns of `ValueAir`: the role of a row, dimension d of a block.
#[repr(C)]
pub struct ValueScheduleCols<T> {
    /// 1 iff the row is a dimension of an element, not padding.
    pub active: T,
    /// 1 iff the block is the first FlashAttention processes: O = +0.
    pub first: T,
    /// 1 iff the block rescales: O = O_in · r.
    pub rescale: T,
    /// Per key: 1 iff it is below m; the others are zero terms.
    pub key: [T; BLOCK],
    /// The stream of head h's accumulators (`ValueBlock::streams`).
    pub acc_stream: T,
    /// The stream of head h's probabilities.
    pub p_stream: T,
    /// The stream of head h's rescale factors.
    pub r_stream: T,
    /// The stream of KV head g's value rows.
    pub v_stream: T,
    /// The index of acc[b][d]: Db + d.
    pub out: T,
    /// The index of O_in[d]: D · prev + d.
    pub o_in: T,
    /// The index of the first key's p: 16b.
    pub p: T,
    /// The index of r.
    pub r: T,
    /// The index of the first key's v[d]: D · 16b + d.
    pub v: T,
}

const NUM_VALUE_SCHEDULE_COLS: usize = size_of::<ValueScheduleCols<u8>>();

/// One row of `ValueAir`: dimension d of a block.
#[repr(C)]
pub struct ValueCols<T> {
    /// O_in[d] · r (`O * F32(r)` in `fa2_value`). Its first operand is O_in[d] on every row of
    /// a block that reads it, its second r on a rescaling one (else 1.0, and the product
    /// unread).
    pub rescale: MulCols<T>,
    /// acc[b][d] = block_fma(O[d], p, v[:, d]), the operands a = p and b = v[:, d].
    pub fma: BlockFmaCols<T>,
    /// acc[b][d]'s halves.
    pub out: HalvesCols<T>,
}

pub const NUM_VALUE_COLS: usize = size_of::<ValueCols<u8>>();

/// r on the rows of a block that does not rescale: 1.0, unread.
const IDLE_R: u32 = 0x3F80_0000;

/// The opened inputs of a block: O_in (D values) unless it is the first, r if it rescales,
/// the p of its keys and their value rows.
pub struct ValueInputs<'a> {
    pub o_in: Option<&'a [u32]>,
    pub r: Option<u32>,
    pub p: &'a [u16],
    pub v: Vec<&'a [u16]>,
}

/// `fa2_value` of elements, D rows each.
#[derive(Clone, Debug)]
pub struct ValueAir {
    /// D, the head dimension.
    pub d: usize,
    pub blocks: Vec<ValueBlock>,
}

impl ValueAir {
    pub fn height(&self) -> usize {
        (self.blocks.len() * self.d).max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for the inputs of every block, and acc[b] of each.
    pub fn trace<F: Field>(&self, inputs: &[ValueInputs]) -> Result<(RowMajorMatrix<F>, Vec<Vec<u32>>), OutOfScope> {
        assert_eq!(inputs.len(), self.blocks.len());
        let mut values = F::zero_vec(self.height() * NUM_VALUE_COLS);
        let mut out = vec![Vec::with_capacity(self.d); inputs.len()];
        for (t, row) in values.chunks_mut(NUM_VALUE_COLS).enumerate() {
            let (c, d) = (t / self.d, t % self.d);
            let r: &mut ValueCols<F> = view_mut(row);
            let Some((blk, inp)) = self.blocks.get(c).zip(inputs.get(c)) else {
                fp32::fill_mul(&mut r.rescale, 0, IDLE_R)?;
                fill_halves(&mut r.out, witness::fill_row(&mut r.fma, &witness::zero_input()));
                continue;
            };
            // O = O_in · r, O_in, or +0
            let o_in = inp.o_in.map_or(0, |o| o[d]);
            let product = fp32::fill_mul(&mut r.rescale, o_in, inp.r.unwrap_or(IDLE_R))
                .map_err(|e| OutOfScope(format!("block {}, dimension {d}: O_in · r: {}", blk.b, e.0)))?;
            let acc = match (blk.prev, blk.rescale) {
                (None, _) => 0,
                (_, true) => product,
                _ => o_in,
            };
            // acc[b][d] = block_fma(O[d], p, v[:, d]), +0 for the keys above m
            let (mut a, mut b) = ([0; NFMA], [0; NFMA]);
            for i in 0..blk.keys {
                (a[i], b[i]) = (inp.p[i], inp.v[i][d]);
            }
            let acc_out = witness::fill_row(&mut r.fma, &BlockFmaInput { acc, a, b });
            fill_halves(&mut r.out, acc_out);
            out[c].push(acc_out);
        }
        Ok((RowMajorMatrix::new(values, NUM_VALUE_COLS), out))
    }
}

impl<F: Field> BaseAir<F> for ValueAir {
    fn width(&self) -> usize {
        NUM_VALUE_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_VALUE_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let d = self.d;
        let mut values = F::zero_vec(self.height() * NUM_VALUE_SCHEDULE_COLS);
        for (t, row) in values.chunks_mut(NUM_VALUE_SCHEDULE_COLS).take(self.blocks.len() * d).enumerate() {
            let (blk, dim) = (self.blocks[t / d], t % d);
            let s: &mut ValueScheduleCols<F> = view_mut(row);
            s.active = F::ONE;
            s.first = F::from_bool(blk.prev.is_none());
            s.rescale = F::from_bool(blk.rescale);
            for (i, key) in s.key.iter_mut().enumerate() {
                *key = F::from_bool(i < blk.keys);
            }
            let [acc, p, r, v] = blk.streams();
            (s.acc_stream, s.p_stream, s.r_stream, s.v_stream) = (F::from_usize(acc), F::from_usize(p), F::from_usize(r), F::from_usize(v));
            s.out = F::from_usize(d * blk.b + dim);
            s.o_in = F::from_usize(blk.prev.map_or(0, |pb| d * pb + dim));
            s.p = F::from_usize(BLOCK * blk.b);
            s.r = F::from_usize(blk.r_index());
            s.v = F::from_usize(d * BLOCK * blk.b + dim);
        }
        Some(RowMajorMatrix::new(values, NUM_VALUE_SCHEDULE_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: InteractionBuilder> Air<AB> for ValueAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row: &ValueCols<AB::Var> = view(main.current_slice());
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &ValueScheduleCols<AB::Var> = view(&schedule);

        // O = O_in · r if the block rescales, O_in if it continues, +0 if it is the first
        let (o_in, _, product) = fp32::eval_mul::<AB>(builder, &row.rescale);
        let io = eval_block_fma::<AB>(builder, &row.fma);
        let reads = AB::Expr::from(s.active) - s.first;
        builder.when(s.first).assert_zero(io.acc_in.clone());
        builder.when(s.rescale).assert_eq(io.acc_in.clone(), product);
        builder.when(reads.clone() - s.rescale).assert_eq(io.acc_in, o_in);
        send_fp32::<AB>(builder, s.acc_stream.into(), s.o_in.into(), row.rescale.a.halves().map(Into::into), reads);
        send_fp32::<AB>(builder, s.r_stream.into(), s.r.into(), row.rescale.b.halves().map(Into::into), s.rescale.into());

        // acc[b][d] = block_fma(O[d], p, v[:, d]): p of key i and value d of its row, +0 above m
        for i in 0..BLOCK {
            builder.when(not::<AB>(s.key[i])).assert_zero(io.a[i].clone());
            builder.when(not::<AB>(s.key[i])).assert_zero(io.b[i].clone());
            let p = [s.p_stream.into(), s.p.into() + AB::Expr::from_usize(i), io.a[i].clone()];
            BUS.send(builder, p, Count::bounded(s.key[i].into(), 1));
            let v = [s.v_stream.into(), s.v.into() + AB::Expr::from_usize(self.d * i), io.b[i].clone()];
            BUS.send(builder, v, Count::bounded(s.key[i].into(), 1));
        }
        let halves = eval_halves::<AB>(builder, &row.out, io.acc_out);
        send_fp32::<AB>(builder, s.acc_stream.into(), s.out.into(), halves, s.active.into());
    }
}
