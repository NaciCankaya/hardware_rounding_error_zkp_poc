//! Elements of the sampled-replay PoC (`poc/slices.py`), against the PoC's commitments as
//! they are: the proof opens every input and output up to the public roots of W, R2, R1 and
//! R0 (`blake3_open.rs`).
//!
//! A statement is one operation of a layer on a list of elements. It can be proven alone
//! (`prove`), or with other statements of the token in one proof (`bundle.rs`), which is what
//! the command line does.
//!
//! ```text
//! Rms          rms2      = rmsnorm(res1, rms2.w)                       ("rms", l, 2)
//! Gemm(proj)   proj[n]   = bf16(dot(x, proj.w[n]))                     ("gemm", l, proj, n)
//!                          x = rms2 for gate and up, mul for down,
//!                              rms1 for q and k, fa2_out for o;
//!                          split-K (`Statement::splits` > 1): `splitk.rs`
//! Silu         silu[j]   = silu(gate[j])                               ("silu", l, j)
//! Mul          mul[j]    = bf16(silu[j] · up[j])                       ("mul", l, j)
//! Res          res2[j]   = bf16(res1[j] + down[j])                     ("res", l, 2, j)
//!                          the last layer's: value j of the token's hidden state in R1
//!
//! Embed        embed     = embed.w[tokens[t]]                          ("embed",)
//!                          tokens[t]: the token id in R1; the row at a private index
//!                          (`embed.rs`); layer 0's
//! FinalNorm    final_norm = rmsnorm(hidden[t], norm.w)                 ("final_norm",)
//!                          hidden[t]: the token's hidden state in R1; the last layer's
//! LmHead       logits[n] = bf16(dot(final_norm, embed.w[n]))           ("lm_head", n)
//!                          the last layer's
//!
//! Rms1         rms1      = rmsnorm(prev, rms1.w)                       ("rms", l, 1)
//!                          prev = res2 of layer l - 1, the embedding row for l = 0
//! QkNorm(q|k)  norm[h]   = rmsnorm(proj[h], norm.w), one head row      ("qk_norm", l, q|k, h)
//! GemmV        v[n]      = bf16(dot(rms1, v.w[n]))                     ("gemm", l, "v", n)
//!                          value n of the token's value rows in R1 (or R2)
//! Score(h)     score[n]  = dot(q_rope[h], key row n), FP32             ("fa2_score", l, h, n)
//!                          the key rows of positions n in R1, or in R0 if cached (or R2)
//! Res1         res1[j]   = bf16(prev[j] + o_proj[j])                   ("res", l, 1, j)
//! Rope(q|k)    rope[j]   = bf16(bf16(x[j]·cos) + bf16(x[j']·sin))      ("rope", l, q|k, j)
//!                          `rope.rs`; the keys' outputs are in R1 (or R2)
//! State(h)     state[t]  = (max, rescale factor) of tile t             ("fa2_state", l, h, t)
//! Soft(h)      soft[n]   = (probability, lane sum) of key n            ("fa2_soft", l, h, n)
//! Value(h)     acc[b]    = the accumulator after block b               ("fa2_value", l, h, b)
//!                          the value rows of its keys in R1, or in R0 if cached (or R2)
//! Norm         out[h]    = bf16(acc[h] · rcp(sum[h])), one head row     ("fa2_norm", l, h)
//!                          `state.rs`, `soft.rs`, `value.rs`, `norm.rs`
//!
//! A column of a generated batch (`Statement::column`, `poc/decode_column.py`) whose decode step
//! runs FlashAttention's split-KV kernel: State, Soft and Value on 128-key tiles within their
//! split (`splitkv.rs`), no Norm, and
//! End(h)       o[s], lse[s] of split s                                 ("fa2_end" | "fa2_lse", l, h, s)
//! Weights      weight[h] = the combine's weights of head h's splits    ("fa2_weights", l, h)
//! Combine      out[h]    = bf16(Σ_s weight[s] · o[s]), one head row     ("fa2_combine", l, h)
//!                          `splitkv.rs`, `combine.rs`
//! ```
//!
//! and in a column the LM head runs on (`Column::head`), the next token:
//!
//! ```text
//! Argmax       tokens[t + 1] = first index of the maximum of logits    ("argmax",)
//!                          `argmax.rs`; the token id of the next position in R1; the last layer's
//! ```
//!
//! and for every sequence, prefill's or a generated batch's, the binding of its token ids to the
//! client's commitment T of them (`bind.rs`): R1's token section opened from R1, the same words
//! from T, a third flat commitment whose root and key commitment round one publishes
//! (`Statement::t_root`); no R2, no W:
//!
//! ```text
//! Tokens       T[j] = R1.tokens[j], every word of R1's token section       ("tokens",)
//! ```
//!
//! Statement: for public roots and key commitments of W and R2 (the challenged token's),
//! a layer, an operation and its elements, there are keys, tensors and paths such that the
//! relation holds on the committed values. The tensors of R2 hang under the token's root
//! (tensor -> token), the weight rows under W's (row -> tensor -> model); a weight vector
//! (rms2.w) is its own tensor digest. GemmV, Score, Rope(k) and Value also take the roots and
//! key commitments of R1 (the request's round one) and, with a cached context, R0: flat
//! commitments, one message each, whose chunks hang under the root directly. They take the
//! token's position, the request's tokens and the context's length, which place the rows. In
//! the protocol variant without the key and value rows in round one (`Dims::kv_rows`), they are
//! the token's in R2 instead, one tensor per layer, KV head and kind, of the positions up to the
//! token's (`R2::Key`, `R2::Val`), and there is no cached context.
//! So do Embed, FinalNorm and the last layer's Res, which read the token's id and write and
//! read its last hidden state there; the three have no layer of their own, and take the one
//! whose elements they follow (layer 0 for Embed, the last for the others).
//!
//! A layer-0 spot check (`poc/layer0.py`) is the elements of its token that compute its
//! layer-0 key and value rows from its token id: Embed, Rms1, Gemm(k), GemmV, QkNorm(k) and
//! Rope(k) of layer 0 (`Statement::layer0`). What they hand one another is not in R2 (the token
//! need not be challenged) but in a commitment of the check's own, in R2's place: the four
//! tensors embed, rms1, k_proj and k_norm (`slices.l0_groups`). Its root is the prover's, chosen
//! after the challenge; every element of the check is proven against it, so it only binds what
//! one element writes to what another reads. The keys' and values' rows are R1's, and W's is the
//! model's: those roots are the verifier's.
//!
//! Each operation has its AIR, which sends the values it reads and writes on `hidden::BUS`
//! as (stream, index, value); `OpenAir` receives them in the opened chunks. The prover's
//! witness is what the elements' openings give (`Opened`): the keys, the opened chunks of
//! each message with the siblings on their paths, and the weight rows.
//!
//! A column of a generated batch differs from a prefill token in what the batch's public shape
//! gives (`Column`): the forward's row count, which RMSNorm's and QK-norm's tree depends on;
//! one more token id in R1 than positions (the last generated token); no logits in R2 where the
//! LM head does not run; and in a decode step with split-KV, the split schedule (NS splits of
//! 128-key tiles, sized from the batch's longest row) and R2's tensors of the splits' ends and
//! the combine's weights (per head row, after the token's other tensors: `slices.r2_groups` as
//! `decode_column.r2_groups` extends it). A GEMM's split-K (`Statement::splits`) is the
//! measured table's for the forward's rows.
//!
//! RMSNorm's sum over fewer than 16 tensor rows (the forward's rows, times the heads for
//! QK-norm) takes another reduction tree in PyTorch: a column's Rms, Rms1, FinalNorm and QkNorm
//! then run `rmsnorm_tree.rs`'s AIR for that row count (`Statement::small_tree`), which the
//! column's public rows give. From 16 rows on, and for every prefill token, they run
//! `rmsnorm.rs`'s; a prefill token of fewer than 16 tokens is out of scope.

use std::collections::BTreeMap;
use std::fmt;

use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;
use serde::Deserialize;

use crate::argmax::{self, ArgmaxAir};
use crate::bind::{self, BindAir};
use crate::b3tree::{Compression, Cv, Message, cv_of};
use crate::bf16_add::{self, Bf16AddCols};
use crate::b3tree::{BLOCK_BYTES, CHUNK_BYTES};
use crate::blake3_open::{Builder, Chunk, EXTERNAL, OpenAir, WordRange, chunks_of};
use crate::cols::{view, view_mut};
use crate::combine::{self, CombineOutAir, CombineWeightsAir, HeadRow, OutRow};
use crate::decode::OutOfScope;
use crate::embed::{self, EmbedAir, ID_STREAM, ROW_STREAM};
use crate::epilogue::{self, EpilogueCols, fp32_to_bf16_rne};
use crate::fp32::{self, MulCols};
use crate::hidden::{self, BUS, HiddenKWalkAir, MIN_HEIGHT, Shape};
use crate::norm::{self, NormAir};
use crate::rmsnorm::{self, HiddenRmsNormAir, RmsNormWitness, STREAM_W, STREAM_X, STREAM_Y};
use crate::rmsnorm_tree::{self, RmsNormTreeAir};
use crate::rope::{self, RopeAir, RopeRow};
use crate::silu::silu;
use crate::soft::{self, SoftAir};
use crate::splitk::SplitKAir;
use crate::splitkv::{self, SPLIT_TILE, Split, SplitEndAir, SplitSoftAir, SplitStateAir, SplitValueAir};
use crate::stark::{self, FriChoice, HiddenProof, HidingConfig, Val};
use crate::state::{StateAir, TILE, Tile};
use crate::table::SILU;
use crate::value::{self, Block, STREAM_R0, STREAM_R1, ValueAir};

/// BF16 values per chunk.
const CHUNK_VALUES: usize = 512;

/// RMSNorm's sum is one warp's tree (`rmsnorm.rs`) from this many tokens on: PyTorch's
/// reduce_kernel then has blocks of 16 rows of 32 threads. Below, a block's threads per row
/// depend on the rows (`rmsnorm_tree.rs`).
pub const RMS_MIN_TOKENS: usize = 16;

/// The model's shapes (`slices.Dims`), and where the key and value rows are committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct Dims {
    pub layers: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// The rows of the embedding, and the logits.
    pub vocab: usize,
    /// R2 holds the key and value rows the token reads (`r2_groups(kv_rows=True)`): the
    /// protocol variant without them in R1 (`r1_kv: False`).
    pub kv_rows: bool,
    /// The LM head reads the embedding's weight `embed.w` (Qwen3-4B); false: its own `lm_head.w`, the
    /// last tensor of W (Qwen3-32B). A job file without it is tied.
    #[serde(default = "tied")]
    pub tied: bool,
}

fn tied() -> bool {
    true
}

pub const QWEN3_4B: Dims = Dims { layers: 36, hidden: 2560, ffn: 9728, heads: 32, kv_heads: 8, head_dim: 128, vocab: 151_936, kv_rows: false, tied: true };

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    Gate,
    Up,
    Down,
    Q,
    K,
    O,
}

/// The query or the key side of QK-norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qk {
    Q,
    K,
}

/// A tensor of R2 that a layer's elements read or write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum R2 {
    /// The layer's input: res2 of the layer before, the embedding row for layer 0.
    Prev,
    Rms1,
    QProj,
    KProj,
    QNorm,
    KNorm,
    QRope,
    /// FlashAttention's scores of a head: one FP32 value per key.
    Score(usize),
    /// FlashAttention's states of a head: the running maximum and the rescale factor, two FP32
    /// values per 64-key tile.
    State(usize),
    /// FlashAttention's entries of a head: per key, the BF16 probability and the FP32 running sum
    /// of its lane.
    Soft(usize),
    /// FlashAttention's output accumulators of a head after each 16-key block: one FP32 value per
    /// value of a head row.
    Acc(usize),
    Fa2Out,
    OProj,
    Res1,
    Rms2,
    Gate,
    Up,
    Silu,
    Mul,
    Down,
    Res2,
    /// The token's: not of a layer.
    FinalNorm,
    Logits,
    /// The key rows of a KV head of the layer, of positions 0..=t: in R2 only without them in R1
    /// (`Dims::kv_rows`), before the layers.
    Key(usize),
    /// The value rows of a KV head of the layer, likewise.
    Val(usize),
    /// FlashAttention's split-KV kernel, per head (a decode column's, `Column::kv_split`): the
    /// splits' outputs o (NS × D FP32 values), their log-sum-exps (NS) and the combine's
    /// weights (NS).
    SplitO(usize),
    Lse(usize),
    Weight(usize),
}

/// A tensor of W in a layer, or of none (`Norm`, `Embed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
    Rms1,
    Rms2,
    QNorm,
    KNorm,
    /// norm.w, the final norm's weight.
    Norm,
    /// embed.w, the embedding's weight, and the LM head's when `Dims::tied`.
    Embed,
    /// lm_head.w, the LM head's own weight (`Dims::tied` false).
    LmHead,
}

impl Proj {
    pub fn w(self) -> W {
        match self {
            Self::Gate => W::Gate,
            Self::Up => W::Up,
            Self::Down => W::Down,
            Self::Q => W::Q,
            Self::K => W::K,
            Self::O => W::O,
        }
    }

    /// The tensors of R2 with the input row and the outputs.
    pub fn io(self) -> (R2, R2) {
        match self {
            Self::Gate => (R2::Rms2, R2::Gate),
            Self::Up => (R2::Rms2, R2::Up),
            Self::Down => (R2::Mul, R2::Down),
            Self::Q => (R2::Rms1, R2::QProj),
            Self::K => (R2::Rms1, R2::KProj),
            Self::O => (R2::Fa2Out, R2::OProj),
        }
    }
}

impl Qk {
    /// The tensors of R2 with the head rows before and after the norm, and the weight.
    pub fn io(self) -> (R2, R2, W) {
        match self {
            Self::Q => (R2::QProj, R2::QNorm, W::QNorm),
            Self::K => (R2::KProj, R2::KNorm, W::KNorm),
        }
    }

    pub fn heads(self, d: &Dims) -> usize {
        match self {
            Self::Q => d.heads,
            Self::K => d.kv_heads,
        }
    }
}

impl R2 {
    /// The name of the tensor for layer l (`slices.r2_groups`).
    pub fn name(self, l: usize) -> String {
        let short = match self {
            Self::Prev if l == 0 => return "embed".into(),
            Self::Prev => return format!("L{}/res2", l - 1),
            Self::Rms1 => "rms1",
            Self::QProj => "q_proj",
            Self::KProj => "k_proj",
            Self::QNorm => "q_norm",
            Self::KNorm => "k_norm",
            Self::QRope => "q_rope",
            Self::Score(h) => return format!("L{l}/fa2/{h}/score"),
            Self::State(h) => return format!("L{l}/fa2/{h}/state"),
            Self::Soft(h) => return format!("L{l}/fa2/{h}/soft"),
            Self::Acc(h) => return format!("L{l}/fa2/{h}/acc"),
            Self::Fa2Out => "fa2_out",
            Self::OProj => "o_proj",
            Self::Res1 => "res1",
            Self::Rms2 => "rms2",
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Silu => "silu",
            Self::Mul => "mul",
            Self::Down => "down",
            Self::Res2 => "res2",
            Self::FinalNorm => return "final_norm".into(),
            Self::Logits => return "logits".into(),
            Self::Key(g) => return format!("k/{l}/{g}"),
            Self::Val(g) => return format!("v/{l}/{g}"),
            Self::SplitO(h) => return format!("L{l}/fa2/{h}/o"),
            Self::Lse(h) => return format!("L{l}/fa2/{h}/lse"),
            Self::Weight(h) => return format!("L{l}/fa2/{h}/weight"),
        };
        format!("L{l}/{short}")
    }
}

impl W {
    /// The name of the tensor in layer l (`slices.w_groups`).
    pub fn name(self, l: usize) -> String {
        let short = match self {
            Self::Q => "q.w",
            Self::K => "k.w",
            Self::V => "v.w",
            Self::O => "o.w",
            Self::Gate => "gate.w",
            Self::Up => "up.w",
            Self::Down => "down.w",
            Self::Rms1 => "rms1.w",
            Self::Rms2 => "rms2.w",
            Self::QNorm => "q_norm.w",
            Self::KNorm => "k_norm.w",
            Self::Norm => return "norm.w".into(),
            Self::Embed => return "embed.w".into(),
            Self::LmHead => return "lm_head.w".into(),
        };
        format!("L{l}/{short}")
    }
}

impl Dims {
    /// Tensors of W (`slices.w_groups`).
    pub fn w_groups(&self) -> usize {
        11 * self.layers + 2 + usize::from(!self.tied)
    }

    /// The LM head's weight: `embed.w` when tied, else `lm_head.w`.
    pub fn lm_head(&self) -> W {
        if self.tied { W::Embed } else { W::LmHead }
    }

    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub fn w_index(&self, layer: usize, w: W) -> usize {
        let i = match w {
            W::Norm => return 11 * self.layers,
            W::Embed => return 11 * self.layers + 1,
            W::LmHead => return 11 * self.layers + 2,
            W::Q => 0,
            W::K => 1,
            W::V => 2,
            W::O => 3,
            W::Gate => 4,
            W::Up => 5,
            W::Down => 6,
            W::Rms1 => 7,
            W::Rms2 => 8,
            W::QNorm => 9,
            W::KNorm => 10,
        };
        11 * layer + i
    }

    /// (rows, values per row) of a tensor of W.
    pub fn w_shape(&self, w: W) -> (usize, usize) {
        match w {
            W::Gate | W::Up => (self.ffn, self.hidden),
            W::Down => (self.hidden, self.ffn),
            W::Q => (self.q_dim(), self.hidden),
            W::K | W::V => (self.kv_dim(), self.hidden),
            W::O => (self.hidden, self.q_dim()),
            W::Rms1 | W::Rms2 | W::Norm => (1, self.hidden),
            W::QNorm | W::KNorm => (1, self.head_dim),
            W::Embed | W::LmHead => (self.vocab, self.hidden),
        }
    }

    fn r2_per_layer(&self) -> usize {
        16 + 4 * self.heads
    }

    /// The key and value rows in R2, before the layers: one tensor per layer, KV head and
    /// kind.
    fn r2_kv(&self) -> usize {
        if self.kv_rows { 2 * self.layers * self.kv_heads } else { 0 }
    }

    /// Tensors of R2 (`slices.r2_groups`): embed, the key and value rows, the layers (the
    /// last without res2), final_norm and logits.
    pub fn r2_groups(&self) -> usize {
        self.r2_kv() + self.layers * self.r2_per_layer() + 2
    }

    pub fn r2_index(&self, layer: usize, g: R2) -> usize {
        let first = 1 + self.r2_kv() + self.r2_per_layer() * layer;
        let after = first + 6 + 4 * self.heads; // the tensors after the heads' FA2 groups
        match g {
            R2::Prev if layer == 0 => 0,
            R2::Prev => self.r2_index(layer - 1, R2::Res2),
            R2::Rms1 => first,
            R2::QProj => first + 1,
            R2::KProj => first + 2,
            R2::QNorm => first + 3,
            R2::KNorm => first + 4,
            R2::QRope => first + 5,
            R2::Score(h) => first + 6 + 4 * h,
            R2::State(h) => first + 8 + 4 * h,
            R2::Soft(h) => first + 7 + 4 * h,
            R2::Acc(h) => first + 9 + 4 * h,
            R2::Fa2Out => after,
            R2::OProj => after + 1,
            R2::Res1 => after + 2,
            R2::Rms2 => after + 3,
            R2::Gate => after + 4,
            R2::Up => after + 5,
            R2::Silu => after + 6,
            R2::Mul => after + 7,
            R2::Down => after + 8,
            R2::Res2 => after + 9,
            R2::FinalNorm => self.r2_groups() - 2,
            R2::Logits => self.r2_groups() - 1,
            R2::Key(g) => 1 + 2 * (self.kv_heads * layer + g),
            R2::Val(g) => 2 + 2 * (self.kv_heads * layer + g),
            R2::SplitO(_) | R2::Lse(_) | R2::Weight(_) => unreachable!("a split-KV tensor is a decode column's (Statement::r2_index)"),
        }
    }

    /// The BF16 values of a tensor of R2; 0 for a tensor of other values (`r2_bytes`).
    pub fn r2_values(&self, g: R2) -> usize {
        match g {
            R2::Score(_) | R2::State(_) | R2::Soft(_) | R2::Acc(_) | R2::Key(_) | R2::Val(_) | R2::SplitO(_) | R2::Lse(_) | R2::Weight(_) => 0,
            R2::Gate | R2::Up | R2::Silu | R2::Mul => self.ffn,
            R2::Prev | R2::Rms1 | R2::OProj | R2::Res1 | R2::Rms2 | R2::Down | R2::Res2 | R2::FinalNorm => self.hidden,
            R2::Logits => self.vocab,
            R2::QProj | R2::QNorm | R2::QRope | R2::Fa2Out => self.q_dim(),
            R2::KProj | R2::KNorm => self.kv_dim(),
        }
    }

    /// The bytes of a tensor of R2 of a token with `keys` keys (its position + 1).
    pub fn r2_bytes(&self, g: R2, keys: usize) -> usize {
        match g {
            R2::Score(_) => 4 * keys,
            R2::State(_) => 8 * keys.div_ceil(TILE),
            R2::Soft(_) => 6 * keys,
            R2::Acc(_) => 4 * self.head_dim * keys.div_ceil(norm::BLOCK),
            R2::Key(_) | R2::Val(_) => 2 * self.head_dim * keys,
            R2::SplitO(_) | R2::Lse(_) | R2::Weight(_) => unreachable!("a split-KV tensor's size is its column's (Statement::bytes)"),
            g => 2 * self.r2_values(g),
        }
    }

    /// The softmax scale 1 / sqrt(head_dim), an FP32 pattern (`decode_column.Column.scale`).
    pub fn softmax_scale(&self) -> u32 {
        ((1.0 / (self.head_dim as f64).sqrt()) as f32).to_bits()
    }

    /// FlashAttention's c = softmax scale · log2(e), an FP32 pattern (`slices.Dims.scale_log2`):
    /// 1 / sqrt(head_dim) as a float, times log2(e) in double, as a float.
    pub fn scale_log2(&self) -> u32 {
        ((f64::from((1.0 / (self.head_dim as f64).sqrt()) as f32) * std::f64::consts::LOG2_E) as f32).to_bits()
    }

    /// The KV head whose key and value rows a head reads.
    pub fn kv_group(&self, head: usize) -> usize {
        head / (self.heads / self.kv_heads)
    }

    /// The bytes of a round-one message of `tokens` tokens (`r1.segments`): the token ids, padded
    /// to whole chunks, the last hidden states, and with `kv` every layer's key and value rows.
    pub fn flat_bytes(&self, tokens: usize, kv: bool) -> usize {
        self.flat_bytes_of(tokens, tokens, kv)
    }

    /// `flat_bytes` of a message with `ids` token ids (a generated sequence commits one more id
    /// than it has positions: `r1.segments`' n_tokens).
    pub fn flat_bytes_of(&self, ids: usize, tokens: usize, kv: bool) -> usize {
        self.flat_hidden(ids) + 2 * self.hidden * tokens + if kv { 4 * self.kv_dim() * tokens * self.layers } else { 0 }
    }

    /// The byte offset of the last hidden states in a round-one message of `tokens` tokens:
    /// after the token ids (uint32), padded to whole chunks.
    pub fn flat_hidden(&self, tokens: usize) -> usize {
        CHUNK_BYTES * (4 * tokens).div_ceil(CHUNK_BYTES)
    }

    /// The byte offset, in a round-one message of `tokens` tokens, of the key (or value) row of
    /// KV head `group` at position `pos` of layer `layer` (`r1.leaf_range`).
    pub fn flat_kv_offset(&self, tokens: usize, layer: usize, value: bool, pos: usize, group: usize) -> usize {
        self.flat_kv_offset_of(tokens, tokens, layer, value, pos, group)
    }

    /// `flat_kv_offset` in a message with `ids` token ids (`flat_bytes_of`).
    pub fn flat_kv_offset_of(&self, ids: usize, tokens: usize, layer: usize, value: bool, pos: usize, group: usize) -> usize {
        let segment = 2 * self.kv_dim() * tokens;
        self.flat_bytes_of(ids, tokens, false) + (2 * layer + usize::from(value)) * segment + 2 * self.kv_dim() * pos + 2 * self.head_dim * group
    }
}

/// An operation and its elements, which are distinct.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    /// ("rms", l, 2)
    Rms,
    /// ("rms", l, 1)
    Rms1,
    Gemm(Proj, Vec<usize>),
    Silu(Vec<usize>),
    Mul(Vec<usize>),
    /// ("res", l, 2, j)
    Res(Vec<usize>),
    /// ("res", l, 1, j)
    Res1(Vec<usize>),
    /// ("qk_norm", l, which, head): one head row per statement.
    QkNorm(Qk, Vec<usize>),
    /// ("gemm", l, "v", n): the outputs are this token's value rows in R1.
    GemmV(Vec<usize>),
    /// ("fa2_score", l, head, key): the head's query row against the key rows in R1 or R0.
    Score(usize, Vec<usize>),
    /// ("rope", l, which, j): value j of the rotated rows; the keys' are the token's key rows in R1.
    Rope(Qk, Vec<usize>),
    /// ("fa2_state", l, head, tile): the running maximum and the rescale factor after a tile.
    State(usize, Vec<usize>),
    /// ("fa2_soft", l, head, key): a key's probability and its lane's running sum.
    Soft(usize, Vec<usize>),
    /// ("fa2_norm", l, head): a head's outputs, its final accumulators over the softmax sum.
    Norm(Vec<usize>),
    /// ("fa2_value", l, head, block): the head's accumulators after a block of 16 keys, whose
    /// value rows are in R1 or R0.
    Value(usize, Vec<usize>),
    /// ("embed",): the token's embedding row, at the private index of its token id in R1.
    Embed,
    /// ("final_norm",): RMSNorm of the token's hidden state in R1.
    FinalNorm,
    /// ("lm_head", n): logit n.
    LmHead(Vec<usize>),
    /// ("fa2_end" | "fa2_lse", l, head, s): split s's output o and its log-sum-exp, both written
    /// by one statement (`splitkv::SplitEndAir`); a split-KV column's.
    End(usize, Vec<usize>),
    /// ("fa2_weights", l, head): the combine's weights of a head row's splits
    /// (`combine::CombineWeightsAir`); a split-KV column's.
    Weights(Vec<usize>),
    /// ("fa2_combine", l, head): a head row's outputs, its splits' o under their weights
    /// (`combine::CombineOutAir`); a split-KV column's.
    Combine(Vec<usize>),
    /// ("argmax",): the next position's token id in R1, the first index of the maximum of the
    /// column's logits (`argmax::ArgmaxAir`); a column's where the LM head runs.
    Argmax,
    /// ("tokens",): R1's token ids are those of the client's commitment T (`bind::BindAir`).
    Tokens,
}

impl Op {
    /// The operation's name in the jobs (`poc/zk.py`).
    pub fn parse(name: &str, head: Option<usize>, elements: Vec<usize>) -> Result<Self, Error> {
        if head.is_some() != matches!(name, "score" | "state" | "soft" | "value" | "end") {
            return Err(Error::Statement(format!("operation {name} with head {head:?}")));
        }
        Ok(match name {
            "end" => Self::End(head.unwrap(), elements),
            "weights" => Self::Weights(elements),
            "combine" => Self::Combine(elements),
            "score" => Self::Score(head.unwrap(), elements),
            "state" => Self::State(head.unwrap(), elements),
            "soft" => Self::Soft(head.unwrap(), elements),
            "norm" => Self::Norm(elements),
            "value" => Self::Value(head.unwrap(), elements),
            "v" => Self::GemmV(elements),
            "qrope" => Self::Rope(Qk::Q, elements),
            "krope" => Self::Rope(Qk::K, elements),
            "rms" if elements.is_empty() => Self::Rms,
            "rms1" if elements.is_empty() => Self::Rms1,
            "gate" => Self::Gemm(Proj::Gate, elements),
            "up" => Self::Gemm(Proj::Up, elements),
            "down" => Self::Gemm(Proj::Down, elements),
            "q" => Self::Gemm(Proj::Q, elements),
            "k" => Self::Gemm(Proj::K, elements),
            "o" => Self::Gemm(Proj::O, elements),
            "silu" => Self::Silu(elements),
            "mul" => Self::Mul(elements),
            "res" => Self::Res(elements),
            "res1" => Self::Res1(elements),
            "qnorm" => Self::QkNorm(Qk::Q, elements),
            "knorm" => Self::QkNorm(Qk::K, elements),
            "embed" if elements.is_empty() => Self::Embed,
            "final_norm" if elements.is_empty() => Self::FinalNorm,
            "lm_head" => Self::LmHead(elements),
            "argmax" if elements.is_empty() => Self::Argmax,
            "tokens" if elements.is_empty() => Self::Tokens,
            _ => return Err(Error::Statement(format!("no operation {name} on elements {elements:?}"))),
        })
    }

    /// The name `parse` takes.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Rms => "rms",
            Self::Rms1 => "rms1",
            Self::Gemm(Proj::Gate, _) => "gate",
            Self::Gemm(Proj::Up, _) => "up",
            Self::Gemm(Proj::Down, _) => "down",
            Self::Gemm(Proj::Q, _) => "q",
            Self::Gemm(Proj::K, _) => "k",
            Self::Gemm(Proj::O, _) => "o",
            Self::Silu(_) => "silu",
            Self::Mul(_) => "mul",
            Self::Res(_) => "res",
            Self::Res1(_) => "res1",
            Self::QkNorm(Qk::Q, _) => "qnorm",
            Self::QkNorm(Qk::K, _) => "knorm",
            Self::GemmV(_) => "v",
            Self::Score(..) => "score",
            Self::Rope(Qk::Q, _) => "qrope",
            Self::Rope(Qk::K, _) => "krope",
            Self::State(..) => "state",
            Self::Soft(..) => "soft",
            Self::Norm(_) => "norm",
            Self::Value(..) => "value",
            Self::Embed => "embed",
            Self::FinalNorm => "final_norm",
            Self::LmHead(_) => "lm_head",
            Self::End(..) => "end",
            Self::Weights(_) => "weights",
            Self::Combine(_) => "combine",
            Self::Argmax => "argmax",
            Self::Tokens => "tokens",
        }
    }

    pub fn elements(&self) -> &[usize] {
        match self {
            Self::Rms | Self::Rms1 | Self::Embed | Self::FinalNorm | Self::Argmax | Self::Tokens => &[],
            Self::Gemm(_, e) | Self::Silu(e) | Self::Mul(e) | Self::Res(e) | Self::Res1(e) | Self::QkNorm(_, e) | Self::GemmV(e) | Self::Score(_, e) | Self::Rope(_, e) | Self::State(_, e) | Self::Soft(_, e) | Self::Norm(e) | Self::Value(_, e) | Self::LmHead(e) => e,
            Self::End(_, e) | Self::Weights(e) | Self::Combine(e) => e,
        }
    }

    /// The same operation on other elements.
    pub fn with_elements(&self, elements: Vec<usize>) -> Self {
        match self {
            Self::Rms => Self::Rms,
            Self::Rms1 => Self::Rms1,
            Self::Gemm(p, _) => Self::Gemm(*p, elements),
            Self::Silu(_) => Self::Silu(elements),
            Self::Mul(_) => Self::Mul(elements),
            Self::Res(_) => Self::Res(elements),
            Self::Res1(_) => Self::Res1(elements),
            Self::QkNorm(qk, _) => Self::QkNorm(*qk, elements),
            Self::GemmV(_) => Self::GemmV(elements),
            Self::Score(h, _) => Self::Score(*h, elements),
            Self::Rope(qk, _) => Self::Rope(*qk, elements),
            Self::State(h, _) => Self::State(*h, elements),
            Self::Soft(h, _) => Self::Soft(*h, elements),
            Self::Norm(_) => Self::Norm(elements),
            Self::Value(h, _) => Self::Value(*h, elements),
            Self::Embed => Self::Embed,
            Self::FinalNorm => Self::FinalNorm,
            Self::LmHead(_) => Self::LmHead(elements),
            Self::End(h, _) => Self::End(*h, elements),
            Self::Weights(_) => Self::Weights(elements),
            Self::Combine(_) => Self::Combine(elements),
            Self::Argmax => Self::Argmax,
            Self::Tokens => Self::Tokens,
        }
    }

    /// The operation has no elements: one whole row.
    pub fn whole(&self) -> bool {
        matches!(self, Self::Rms | Self::Rms1 | Self::Embed | Self::FinalNorm | Self::Argmax | Self::Tokens)
    }
}

/// Why a statement cannot be proven, or a proof is rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The statement is malformed: its layer, elements or layout.
    Statement(String),
    /// Values or shapes the circuits do not cover (`decode::OutOfScope`), such as a NaN input
    /// of RMSNorm, or two NaN operands of the product or the residual add.
    OutOfScope(String),
    /// The openings are incomplete, inconsistent, or do not hash to the public roots.
    Opening(String),
    /// A committed output is not the operation applied to the committed inputs.
    Relation(String),
    /// The proof does not verify.
    Proof(String),
}

impl Error {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Statement(_) => "statement",
            Self::OutOfScope(_) => "out_of_scope",
            Self::Opening(_) => "opening",
            Self::Relation(_) => "relation",
            Self::Proof(_) => "proof",
        }
    }

    pub fn reason(&self) -> &str {
        match self {
            Self::Statement(r) | Self::OutOfScope(r) | Self::Opening(r) | Self::Relation(r) | Self::Proof(r) => r,
        }
    }

    /// The same error, its reason after `what` (the part of a bundle it is in).
    pub fn within(self, what: &str) -> Self {
        let named = |r: String| format!("{what}{r}");
        match self {
            Self::Statement(r) => Self::Statement(named(r)),
            Self::OutOfScope(r) => Self::OutOfScope(named(r)),
            Self::Opening(r) => Self::Opening(named(r)),
            Self::Relation(r) => Self::Relation(named(r)),
            Self::Proof(r) => Self::Proof(named(r)),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind(), self.reason())
    }
}

impl From<OutOfScope> for Error {
    fn from(e: OutOfScope) -> Self {
        Self::OutOfScope(e.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    pub dims: Dims,
    /// Tokens in the request's forward pass: RMSNorm's sum depends on them, and R1's layout.
    pub tokens: usize,
    /// The challenged token's position, and the positions before the request (the cached context,
    /// whose key and value rows are in R0). Used by the operations that read R1 or FlashAttention's
    /// tensors, which have one entry per key.
    pub token: usize,
    pub ctx: usize,
    pub layer: usize,
    pub op: Op,
    /// W's root and key commitment; unused by operations without weights.
    pub w_root: Cv,
    pub w_key: Cv,
    /// The token's R2 root and key commitment.
    pub r2_root: Cv,
    pub r2_key: Cv,
    /// The roots and key commitments of R1 (the request's round one) and R0 (the cached context's);
    /// unused by operations that do not read them.
    pub r1_root: Cv,
    pub r1_key: Cv,
    pub r0_root: Cv,
    pub r0_key: Cv,
    /// The root and key commitment of T, the client's commitment of the sequence's token ids
    /// (`bind.rs`); unused but by Tokens.
    pub t_root: Cv,
    pub t_key: Cv,
    /// The public RoPE tables of the token's position, one BF16 pattern per value of a head row;
    /// empty but for Rope.
    pub cos: Vec<u16>,
    pub sin: Vec<u16>,
    /// An element of the layer-0 spot check of the token (`token`): R2's root and key
    /// commitment are the check's commitment's, of the tensors `L0_GROUPS`.
    pub layer0: bool,
    /// A GEMM's split-K (`splitk.rs`): K in this many chunks, each its own chain from +0, the
    /// FP32 partials added in chunk order. 1: one chain over all of K, and every other
    /// operation. Public, from a table per shape and batch size.
    pub splits: usize,
    /// A column of a generated batch (`poc/decode_column.py`); none: a prefill token. Public,
    /// from the batch's shape.
    pub column: Option<Column>,
}

/// What a column of a generated batch has that a prefill token does not, all from the batch's
/// public shape (`decode_column.Column`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Column {
    /// The rows of the forward that computes the column (B · P in the batch's prefill, B in a
    /// decode step): RMSNorm's and QK-norm's reduction tree depends on them (`RMS_MIN_TOKENS`).
    pub rows: usize,
    /// The token ids in R1: the sequence's positions (`Statement::tokens`) and its last
    /// generated token, which no forward reads.
    pub ids: usize,
    /// The LM head runs on the column: R2 holds its logits.
    pub head: bool,
    /// FlashAttention's split-KV kernel, in a decode step that runs it; none: the standard
    /// kernel, as in prefill.
    pub kv_split: Option<KvSplit>,
}

/// A decode step's split-KV schedule (`splitkv::splits`): `ns` splits of tiles of `tile` keys,
/// sized from the batch's longest row of `max_keys` keys (FlashAttention's seqlen_k).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSplit {
    pub ns: usize,
    pub max_keys: usize,
    pub tile: usize,
}

impl Column {
    /// R2's tensors before the split-KV ones: a prefill token's, without the logits if the LM
    /// head does not run on the column.
    fn r2_base(&self, d: &Dims) -> usize {
        d.r2_groups() - usize::from(!self.head)
    }
}

/// The tensors of a layer-0 spot check's commitment, in its order (`slices.l0_groups`): what
/// layer 0 computes from the token id up to the key and value rows, R2's tensors of layer 0.
pub const L0_GROUPS: [R2; 4] = [R2::Prev, R2::Rms1, R2::KProj, R2::KNorm];

/// The opened part of a flat commitment (R1 or R0): its key and its message.
#[derive(Clone, Debug)]
pub struct Flat {
    pub key: Cv,
    pub msg: Message,
}

/// The opened rows of one tensor of W.
#[derive(Clone, Debug)]
pub struct Weights {
    pub key: Cv,
    /// The rows by index; a vector is row 0, its message the tensor's.
    pub rows: BTreeMap<usize, Message>,
    /// The row digests of a matrix; none for a vector, whose digest is the tensor's.
    pub list: Option<Message>,
    /// The tensor digests of W.
    pub top: Message,
}

/// The messages the statement opens. The verifier's are dummies of the same lengths.
#[derive(Clone, Debug)]
pub struct Opened {
    pub r2_key: Cv,
    /// The tensors `Statement::tensors`, in that order.
    pub r2: Vec<Message>,
    /// The tensor digests of R2.
    pub r2_top: Message,
    /// The rows `Statement::weights`.
    pub w: Option<Weights>,
    /// R1 and R0, if the statement reads them (`Statement::flats`); T, if it reads it
    /// (`Statement::token_flat`).
    pub r1: Option<Flat>,
    pub r0: Option<Flat>,
    pub t: Option<Flat>,
}

/// What an operation opens: tensors of R2 with their chunks, rows of a tensor of W, and chunks
/// of R1 and R0. Or a matrix of W at a private row (`indexed`): the operation's AIR opens the
/// row up to the matrix's tensor digest (`embed.rs`), and the openings open no row of it and
/// take that digest from the AIR.
#[derive(Default)]
struct Plan {
    r2: Vec<(R2, Vec<Chunk>)>,
    w: Option<(W, Rows)>,
    indexed: Option<W>,
    r1: Vec<Chunk>,
    r0: Vec<Chunk>,
    t: Vec<Chunk>,
}

impl Plan {
    fn new(r2: Vec<(R2, Vec<Chunk>)>, w: Option<(W, Rows)>) -> Self {
        Self { r2, w, ..Self::default() }
    }

    /// Moves every stream by `base`: the statement's names on the bus as one part of a proof
    /// of several (`bundle.rs`).
    fn shift(&mut self, base: usize) {
        let rows = self.w.iter_mut().flat_map(|(_, rows)| rows.iter_mut().map(|(_, chunks)| chunks));
        for chunks in self.r2.iter_mut().map(|(_, chunks)| chunks).chain(rows).chain([&mut self.r1, &mut self.r0, &mut self.t]) {
            for c in chunks.iter_mut() {
                let streams = c.values.iter_mut().map(|v| &mut v.1).chain(c.ranges.iter_mut().map(|r| &mut r.stream)).chain([&mut c.stream]);
                for stream in streams {
                    assert!(*stream < PART_STREAMS, "stream {stream} of a statement");
                    *stream += base;
                }
            }
        }
    }
}

/// The streams of one statement are below this: the distance between the names of two
/// statements in one proof.
pub const PART_STREAMS: usize = 1 << 16;

/// The keys and the public rows of the openings of one proof. A key is committed once,
/// however many statements open under it; each public row has what a mismatch means.
#[derive(Default)]
pub(crate) struct Public {
    /// (the commitment, the key, its index in the builder)
    keys: Vec<(Cv, Cv, usize)>,
    /// (the row, what it checks)
    pub(crate) rows: Vec<(usize, String)>,
}

impl Public {
    fn key(&mut self, b: &mut Builder, key: Cv, commitment: Cv, name: &str) -> Result<usize, Error> {
        if let Some(&(_, known, id)) = self.keys.iter().find(|k| k.0 == commitment) {
            return if known == key { Ok(id) } else { Err(Error::Opening(format!("{name} is opened under a key that another opening of the same commitment does not use"))) };
        }
        let id = b.key(key, commitment);
        self.keys.push((commitment, key, id));
        self.rows.push((b.steps.len() - 1, format!("the {name} key does not match its commitment")));
        Ok(id)
    }

    fn root(&mut self, b: &mut Builder, row: usize, root: Cv, what: String) {
        b.publish(row, root);
        self.rows.push((row, what));
    }
}

/// Rows of a tensor with their chunks.
type Rows = Vec<(usize, Vec<Chunk>)>;

/// Every chunk of `values` BF16 values, each word received `copies` times as a word of
/// `stream`.
fn words(values: usize, stream: usize, copies: usize) -> Vec<Chunk> {
    chunks_of(0, 2 * values).map(|c| Chunk { copies, stream, base: 256 * c, ..Chunk::free(c) }).collect()
}

/// The chunks with the BF16 values [start, start + count) of a tensor, value j received as value
/// j - start of `stream`.
fn each(start: usize, count: usize, stream: usize) -> Vec<Chunk> {
    let end = start + count;
    let chunk = |c: usize| (start.max(CHUNK_VALUES * c)..end.min(CHUNK_VALUES * (c + 1))).map(|j| (j % CHUNK_VALUES, stream, j - start)).collect();
    chunks_of(2 * start, 2 * end).map(|c| Chunk { values: chunk(c), ..Chunk::free(c) }).collect()
}

/// The chunks with the BF16 values `values` of a message: (the value's index in the message,
/// its index in `stream`), each received once.
fn pick(chunks: &mut Vec<Chunk>, values: impl IntoIterator<Item = (usize, usize)>, stream: usize) {
    for (j, index) in values {
        if !chunks.iter().any(|x| x.index == j / CHUNK_VALUES) {
            chunks.push(Chunk::free(j / CHUNK_VALUES));
        }
        chunks.iter_mut().find(|x| x.index == j / CHUNK_VALUES).unwrap().values.push((j % CHUNK_VALUES, stream, index));
    }
}

/// The chunks with the values `elements`, element c received as value c of `stream`.
fn picks(elements: &[usize], stream: usize) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    pick(&mut chunks, elements.iter().enumerate().map(|(c, &j)| (j, c)), stream);
    chunks
}

/// The chunks with the FP32 values `elements` of a tensor of them: element c received as its
/// halves, values 2c (the low one) and 2c + 1 of `stream`.
fn halves(elements: &[usize], stream: usize) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    pick(&mut chunks, elements.iter().enumerate().flat_map(|(c, &n)| [(2 * n, 2 * c), (2 * n + 1, 2 * c + 1)]), stream);
    chunks
}

/// Adds the row of `words` data words at byte `offset` of a message: received `copies` times as
/// the words 0.. of `stream`, a K-walk operand. Rows are whole blocks inside one chunk: head rows
/// of a multiple of 32 BF16 values, at multiples of their size.
fn add_row(chunks: &mut Vec<Chunk>, offset: usize, words: usize, stream: usize, copies: usize) {
    assert!(offset % BLOCK_BYTES == 0 && (4 * words) % BLOCK_BYTES == 0 && offset / CHUNK_BYTES == (offset + 4 * words - 1) / CHUNK_BYTES);
    let c = offset / CHUNK_BYTES;
    if !chunks.iter().any(|x| x.index == c) {
        chunks.push(Chunk::free(c));
    }
    let range = WordRange { first: offset % CHUNK_BYTES / 4, len: words, stream, base: 0, copies };
    chunks.iter_mut().find(|x| x.index == c).unwrap().ranges.push(range);
}

/// The chunks of a list of digests that hold the digests `index` of the rows `row`.
fn listed(digests: &[(usize, usize)]) -> Vec<Chunk> {
    let mut chunks: Vec<Chunk> = Vec::new();
    for &(index, row) in digests {
        let c = chunks_of(32 * index, 32 * index + 32).start;
        if !chunks.iter().any(|x| x.index == c) {
            chunks.push(Chunk::free(c));
        }
        chunks.iter_mut().find(|x| x.index == c).unwrap().links.push((32 * index - 1024 * c, row));
    }
    chunks
}

/// The chunks of tensor `g` among those of a plan, a new entry if it has none yet.
fn chunks_of_tensor(r2: &mut Vec<(R2, Vec<Chunk>)>, g: R2) -> &mut Vec<Chunk> {
    let i = r2.iter().position(|(t, _)| *t == g).unwrap_or_else(|| {
        r2.push((g, Vec::new()));
        r2.len() - 1
    });
    &mut r2[i].1
}

/// BF16 value j of an opened message.
fn value(m: &Message, j: usize) -> Result<u16, String> {
    if 2 * j + 2 > m.len() {
        return Err(format!("value {j} lies beyond the message of {} bytes", m.len()));
    }
    let chunk = m.chunk(j / CHUNK_VALUES)?;
    let i = 2 * (j % CHUNK_VALUES);
    Ok(u16::from_le_bytes([chunk[i], chunk[i + 1]]))
}

/// Every BF16 value of an opened message.
fn values(m: &Message) -> Result<Vec<u16>, String> {
    (0..m.len() / 2).map(|j| value(m, j)).collect()
}

/// The BF16 values [start, start + count) of an opened message.
fn span(m: &Message, start: usize, count: usize) -> Result<Vec<u16>, String> {
    (start..start + count).map(|j| value(m, j)).collect()
}

impl Statement {
    /// The elements and the number of values they index.
    fn elements(&self) -> (&[usize], usize) {
        let d = &self.dims;
        match &self.op {
            Op::Rms | Op::Rms1 => (&[], 0),
            Op::Gemm(proj, e) => (e, d.r2_values(proj.io().1)),
            Op::Silu(e) | Op::Mul(e) => (e, d.ffn),
            Op::Res(e) | Op::Res1(e) => (e, d.hidden),
            Op::QkNorm(qk, e) => (e, qk.heads(d)),
            Op::GemmV(e) => (e, d.kv_dim()),
            Op::Score(_, e) => (e, self.token + 1),
            Op::Rope(qk, e) => (e, qk.heads(d) * d.head_dim),
            Op::State(_, e) => (e, (self.token + 1).div_ceil(self.tile())),
            Op::Soft(_, e) => (e, self.token + 1),
            Op::Norm(e) => (e, d.heads),
            Op::Value(_, e) => (e, (self.token + 1).div_ceil(norm::BLOCK)),
            Op::Embed | Op::FinalNorm | Op::Argmax | Op::Tokens => (&[], 0),
            Op::LmHead(e) => (e, d.vocab),
            Op::End(_, e) => (e, self.schedule().map_or(0, |s| splitkv::filled(&s))),
            Op::Weights(e) | Op::Combine(e) => (e, d.heads),
        }
    }

    /// The rows of the forward that computes the token: a column's, else the request's tokens.
    pub fn rows(&self) -> usize {
        self.column.map_or(self.tokens, |c| c.rows)
    }

    /// The token ids in R1: a column's, else one per token.
    pub fn ids(&self) -> usize {
        self.column.map_or(self.tokens, |c| c.ids)
    }

    /// The split-KV schedule of a decode step that runs it.
    pub fn kv_split(&self) -> Option<KvSplit> {
        self.column.and_then(|c| c.kv_split)
    }

    /// Keys per tile of FlashAttention's main loop: 128 in a split-KV column, 64 else.
    pub fn tile(&self) -> usize {
        if self.kv_split().is_some() { SPLIT_TILE } else { TILE }
    }

    /// The splits of the head rows of a split-KV column (`splitkv::splits`), if its schedule is
    /// one: NS of at most `combine::MAX_SPLITS`, 128-key tiles, the longest row at least this
    /// one.
    pub fn schedule(&self) -> Option<Vec<Split>> {
        let s = self.kv_split()?;
        let keys = self.token + 1;
        ((2..=combine::MAX_SPLITS).contains(&s.ns) && s.tile == SPLIT_TILE && s.max_keys >= keys).then(|| splitkv::splits(keys, s.ns, s.max_keys))
    }

    /// The split of a split-KV column that holds tile j.
    fn split_of(splits: &[Split], j: usize) -> &Split {
        splits.iter().find(|s| s.tiles.contains(&j)).expect("every tile of a row is in one split")
    }

    /// The operation reads or writes key and value rows.
    fn reads_kv(&self) -> bool {
        matches!(self.op, Op::GemmV(_) | Op::Score(..) | Op::Rope(Qk::K, _) | Op::Value(..))
    }

    /// The residual add of the last layer, whose output is the token's hidden state in R1.
    fn last_res(&self) -> bool {
        matches!(self.op, Op::Res(_)) && self.layer + 1 == self.dims.layers
    }

    /// The operation reads or writes R1 at the token's position, or the key and value rows of
    /// positions up to it.
    fn reads_r1(&self) -> bool {
        self.reads_kv() || self.last_res() || matches!(self.op, Op::Embed | Op::FinalNorm | Op::Argmax | Op::Tokens)
    }

    /// The layer an operation of none takes: layer 0's for the embedding, the last one's for
    /// the final norm, the LM head and the next token; any of the model's for the others.
    fn layer_ok(&self) -> bool {
        self.layer < self.dims.layers
            && match self.op {
                Op::Embed | Op::Tokens => self.layer == 0,
                Op::FinalNorm | Op::LmHead(_) | Op::Argmax => self.layer + 1 == self.dims.layers,
                _ => true,
            }
    }

    /// The rows of the tensor of which an RMSNorm statement normalises one row: the forward's
    /// rows, times the heads for QK-norm (each token has a row per head); none for another
    /// operation.
    pub fn norm_rows(&self) -> Option<usize> {
        match &self.op {
            Op::Rms | Op::Rms1 | Op::FinalNorm => Some(self.rows()),
            Op::QkNorm(qk, _) => Some(self.rows() * qk.heads(&self.dims)),
            _ => None,
        }
    }

    /// The tensor rows of a column's RMSNorm over fewer than 16 of them, whose sum PyTorch
    /// reduces with the tree of `rmsnorm_tree.rs` for that row count; none: `rmsnorm.rs`'s tree,
    /// from 16 rows on and for every prefill token. From the column's rows, which are public.
    pub fn small_tree(&self) -> Option<usize> {
        self.column.and(self.norm_rows()).filter(|&rows| rows < RMS_MIN_TOKENS)
    }

    /// The witness of an RMSNorm row of x and w on the statement's tree (`small_tree`).
    fn rms_trace(&self, x: &[u16], w: &[u16]) -> Result<RmsNormWitness<Val>, OutOfScope> {
        match self.small_tree() {
            Some(rows) => rmsnorm_tree::trace(x, w, rows),
            None => rmsnorm::trace(x, w),
        }
    }

    /// RMSNorm's AIR for a row of h values on the statement's tree (`small_tree`).
    fn rms_air(&self, h: usize) -> Result<PocAir, OutOfScope> {
        Ok(match self.small_tree() {
            Some(rows) => PocAir::RmsTree(RmsNormTreeAir::new(h, rows)?),
            None => PocAir::Rms(HiddenRmsNormAir::new(h)?),
        })
    }

    /// The index in R1, as a BF16 value, of the low half of the next position's token id: the
    /// token the column's logits choose (`Op::Argmax`).
    pub fn next_id_value(&self) -> usize {
        2 * (self.leaf() + 1)
    }

    pub fn check(&self) -> Result<(), Error> {
        let d = &self.dims;
        // a column of a generated batch: its R1 holds its key and value rows and its token ids,
        // one at least per position; no cached context. A layer-0 spot check of one of its
        // positions is a column too: the kernels of the forward that computed it
        if let Some(c) = self.column {
            if self.ctx > 0 || d.kv_rows || c.ids < self.tokens || c.rows == 0 {
                return Err(Error::Statement(format!("a column of {} rows with {} token ids for {} positions, {} cached, key and value rows in R2 {}", c.rows, c.ids, self.tokens, self.ctx, d.kv_rows)));
            }
            if c.kv_split.is_some() && self.schedule().is_none() {
                return Err(Error::Statement(format!("a split-KV schedule {:?} for a row of {} keys", c.kv_split.unwrap(), self.token + 1)));
            }
            if matches!(self.op, Op::LmHead(_) | Op::Argmax) && !c.head {
                return Err(Error::Statement(format!("{} of a column the LM head does not run on", self.op.name())));
            }
        }
        // the next token of a prefill token is the request's, not its logits' argmax
        if self.op == Op::Argmax && (self.column.is_none() || self.leaf() + 1 >= self.ids()) {
            return Err(Error::Statement(format!("the next token of position {} with {} token ids in R1, column {}", self.token, self.ids(), self.column.is_some())));
        }
        // FlashAttention's split-KV kernel ends each split and combines them; the standard one
        // normalises the head row
        let split = self.kv_split().is_some();
        if (split && matches!(self.op, Op::Norm(_))) || (!split && matches!(self.op, Op::End(..) | Op::Weights(_) | Op::Combine(_))) {
            return Err(Error::Statement(format!("{} in a column {} FlashAttention's split-KV kernel", self.op.name(), if split { "of" } else { "without" })));
        }
        if self.reads_kv() && d.kv_rows && self.ctx > 0 {
            return Err(Error::Statement("a cached context with the key and value rows in R2 (no KV in round one)".into()));
        }
        if self.reads_r1() && (self.token < self.ctx || self.token >= self.ctx + self.tokens) {
            return Err(Error::Statement(format!("token {} is not among the request's {} tokens after {}", self.token, self.tokens, self.ctx)));
        }
        // a layer-0 spot check: the elements that compute layer 0's key and value rows, which
        // read R1's, and the tensors of the check's commitment in between
        let spot = matches!(self.op, Op::Embed | Op::Rms1 | Op::Gemm(Proj::K, _) | Op::GemmV(_) | Op::QkNorm(Qk::K, _) | Op::Rope(Qk::K, _));
        if self.layer0 && (!spot || self.layer != 0 || self.ctx > 0 || d.kv_rows) {
            return Err(Error::Statement(format!("{} of layer {} after {} cached is no element of a layer-0 spot check", self.op.name(), self.layer, self.ctx)));
        }
        if self.splits != 1 {
            let Op::Gemm(proj, _) = &self.op else { return Err(Error::Statement(format!("{} with split-K over {} chunks", self.op.name(), self.splits))) };
            crate::splitk::chunks(d.r2_values(proj.io().0), self.splits).map_err(Error::Statement)?;
        }
        let (e, n) = self.elements();
        let mut sorted = e.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        if !self.layer_ok() || sorted.len() != e.len() || e.iter().any(|&j| j >= n) || (e.is_empty() && !self.op.whole()) {
            return Err(Error::Statement(format!("layer {} or elements {e:?} out of range, repeated or empty", self.layer)));
        }
        match &self.op {
            // an embedding of at most 2^20 rows (`embed.rs`)
            Op::Embed if d.vocab == 0 || d.vocab > 1 << embed::MAX_ID_BITS || d.hidden == 0 => {
                return Err(Error::Statement(format!("an embedding of {} rows of {} values", d.vocab, d.hidden)));
            }
            Op::Gemm(..) | Op::GemmV(_) | Op::LmHead(_) => {
                Shape::new(self.dims.w_shape(self.op_w().unwrap()).1, 1, e.len())?;
            }
            Op::Rope(..) => {
                let d = self.dims.head_dim;
                if self.cos.len() != d || self.sin.len() != d || d % 2 != 0 {
                    return Err(Error::Statement(format!("RoPE tables of {} and {} values for head rows of {d}", self.cos.len(), self.sin.len())));
                }
            }
            Op::Score(h, _) => {
                if *h >= self.dims.heads {
                    return Err(Error::Statement(format!("head {h} of {}", self.dims.heads)));
                }
                Shape::new(self.dims.head_dim, 1, e.len())?;
            }
            Op::State(h, _) | Op::Soft(h, _) | Op::Value(h, _) | Op::End(h, _) if *h >= self.dims.heads => return Err(Error::Statement(format!("head {h} of {}", self.dims.heads))),
            // fewer than 16 rows: a column's tree for them (`small_tree`); a prefill token's is out
            // of scope
            Op::Rms | Op::Rms1 | Op::FinalNorm if self.rows() < RMS_MIN_TOKENS && self.column.is_none() => {
                return Err(Error::OutOfScope(format!("RMSNorm's sum over {} rows takes another reduction tree", self.rows())));
            }
            Op::Rms | Op::Rms1 | Op::FinalNorm => {
                self.rms_air(self.dims.hidden)?;
            }
            Op::QkNorm(qk, e) => {
                if e.len() != 1 {
                    return Err(Error::Statement(format!("QK-norm takes one head row per statement, not {}", e.len())));
                }
                let rows = self.rows() * qk.heads(&self.dims);
                if rows < RMS_MIN_TOKENS && self.column.is_none() {
                    return Err(Error::OutOfScope(format!("QK-norm's sum over {rows} head rows takes another reduction tree")));
                }
                self.rms_air(self.dims.head_dim)?;
            }
            Op::Argmax => {
                ArgmaxAir::new(d.vocab)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn op_w(&self) -> Option<W> {
        match &self.op {
            Op::Rms => Some(W::Rms2),
            Op::Rms1 => Some(W::Rms1),
            Op::Gemm(proj, _) => Some(proj.w()),
            Op::GemmV(_) => Some(W::V),
            Op::QkNorm(qk, _) => Some(qk.io().2),
            Op::FinalNorm => Some(W::Norm),
            Op::LmHead(_) => Some(self.dims.lm_head()),
            Op::Embed => Some(W::Embed),
            _ => None,
        }
    }

    /// The tensors of R2: the token's (`Dims::r2_groups`), or a layer-0 spot check's
    /// commitment's (`L0_GROUPS`).
    pub fn r2_groups(&self) -> usize {
        let d = &self.dims;
        match self.column {
            _ if self.op == Op::Tokens => 0,
            _ if self.layer0 => L0_GROUPS.len(),
            // a column's: the split-KV tensors of every head row after the others
            Some(c) => c.r2_base(d) + if c.kv_split.is_some() { 3 * d.layers * d.heads } else { 0 },
            None => d.r2_groups(),
        }
    }

    /// The index of a tensor of R2 the statement opens.
    pub fn r2_index(&self, g: R2) -> usize {
        if self.layer0 {
            return L0_GROUPS.iter().position(|&x| x == g).expect("a tensor of the check's commitment");
        }
        let (d, l) = (&self.dims, self.layer);
        // a split-KV column's tensors of head h: o, lse, weight, after the column's others
        let split = |h: usize, i: usize| self.column.expect("a split-KV column").r2_base(d) + 3 * (d.heads * l + h) + i;
        match g {
            R2::SplitO(h) => split(h, 0),
            R2::Lse(h) => split(h, 1),
            R2::Weight(h) => split(h, 2),
            _ => d.r2_index(l, g),
        }
    }

    /// The token's position in the request: its leaf in R1.
    fn leaf(&self) -> usize {
        self.token - self.ctx
    }

    /// The index in R1, as a BF16 value, of value j of the token's last hidden state.
    pub fn hidden_value(&self, j: usize) -> usize {
        let d = &self.dims;
        (d.flat_hidden(self.ids()) + 2 * d.hidden * self.leaf()) / 2 + j
    }

    /// The index in R1, as a BF16 value, of the low half of the token's id (uint32).
    pub fn id_value(&self) -> usize {
        2 * self.leaf()
    }

    /// The opening of `embed.w` at a private row, from W's key, the openings' key `key`.
    pub fn embed_air(&self, key: usize) -> EmbedAir {
        EmbedAir::new(2 * self.dims.hidden, self.dims.vocab, key)
    }

    /// With the key and value rows in R2 (`Dims::kv_rows`): the tensor of KV head `group`'s key
    /// (or value) rows, and the BF16 value where position `pos`'s row starts in it.
    pub fn kv_tensor(&self, value: bool, group: usize, pos: usize) -> (R2, usize) {
        (if value { R2::Val(group) } else { R2::Key(group) }, self.dims.head_dim * pos)
    }

    /// The byte offset of the key (or value) row of KV head `group` at position `pos`, and whether
    /// it is in R0 (a cached position) or in R1.
    pub fn kv_row(&self, value: bool, group: usize, pos: usize) -> (bool, usize) {
        let d = &self.dims;
        if pos < self.ctx {
            (true, d.flat_kv_offset(self.ctx, self.layer, value, pos, group))
        } else {
            (false, d.flat_kv_offset_of(self.ids(), self.tokens, self.layer, value, pos - self.ctx, group))
        }
    }

    /// Streams of `hidden::BUS`. Rms, FinalNorm: `rmsnorm`'s. Gemm and LmHead with N outputs:
    /// 0 = x, 1 + c = weight row c, 1 + N = the outputs. Score with N keys: 0 = the query row,
    /// 1 + c = key row c, 1 + N = the scores' halves. Embed: `embed::ID_STREAM` = the token id's
    /// halves, `ROW_STREAM` = the row's words. Argmax: `argmax::LOGIT_STREAM` = the logits,
    /// `argmax::ID_STREAM` = the next token id's halves. The others: the inputs, then the output.
    fn plan(&self) -> Plan {
        let d = &self.dims;
        match &self.op {
            Op::Tokens => {
                // every word of R1's token section, and of T: word j as word j of each's stream
                let words = d.flat_hidden(self.ids()) / 4;
                Plan { r1: self::words(2 * words, bind::R1_STREAM, 1), t: self::words(2 * words, bind::T_STREAM, 1), ..Plan::default() }
            }
            Op::Embed => {
                // the token id's halves in R1; R2's embed received as the words the AIR hashes
                // as the row of embed.w at the private index
                let mut r1 = Vec::new();
                pick(&mut r1, [(self.id_value(), 0), (self.id_value() + 1, 1)], ID_STREAM);
                Plan { r1, indexed: Some(W::Embed), ..Plan::new(vec![(R2::Prev, words(d.hidden, ROW_STREAM, 1))], None) }
            }
            Op::FinalNorm => {
                // x: the token's hidden state in R1
                let mut plan = Plan::new(vec![(R2::FinalNorm, each(0, d.hidden, STREAM_Y))], Some((W::Norm, vec![(0, each(0, d.hidden, STREAM_W))])));
                plan.r1 = each(self.hidden_value(0), d.hidden, STREAM_X);
                plan
            }
            Op::Argmax => {
                // every logit, value i as value i of the logits' stream; the next position's
                // token id in R1, as its two 16-bit halves
                let mut r1 = Vec::new();
                pick(&mut r1, [(self.next_id_value(), 0), (self.next_id_value() + 1, 1)], argmax::ID_STREAM);
                Plan { r1, ..Plan::new(vec![(R2::Logits, each(0, d.vocab, argmax::LOGIT_STREAM))], None) }
            }
            Op::LmHead(e) => {
                let k = d.hidden;
                let rows = e.iter().enumerate().map(|(c, &n)| (n, words(k, 1 + c, 1))).collect();
                Plan::new(vec![(R2::FinalNorm, words(k, 0, e.len())), (R2::Logits, picks(e, 1 + e.len()))], Some((d.lm_head(), rows)))
            }
            Op::Res(e) if self.last_res() => {
                // the output: the token's hidden state in R1
                let mut plan = Plan::new(vec![(R2::Res1, picks(e, 0)), (R2::Down, picks(e, 1))], None);
                pick(&mut plan.r1, e.iter().enumerate().map(|(c, &j)| (self.hidden_value(j), c)), 2);
                plan
            }
            Op::Rms | Op::Rms1 => {
                let (x, y, w) = if self.op == Op::Rms { (R2::Res1, R2::Rms2, W::Rms2) } else { (R2::Prev, R2::Rms1, W::Rms1) };
                Plan::new(vec![(x, each(0, d.hidden, STREAM_X)), (y, each(0, d.hidden, STREAM_Y))], Some((w, vec![(0, each(0, d.hidden, STREAM_W))])))
            }
            Op::QkNorm(qk, e) => {
                let (x, y, w) = qk.io();
                let (n, start) = (d.head_dim, d.head_dim * e.first().copied().unwrap_or(0));
                Plan::new(vec![(x, each(start, n, STREAM_X)), (y, each(start, n, STREAM_Y))], Some((w, vec![(0, each(0, n, STREAM_W))])))
            }
            Op::Gemm(proj, e) => {
                let (x, out) = proj.io();
                let k = d.r2_values(x);
                let rows = e.iter().enumerate().map(|(c, &n)| (n, words(k, 1 + c, 1))).collect();
                Plan::new(vec![(x, words(k, 0, e.len())), (out, picks(e, 1 + e.len()))], Some((proj.w(), rows)))
            }
            Op::GemmV(e) => {
                // output n is value n mod head_dim of the token's value row of KV head n / head_dim,
                // in R1, or in that head's tensor of value rows in R2
                let rows = e.iter().enumerate().map(|(c, &n)| (n, words(d.hidden, 1 + c, 1))).collect();
                let mut plan = Plan::new(vec![(R2::Rms1, words(d.hidden, 0, e.len()))], Some((W::V, rows)));
                for (c, &n) in e.iter().enumerate() {
                    let (g, i) = (n / d.head_dim, n % d.head_dim);
                    if d.kv_rows {
                        let (tensor, at) = self.kv_tensor(true, g, self.token);
                        pick(chunks_of_tensor(&mut plan.r2, tensor), [(at + i, c)], 1 + e.len());
                    } else {
                        pick(&mut plan.r1, [(self.kv_row(true, g, self.token).1 / 2 + i, c)], 1 + e.len());
                    }
                }
                plan
            }
            Op::Score(h, e) => {
                let words = d.head_dim / 2;
                let mut q = Vec::new();
                add_row(&mut q, 2 * d.head_dim * h, words, 0, e.len());
                let (mut r1, mut r0, mut keys) = (Vec::new(), Vec::new(), Vec::new());
                for (c, &key) in e.iter().enumerate() {
                    if d.kv_rows {
                        add_row(&mut keys, 2 * self.kv_tensor(false, d.kv_group(*h), key).1, words, 1 + c, 1);
                    } else {
                        let (cached, offset) = self.kv_row(false, d.kv_group(*h), key);
                        add_row(if cached { &mut r0 } else { &mut r1 }, offset, words, 1 + c, 1);
                    }
                }
                let mut r2 = vec![(R2::QRope, q)];
                if d.kv_rows {
                    r2.push((R2::Key(d.kv_group(*h)), keys));
                }
                r2.push((R2::Score(*h), halves(e, 1 + e.len())));
                Plan { r1, r0, ..Plan::new(r2, None) }
            }
            Op::Rope(qk, e) => {
                // the values read, under their positions in the tensor; the outputs: values of
                // q_rope, or of the token's key rows in R1
                let mut read = Vec::new();
                pick(&mut read, self.rope_rows(e).iter().flat_map(|r| [(r.x, r.x), (r.y, r.y)]), 0);
                let mut plan = Plan::new(vec![(qk.io().1, read)], None);
                match qk {
                    Qk::Q => plan.r2.push((R2::QRope, picks(e, 1))),
                    Qk::K if d.kv_rows => {
                        for (c, &j) in e.iter().enumerate() {
                            let (tensor, at) = self.kv_tensor(false, j / d.head_dim, self.token);
                            pick(chunks_of_tensor(&mut plan.r2, tensor), [(at + j % d.head_dim, c)], 1);
                        }
                    }
                    Qk::K => pick(&mut plan.r1, e.iter().enumerate().map(|(c, &j)| (self.key_value(j), c)), 1),
                }
                plan
            }
            Op::State(h, e) => {
                // the halves of the tile's scores (stream 0) and of the states read and written
                // (stream 1), each under its position in its tensor
                let (mut scores, mut states, w) = (Vec::new(), Vec::new(), self.tile());
                for t in self.tiles(e) {
                    pick(&mut scores, (2 * w * t.index..2 * (w * t.index + t.keys)).map(|v| (v, v)), 0);
                    let read = if t.prev { 4 * t.index + 4..4 * t.index + 6 } else { 0..0 };
                    pick(&mut states, read.chain(4 * t.index..4 * t.index + 4).map(|v| (v, v)), 1);
                }
                Plan::new(vec![(R2::Score(*h), scores), (R2::State(*h), states)], None)
            }
            Op::Soft(h, e) => {
                // per key: its score (stream 0), its tile's maximum and, for a fused add, factor
                // (stream 1), the sum of the entry before and the entry written (stream 2)
                let (mut scores, mut states, mut entries) = (Vec::new(), Vec::new(), Vec::new());
                for key in self.keys(e) {
                    let (n, j) = (key.index, key.index / self.tile());
                    pick(&mut scores, (2 * n..2 * n + 2).map(|v| (v, v)), 0);
                    pick(&mut states, (4 * j..4 * j + if key.fused { 4 } else { 2 }).map(|v| (v, v)), 1);
                    let before = key.prev.map_or(0..0, |q| 3 * q + 1..3 * q + 3);
                    pick(&mut entries, before.chain(3 * n..3 * n + 3).map(|v| (v, v)), 2);
                }
                Plan::new(vec![(R2::Score(*h), scores), (R2::State(*h), states), (R2::Soft(*h), entries)], None)
            }
            Op::Norm(e) => {
                // per head k: its final accumulators (stream 1 + 2k) and lane sums (stream 2 + 2k);
                // the outputs, the heads' rows of one tensor (stream 0)
                let (n, mut r2, mut out) = (d.head_dim, Vec::new(), Vec::new());
                for (k, h) in e.iter().map(|&h| norm::head(h, self.token + 1)).enumerate() {
                    let (mut acc, mut sums) = (Vec::new(), Vec::new());
                    pick(&mut acc, (2 * n * h.block..2 * n * (h.block + 1)).map(|v| (v, v)), 1 + 2 * k);
                    pick(&mut sums, h.lanes.iter().flatten().flat_map(|&q| [3 * q + 1, 3 * q + 2]).map(|v| (v, v)), 2 + 2 * k);
                    r2.extend([(R2::Acc(h.head), acc), (R2::Soft(h.head), sums)]);
                    pick(&mut out, (n * h.head..n * (h.head + 1)).map(|v| (v, v)), 0);
                }
                r2.push((R2::Fa2Out, out));
                Plan::new(r2, None)
            }
            Op::Value(h, e) => {
                // the keys' probabilities (stream 1) and the factor (stream 2), once per row of the
                // element; the accumulators before and after (stream 0); the value rows in R1, R0
                let n = d.head_dim;
                let (mut probs, mut factors, mut acc, mut vals) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let mut plan = Plan::default();
                for b in self.blocks(*h, e) {
                    let at = 4 * (b.index / (self.tile() / norm::BLOCK)) + 2;
                    for _ in 0..n {
                        pick(&mut probs, (0..b.keys).map(|i| 3 * (norm::BLOCK * b.index + i)).map(|v| (v, v)), 1);
                        pick(&mut factors, (if b.rescale { at..at + 2 } else { 0..0 }).map(|v| (v, v)), 2);
                    }
                    let before = b.prev.map_or(0..0, |p| 2 * n * p..2 * n * (p + 1));
                    pick(&mut acc, before.chain(2 * n * b.index..2 * n * (b.index + 1)).map(|v| (v, v)), 0);
                    for &(stream, at) in &b.rows {
                        let rows = if d.kv_rows { &mut vals } else if stream == STREAM_R0 { &mut plan.r0 } else { &mut plan.r1 };
                        pick(rows, (at..at + n).map(|v| (v, v)), stream);
                    }
                }
                plan.r2.push((R2::Soft(*h), probs));
                if !factors.is_empty() {
                    plan.r2.push((R2::State(*h), factors));
                }
                if d.kv_rows {
                    plan.r2.push((R2::Val(d.kv_group(*h)), vals));
                }
                plan.r2.push((R2::Acc(*h), acc));
                plan
            }
            Op::End(h, e) => {
                // per split: the accumulators of its last block (stream 0), its lanes' final sums
                // (1), its max (2); the outputs o (3) and lse (4)
                let (n, splits) = (d.head_dim, self.schedule().unwrap_or_default());
                let (mut acc, mut lanes, mut max, mut o, mut lse) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for end in e.iter().filter_map(|&s| splits.get(s)).map(Split::split_end) {
                    let s = end.split;
                    pick(&mut acc, (2 * n * end.block..2 * n * (end.block + 1)).map(|v| (v, v)), splitkv::STREAM_ACC);
                    pick(&mut lanes, end.lanes.iter().flatten().flat_map(|&q| [3 * q + 1, 3 * q + 2]).map(|v| (v, v)), splitkv::STREAM_SOFT);
                    pick(&mut max, (4 * end.tile..4 * end.tile + 2).map(|v| (v, v)), splitkv::STREAM_STATE);
                    pick(&mut o, (2 * n * s..2 * n * (s + 1)).map(|v| (v, v)), splitkv::STREAM_O);
                    pick(&mut lse, (2 * s..2 * s + 2).map(|v| (v, v)), splitkv::STREAM_LSE);
                }
                Plan::new(vec![(R2::Acc(*h), acc), (R2::Soft(*h), lanes), (R2::State(*h), max), (R2::SplitO(*h), o), (R2::Lse(*h), lse)], None)
            }
            Op::Weights(e) => {
                // per head row k: its splits' lse (stream 2k), each sent twice (the running
                // maximum's candidate and the weight's operand), and their weights (2k + 1)
                let filled = self.schedule().map_or(0, |s| splitkv::filled(&s));
                let mut r2 = Vec::new();
                for (k, &h) in e.iter().enumerate() {
                    let (mut lse, mut w) = (Vec::new(), Vec::new());
                    pick(&mut lse, (0..2 * filled).chain(0..2 * filled).map(|v| (v, v)), 2 * k);
                    pick(&mut w, (0..2 * filled).map(|v| (v, v)), 2 * k + 1);
                    r2.extend([(R2::Lse(h), lse), (R2::Weight(h), w)]);
                }
                Plan::new(r2, None)
            }
            Op::Combine(e) => {
                // per head row k: its splits' o (stream 1 + 2k) and their weights (2 + 2k), a
                // weight once per value of the row; the outputs, the heads' rows of one tensor (0)
                let (n, filled) = (d.head_dim, self.schedule().map_or(0, |s| splitkv::filled(&s)));
                let (mut r2, mut out) = (Vec::new(), Vec::new());
                for (k, &h) in e.iter().enumerate() {
                    let (mut o, mut w) = (Vec::new(), Vec::new());
                    pick(&mut o, (0..2 * n * filled).map(|v| (v, v)), 1 + 2 * k);
                    for _ in 0..n {
                        pick(&mut w, (0..2 * filled).map(|v| (v, v)), 2 + 2 * k);
                    }
                    r2.extend([(R2::SplitO(h), o), (R2::Weight(h), w)]);
                    pick(&mut out, (n * h..n * (h + 1)).map(|v| (v, v)), 0);
                }
                r2.push((R2::Fa2Out, out));
                Plan::new(r2, None)
            }
            Op::Silu(e) => Plan::new(vec![(R2::Gate, picks(e, 0)), (R2::Silu, picks(e, 1))], None),
            Op::Mul(e) => Plan::new(vec![(R2::Silu, picks(e, 0)), (R2::Up, picks(e, 1)), (R2::Mul, picks(e, 2))], None),
            Op::Res(e) => Plan::new(vec![(R2::Res1, picks(e, 0)), (R2::Down, picks(e, 1)), (R2::Res2, picks(e, 2))], None),
            Op::Res1(e) => Plan::new(vec![(R2::Prev, picks(e, 0)), (R2::OProj, picks(e, 1)), (R2::Res1, picks(e, 2))], None),
        }
    }

    /// The tiles `e` of the token's keys: tile j holds the keys 64j .. min(64j + 64, token + 1),
    /// and every tile but the last one has one processed before it (tiles go last to first).
    /// In a split-KV column, tiles of 128 keys, each in its split (`Split::tile`).
    fn tiles(&self, e: &[usize]) -> Vec<Tile> {
        let keys = self.token + 1;
        if let Some(splits) = self.schedule() {
            return e.iter().map(|&j| Self::split_of(&splits, j).tile(j)).collect();
        }
        e.iter().map(|&j| Tile { index: j, keys: TILE.min(keys.saturating_sub(TILE * j)), prev: j + 1 < keys.div_ceil(TILE) }).collect()
    }

    /// The keys `e` with their lane chains (`soft::lane`); in a split-KV column, within their
    /// split (`Split::key`).
    fn keys(&self, e: &[usize]) -> Vec<soft::Key> {
        match self.schedule() {
            Some(splits) => e.iter().map(|&n| Self::split_of(&splits, n / SPLIT_TILE).key(n)).collect(),
            None => e.iter().map(|&n| soft::lane(n, self.token + 1)).collect(),
        }
    }

    /// The blocks `e` of head h's keys, with where each key's value row is: R0 for a cached
    /// position, else R1, as BF16 values of the message; with the rows in R2, under R1's stream
    /// as BF16 values of the head's tensor of value rows.
    fn blocks(&self, h: usize, e: &[usize]) -> Vec<Block> {
        let place = |key: usize| {
            if self.dims.kv_rows {
                return (STREAM_R1, self.kv_tensor(true, self.dims.kv_group(h), key).1);
            }
            let (cached, offset) = self.kv_row(true, self.dims.kv_group(h), key);
            (if cached { STREAM_R0 } else { STREAM_R1 }, offset / 2)
        };
        let splits = self.schedule();
        let block = |&b: &usize| {
            // in a split-KV column, within the block's split (`Split::block`)
            let block = match &splits {
                Some(splits) => Self::split_of(splits, b / splitkv::TILE_BLOCKS).block(b),
                None => value::block(b, self.token + 1),
            };
            Block { rows: (0..block.keys).map(|i| place(norm::BLOCK * b + i)).collect(), ..block }
        };
        e.iter().map(block).collect()
    }

    /// The rows of the RoPE circuit for the values `e`: value j of the tensor of head rows is
    /// value j mod D of its row, rotated with the row's value D/2 further or back.
    fn rope_rows(&self, e: &[usize]) -> Vec<RopeRow> {
        let d = self.dims.head_dim;
        let row = |&j: &usize| {
            let (i, first) = (j % d, j - j % d);
            RopeRow { cos: self.cos[i], sin: rope::sine(self.sin[i], i, d), x: j, y: first + rope::partner(i, d) }
        };
        e.iter().map(row).collect()
    }

    /// The index in R1, as a BF16 value, of value j of the token's key rows of a layer (value
    /// j mod D of KV head j / D).
    pub fn key_value(&self, j: usize) -> usize {
        let d = self.dims.head_dim;
        self.kv_row(false, j / d, self.token).1 / 2 + j % d
    }

    /// The tensors of R2 the statement opens.
    pub fn tensors(&self) -> Vec<R2> {
        self.plan().r2.into_iter().map(|(g, _)| g).collect()
    }

    /// The bytes of a tensor of R2 for this token: in a split-KV column, the states of 128-key
    /// tiles, and per head row NS outputs o, log-sum-exps and weights.
    pub fn bytes(&self, g: R2) -> usize {
        let keys = self.token + 1;
        match (g, self.kv_split()) {
            (R2::State(_), Some(_)) => 8 * keys.div_ceil(SPLIT_TILE),
            (R2::SplitO(_), Some(s)) => 4 * s.ns * self.dims.head_dim,
            (R2::Lse(_) | R2::Weight(_), Some(s)) => 4 * s.ns,
            _ => self.dims.r2_bytes(g, keys),
        }
    }

    /// The tensor of W and its rows the statement opens; no rows for a matrix opened at a
    /// private row, which only the prover knows.
    pub fn weights(&self) -> Option<(W, Vec<usize>)> {
        let plan = self.plan();
        plan.w.map(|(w, rows)| (w, rows.into_iter().map(|(n, _)| n).collect())).or(plan.indexed.map(|w| (w, vec![])))
    }

    /// The bytes of R1 and of R0, each if the statement opens it.
    pub fn flats(&self) -> (Option<usize>, Option<usize>) {
        let plan = self.plan();
        let bytes = |chunks: &[Chunk], ids: usize, tokens: usize, kv: bool| (!chunks.is_empty()).then(|| self.dims.flat_bytes_of(ids, tokens, kv));
        (bytes(&plan.r1, self.ids(), self.tokens, !self.dims.kv_rows), bytes(&plan.r0, self.ctx, self.ctx, true))
    }

    /// The bytes of T, the client's commitment of the token ids, if the statement opens it: R1's
    /// token section.
    pub fn token_flat(&self) -> Option<usize> {
        (!self.plan().t.is_empty()).then(|| self.dims.flat_hidden(self.ids()))
    }

    pub fn dummy(&self) -> Opened {
        let d = &self.dims;
        let (r1, r0) = self.flats();
        let flat = |bytes: Option<usize>| bytes.map(|n| Flat { key: [0; 8], msg: Message::dummy(n) });
        Opened {
            r2_key: [0; 8],
            r2: self.tensors().into_iter().map(|g| Message::dummy(self.bytes(g))).collect(),
            r2_top: Message::dummy(32 * self.r2_groups().max(1)),          // Tokens: no R2, none read
            w: self.weights().map(|(w, rows)| {
                let (n, k) = d.w_shape(w);
                Weights {
                    key: [0; 8],
                    rows: rows.into_iter().map(|r| (r, Message::dummy(2 * k))).collect(),
                    list: (n > 1).then(|| Message::dummy(32 * n)),
                    top: Message::dummy(32 * d.w_groups()),
                }
            }),
            r1: flat(r1),
            r0: flat(r0),
            t: flat(self.token_flat()),
        }
    }

    /// The openings, and their compressions for `o`.
    pub fn openings(&self, o: &Opened) -> Result<(OpenAir, Vec<Compression>), Error> {
        let (mut b, mut public) = (Builder::default(), Public::default());
        self.open_into(&mut b, &mut public, o, 0, "")?;
        Ok(b.finish())
    }

    /// Adds the statement's openings to those of a proof, with their compressions for `o`: its
    /// streams moved by `base`, its keys those of `public`, its public rows named after `part`.
    /// Returns the index of W's key if the operation's AIR starts from it (`Op::Embed`).
    pub(crate) fn open_into(&self, b: &mut Builder, public: &mut Public, o: &Opened, base: usize, part: &str) -> Result<Option<usize>, Error> {
        let (d, l) = (&self.dims, self.layer);
        let mut plan = self.plan();
        plan.shift(base);
        let at = |what: String| move |e: String| Error::Opening(format!("{part}{what}: {e}"));
        let hashes = |name: &str| format!("{part}the openings do not hash to the {name} root");

        // R2: the tensors, then the token's list (none for Tokens, which reads R1 and T only)
        if o.r2.len() != plan.r2.len() {
            return Err(Error::Opening(format!("{part}{} tensors of R2 opened, the statement reads {}", o.r2.len(), plan.r2.len())));
        }
        if self.op != Op::Tokens {
            let key = public.key(b, o.r2_key, self.r2_key, "R2")?;
            let mut tensors = Vec::with_capacity(plan.r2.len());
            for ((g, chunks), m) in plan.r2.into_iter().zip(&o.r2) {
                tensors.push((self.r2_index(g), b.open(key, m, chunks).map_err(at(g.name(l)))?.0));
            }
            let (root, _) = b.open(key, &o.r2_top, listed(&tensors)).map_err(at("R2's tensor digests".into()))?;
            public.root(b, root, self.r2_root, hashes("R2"));
        }

        // W: the rows, their tensor's list (a vector is its own digest), the model's list
        if let Some((w, rows)) = plan.w {
            let o = o.w.as_ref().ok_or_else(|| Error::Opening(format!("{part}{} is not opened", w.name(l))))?;
            let key = public.key(b, o.key, self.w_key, "W")?;
            let mut digests = Vec::with_capacity(rows.len());
            for (n, chunks) in rows {
                let m = o.rows.get(&n).ok_or_else(|| Error::Opening(format!("{part}row {n} of {} is not opened", w.name(l))))?;
                digests.push((n, b.open(key, m, chunks).map_err(at(format!("row {n} of {}", w.name(l))))?.0));
            }
            let tensor = match &o.list {
                Some(list) => b.open(key, list, listed(&digests)).map_err(at(format!("the row digests of {}", w.name(l))))?.0,
                None => digests[0].1,
            };
            let (root, _) = b.open(key, &o.top, listed(&[(d.w_index(l, w), tensor)])).map_err(at("W's tensor digests".into()))?;
            public.root(b, root, self.w_root, hashes("W"));
        }

        // a matrix of W at a private row: the operation's AIR opens it up to the tensor digest,
        // from W's key, and sends that digest as node `EXTERNAL` to its place in the model's list
        let mut indexed = None;
        if let Some(w) = plan.indexed {
            let o = o.w.as_ref().ok_or_else(|| Error::Opening(format!("{part}{} is not opened", w.name(l))))?;
            let key = public.key(b, o.key, self.w_key, "W")?;
            b.share_key(key, self.embed_air(key).keyed_rows());
            let (root, _) = b.open(key, &o.top, listed(&[(d.w_index(l, w), EXTERNAL)])).map_err(at("W's tensor digests".into()))?;
            public.root(b, root, self.w_root, hashes("W"));
            indexed = Some(key);
        }

        // R1, R0 and T: chunks of the one message, up to its root
        for (name, chunks, flat, root, commitment) in [("R1", plan.r1, &o.r1, self.r1_root, self.r1_key), ("R0", plan.r0, &o.r0, self.r0_root, self.r0_key), ("T", plan.t, &o.t, self.t_root, self.t_key)] {
            if chunks.is_empty() {
                continue;
            }
            let flat = flat.as_ref().ok_or_else(|| Error::Opening(format!("{part}{name} is not opened")))?;
            let key = public.key(b, flat.key, commitment, name)?;
            let (row, _) = b.open(key, &flat.msg, chunks).map_err(at(name.into()))?;
            public.root(b, row, root, hashes(name));
        }
        Ok(indexed)
    }

    /// The operation's AIR. `key`: the index of W's key in the openings, which the embedding
    /// lookup's AIR starts from (`open_into`); its trace does not depend on it.
    pub(crate) fn op_air(&self, key: Option<usize>) -> PocAir {
        let d = &self.dims;
        match &self.op {
            Op::Embed => PocAir::Embed(self.embed_air(key.unwrap_or_default())),
            // a column's RMSNorm over fewer than 16 tensor rows: the tree for them
            Op::Rms | Op::Rms1 | Op::FinalNorm if self.small_tree().is_some() => self.rms_air(d.hidden).expect("a checked statement"),
            Op::QkNorm(..) if self.small_tree().is_some() => self.rms_air(d.head_dim).expect("a checked statement"),
            Op::Rms | Op::Rms1 | Op::FinalNorm => PocAir::Rms(HiddenRmsNormAir { h: d.hidden }),
            Op::QkNorm(..) => PocAir::Rms(HiddenRmsNormAir { h: d.head_dim }),
            Op::Argmax => PocAir::Argmax(ArgmaxAir { vocab: d.vocab }),
            Op::Tokens => PocAir::Bind(BindAir { words: d.flat_hidden(self.ids()) / 4 }),
            Op::Gemm(proj, e) if self.splits != 1 => PocAir::SplitK(SplitKAir::new(d.r2_values(proj.io().0), e.len(), self.splits).expect("a checked statement")),
            Op::Gemm(proj, e) => PocAir::KWalk(HiddenKWalkAir { shape: Shape { k: d.r2_values(proj.io().0), m: 1, n: e.len() }, fp32: false }),
            Op::LmHead(e) => PocAir::KWalk(HiddenKWalkAir { shape: Shape { k: d.hidden, m: 1, n: e.len() }, fp32: false }),
            Op::GemmV(e) => PocAir::KWalk(HiddenKWalkAir { shape: Shape { k: d.hidden, m: 1, n: e.len() }, fp32: false }),
            Op::Score(_, e) => PocAir::KWalk(HiddenKWalkAir { shape: Shape { k: d.head_dim, m: 1, n: e.len() }, fp32: true }),
            Op::Rope(_, e) => PocAir::Rope(RopeAir { rows: self.rope_rows(e) }),
            // a split-KV column: the main loop's AIRs on 128-key tiles (`splitkv.rs`)
            Op::State(_, e) if self.kv_split().is_some() => PocAir::SplitState(SplitStateAir { tiles: self.tiles(e), scale: d.scale_log2() }),
            Op::Soft(_, e) if self.kv_split().is_some() => PocAir::SplitSoft(SplitSoftAir { keys: self.keys(e), scale: d.scale_log2() }),
            Op::Value(h, e) if self.kv_split().is_some() => PocAir::SplitValue(SplitValueAir { blocks: self.blocks(*h, e), dim: d.head_dim }),
            Op::State(_, e) => PocAir::State(StateAir { tiles: self.tiles(e), scale: d.scale_log2() }),
            Op::Soft(_, e) => PocAir::Soft(SoftAir { keys: self.keys(e), scale: d.scale_log2() }),
            Op::Norm(e) => PocAir::Norm(NormAir { heads: e.iter().map(|&h| norm::head(h, self.token + 1)).collect(), dim: d.head_dim }),
            Op::Value(h, e) => PocAir::Value(ValueAir { blocks: self.blocks(*h, e), dim: d.head_dim }),
            Op::End(_, e) => {
                let splits = self.schedule().expect("a checked statement");
                PocAir::SplitEnd(SplitEndAir { ends: e.iter().map(|&s| splits[s].split_end()).collect(), dim: d.head_dim, scale: d.softmax_scale() })
            }
            Op::Weights(e) => {
                let (ns, filled) = (self.kv_split().expect("a checked statement").ns, self.schedule().map_or(0, |s| splitkv::filled(&s)));
                PocAir::CombineWeights(CombineWeightsAir { rows: e.iter().map(|_| HeadRow { splits: ns, filled }).collect() })
            }
            Op::Combine(e) => {
                let filled = self.schedule().map_or(0, |s| splitkv::filled(&s));
                PocAir::CombineOut(CombineOutAir { rows: e.iter().map(|&h| OutRow { head: h, filled }).collect(), dim: d.head_dim })
            }
            Op::Silu(e) => PocAir::Point(PointAir { kind: Kind::Silu, n: e.len() }),
            Op::Mul(e) => PocAir::Point(PointAir { kind: Kind::Mul, n: e.len() }),
            Op::Res(e) | Op::Res1(e) => PocAir::Point(PointAir { kind: Kind::Add, n: e.len() }),
        }
    }

    /// [the operation, the openings] and their heights.
    pub fn airs(&self) -> Result<([PocAir; 2], [usize; 2]), Error> {
        self.check()?;
        let (mut b, mut public) = (Builder::default(), Public::default());
        let key = self.open_into(&mut b, &mut public, &self.dummy(), 0, "")?;
        let (open, _) = b.finish();
        let op = self.op_air(key);
        let heights = [op.height(), open.height()];
        Ok(([op, PocAir::Open(open)], heights))
    }

    /// The trace of the operation's AIR on the opened inputs, and whether the committed
    /// outputs are what it computes. Fails if the inputs are out of the AIR's scope.
    pub(crate) fn op_trace(&self, o: &Opened) -> Result<(RowMajorMatrix<Val>, Result<(), Error>), Error> {
        if let PocAir::Bind(air) = self.op_air(None) {
            // R1's words of the token section, and T's, as (first half, second half)
            let words = |f: &Option<Flat>, name: &str| -> Result<Vec<(u16, u16)>, Error> {
                let f = f.as_ref().ok_or_else(|| Error::Opening(format!("{name} is not opened")))?;
                let v = span(&f.msg, 0, 2 * air.words).map_err(|e| Error::Opening(format!("{name}: {e}")))?;
                Ok(v.chunks(2).map(|h| (h[0], h[1])).collect())
            };
            let (r1, t) = (words(&o.r1, "R1")?, words(&o.t, "T")?);
            let id = |(lo, hi): (u16, u16)| u32::from(lo) | u32::from(hi) << 16;
            let relation = match r1.iter().zip(&t).position(|(a, b)| a != b) {
                Some(j) => Err(Error::Relation(format!("word {j} of the token ids is {} in R1, {} in T", id(r1[j]), id(t[j])))),
                None => Ok(()),
            };
            return Ok((air.trace::<Val>(&r1), relation));
        }
        let (d, l, tensors) = (&self.dims, self.layer, self.tensors());
        if o.r2.len() != tensors.len() {
            return Err(Error::Opening(format!("{} tensors of R2 opened, the statement reads {}", o.r2.len(), tensors.len())));
        }
        let opening = |what: String| move |e: String| Error::Opening(format!("{what}: {e}"));
        let all = |t: usize| values(&o.r2[t]).map_err(opening(tensors[t].name(l)));
        let at = |t: usize, j: usize| value(&o.r2[t], j).map_err(opening(tensors[t].name(l)));
        let rows = |n: usize| -> Result<Vec<u16>, Error> {
            let what = format!("row {n} of {}", self.op_w().map_or(String::new(), |w| w.name(l)));
            let row = o.w.as_ref().and_then(|w| w.rows.get(&n)).ok_or_else(|| Error::Opening(format!("{what} is not opened")))?;
            values(row).map_err(opening(what))
        };
        // BF16 values of R1 or R0, by their index in the message
        let flat = |cached: bool, start: usize, count: usize| -> Result<Vec<u16>, Error> {
            let name = if cached { "R0" } else { "R1" };
            let f = if cached { &o.r0 } else { &o.r1 }.as_ref().ok_or_else(|| Error::Opening(format!("{name} is not opened")))?;
            span(&f.msg, start, count).map_err(opening(name.into()))
        };
        // values [off, off + count) of the key (or value) row of KV head g at position p: in R1 or
        // R0, or with the rows in R2 in that head's tensor
        let kv = |value: bool, g: usize, p: usize, off: usize, count: usize| -> Result<Vec<u16>, Error> {
            if !d.kv_rows {
                let (cached, offset) = self.kv_row(value, g, p);
                return flat(cached, offset / 2 + off, count);
            }
            let (tensor, at) = self.kv_tensor(value, g, p);
            let t = tensors.iter().position(|&x| x == tensor).ok_or_else(|| Error::Opening(format!("{} is not opened", tensor.name(l))))?;
            span(&o.r2[t], at + off, count).map_err(opening(tensor.name(l)))
        };
        let kwalk = |a: &[u16], b: &[Vec<u16>], height: usize| {
            let a: Vec<&[u16]> = vec![a; b.len()];
            let b: Vec<&[u16]> = b.iter().map(Vec::as_slice).collect();
            hidden::kwalk_trace::<Val>(&a, &b, height)
        };
        // an FP32 value of a tensor of R2 from its two halves
        let fp32 = |t: usize, v: usize| Ok::<u32, Error>(u32::from(at(t, v)?) | u32::from(at(t, v + 1)?) << 16);
        // the output tensor, and (index, committed, computed) of every output
        let out = tensors.len() - 1;
        let mut what = tensors[out].name(l);
        let (trace, outputs): (_, Vec<(usize, u32, u32)>) = match (&self.op, self.op_air(None)) {
            (Op::Embed, PocAir::Embed(air)) => {
                // the row opened at the private index, the chunk of the row digests that lists it
                let at = |e: String| Error::Opening(format!("embed.w: {e}"));
                let w = o.w.as_ref().ok_or_else(|| at("not opened".into()))?;
                let (&index, row) = w.rows.iter().next().filter(|_| w.rows.len() == 1).ok_or_else(|| at("not one row is opened".into()))?;
                let list = w.list.as_ref().ok_or_else(|| at("its row digests are not opened".into()))?;
                let (trace, root) = air.trace::<Val>(w.key, index, row, list).map_err(at)?;
                // the root of the row digests: the tensor digest in W's list
                let entry = 32 * d.w_index(l, W::Embed);
                let top = w.top.chunk(entry / CHUNK_BYTES).map_err(at)?;
                if cv_of(top[entry % CHUNK_BYTES..entry % CHUNK_BYTES + 32].try_into().unwrap()) != root {
                    return Err(at("the row and its digest's chunk do not hash to the tensor digest in W's list".into()));
                }
                // the row is the token id's, and R2's embed is the row
                let id = flat(false, self.id_value(), 2)?;
                let id = u32::from(id[0]) | u32::from(id[1]) << 16;
                if id as usize != index {
                    return Ok((trace, Err(Error::Relation(format!("the opened row of embed.w is row {index}, the token id in R1 is {id}")))));
                }
                let row = values(row).map_err(at)?;
                (trace, all(0)?.into_iter().zip(row).enumerate().map(|(j, (committed, computed))| (j, committed.into(), computed.into())).collect())
            }
            (Op::FinalNorm, PocAir::Rms(HiddenRmsNormAir { h }) | PocAir::RmsTree(RmsNormTreeAir { h, .. })) => {
                // x: the token's hidden state in R1
                let x = flat(false, self.hidden_value(0), h)?;
                let y = all(0)?;
                let wit = self.rms_trace(&x, &rows(0)?)?;
                (wit.trace, (0..y.len()).map(|j| (j, y[j].into(), wit.y[j].into())).collect())
            }
            (Op::Argmax, PocAir::Argmax(_)) => {
                // the first index of the maximum of the logits, and the next position's token id
                let wit = argmax::trace::<Val>(&all(0)?)?;
                let id = flat(false, self.next_id_value(), 2)?;
                what = "R1's token ids".into();
                (wit.trace, vec![(self.token + 1, u32::from(id[0]) | u32::from(id[1]) << 16, wit.token as u32)])
            }
            (Op::Res(e), PocAir::Point(air)) if self.last_res() => {
                // the output: the token's hidden state in R1
                let inputs: Vec<(u16, u16)> = e.iter().map(|&j| Ok((at(0, j)?, at(1, j)?))).collect::<Result<_, Error>>()?;
                let (trace, results) = air.trace::<Val>(&inputs)?;
                what = format!("the hidden state of token {} in R1", self.token);
                let outputs = e.iter().zip(&results).map(|(&j, &r)| Ok((j, flat(false, self.hidden_value(j), 1)?[0].into(), r.into())));
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            (Op::Rms | Op::Rms1 | Op::QkNorm(..), PocAir::Rms(HiddenRmsNormAir { h }) | PocAir::RmsTree(RmsNormTreeAir { h, .. })) => {
                // one row of h values: the whole tensor, or head e of it
                let start = if let Op::QkNorm(_, e) = &self.op { h * e[0] } else { 0 };
                let row = |t: usize| (start..start + h).map(|j| at(t, j)).collect::<Result<Vec<u16>, Error>>();
                let (x, y) = (row(0)?, row(1)?);
                let wit = self.rms_trace(&x, &rows(0)?)?;
                (wit.trace, (0..y.len()).map(|j| (start + j, y[j].into(), wit.y[j].into())).collect())
            }
            (Op::Gemm(_, e) | Op::LmHead(e), PocAir::KWalk(air)) => {
                let b: Vec<Vec<u16>> = e.iter().map(|&n| rows(n)).collect::<Result<_, _>>()?;
                let (trace, results) = kwalk(&all(0)?, &b, air.height())?;
                let outputs = e.iter().zip(&results).map(|(&n, &r)| Ok((n, at(out, n)?.into(), fp32_to_bf16_rne(r).into())));
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            (Op::Gemm(_, e), PocAir::SplitK(air)) => {
                let b: Vec<Vec<u16>> = e.iter().map(|&n| rows(n)).collect::<Result<_, _>>()?;
                let (trace, results) = air.trace::<Val>(&all(0)?, &b.iter().map(Vec::as_slice).collect::<Vec<_>>())?;
                let outputs = e.iter().zip(&results).map(|(&n, r)| Ok((n, at(out, n)?.into(), r.bf16.into())));
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            (Op::GemmV(e), PocAir::KWalk(air)) => {
                let b: Vec<Vec<u16>> = e.iter().map(|&n| rows(n)).collect::<Result<_, _>>()?;
                let (trace, results) = kwalk(&all(0)?, &b, air.height())?;
                what = format!("L{l}'s value rows of token {} in {}", self.token, if d.kv_rows { "R2" } else { "R1" });
                let outputs = e.iter().zip(&results).map(|(&n, &r)| Ok((n, kv(true, n / d.head_dim, self.token, n % d.head_dim, 1)?[0].into(), fp32_to_bf16_rne(r).into())));
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            (Op::Score(h, e), PocAir::KWalk(air)) => {
                let q = span(&o.r2[0], d.head_dim * h, d.head_dim).map_err(opening(tensors[0].name(l)))?;
                let keys = e.iter().map(|&key| kv(false, d.kv_group(*h), key, 0, d.head_dim));
                let (trace, results) = kwalk(&q, &keys.collect::<Result<Vec<_>, _>>()?, air.height())?;
                let committed = |n: usize| Ok::<u32, Error>(u32::from(at(out, 2 * n)?) | u32::from(at(out, 2 * n + 1)?) << 16);
                let outputs = e.iter().zip(&results).map(|(&n, &r)| Ok((n, committed(n)?, r)));
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            (Op::Rope(qk, e), PocAir::Rope(air)) => {
                let inputs: Vec<(u16, u16)> = air.rows.iter().map(|r| Ok((at(0, r.x)?, at(0, r.y)?))).collect::<Result<_, Error>>()?;
                let (trace, results) = air.trace::<Val>(&inputs)?;
                let committed = |j: usize| match qk {
                    Qk::Q => at(1, j),
                    Qk::K => Ok(kv(false, j / d.head_dim, self.token, j % d.head_dim, 1)?[0]),
                };
                if *qk == Qk::K {
                    what = format!("L{l}'s key rows of token {} in {}", self.token, if d.kv_rows { "R2" } else { "R1" });
                }
                let outputs = e.iter().zip(&results).map(|(&j, &r)| Ok((j, committed(j)?.into(), r.into())));
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            (Op::State(_, e), air @ (PocAir::State(_) | PocAir::SplitState(_))) => {
                // 64-key tiles, or 128 in a split-KV column
                let (tiles, w) = (self.tiles(e), self.tile());
                let inputs = tiles.iter().map(|t| {
                    let scores = (0..t.keys).map(|i| fp32(0, 2 * (w * t.index + i))).collect::<Result<Vec<u32>, Error>>()?;
                    Ok((scores, if t.prev { Some(fp32(1, 4 * t.index + 4)?) } else { None }))
                });
                let inputs = inputs.collect::<Result<Vec<_>, Error>>()?;
                let (trace, states) = match air {
                    PocAir::State(air) => air.trace::<Val>(&inputs)?,
                    PocAir::SplitState(air) => air.trace::<Val>(&inputs)?,
                    _ => unreachable!(),
                };
                let mut outputs = Vec::new();
                for (t, (mx, r)) in tiles.iter().zip(states) {
                    outputs.extend([(2 * t.index, fp32(1, 4 * t.index)?, mx), (2 * t.index + 1, fp32(1, 4 * t.index + 2)?, r)]);
                }
                (trace, outputs)
            }
            (Op::Soft(_, e), air @ (PocAir::Soft(_) | PocAir::SplitSoft(_))) => {
                let keys = self.keys(e);
                let inputs = keys.iter().map(|key| {
                    let (n, j) = (key.index, key.index / self.tile());
                    let r = if key.fused { fp32(1, 4 * j + 2)? } else { 0 };
                    Ok((fp32(0, 2 * n)?, fp32(1, 4 * j)?, r, key.prev.map(|q| fp32(2, 3 * q + 1)).transpose()?))
                });
                let inputs = inputs.collect::<Result<Vec<_>, Error>>()?;
                let (trace, entries) = match air {
                    PocAir::Soft(air) => air.trace::<Val>(&inputs)?,
                    PocAir::SplitSoft(air) => air.trace::<Val>(&inputs)?,
                    _ => unreachable!(),
                };
                let mut outputs = Vec::new();
                for (key, (p16, l)) in keys.iter().zip(entries) {
                    let n = key.index;
                    outputs.extend([(n, at(2, 3 * n)?.into(), p16.into()), (n, fp32(2, 3 * n + 1)?, l)]);
                }
                (trace, outputs)
            }
            (Op::Norm(_), PocAir::Norm(air)) => {
                let n = air.dim;
                let inputs = air.heads.iter().enumerate().map(|(k, h)| {
                    let acc = (0..n).map(|i| fp32(2 * k, 2 * (n * h.block + i))).collect::<Result<Vec<u32>, Error>>()?;
                    let mut lanes = [None; norm::LANES];
                    for (lane, key) in lanes.iter_mut().zip(h.lanes) {
                        *lane = key.map(|q| fp32(2 * k + 1, 3 * q + 1)).transpose()?;
                    }
                    Ok((acc, lanes))
                });
                let (trace, rows) = air.trace::<Val>(&inputs.collect::<Result<Vec<_>, Error>>()?)?;
                let mut outputs = Vec::new();
                for (h, row) in air.heads.iter().zip(rows) {
                    for (i, y) in row.into_iter().enumerate() {
                        outputs.push((n * h.head + i, at(out, n * h.head + i)?.into(), y.into()));
                    }
                }
                (trace, outputs)
            }
            (Op::Value(h, e), air @ (PocAir::Value(_) | PocAir::SplitValue(_))) => {
                // the tensors: the entries, the states if a block rescales, the accumulators
                let (n, blocks, per) = (d.head_dim, self.blocks(*h, e), self.tile() / norm::BLOCK);
                let inputs = blocks.iter().map(|b| {
                    let acc = b.prev.map(|p| (0..n).map(|i| fp32(out, 2 * (n * p + i))).collect::<Result<Vec<u32>, Error>>()).transpose()?;
                    let r = if b.rescale { Some(fp32(1, 4 * (b.index / per) + 2)?) } else { None };
                    let p = (0..b.keys).map(|i| at(0, 3 * (norm::BLOCK * b.index + i))).collect::<Result<Vec<u16>, Error>>()?;
                    let v = (0..b.keys).map(|i| kv(true, d.kv_group(*h), norm::BLOCK * b.index + i, 0, n)).collect::<Result<Vec<_>, Error>>()?;
                    Ok(value::Inputs { acc, r, p, v })
                });
                let inputs = inputs.collect::<Result<Vec<_>, Error>>()?;
                let (trace, after) = match air {
                    PocAir::Value(air) => air.trace::<Val>(&inputs)?,
                    PocAir::SplitValue(air) => air.trace::<Val>(&inputs)?,
                    _ => unreachable!(),
                };
                let mut outputs = Vec::new();
                for (b, acc) in blocks.iter().zip(after) {
                    for (i, y) in acc.into_iter().enumerate() {
                        outputs.push((n * b.index + i, fp32(out, 2 * (n * b.index + i))?, y));
                    }
                }
                (trace, outputs)
            }
            (Op::End(h, _), PocAir::SplitEnd(air)) => {
                // the tensors: acc, soft, state (the inputs), o, lse (the outputs)
                let n = air.dim;
                let inputs = air.ends.iter().map(|e| {
                    let acc = (0..n).map(|i| fp32(0, 2 * (n * e.block + i))).collect::<Result<Vec<u32>, Error>>()?;
                    let mut lanes = [None; norm::LANES];
                    for (lane, key) in lanes.iter_mut().zip(e.lanes) {
                        *lane = key.map(|q| fp32(1, 3 * q + 1)).transpose()?;
                    }
                    Ok((acc, lanes, fp32(2, 4 * e.tile)?))
                });
                let (trace, ends) = air.trace::<Val>(&inputs.collect::<Result<Vec<_>, Error>>()?)?;
                // o[s][i] as value n·s + i, lse[s] as n·NS + s
                let ns = self.kv_split().map_or(0, |s| s.ns);
                what = format!("L{l}/fa2/{h}/o and lse (lse[s] as value {} + s)", n * ns);
                let mut outputs = Vec::new();
                for (e, (o, lse)) in air.ends.iter().zip(ends) {
                    for (i, y) in o.into_iter().enumerate() {
                        outputs.push((n * e.split + i, fp32(3, 2 * (n * e.split + i))?, y));
                    }
                    outputs.push((n * ns + e.split, fp32(4, 2 * e.split)?, lse));
                }
                (trace, outputs)
            }
            (Op::Weights(e), PocAir::CombineWeights(air)) => {
                // per head row k: its lse (tensor 2k) and its weights (2k + 1)
                let inputs = air.rows.iter().enumerate().map(|(k, r)| (0..r.filled).map(|s| fp32(2 * k, 2 * s)).collect::<Result<Vec<u32>, Error>>());
                let (trace, weights) = air.trace::<Val>(&inputs.collect::<Result<Vec<_>, Error>>()?)?;
                let ns = self.kv_split().map_or(0, |s| s.ns);
                what = format!("the combine's weights of L{l} (head h's split s as value {ns}·h + s)");
                let mut outputs = Vec::new();
                for (k, (&h, w)) in e.iter().zip(weights).enumerate() {
                    for (s, &y) in w.w.iter().enumerate() {
                        outputs.push((ns * h + s, fp32(2 * k + 1, 2 * s)?, y));
                    }
                }
                (trace, outputs)
            }
            (Op::Combine(e), PocAir::CombineOut(air)) => {
                // per head row k: its splits' o (tensor 2k) and weights (2k + 1); the outputs last
                let n = air.dim;
                let inputs = air.rows.iter().enumerate().map(|(k, r)| {
                    let w = (0..r.filled).map(|s| fp32(2 * k + 1, 2 * s)).collect::<Result<Vec<u32>, Error>>()?;
                    let o = (0..r.filled).map(|s| (0..n).map(|i| fp32(2 * k, 2 * (n * s + i))).collect::<Result<Vec<u32>, Error>>()).collect::<Result<Vec<_>, Error>>()?;
                    Ok((w, o))
                });
                let (trace, rows) = air.trace::<Val>(&inputs.collect::<Result<Vec<_>, Error>>()?)?;
                let mut outputs = Vec::new();
                for (&h, row) in e.iter().zip(rows) {
                    for (i, y) in row.into_iter().enumerate() {
                        outputs.push((n * h + i, at(out, n * h + i)?.into(), y.into()));
                    }
                }
                (trace, outputs)
            }
            (Op::Silu(e) | Op::Mul(e) | Op::Res(e) | Op::Res1(e), PocAir::Point(air)) => {
                let inputs: Vec<(u16, u16)> = e.iter().map(|&j| Ok((at(0, j)?, if out > 1 { at(1, j)? } else { 0 }))).collect::<Result<_, Error>>()?;
                let (trace, results) = air.trace::<Val>(&inputs)?;
                let outputs = e.iter().zip(&results).map(|(&j, &r)| Ok((j, at(out, j)?.into(), r.into())));
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            _ => unreachable!(),
        };
        let relation = match outputs.into_iter().find(|&(_, committed, computed)| committed != computed) {
            Some((j, committed, computed)) => Err(Error::Relation(format!("value {j} of {what} is committed as {committed:#06x}, the operation gives {computed:#06x}"))),
            None => Ok(()),
        };
        Ok((trace, relation))
    }

    /// The elements that cannot be proven, each on its own, and why: out of scope, or a
    /// committed output that is not what the operation computes. Fails as a whole for an
    /// RMSNorm statement, which has no elements, or for openings that are not complete.
    pub fn exclusions(&self, o: &Opened) -> Result<Vec<(usize, Error)>, Error> {
        self.check()?;
        if self.op.whole() {
            return self.op_trace(o)?.1.map(|()| vec![]);
        }
        let (mut out, tensors) = (vec![], self.tensors());
        for &e in self.op.elements() {
            let one = Statement { op: self.op.with_elements(vec![e]), ..self.clone() };
            // the tensors of R2 this element reads, among the statement's
            let r2 = one.tensors().iter().map(|g| o.r2[tensors.iter().position(|t| t == g).expect("an element's tensors are the statement's")].clone()).collect();
            match one.op_trace(&Opened { r2, ..o.clone() }) {
                Ok((_, Ok(()))) => {}
                Ok((_, Err(err))) | Err(err @ Error::OutOfScope(_)) => out.push((e, err)),
                Err(err) => return Err(err),
            }
        }
        Ok(out)
    }
}

pub fn bf16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

// ---------------------------------------------------------------- elementwise operations

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// s = silu(g): streams g, s.
    Silu,
    /// m = bf16(s · u): streams s, u, m.
    Mul,
    /// c = bf16(a + b): streams a, b, c.
    Add,
}

/// One elementwise operation on n elements, one per row; element c sends its inputs and
/// its output as value c of their streams. Padding rows compute on zeros and send nothing.
#[derive(Clone, Debug)]
pub struct PointAir {
    pub kind: Kind,
    pub n: usize,
}

#[repr(C)]
struct PointScheduleCols<T> {
    /// 1 iff the row is an element.
    active: T,
    /// c.
    index: T,
}

const NUM_POINT_SCHEDULE_COLS: usize = size_of::<PointScheduleCols<u8>>();

#[repr(C)]
struct SiluCols<T> {
    g: T,
    s: T,
}

#[repr(C)]
struct ProductCols<T> {
    s: T,
    u: T,
    /// fp32_mul(s << 16, u << 16): exact, unless it underflows or overflows.
    mul: MulCols<T>,
    cast: EpilogueCols<T>,
}

impl PointAir {
    pub fn height(&self) -> usize {
        self.n.max(MIN_HEIGHT).next_power_of_two()
    }

    fn num_cols(&self) -> usize {
        match self.kind {
            Kind::Silu => size_of::<SiluCols<u8>>(),
            Kind::Mul => size_of::<ProductCols<u8>>(),
            Kind::Add => bf16_add::NUM_ADD_COLS,
        }
    }

    /// The trace for the inputs (a, b) of every element (b unused for `Silu`), and the
    /// outputs.
    pub fn trace<F: Field>(&self, inputs: &[(u16, u16)]) -> Result<(RowMajorMatrix<F>, Vec<u16>), OutOfScope> {
        assert_eq!(inputs.len(), self.n);
        let width = self.num_cols();
        let mut values = F::zero_vec(self.height() * width);
        let mut out = Vec::with_capacity(self.n);
        for (c, row) in values.chunks_mut(width).enumerate() {
            let (a, b) = inputs.get(c).copied().unwrap_or((0, 0));
            let y = match self.kind {
                Kind::Silu => {
                    let r: &mut SiluCols<F> = view_mut(row);
                    (r.g, r.s) = (F::from_u16(a), F::from_u16(silu(a)));
                    silu(a)
                }
                Kind::Mul => {
                    let r: &mut ProductCols<F> = view_mut(row);
                    (r.s, r.u) = (F::from_u16(a), F::from_u16(b));
                    let product = fp32::fill_mul(&mut r.mul, u32::from(a) << 16, u32::from(b) << 16)
                        .map_err(|e| OutOfScope(format!("element {c}: {a:#06x} · {b:#06x}: {}", e.0)))?;
                    epilogue::fill(&mut r.cast, product)
                }
                Kind::Add => bf16_add::fill::<F>(view_mut::<F, Bf16AddCols<F>>(row), a, b).map_err(|e| OutOfScope(format!("element {c}: {a:#06x} + {b:#06x}: {}", e.0)))?,
            };
            if c < self.n {
                out.push(y);
            }
        }
        Ok((RowMajorMatrix::new(values, width), out))
    }
}

impl<F: Field> BaseAir<F> for PointAir {
    fn width(&self) -> usize {
        self.num_cols()
    }

    fn preprocessed_width(&self) -> usize {
        NUM_POINT_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_POINT_SCHEDULE_COLS);
        for (c, row) in values.chunks_mut(NUM_POINT_SCHEDULE_COLS).take(self.n).enumerate() {
            let s: &mut PointScheduleCols<F> = view_mut(row);
            (s.active, s.index) = (F::ONE, F::from_usize(c));
        }
        Some(RowMajorMatrix::new(values, NUM_POINT_SCHEDULE_COLS))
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

impl<AB: InteractionBuilder> Air<AB> for PointAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row: Vec<AB::Var> = main.current_slice().to_vec();
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &PointScheduleCols<AB::Var> = view(&schedule);
        let widen = |bf16: AB::Var| AB::Expr::from(bf16) * AB::Expr::from_u32(1 << 16);
        let sends: Vec<AB::Expr> = match self.kind {
            Kind::Silu => {
                let r: &SiluCols<AB::Var> = view(&row);
                SILU.lookup_key(builder, [r.g, r.s], Count::bounded(AB::Expr::ONE, 1));
                vec![r.g.into(), r.s.into()]
            }
            Kind::Mul => {
                let r: &ProductCols<AB::Var> = view(&row);
                let (a, b, product) = fp32::eval_mul::<AB>(builder, &r.mul);
                builder.assert_eq(a, widen(r.s));
                builder.assert_eq(b, widen(r.u));
                vec![r.s.into(), r.u.into(), epilogue::eval::<AB>(builder, &r.cast, product)]
            }
            Kind::Add => {
                let (a, b, c) = bf16_add::eval::<AB>(builder, view(&row));
                vec![a, b, c]
            }
        };
        for (stream, value) in sends.into_iter().enumerate() {
            BUS.send(builder, [AB::Expr::from_usize(stream), s.index.into(), value], Count::bounded(s.active.into(), 1));
        }
    }
}

// ---------------------------------------------------------------- the AIRs as one type

/// An operation's AIR or the openings, as one type for p3-batch-stark.
#[derive(Clone, Debug)]
pub enum PocAir {
    Embed(EmbedAir),
    Rms(HiddenRmsNormAir),
    KWalk(HiddenKWalkAir),
    SplitK(SplitKAir),
    Point(PointAir),
    Rope(RopeAir),
    State(StateAir),
    Soft(SoftAir),
    Norm(NormAir),
    Value(ValueAir),
    /// FlashAttention's split-KV kernel (`splitkv.rs`, `combine.rs`).
    SplitState(SplitStateAir),
    SplitSoft(SplitSoftAir),
    SplitValue(SplitValueAir),
    SplitEnd(SplitEndAir),
    CombineWeights(CombineWeightsAir),
    CombineOut(CombineOutAir),
    /// RMSNorm over fewer than 16 tensor rows (`rmsnorm_tree.rs`), and the next token
    /// (`argmax.rs`): a column's.
    RmsTree(RmsNormTreeAir),
    Argmax(ArgmaxAir),
    /// The binding of the token ids to the client's commitment (`bind.rs`).
    Bind(BindAir),
    Open(OpenAir),
}

macro_rules! each_air {
    ($self:expr, $a:ident => $e:expr) => {
        match $self {
            PocAir::Embed($a) => $e,
            PocAir::Rms($a) => $e,
            PocAir::KWalk($a) => $e,
            PocAir::SplitK($a) => $e,
            PocAir::Point($a) => $e,
            PocAir::Rope($a) => $e,
            PocAir::State($a) => $e,
            PocAir::Soft($a) => $e,
            PocAir::Norm($a) => $e,
            PocAir::Value($a) => $e,
            PocAir::SplitState($a) => $e,
            PocAir::SplitSoft($a) => $e,
            PocAir::SplitValue($a) => $e,
            PocAir::SplitEnd($a) => $e,
            PocAir::CombineWeights($a) => $e,
            PocAir::CombineOut($a) => $e,
            PocAir::RmsTree($a) => $e,
            PocAir::Argmax($a) => $e,
            PocAir::Bind($a) => $e,
            PocAir::Open($a) => $e,
        }
    };
}

impl PocAir {
    pub fn height(&self) -> usize {
        each_air!(self, a => a.height())
    }
}

impl<F: Field> BaseAir<F> for PocAir {
    fn width(&self) -> usize {
        each_air!(self, a => BaseAir::<F>::width(a))
    }

    fn preprocessed_width(&self) -> usize {
        each_air!(self, a => BaseAir::<F>::preprocessed_width(a))
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        each_air!(self, a => a.preprocessed_trace())
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        each_air!(self, a => BaseAir::<F>::main_next_row_columns(a))
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        each_air!(self, a => BaseAir::<F>::preprocessed_next_row_columns(a))
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        each_air!(self, a => BaseAir::<F>::max_constraint_degree(a))
    }
}

impl<AB: InteractionBuilder> Air<AB> for PocAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        each_air!(self, a => a.eval(builder))
    }
}

// ---------------------------------------------------------------- proofs

/// The traces of the statement's AIRs, without the prover's checks of `witness`: what a
/// prover that ignores them could prove from. The AIRs reject them unless those hold.
pub fn traces(st: &Statement, o: &Opened) -> Result<[RowMajorMatrix<Val>; 2], Error> {
    st.check()?;
    let (op, _) = st.op_trace(o)?;
    let (open, compressions) = st.openings(o)?;
    Ok([op, open.trace(compressions)])
}

/// The traces of the statement's AIRs and the number of compressions. Fails unless every
/// committed output is what the operation computes, and the openings hash to the public
/// roots under keys that match the key commitments.
pub fn witness(st: &Statement, o: &Opened) -> Result<([RowMajorMatrix<Val>; 2], usize), Error> {
    st.check()?;
    let (op, relation) = st.op_trace(o)?;
    relation?;
    let (mut b, mut public) = (Builder::default(), Public::default());
    st.open_into(&mut b, &mut public, o, 0, "")?;
    let (open, compressions) = b.finish();
    check_public(&open, &compressions, &public)?;
    let n = compressions.len();
    Ok(([op, open.trace(compressions)], n))
}

/// The compressions of openings that hold every chunk the statements read once, however many
/// of them read it: what the parts of a bundle would need if they shared their openings
/// (`bundle.rs`; not built), for statements of one token under the same roots.
pub fn shared_compressions(parts: &[Statement]) -> Result<usize, Error> {
    use std::collections::BTreeSet;
    // per message, by a name: its length and the chunks read
    let mut messages: BTreeMap<String, (usize, BTreeSet<usize>)> = BTreeMap::new();
    let mut read = |name: String, bytes: usize, chunks: &mut dyn Iterator<Item = usize>| messages.entry(name).or_insert((bytes, BTreeSet::new())).1.extend(chunks);
    let slot = |index: usize| chunks_of(32 * index, 32 * index + 32).start;
    for st in parts {
        st.check()?;
        let (d, l, plan) = (&st.dims, st.layer, st.plan());
        for (g, chunks) in &plan.r2 {
            read(format!("R2/{}", g.name(l)), st.bytes(*g), &mut chunks.iter().map(|c| c.index));
            read("R2 top".into(), 32 * st.r2_groups(), &mut [slot(st.r2_index(*g))].into_iter());
        }
        if let Some((w, rows)) = &plan.w {
            let (n, k) = d.w_shape(*w);
            for (row, chunks) in rows {
                read(format!("W/{}/{row}", w.name(l)), 2 * k, &mut chunks.iter().map(|c| c.index));
                if n > 1 {
                    read(format!("W/{} rows", w.name(l)), 32 * n, &mut [slot(*row)].into_iter());
                }
            }
            read("W top".into(), 32 * d.w_groups(), &mut [slot(d.w_index(l, *w))].into_iter());
        }
        if let Some(w) = plan.indexed {
            read("W top".into(), 32 * d.w_groups(), &mut [slot(d.w_index(l, w))].into_iter());
        }
        let (r1, r0) = st.flats();
        for (name, bytes, chunks) in [("R1", r1, &plan.r1), ("R0", r0, &plan.r0), ("T", st.token_flat(), &plan.t)] {
            if let Some(bytes) = bytes {
                read(name.into(), bytes, &mut chunks.iter().map(|c| c.index));
            }
        }
    }
    // one key per commitment, and every message's chunks with their paths
    let mut b = Builder::default();
    let mut keys: BTreeMap<&str, usize> = BTreeMap::new();
    for (name, (bytes, chunks)) in &messages {
        let tree = name.split([' ', '/']).next().unwrap();
        let key = *keys.entry(tree).or_insert_with(|| b.key([0; 8], [0; 8]));
        b.open(key, &Message::dummy(*bytes), chunks.iter().map(|&c| Chunk::free(c)).collect()).map_err(Error::Opening)?;
    }
    Ok(b.steps.len())
}

/// The prover's checks of `witness` without the traces: the number of compressions.
pub fn precheck(st: &Statement, o: &Opened) -> Result<usize, Error> {
    st.check()?;
    st.op_trace(o)?.1?;
    let (mut b, mut public) = (Builder::default(), Public::default());
    st.open_into(&mut b, &mut public, o, 0, "")?;
    let (open, compressions) = b.finish();
    check_public(&open, &compressions, &public)?;
    Ok(compressions.len())
}

/// Every public row of the openings has its public value: the keys match their commitments and
/// the opened chunks hash to the roots.
pub(crate) fn check_public(open: &OpenAir, compressions: &[Compression], public: &Public) -> Result<(), Error> {
    match public.rows.iter().find(|&&(row, _)| open.steps[row].public != Some(compressions[row].cv_out())) {
        Some((_, what)) => Err(Error::Opening(what.clone())),
        None => Ok(()),
    }
}

pub fn prove(f: FriChoice, config: &HidingConfig, st: &Statement, o: &Opened) -> Result<HiddenProof, Error> {
    let (traces, _) = witness(st, o)?;
    let (airs, _) = st.airs()?;
    Ok(stark::prove_hidden_batch(f, config, &airs, traces.into(), vec![vec![], vec![]]))
}

pub fn verify(f: FriChoice, config: &HidingConfig, st: &Statement, proof: &HiddenProof) -> Result<(), Error> {
    let (airs, heights) = st.airs()?;
    stark::verify_hidden_batch(f, config, &airs, &heights, vec![vec![], vec![]], proof).map_err(Error::Proof)
}
