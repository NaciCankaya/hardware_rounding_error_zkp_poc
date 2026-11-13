//! Elements of one layer in the sampled-replay PoC (`poc/slices.py`), against the PoC's
//! commitments as they are: the proof opens every input and output up to the public roots of
//! W, R2, R1 and R0 (`blake3_open.rs`).
//!
//! One proof is one operation of a layer on a list of elements:
//!
//! ```text
//! Rms          rms2      = rmsnorm(res1, rms2.w)                       ("rms", l, 2)
//! Gemm(proj)   proj[n]   = bf16(dot(x, proj.w[n]))                     ("gemm", l, proj, n)
//!                          x = rms2 for gate and up, mul for down,
//!                              rms1 for q and k, fa2_out for o
//! Silu         silu[j]   = silu(gate[j])                               ("silu", l, j)
//! Mul          mul[j]    = bf16(silu[j] · up[j])                       ("mul", l, j)
//! Res          res2[j]   = bf16(res1[j] + down[j])                     ("res", l, 2, j)
//!
//! Rms1         rms1      = rms_norm(prev, rms1.w)                      ("rms", l, 1)
//!                          prev = res2 of layer l - 1, the embedding row for l = 0
//! QkNorm(q|k)  norm[h]   = rms_norm(proj[h], norm.w), one head row     ("qk_norm", l, q|k, h)
//! GemmV        v[n]      = bf16(k_walk(rms1, v.w[n]))                  ("gemm", l, "v", n)
//!                          value n of the token's value rows in R1
//! Score(h)     score[n]  = k_walk(q_rope[h], key row n), FP32          ("fa2_score", l, h, n)
//!                          the key rows of positions n in R1, or in R0 if cached
//! Res1         res1[j]   = bf16(prev[j] + o_proj[j])                   ("res", l, 1, j)
//! ```
//!
//! Statement: for public roots and key commitments of W and R2 (the challenged token's),
//! a layer, an operation and its elements, there are keys, tensors and paths such that the
//! relation holds on the committed values. The tensors of R2 hang under the token's root
//! (tensor -> token), the weight rows under W's (row -> tensor -> model); a weight vector
//! (rms2.w) is its own tensor digest. GemmV and Score also take the roots and key
//! commitments of R1 (the request's round one) and, with a cached context, R0: flat
//! commitments, one message each, whose chunks hang under the root directly. They take the
//! token's position, the request's tokens and the context's length, which place the rows.
//!
//! Each operation has its AIR, which sends the values it reads and writes on `hidden::BUS`
//! as (stream, index, value); `OpenAir` receives them in the opened chunks. The prover's
//! witness is what the elements' openings give (`Opened`): the keys, the opened chunks of
//! each message with the siblings on their paths, and the weight rows.
//!
//! Not covered: the last layer's res2 (it is R1's `hidden`), RMSNorm's sum for fewer than 16
//! tokens and QK-norm's for fewer than 16 head rows (PyTorch then reduces with another tree),
//! and GemmV and Score in the protocol variant that keeps the key and value rows in R2.

use std::collections::BTreeMap;
use std::fmt;

use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;
use serde::Deserialize;

use crate::b3tree::{Compression, Cv, Message};
use crate::bf16_add::{self, Bf16AddCols};
use crate::b3tree::{BLOCK_BYTES, CHUNK_BYTES};
use crate::blake3_open::{Builder, Chunk, OpenAir, WordRange, chunks_of};
use crate::cols::{view, view_mut};
use crate::decode::OutOfScope;
use crate::epilogue::{self, EpilogueCols, fp32_to_bf16_rne};
use crate::fp32::{self, MulCols};
use crate::hidden::{self, BUS, HiddenKWalkAir, MIN_HEIGHT, Shape};
use crate::rmsnorm::{self, HiddenRmsNormAir, STREAM_W, STREAM_X, STREAM_Y};
use crate::silu::silu;
use crate::stark::{self, FriChoice, HiddenProof, HidingConfig, Val};
use crate::table::SILU;

/// BF16 values per chunk.
const CHUNK_VALUES: usize = 512;

/// RMSNorm's sum is one warp's tree (`rmsnorm.rs`) from this many tokens on: PyTorch's
/// reduce_kernel then has blocks of 16 rows of 32 threads.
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
    /// R2 holds the key and value rows the token reads (`r2_groups(kv_rows=True)`): the
    /// protocol variant without them in R1 (`r1_kv: False`).
    pub kv_rows: bool,
}

pub const QWEN3_4B: Dims = Dims { layers: 36, hidden: 2560, ffn: 9728, heads: 32, kv_heads: 8, head_dim: 128, kv_rows: false };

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
}

/// A tensor of W in a layer.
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
        };
        format!("L{l}/{short}")
    }
}

impl Dims {
    /// Tensors of W (`slices.w_groups`).
    pub fn w_groups(&self) -> usize {
        11 * self.layers + 2
    }

    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub fn w_index(&self, layer: usize, w: W) -> usize {
        let i = match w {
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
            W::Rms1 | W::Rms2 => (1, self.hidden),
            W::QNorm | W::KNorm => (1, self.head_dim),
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
        }
    }

    /// The BF16 values of a tensor of R2; 0 for a tensor of other values (`r2_bytes`).
    pub fn r2_values(&self, g: R2) -> usize {
        match g {
            R2::Score(_) => 0,
            R2::Gate | R2::Up | R2::Silu | R2::Mul => self.ffn,
            R2::Prev | R2::Rms1 | R2::OProj | R2::Res1 | R2::Rms2 | R2::Down | R2::Res2 => self.hidden,
            R2::QProj | R2::QNorm | R2::QRope | R2::Fa2Out => self.q_dim(),
            R2::KProj | R2::KNorm => self.kv_dim(),
        }
    }

    /// The bytes of a tensor of R2 of a token with `keys` keys (its position + 1).
    pub fn r2_bytes(&self, g: R2, keys: usize) -> usize {
        match g {
            R2::Score(_) => 4 * keys,
            g => 2 * self.r2_values(g),
        }
    }

    /// The KV head whose key and value rows a head reads.
    pub fn kv_group(&self, head: usize) -> usize {
        head / (self.heads / self.kv_heads)
    }

    /// The bytes of a round-one message of `tokens` tokens (`r1.segments`): the token ids, padded
    /// to whole chunks, the last hidden states, and with `kv` every layer's key and value rows.
    pub fn flat_bytes(&self, tokens: usize, kv: bool) -> usize {
        CHUNK_BYTES * (4 * tokens).div_ceil(CHUNK_BYTES) + 2 * self.hidden * tokens + if kv { 4 * self.kv_dim() * tokens * self.layers } else { 0 }
    }

    /// The byte offset, in a round-one message of `tokens` tokens, of the key (or value) row of
    /// KV head `group` at position `pos` of layer `layer` (`r1.leaf_range`).
    pub fn flat_kv_offset(&self, tokens: usize, layer: usize, value: bool, pos: usize, group: usize) -> usize {
        let segment = 2 * self.kv_dim() * tokens;
        self.flat_bytes(tokens, false) + (2 * layer + usize::from(value)) * segment + 2 * self.kv_dim() * pos + 2 * self.head_dim * group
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
}

impl Op {
    /// The operation's name in the jobs (`poc/zk.py`).
    pub fn parse(name: &str, head: Option<usize>, elements: Vec<usize>) -> Result<Self, Error> {
        if head.is_some() != (name == "score") {
            return Err(Error::Statement(format!("operation {name} with head {head:?}")));
        }
        Ok(match name {
            "score" => Self::Score(head.unwrap(), elements),
            "v" => Self::GemmV(elements),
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
            _ => return Err(Error::Statement(format!("no operation {name} on elements {elements:?}"))),
        })
    }

    pub fn elements(&self) -> &[usize] {
        match self {
            Self::Rms | Self::Rms1 => &[],
            Self::Gemm(_, e) | Self::Silu(e) | Self::Mul(e) | Self::Res(e) | Self::Res1(e) | Self::QkNorm(_, e) | Self::GemmV(e) | Self::Score(_, e) => e,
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
        }
    }

    /// The operation has no elements: one whole row.
    pub fn whole(&self) -> bool {
        matches!(self, Self::Rms | Self::Rms1)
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
}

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
    /// R1 and R0, if the statement reads them (`Statement::flats`).
    pub r1: Option<Flat>,
    pub r0: Option<Flat>,
}

/// What an operation opens: tensors of R2 with their chunks, rows of a tensor of W, and chunks
/// of R1 and R0.
#[derive(Default)]
struct Plan {
    r2: Vec<(R2, Vec<Chunk>)>,
    w: Option<(W, Rows)>,
    r1: Vec<Chunk>,
    r0: Vec<Chunk>,
}

impl Plan {
    fn new(r2: Vec<(R2, Vec<Chunk>)>, w: Option<(W, Rows)>) -> Self {
        Self { r2, w, ..Self::default() }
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

/// BF16 value j of an opened message.
fn value(m: &Message, j: usize) -> Result<u16, String> {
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
        }
    }

    /// The operation reads or writes key and value rows.
    fn reads_kv(&self) -> bool {
        matches!(self.op, Op::GemmV(_) | Op::Score(..))
    }

    pub fn check(&self) -> Result<(), Error> {
        if self.reads_kv() {
            if self.dims.kv_rows {
                return Err(Error::Statement("the key and value rows are in R2 (no KV in round one): not covered".into()));
            }
            if self.token < self.ctx || self.token >= self.ctx + self.tokens {
                return Err(Error::Statement(format!("token {} is not among the request's {} tokens after {}", self.token, self.tokens, self.ctx)));
            }
        }
        let (e, n) = self.elements();
        let mut sorted = e.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        if self.layer >= self.dims.layers || sorted.len() != e.len() || e.iter().any(|&j| j >= n) || (e.is_empty() && !self.op.whole()) {
            return Err(Error::Statement(format!("layer {} or elements {e:?} out of range, repeated or empty", self.layer)));
        }
        match &self.op {
            Op::Res(_) if self.layer + 1 == self.dims.layers => return Err(Error::Statement("the last layer's res2 is R1's hidden".into())),
            Op::Gemm(..) | Op::GemmV(_) => {
                Shape::new(self.dims.w_shape(self.op_w().unwrap()).1, 1, e.len())?;
            }
            Op::Score(h, _) => {
                if *h >= self.dims.heads {
                    return Err(Error::Statement(format!("head {h} of {}", self.dims.heads)));
                }
                Shape::new(self.dims.head_dim, 1, e.len())?;
            }
            Op::Rms | Op::Rms1 if self.tokens < RMS_MIN_TOKENS => {
                return Err(Error::OutOfScope(format!("RMSNorm's sum over {} tokens takes another reduction tree", self.tokens)));
            }
            Op::Rms | Op::Rms1 => {
                HiddenRmsNormAir::new(self.dims.hidden)?;
            }
            Op::QkNorm(qk, e) => {
                if e.len() != 1 {
                    return Err(Error::Statement(format!("QK-norm takes one head row per statement, not {}", e.len())));
                }
                let rows = self.tokens * qk.heads(&self.dims);
                if rows < RMS_MIN_TOKENS {
                    return Err(Error::OutOfScope(format!("QK-norm's sum over {rows} head rows takes another reduction tree")));
                }
                HiddenRmsNormAir::new(self.dims.head_dim)?;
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
            _ => None,
        }
    }

    /// The byte offset of the key (or value) row of KV head `group` at position `pos`, and whether
    /// it is in R0 (a cached position) or in R1.
    pub fn kv_row(&self, value: bool, group: usize, pos: usize) -> (bool, usize) {
        let d = &self.dims;
        if pos < self.ctx {
            (true, d.flat_kv_offset(self.ctx, self.layer, value, pos, group))
        } else {
            (false, d.flat_kv_offset(self.tokens, self.layer, value, pos - self.ctx, group))
        }
    }

    /// Streams of `hidden::BUS`. Rms: `rmsnorm`'s. Gemm with N outputs: 0 = x, 1 + c =
    /// weight row c, 1 + N = the outputs. Score with N keys: 0 = the query row, 1 + c = key row
    /// c, 1 + N = the scores' halves. The others: the inputs, then the output.
    fn plan(&self) -> Plan {
        let d = &self.dims;
        match &self.op {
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
                // output n is value n mod head_dim of the token's value row of KV head n / head_dim
                let rows = e.iter().enumerate().map(|(c, &n)| (n, words(d.hidden, 1 + c, 1))).collect();
                let mut r1 = Vec::new();
                let place = |n: usize| self.kv_row(true, n / d.head_dim, self.token).1 / 2 + n % d.head_dim;
                pick(&mut r1, e.iter().enumerate().map(|(c, &n)| (place(n), c)), 1 + e.len());
                Plan { r1, ..Plan::new(vec![(R2::Rms1, words(d.hidden, 0, e.len()))], Some((W::V, rows))) }
            }
            Op::Score(h, e) => {
                let words = d.head_dim / 2;
                let mut q = Vec::new();
                add_row(&mut q, 2 * d.head_dim * h, words, 0, e.len());
                let (mut r1, mut r0) = (Vec::new(), Vec::new());
                for (c, &key) in e.iter().enumerate() {
                    let (cached, offset) = self.kv_row(false, d.kv_group(*h), key);
                    add_row(if cached { &mut r0 } else { &mut r1 }, offset, words, 1 + c, 1);
                }
                Plan { r1, r0, ..Plan::new(vec![(R2::QRope, q), (R2::Score(*h), halves(e, 1 + e.len()))], None) }
            }
            Op::Silu(e) => Plan::new(vec![(R2::Gate, picks(e, 0)), (R2::Silu, picks(e, 1))], None),
            Op::Mul(e) => Plan::new(vec![(R2::Silu, picks(e, 0)), (R2::Up, picks(e, 1)), (R2::Mul, picks(e, 2))], None),
            Op::Res(e) => Plan::new(vec![(R2::Res1, picks(e, 0)), (R2::Down, picks(e, 1)), (R2::Res2, picks(e, 2))], None),
            Op::Res1(e) => Plan::new(vec![(R2::Prev, picks(e, 0)), (R2::OProj, picks(e, 1)), (R2::Res1, picks(e, 2))], None),
        }
    }

    /// The tensors of R2 the statement opens.
    pub fn tensors(&self) -> Vec<R2> {
        self.plan().r2.into_iter().map(|(g, _)| g).collect()
    }

    /// The bytes of a tensor of R2 for this token.
    pub fn bytes(&self, g: R2) -> usize {
        self.dims.r2_bytes(g, self.token + 1)
    }

    /// The tensor of W and its rows the statement opens.
    pub fn weights(&self) -> Option<(W, Vec<usize>)> {
        self.plan().w.map(|(w, rows)| (w, rows.into_iter().map(|(n, _)| n).collect()))
    }

    /// The bytes of R1 and of R0, each if the statement opens it.
    pub fn flats(&self) -> (Option<usize>, Option<usize>) {
        let plan = self.plan();
        let bytes = |chunks: &[Chunk], tokens: usize, kv: bool| (!chunks.is_empty()).then(|| self.dims.flat_bytes(tokens, kv));
        (bytes(&plan.r1, self.tokens, !self.dims.kv_rows), bytes(&plan.r0, self.ctx, true))
    }

    pub fn dummy(&self) -> Opened {
        let d = &self.dims;
        let (r1, r0) = self.flats();
        let flat = |bytes: Option<usize>| bytes.map(|n| Flat { key: [0; 8], msg: Message::dummy(n) });
        Opened {
            r2_key: [0; 8],
            r2: self.tensors().into_iter().map(|g| Message::dummy(self.bytes(g))).collect(),
            r2_top: Message::dummy(32 * d.r2_groups()),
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
        }
    }

    /// The openings, and their compressions for `o`.
    pub fn openings(&self, o: &Opened) -> Result<(OpenAir, Vec<Compression>), Error> {
        let (d, l) = (&self.dims, self.layer);
        let plan = self.plan();
        let mut b = Builder::default();
        let at = |what: String| move |e: String| Error::Opening(format!("{what}: {e}"));

        // R2: the tensors, then the token's list
        let key = b.key(o.r2_key, self.r2_key);
        let mut tensors = Vec::with_capacity(plan.r2.len());
        for ((g, chunks), m) in plan.r2.into_iter().zip(&o.r2) {
            tensors.push((d.r2_index(l, g), b.open(key, m, chunks).map_err(at(g.name(l)))?.0));
        }
        let (root, _) = b.open(key, &o.r2_top, listed(&tensors)).map_err(at("R2's tensor digests".into()))?;
        b.publish(root, self.r2_root);

        // W: the rows, their tensor's list (a vector is its own digest), the model's list
        if let Some((w, rows)) = plan.w {
            let o = o.w.as_ref().ok_or_else(|| Error::Opening(format!("{} is not opened", w.name(l))))?;
            let key = b.key(o.key, self.w_key);
            let mut digests = Vec::with_capacity(rows.len());
            for (n, chunks) in rows {
                let m = o.rows.get(&n).ok_or_else(|| Error::Opening(format!("row {n} of {} is not opened", w.name(l))))?;
                digests.push((n, b.open(key, m, chunks).map_err(at(format!("row {n} of {}", w.name(l))))?.0));
            }
            let tensor = match &o.list {
                Some(list) => b.open(key, list, listed(&digests)).map_err(at(format!("the row digests of {}", w.name(l))))?.0,
                None => digests[0].1,
            };
            let (root, _) = b.open(key, &o.top, listed(&[(d.w_index(l, w), tensor)])).map_err(at("W's tensor digests".into()))?;
            b.publish(root, self.w_root);
        }

        // R1 and R0: chunks of the one message, up to its root
        for (name, chunks, flat, root, commitment) in [("R1", plan.r1, &o.r1, self.r1_root, self.r1_key), ("R0", plan.r0, &o.r0, self.r0_root, self.r0_key)] {
            if chunks.is_empty() {
                continue;
            }
            let flat = flat.as_ref().ok_or_else(|| Error::Opening(format!("{name} is not opened")))?;
            let key = b.key(flat.key, commitment);
            let (row, _) = b.open(key, &flat.msg, chunks).map_err(at(name.into()))?;
            b.publish(row, root);
        }
        Ok(b.finish())
    }

    /// What each public row of the openings checks, in their order.
    fn published(&self) -> Vec<String> {
        let plan = self.plan();
        let used = [("R2", true), ("W", plan.w.is_some()), ("R1", !plan.r1.is_empty()), ("R0", !plan.r0.is_empty())];
        let names = used.iter().filter(|u| u.1).map(|u| u.0);
        names.flat_map(|n| [format!("the {n} key does not match its commitment"), format!("the openings do not hash to the {n} root")]).collect()
    }

    fn op_air(&self) -> PocAir {
        let d = &self.dims;
        match &self.op {
            Op::Rms | Op::Rms1 => PocAir::Rms(HiddenRmsNormAir { h: d.hidden }),
            Op::QkNorm(..) => PocAir::Rms(HiddenRmsNormAir { h: d.head_dim }),
            Op::Gemm(proj, e) => PocAir::KWalk(HiddenKWalkAir { shape: Shape { k: d.r2_values(proj.io().0), m: 1, n: e.len() }, fp32: false }),
            Op::GemmV(e) => PocAir::KWalk(HiddenKWalkAir { shape: Shape { k: d.hidden, m: 1, n: e.len() }, fp32: false }),
            Op::Score(_, e) => PocAir::KWalk(HiddenKWalkAir { shape: Shape { k: d.head_dim, m: 1, n: e.len() }, fp32: true }),
            Op::Silu(e) => PocAir::Point(PointAir { kind: Kind::Silu, n: e.len() }),
            Op::Mul(e) => PocAir::Point(PointAir { kind: Kind::Mul, n: e.len() }),
            Op::Res(e) | Op::Res1(e) => PocAir::Point(PointAir { kind: Kind::Add, n: e.len() }),
        }
    }

    /// [the operation, the openings] and their heights.
    pub fn airs(&self) -> Result<([PocAir; 2], [usize; 2]), Error> {
        self.check()?;
        let op = self.op_air();
        let (open, _) = self.openings(&self.dummy())?;
        let heights = [op.height(), open.height()];
        Ok(([op, PocAir::Open(open)], heights))
    }

    /// The trace of the operation's AIR on the opened inputs, and whether the committed
    /// outputs are what it computes. Fails if the inputs are out of the AIR's scope.
    fn op_trace(&self, o: &Opened) -> Result<(RowMajorMatrix<Val>, Result<(), Error>), Error> {
        let (d, l, tensors) = (&self.dims, self.layer, self.tensors());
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
        let kwalk = |a: &[u16], b: &[Vec<u16>], height: usize| {
            let a: Vec<&[u16]> = vec![a; b.len()];
            let b: Vec<&[u16]> = b.iter().map(Vec::as_slice).collect();
            hidden::kwalk_trace::<Val>(&a, &b, height)
        };
        // the output tensor, and (index, committed, computed) of every output
        let out = tensors.len() - 1;
        let mut what = tensors[out].name(l);
        let (trace, outputs): (_, Vec<(usize, u32, u32)>) = match (&self.op, self.op_air()) {
            (Op::Rms | Op::Rms1 | Op::QkNorm(..), PocAir::Rms(air)) => {
                // one row of air.h values: the whole tensor, or head e of it
                let start = if let Op::QkNorm(_, e) = &self.op { air.h * e[0] } else { 0 };
                let row = |t: usize| (start..start + air.h).map(|j| at(t, j)).collect::<Result<Vec<u16>, Error>>();
                let (x, y) = (row(0)?, row(1)?);
                let wit = rmsnorm::trace::<Val>(&x, &rows(0)?)?;
                (wit.trace, (0..y.len()).map(|j| (start + j, y[j].into(), wit.y[j].into())).collect())
            }
            (Op::Gemm(_, e), PocAir::KWalk(air)) => {
                let b: Vec<Vec<u16>> = e.iter().map(|&n| rows(n)).collect::<Result<_, _>>()?;
                let (trace, results) = kwalk(&all(0)?, &b, air.height())?;
                let outputs = e.iter().zip(&results).map(|(&n, &r)| Ok((n, at(out, n)?.into(), fp32_to_bf16_rne(r).into())));
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            (Op::GemmV(e), PocAir::KWalk(air)) => {
                let b: Vec<Vec<u16>> = e.iter().map(|&n| rows(n)).collect::<Result<_, _>>()?;
                let (trace, results) = kwalk(&all(0)?, &b, air.height())?;
                what = format!("L{l}'s value rows of token {} in R1", self.token);
                let place = |n: usize| self.kv_row(true, n / d.head_dim, self.token).1 / 2 + n % d.head_dim;
                let outputs = e.iter().zip(&results).map(|(&n, &r)| Ok((n, flat(false, place(n), 1)?[0].into(), fp32_to_bf16_rne(r).into())));
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            (Op::Score(h, e), PocAir::KWalk(air)) => {
                let q = span(&o.r2[0], d.head_dim * h, d.head_dim).map_err(opening(tensors[0].name(l)))?;
                let keys = e.iter().map(|&key| {
                    let (cached, offset) = self.kv_row(false, d.kv_group(*h), key);
                    flat(cached, offset / 2, d.head_dim)
                });
                let (trace, results) = kwalk(&q, &keys.collect::<Result<Vec<_>, _>>()?, air.height())?;
                let committed = |n: usize| Ok::<u32, Error>(u32::from(at(out, 2 * n)?) | u32::from(at(out, 2 * n + 1)?) << 16);
                let outputs = e.iter().zip(&results).map(|(&n, &r)| Ok((n, committed(n)?, r)));
                (trace, outputs.collect::<Result<_, Error>>()?)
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
        let mut out = vec![];
        for &e in self.op.elements() {
            let one = Statement { op: self.op.with_elements(vec![e]), ..self.clone() };
            match one.op_trace(o) {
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
    Rms(HiddenRmsNormAir),
    KWalk(HiddenKWalkAir),
    Point(PointAir),
    Open(OpenAir),
}

macro_rules! each_air {
    ($self:expr, $a:ident => $e:expr) => {
        match $self {
            PocAir::Rms($a) => $e,
            PocAir::KWalk($a) => $e,
            PocAir::Point($a) => $e,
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
    let (open, compressions) = st.openings(o)?;
    let published = open.steps.iter().zip(&compressions).filter_map(|(s, c)| s.public.map(|d| d == c.cv_out()));
    if let Some((i, _)) = published.enumerate().find(|&(_, ok)| !ok) {
        return Err(Error::Opening(st.published()[i].clone()));
    }
    let n = compressions.len();
    Ok(([op, open.trace(compressions)], n))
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
