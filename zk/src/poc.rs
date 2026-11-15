//! The elements of the sampled-replay PoC (`poc/slices.py`) against its commitments as they
//! are: the proof opens every input and output up to the public roots of W, R1 and R2
//! (`plan.rs`, `blake3_open.rs`).
//!
//! One proof is one operation on a list of elements, of a layer but for embed, final_norm
//! and lm_head:
//!
//! ```text
//! Embed        embed      = embed.w[tokens[t]]                          ("embed",)
//!                           the row at a private index (`embed.rs`)
//! Rms(1)       rms1       = rmsnorm(x, rms1.w)                          ("rms", l, 1)
//!                           x = embed in layer 0, else res2 of layer l - 1
//! Rms(2)       rms2       = rmsnorm(res1, rms2.w)                       ("rms", l, 2)
//! FinalNorm    final_norm = rmsnorm(hidden[t], norm.w)                  ("final_norm",)
//! Gemm(proj)   proj[n]    = bf16(dot(x, proj.w[n]))                     ("gemm", l, proj, n)
//!                           x = rms1 for q, k and v, fa2_out for o, rms2 for gate and up,
//!                           mul for down; v[n] is in t's value rows of the layer
//! LmHead       logits[n]  = bf16(dot(final_norm, embed.w[n]))           ("lm_head", n)
//! QkNorm       q_norm[h]  = rmsnorm(q_proj[Dh .. Dh + D], q_norm.w)     ("qk_norm", l, "q", h)
//!              k_norm[g]  = rmsnorm(k_proj[Dg .. Dg + D], k_norm.w)     ("qk_norm", l, "k", g)
//! Rope         q_rope[j]  = rope(q_norm[j / D], j % D, cos, sin)        ("rope", l, "q", j)
//!              k[j]       = rope(k_norm[j / D], j % D, cos, sin)        ("rope", l, "k", j)
//!                           k[j] is value j % D of t's key row of KV head j / D
//! Fa2Score     score_h[n] = dot(q_rope[Dh .. Dh + D], k_g[n])          ("fa2_score", l, h, n)
//!                           k_g[n]: the key row of h's KV head g at position n
//! Fa2State     state_h[j] = fa2_state(score_h[64j ..], prev_max)        ("fa2_state", l, h, j)
//!                           prev_max = state_h[j + 1].mx but for the last tile (`fa2_state.rs`)
//! Fa2Soft      soft_h[n]  = (bf16(p), fa2_lane_add(soft_h[prev].l, p,   ("fa2_soft", l, h, n)
//!                                     state_h[n / 64].r))
//!                           p = fa2_prob(score_h[n], state_h[n / 64].mx), prev =
//!                           lane_prev_key(n); the lane's case (`fa2_soft.rs`)
//! Fa2Value     acc_h[b]   = fa2_value(acc_h[prev], soft_h[16b ..].p,   ("fa2_value", l, h, b)
//!                                     v_g[16b ..], state_h[b / 4].r)
//!                           prev = prev_block(b); r where b rescales (`fa2.rs`)
//! Fa2Norm      fa2_out[h] = fa2_norm(acc_h[final_block],                ("fa2_norm", l, h)
//!                                    soft_h[lane_final_key(k)].l)       (`fa2_norm.rs`)
//! Silu         silu[j]    = silu(gate[j])                               ("silu", l, j)
//! Mul          mul[j]     = bf16(silu[j] · up[j])                       ("mul", l, j)
//! Res(1)       res1[j]    = bf16(x[j] + o_proj[j])                      ("res", l, 1, j)
//!                           x as for rms1
//! Res(2)       res2[j]    = bf16(res1[j] + down[j])                     ("res", l, 2, j)
//!                           res2 of the last layer is hidden[t]
//! ```
//!
//! Statement: for public roots and key commitments of the commitments it reads, of W, R1,
//! R2 (the challenged token's) and R0 (an earlier request's R1, which FlashAttention's
//! elements read for a cached context), the challenged token, a
//! layer, an operation and its elements, there are keys, messages and paths such that the
//! relation holds on the committed values. Where the values are is `Statement::uses`, as
//! `slices.Token.inputs` and `output` give them: R2's tensors under the token's root
//! (tensor -> token), the weight rows under W's (row -> tensor -> model; a weight vector is
//! its own tensor digest), R1's hidden state and key and value rows in its one message (in
//! R2 without them in R1: `Dims::kv_rows`), the key and value rows of cached positions in
//! R0's (`slices.Token._kv`). A layer-0 spot check (`poc/layer0.py`) is the elements of its
//! token that compute its layer-0 key and value rows from its token id, R2 being the check's
//! own commitment (`Token::layer0`, `layout::l0_groups`).
//!
//! Each operation has its AIR, which sends the values it reads and writes on `hidden::BUS`
//! as (stream, index, value); `OpenAir` receives them in the opened chunks (`plan.rs`).
//! The prover's witness is what the elements' openings give (`plan::Opened`).
//!
//! Not covered: RMSNorm's sum for fewer than 16 rows to normalise (tokens, and tokens times
//! heads for QK-norm), which PyTorch reduces with another tree.

use std::fmt;

use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;
use serde::Deserialize;

use crate::b3tree::{CHUNK_BYTES, Compression, cv_of};
use crate::bf16_add::{self, Bf16AddCols};
use crate::blake3_open::OpenAir;
use crate::cols::{view, view_mut};
use crate::decode::OutOfScope;
use crate::embed::{EmbedAir, ID_STREAM, ROW_STREAM};
use crate::epilogue::{self, EpilogueCols, fp32_to_bf16_rne};
use crate::fa2::{self, ValueAir, ValueBlock, ValueInputs, scale_log2};
use crate::fa2_norm::{Head, NormAir, NormInputs};
use crate::fa2_soft::{Key, Lane, SoftAir, SoftInputs};
use crate::fa2_state::{StateAir, StateInputs, Tile};
use crate::fp32::{self, MulCols};
use crate::hidden::{BUS, HiddenKWalkAir, MIN_HEIGHT, Output, Shape};
use crate::layout::{BLOCK, LANES, Layouts, Msg, TILE, Tree, n_blocks, n_tiles};
use crate::plan::{self, Opened, Part, Plan, Roots, Use, at};
use crate::rmsnorm::{self, HiddenRmsNormAir, STREAM_W, STREAM_X, STREAM_Y};
use crate::rope::{self, RopeAir, RopeElement};
use crate::silu::silu;
use crate::stark::{self, FriChoice, HiddenProof, HidingConfig, Val};
use crate::table::SILU;

/// RMSNorm's sum is one warp's tree (`rmsnorm.rs`) from this many rows to normalise on (the
/// tokens, for QK-norm the tokens times the heads): PyTorch's reduce_kernel then has blocks
/// of 16 rows of 32 threads.
pub const RMS_MIN_ROWS: usize = 16;

/// The model's shapes (`slices.Dims`), and where the key and value rows are committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct Dims {
    pub layers: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    /// R2 holds the key and value rows the token reads (`r2_groups(kv_rows=True)`): the
    /// protocol variant without them in R1 (`r1_kv: False`).
    pub kv_rows: bool,
}

pub const QWEN3_4B: Dims = Dims { layers: 36, hidden: 2560, ffn: 9728, heads: 32, kv_heads: 8, head_dim: 128, vocab: 151_936, kv_rows: false };

/// The projections of a layer, in the order of `slices.PROJ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

pub const PROJ: [Proj; 7] = [Proj::Q, Proj::K, Proj::V, Proj::O, Proj::Gate, Proj::Up, Proj::Down];

impl Proj {
    pub fn name(self) -> &'static str {
        ["q", "k", "v", "o", "gate", "up", "down"][self as usize]
    }
}

impl Dims {
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// The outputs of a projection (`slices.Dims.out_dim`).
    pub fn out_dim(&self, p: Proj) -> usize {
        match p {
            Proj::Q => self.q_dim(),
            Proj::K | Proj::V => self.kv_dim(),
            Proj::O | Proj::Down => self.hidden,
            Proj::Gate | Proj::Up => self.ffn,
        }
    }

    /// The length of a projection's input row, its K (`slices.Dims.in_dim`).
    pub fn in_dim(&self, p: Proj) -> usize {
        match p {
            Proj::O => self.q_dim(),
            Proj::Down => self.ffn,
            _ => self.hidden,
        }
    }
}

/// The challenged token (`slices.Token`): public, the same for each of its statements.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Token {
    /// M: tokens in the request's forward pass (RMSNorm's sum depends on them).
    pub tokens: usize,
    /// t: the token's absolute position. It reads the keys and values of positions 0..m,
    /// m = t + 1, which size its FlashAttention tensors in R2 (`layout::r2_groups`).
    pub t: usize,
    /// ctx: the positions of an earlier request in the KV cache, committed in R0; this
    /// request's R1 holds positions ctx..ctx + M, the token's leaf being t - ctx.
    pub ctx: usize,
    /// RoPE's cos and sin at position t (BF16 bits, head_dim each): the public tables the
    /// verifier accepted (`poc/rope.py`), constants of RoPE's preprocessed columns (`rope.rs`).
    pub cos: Vec<u16>,
    pub sin: Vec<u16>,
    /// The token of a layer-0 spot check: R2 is the check's commitment (`layout::l0_groups`).
    #[serde(default)]
    pub layer0: bool,
}

/// An operation, of a layer but for `Embed`, `FinalNorm` and `LmHead` (`poc/zk.py`'s names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// "embed"
    Embed,
    /// "rms1", "rms2": input_layernorm (1) or post_attention_layernorm (2).
    Rms(usize),
    /// "final_norm"
    FinalNorm,
    /// "q", "k", "v", "o", "gate", "up", "down"
    Gemm(Proj),
    /// "lm_head"
    LmHead,
    /// "qk_norm": q_norm and k_norm of a head row
    QkNorm,
    /// "rope"
    Rope,
    /// "fa2_score"
    Fa2Score,
    /// "fa2_state"
    Fa2State,
    /// "fa2_soft"
    Fa2Soft,
    /// "fa2_value"
    Fa2Value,
    /// "fa2_norm"
    Fa2Norm,
    /// "silu"
    Silu,
    /// "mul"
    Mul,
    /// "res1", "res2": after attention (1) or after the MLP (2).
    Res(usize),
}

impl Op {
    pub fn parse(name: &str) -> Result<Self, Error> {
        Ok(match name {
            "embed" => Self::Embed,
            "rms1" => Self::Rms(1),
            "rms2" => Self::Rms(2),
            "final_norm" => Self::FinalNorm,
            "lm_head" => Self::LmHead,
            "qk_norm" => Self::QkNorm,
            "rope" => Self::Rope,
            "fa2_score" => Self::Fa2Score,
            "fa2_state" => Self::Fa2State,
            "fa2_soft" => Self::Fa2Soft,
            "fa2_value" => Self::Fa2Value,
            "fa2_norm" => Self::Fa2Norm,
            "silu" => Self::Silu,
            "mul" => Self::Mul,
            "res1" => Self::Res(1),
            "res2" => Self::Res(2),
            _ => Self::Gemm(PROJ.into_iter().find(|p| p.name() == name).ok_or_else(|| Error::Statement(format!("no operation {name}")))?),
        })
    }

    pub fn layered(self) -> bool {
        !matches!(self, Self::Embed | Self::FinalNorm | Self::LmHead)
    }
}

/// An element of an operation: the indices of its spec after the operation and the layer
/// (`poc/zk.py`), q and k as 0 and 1; none for a row of RMSNorm.
pub type Element = Vec<usize>;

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
    pub token: Token,
    /// None for `Embed`, `FinalNorm` and `LmHead`.
    pub layer: Option<usize>,
    pub op: Op,
    /// Distinct.
    pub elements: Vec<Element>,
    /// The public roots and key commitments, at least of the commitments it opens.
    pub roots: Roots,
}

impl Statement {
    pub fn layouts(&self) -> Layouts {
        Layouts::new(&self.dims, &self.token)
    }

    /// The bounds of an element's indices (`slices.Token.families`); for QK-norm and RoPE
    /// they depend on q (0) or k (1).
    fn bounds(&self, e: &[usize]) -> Vec<usize> {
        let (d, m, k) = (&self.dims, self.token.t + 1, e.first() == Some(&1));
        match self.op {
            Op::Embed | Op::Rms(_) | Op::FinalNorm => vec![],
            Op::Gemm(p) => vec![d.out_dim(p)],
            Op::LmHead => vec![d.vocab],
            Op::QkNorm => vec![2, if k { d.kv_heads } else { d.heads }],
            Op::Rope => vec![2, if k { d.kv_dim() } else { d.q_dim() }],
            Op::Fa2Score => vec![d.heads, m],
            Op::Fa2State => vec![d.heads, n_tiles(m)],
            Op::Fa2Soft => vec![d.heads, m],
            Op::Fa2Value => vec![d.heads, n_blocks(m)],
            Op::Fa2Norm => vec![d.heads],
            Op::Silu | Op::Mul => vec![d.ffn],
            Op::Res(_) => vec![d.hidden],
        }
    }

    pub fn check(&self) -> Result<(), Error> {
        let (d, k, e) = (&self.dims, &self.token, &self.elements);
        // shapes whose layouts the positions fit: no empty dimension, KV heads that divide the
        // heads, rows of at most 2^20 values, 2^16 heads in all layers, positions below 2^24
        let sizes = [d.layers, d.hidden, d.ffn, d.heads, d.kv_heads, d.head_dim, d.vocab];
        if !sizes.iter().all(|s| (1..=1 << 20).contains(s)) || !d.heads.is_multiple_of(d.kv_heads) || d.q_dim() > 1 << 20 || d.layers * (d.heads + d.kv_heads) > 1 << 16 || k.tokens.max(k.ctx) >= 1 << 24 {
            return Err(Error::Statement(format!("dims {d:?} with {} tokens after {} cached", k.tokens, k.ctx)));
        }
        if !k.ctx.is_multiple_of(BLOCK) || (d.kv_rows && k.ctx > 0) || !(k.ctx..k.ctx + k.tokens).contains(&k.t) || k.cos.len() != d.head_dim || k.sin.len() != d.head_dim {
            return Err(Error::Statement(format!("token {} of {} after {} cached, with {} and {} RoPE values", k.t, k.tokens, k.ctx, k.cos.len(), k.sin.len())));
        }
        // a layer-0 spot check reads the key and value rows of R1, without a cached context
        if k.layer0 && (d.kv_rows || k.ctx > 0) {
            return Err(Error::Statement(format!("a layer-0 spot check after {} cached, key and value rows in R2: {}", k.ctx, d.kv_rows)));
        }
        let mut sorted = e.clone();
        sorted.sort_unstable();
        sorted.dedup();
        let layer = match self.layer {
            Some(l) => self.op.layered() && l < d.layers,
            None => !self.op.layered(),
        };
        let in_range = |x: &Element| {
            let bounds = self.bounds(x);
            x.len() == bounds.len() && x.iter().zip(&bounds).all(|(i, b)| i < b)
        };
        if !layer || e.is_empty() || sorted.len() != e.len() || !e.iter().all(in_range) {
            return Err(Error::Statement(format!("layer {:?} or elements {e:?} out of range, repeated or empty", self.layer)));
        }
        if let Op::Rms(which) | Op::Res(which) = self.op
            && !(1..=2).contains(&which)
        {
            return Err(Error::Statement(format!("no operation {:?}", self.op)));
        }
        let qk_rows = |which: usize| k.tokens * [d.heads, d.kv_heads][which];
        match self.op {
            Op::Rms(_) | Op::FinalNorm if k.tokens < RMS_MIN_ROWS => {
                return Err(Error::OutOfScope(format!("RMSNorm's sum over {} tokens takes another reduction tree", k.tokens)));
            }
            Op::Rms(_) | Op::FinalNorm => {
                HiddenRmsNormAir::new(d.hidden, vec![0])?;
            }
            Op::QkNorm if e.iter().any(|x| qk_rows(x[0]) < RMS_MIN_ROWS) => {
                let rows = e.iter().map(|x| qk_rows(x[0])).min().unwrap_or_default();
                return Err(Error::OutOfScope(format!("QK-norm's sum over {rows} rows takes another reduction tree")));
            }
            Op::QkNorm => {
                HiddenRmsNormAir::new(d.head_dim, vec![0])?;
            }
            Op::Gemm(p) => {
                Shape::new(d.in_dim(p), 1, e.len())?;
            }
            Op::LmHead => {
                Shape::new(d.hidden, 1, e.len())?;
            }
            Op::Rope if !d.head_dim.is_multiple_of(2) => {
                return Err(Error::OutOfScope(format!("rotate-half RoPE of {} values", d.head_dim)));
            }
            Op::Fa2Score => {
                Shape::new(d.head_dim, 1, e.len())?;
            }
            _ => {}
        }
        if let Some(u) = self.uses().iter().flatten().find(|u| !self.roots.contains_key(&u.tree)) {
            return Err(Error::Statement(format!("no root of {}", u.tree)));
        }
        Ok(())
    }

    /// What each element reads, in the order of `slices.Token.inputs`, then what it writes
    /// (`output`), value by value, with the stream and index under which the operation's AIR
    /// sends each on `hidden::BUS`, for the c-th of N elements:
    ///
    /// ```text
    /// Embed           token id, row, out   the token id value 0 of `embed::ID_STREAM`; the row at
    ///                                      the private index (`On::Indexed`), which `embed.rs`
    ///                                      opens, and out as the words of `ROW_STREAM`
    /// Rms, FinalNorm  x, w, y              `rmsnorm::STREAM_X`, `STREAM_W`, `STREAM_Y`, value j as j
    /// QkNorm          x, w, y              as RMSNorm; x and y value j as cD + j, w as kD + j (q's
    ///                                      k = 0, k's 1)
    /// Gemm, LmHead    x, weight row, out   x and the row as words, streams 0 and 1 + c; out value c
    ///                                      of stream 1 + N
    /// Rope            x[j], x[j ± D/2], y  the head row's stream (`rope::stream`), value j as j; y
    ///                                      value c of stream 0
    /// Fa2Score        q row, k row, score  the rows as words, a stream each (`fa2::score_streams`);
    ///                                      the score value c of stream 0
    /// Fa2State        scores, prev_max,    a stream per tensor (`fa2::Tensor`), each value under its
    ///                 (mx, r)              index in it; prev_max for a tile after the first
    /// Fa2Soft         s, mx, r, l_prev,    as Fa2State (`SoftUses`): r for `Lane::Rescale`, l_prev
    ///                 p, l                 but for `Lane::First`; l_prev and l the records' l, p theirs
    /// Fa2Value        p (D times), v rows, as Fa2State (`fa2::ValueBlock::streams`, `ValueUses`)
    ///                 O_in, r (D times),
    ///                 acc[b]
    /// Fa2Norm         O, the lane sums,    as Fa2State (`NormUses`): the lane sums of the lanes
    ///                 out                  with a key, the records' l
    /// Silu, Mul, Res  inputs, output       streams 0, 1, (2), value c
    /// ```
    ///
    /// Values that two elements read, or one writes and the other reads, are named alike. For
    /// a statement that passes `check`.
    pub fn uses(&self) -> Vec<Vec<Use>> {
        let (d, n, h, dh) = (&self.dims, self.elements.len(), self.dims.hidden, self.dims.head_dim);
        let (l, k) = (self.layer.unwrap_or_default(), &self.token);
        let r = k.t - k.ctx; // the token's leaf in R1
        let r2 = |g: String| at(Tree::R2, g);
        let layer = |g: &str| at(Tree::R2, format!("L{l}/{g}"));
        let w = |g: String| at(Tree::W, g);
        let hidden = at(Tree::R1, "hidden");
        // the residual stream before the layer: res2 of the one before, embed in layer 0
        let before = || if l == 0 { r2("embed".into()) } else { r2(format!("L{}/res2", l - 1)) };
        // the key or value row of KV head g at position p and its leaf: R0's for a cached
        // position, else this request's, R1's or R2's without them in R1 (`slices.Token._kv`)
        let kv_row = |kind: &str, g: usize, p: usize| {
            let tree = if p < k.ctx { Tree::R0 } else if d.kv_rows { Tree::R2 } else { Tree::R1 };
            (at(tree, format!("{kind}/{l}/{g}")), if p < k.ctx { p } else { p - k.ctx })
        };
        let uses = |c: usize, e: &[usize]| match self.op {
            Op::Embed => vec![at(Tree::R1, "tokens").values(r, 1, ID_STREAM, 0), w("embed.w".into()).indexed(h), r2("embed".into()).words(0, h, ROW_STREAM)],
            Op::Rms(which) => {
                let x = if which == 1 { before() } else { layer("res1") };
                let y = layer(&format!("rms{which}"));
                vec![x.values(0, h, STREAM_X, 0), w(format!("L{l}/rms{which}.w")).values(0, h, STREAM_W, 0), y.values(0, h, STREAM_Y, 0)]
            }
            Op::FinalNorm => vec![hidden.values(h * r, h, STREAM_X, 0), w("norm.w".into()).values(0, h, STREAM_W, 0), r2("final_norm".into()).values(0, h, STREAM_Y, 0)],
            Op::Gemm(p) => {
                let (k, i) = (d.in_dim(p), e[0]);
                let x = match p {
                    Proj::O => layer("fa2_out"),
                    Proj::Down => layer("mul"),
                    Proj::Gate | Proj::Up => layer("rms2"),
                    _ => layer("rms1"),
                };
                let out = match p {
                    // FlashAttention's value rows: R1's, or R2's without them in R1
                    Proj::V => {
                        let tree = if d.kv_rows { Tree::R2 } else { Tree::R1 };
                        at(tree, format!("v/{l}/{}", i / d.head_dim)).values(d.head_dim * r + i % d.head_dim, 1, 1 + n, c)
                    }
                    Proj::Q | Proj::K | Proj::O => layer(&format!("{}_proj", p.name())).values(i, 1, 1 + n, c),
                    _ => layer(p.name()).values(i, 1, 1 + n, c),
                };
                vec![x.words(0, k, 0), w(format!("L{l}/{}.w", p.name())).words(k * i, k, 1 + c), out]
            }
            Op::LmHead => vec![r2("final_norm".into()).words(0, h, 0), w("embed.w".into()).words(h * e[0], h, 1 + c), r2("logits".into()).values(e[0], 1, 1 + n, c)],
            Op::QkNorm => {
                let (which, head, name) = (e[0], e[1], ["q", "k"][e[0]]);
                let (x, y) = (layer(&format!("{name}_proj")), layer(&format!("{name}_norm")));
                vec![x.values(dh * head, dh, STREAM_X, dh * c), w(format!("L{l}/{name}_norm.w")).values(0, dh, STREAM_W, dh * which), y.values(dh * head, dh, STREAM_Y, dh * c)]
            }
            Op::Rope => {
                let (re, head) = (self.rope_element(e), e[1] / dh);
                let (other, _) = rope::partner(dh, re.j);
                let x = layer(&format!("{}_norm", ["q", "k"][e[0]]));
                // k's output is in t's key row of KV head j / D
                let out = if e[0] == 0 {
                    layer("q_rope").values(e[1], 1, 0, c)
                } else {
                    let (row, leaf) = kv_row("k", head, k.t);
                    row.values(dh * leaf + re.j, 1, 0, c)
                };
                vec![x.values(dh * head + re.j, 1, re.stream, re.j), x.values(dh * head + other, 1, re.stream, other), out]
            }
            Op::Fa2Score => {
                let (head, p) = (e[0], e[1]);
                let (q_stream, k_stream) = fa2::score_streams(d.heads, d.kv_heads, head, p);
                let (key, leaf) = kv_row("k", head / (d.heads / d.kv_heads), p);
                vec![layer("q_rope").words(dh * head, dh, q_stream), key.words(dh * leaf, dh, k_stream), layer(&format!("fa2/{head}/score")).values(p, 1, 0, c)]
            }
            Op::Fa2State => {
                let tile = self.state_tile(e);
                let ([score, state], first) = (tile.streams(), TILE * tile.j);
                let fa2 = |g: &str| layer(&format!("fa2/{}/{g}", tile.h));
                // the tile's scores, prev_max (mx of tile j + 1), and (mx, r) of tile j
                let mut u = vec![fa2("score").values(first, tile.keys, score, first)];
                if tile.rescale {
                    u.push(fa2("state").values(2 * tile.j + 2, 1, state, 2 * tile.j + 2));
                }
                u.push(fa2("state").values(2 * tile.j, 2, state, 2 * tile.j));
                u
            }
            Op::Fa2Soft => {
                let key = self.soft_key(e);
                // the index of its tile's mx in the states (r's is the next)
                let ([score, state, p, l], (n, mx_at)) = (key.streams(), (key.n, key.state()));
                let fa2 = |g: &str| layer(&format!("fa2/{}/{g}", key.h));
                // s, mx and r of its tile, l_prev, and the record
                let mut u = vec![fa2("score").values(n, 1, score, n), fa2("state").values(mx_at, 1, state, mx_at)];
                if key.lane == Lane::Rescale {
                    u.push(fa2("state").values(mx_at + 1, 1, state, mx_at + 1));
                }
                u.extend(key.prev.map(|prev| fa2("soft").values(prev, 1, l, prev).part(Part::L)));
                u.extend([fa2("soft").values(n, 1, p, n).part(Part::P), fa2("soft").values(n, 1, l, n).part(Part::L)]);
                u
            }
            Op::Fa2Norm => {
                let head = self.norm_head(e);
                let ([acc, l, out], first) = (head.streams(), dh * head.block);
                let fa2 = |g: &str| layer(&format!("fa2/{}/{g}", head.h));
                // O, the lanes' sums, and the head's output row
                let mut u = vec![fa2("acc").values(first, dh, acc, first)];
                u.extend(head.lanes.iter().flatten().map(|&k| fa2("soft").values(k, 1, l, k).part(Part::L)));
                u.push(layer("fa2_out").values(dh * head.h, dh, out, dh * head.h));
                u
            }
            Op::Fa2Value => {
                let blk = self.value_block(e);
                let ([acc_stream, p_stream, r_stream, v_stream], first) = (blk.streams(), BLOCK * blk.b);
                let fa2 = |g: &str| layer(&format!("fa2/{}/{g}", blk.h));
                // the keys' p, which every dimension reads, and their value rows
                let mut u = vec![fa2("soft").values(first, blk.keys, p_stream, first).part(Part::P); dh];
                for p in first..first + blk.keys {
                    let (row, leaf) = kv_row("v", blk.g, p);
                    u.push(row.values(dh * leaf, dh, v_stream, dh * p));
                }
                u.extend(blk.prev.map(|pb| fa2("acc").values(dh * pb, dh, acc_stream, dh * pb)));
                if blk.rescale {
                    u.extend(vec![fa2("state").values(blk.r_index(), 1, r_stream, blk.r_index()); dh]);
                }
                u.push(fa2("acc").values(dh * blk.b, dh, acc_stream, dh * blk.b));
                u
            }
            Op::Silu => vec![layer("gate").values(e[0], 1, 0, c), layer("silu").values(e[0], 1, 1, c)],
            Op::Mul => vec![layer("silu").values(e[0], 1, 0, c), layer("up").values(e[0], 1, 1, c), layer("mul").values(e[0], 1, 2, c)],
            Op::Res(1) => vec![before().values(e[0], 1, 0, c), layer("o_proj").values(e[0], 1, 1, c), layer("res1").values(e[0], 1, 2, c)],
            Op::Res(_) => {
                // the last layer's output is R1's hidden state
                let out = if l + 1 == d.layers { hidden.values(h * r + e[0], 1, 2, c) } else { layer("res2").values(e[0], 1, 2, c) };
                vec![layer("res1").values(e[0], 1, 0, c), layer("down").values(e[0], 1, 1, c), out]
            }
        };
        self.elements.iter().enumerate().map(|(c, e)| uses(c, e)).collect()
    }

    /// What the statement opens.
    pub fn plan(&self) -> Result<Plan, Error> {
        self.check()?;
        let uses: Vec<Use> = self.uses().into_iter().flatten().collect();
        Plan::new(&self.layouts(), &uses).map_err(Error::Statement)
    }

    pub fn dummy(&self) -> Result<Opened, Error> {
        Ok(self.plan()?.dummy(&self.layouts()))
    }

    /// The openings, and their compressions for `o`.
    pub fn openings(&self, o: &Opened) -> Result<(OpenAir, Vec<Compression>), Error> {
        self.plan()?.open(&self.layouts(), &self.roots, o)
    }

    /// RoPE's element (which, j): value j % D of head j / D of q_norm (0) or k_norm (1).
    fn rope_element(&self, e: &[usize]) -> RopeElement {
        let (d, j) = (&self.dims, e[1] % self.dims.head_dim);
        RopeElement { stream: rope::stream(d.heads, e[0], e[1] / d.head_dim), j, cos: self.token.cos[j], sin: self.token.sin[j] }
    }

    /// fa2_state's element (h, j): tile j of head h for the token's m = t + 1 keys.
    fn state_tile(&self, e: &[usize]) -> Tile {
        Tile::new(self.dims.heads, self.token.t + 1, e[0], e[1])
    }

    /// fa2_soft's element (h, n): key n of head h.
    fn soft_key(&self, e: &[usize]) -> Key {
        Key::new(self.dims.heads, self.token.t + 1, e[0], e[1])
    }

    /// fa2_value's element (h, b): block b of head h.
    fn value_block(&self, e: &[usize]) -> ValueBlock {
        ValueBlock::new(self.dims.heads, self.dims.kv_heads, self.token.t + 1, e[0], e[1])
    }

    /// fa2_norm's element (h): head h's output row.
    fn norm_head(&self, e: &[usize]) -> Head {
        Head::new(self.dims.heads, self.token.t + 1, e[0])
    }

    fn op_air(&self) -> PocAir {
        let (d, n, e) = (&self.dims, self.elements.len(), &self.elements);
        match self.op {
            // the AIR the openings share W's key with (`Plan::open`)
            Op::Embed => PocAir::Embed(self.plan().ok().and_then(|p| p.indexed_air(&self.layouts())).expect("the embedding lookup's plan")),
            Op::Rms(_) | Op::FinalNorm => PocAir::Rms(HiddenRmsNormAir { h: d.hidden, weights: vec![0] }),
            Op::Gemm(p) => PocAir::KWalk(HiddenKWalkAir::gemm(Shape { k: d.in_dim(p), m: 1, n })),
            Op::LmHead => PocAir::KWalk(HiddenKWalkAir::gemm(Shape { k: d.hidden, m: 1, n })),
            Op::QkNorm => PocAir::Rms(HiddenRmsNormAir { h: d.head_dim, weights: e.iter().map(|x| x[0]).collect() }),
            Op::Rope => PocAir::Rope(RopeAir { d: d.head_dim, elements: e.iter().map(|x| self.rope_element(x)).collect() }),
            Op::Fa2Score => {
                let streams: Vec<(usize, usize)> = e.iter().map(|x| fa2::score_streams(d.heads, d.kv_heads, x[0], x[1])).collect();
                PocAir::KWalk(fa2::score_air(d.head_dim, &streams))
            }
            Op::Fa2State => PocAir::State(StateAir { c: scale_log2(d.head_dim), tiles: e.iter().map(|x| self.state_tile(x)).collect() }),
            Op::Fa2Soft => PocAir::Soft(SoftAir { c: scale_log2(d.head_dim), keys: e.iter().map(|x| self.soft_key(x)).collect() }),
            Op::Fa2Value => PocAir::Value(ValueAir { d: d.head_dim, blocks: e.iter().map(|x| self.value_block(x)).collect() }),
            Op::Fa2Norm => PocAir::Norm(NormAir { d: d.head_dim, heads: e.iter().map(|x| self.norm_head(x)).collect() }),
            Op::Silu => PocAir::Point(PointAir { kind: Kind::Silu, n }),
            Op::Mul => PocAir::Point(PointAir { kind: Kind::Mul, n }),
            Op::Res(_) => PocAir::Point(PointAir { kind: Kind::Add, n }),
        }
    }

    /// [the operation, the openings] and their heights, for a statement that passes `check`.
    pub fn airs(&self) -> Result<([PocAir; 2], [usize; 2]), Error> {
        self.check()?;
        let op = self.op_air();
        let (open, _) = self.openings(&self.dummy()?)?;
        let heights = [op.height(), open.height()];
        Ok(([op, PocAir::Open(open)], heights))
    }

    /// The trace of the operation's AIR on the opened inputs, and whether the committed
    /// outputs are what it computes. Fails if the inputs are out of the AIR's scope.
    fn op_trace(&self, o: &Opened) -> Result<(RowMajorMatrix<Val>, Result<(), Error>), Error> {
        let (layouts, uses) = (self.layouts(), self.uses());
        // a use's values: BF16, or (`read32`) FP32 bits
        let read32 = |u: &Use| plan::read(&layouts, o, u).map_err(|e| Error::Opening(format!("{}: {e}", u.group)));
        let read = |u: &Use| -> Result<Vec<u16>, Error> { Ok(read32(u)?.into_iter().map(|v| v as u16).collect()) };
        // (the output, which of its values, committed, computed) of every output
        let (trace, outputs): (_, Vec<(&Use, usize, u32, u32)>) = match self.op_air() {
            PocAir::Embed(air) => {
                let u = &uses[0];
                let at = |e: String| Error::Opening(format!("{}: {e}", u[1].group));
                let (index, row) = plan::indexed(o, &u[1].group).map_err(at)?;
                let list = o.messages.get(&Msg::Rows(u[1].group.clone())).ok_or_else(|| at("its row digests are not opened".into()))?;
                let key = *o.keys.get(&Tree::W).ok_or_else(|| at("no key".into()))?;
                let (trace, root) = air.trace::<Val>(key, index, row, list).map_err(at)?;
                // the root of the row digests is the tensor digest in W's list
                let entry = 32 * layouts.get(Tree::W).unwrap().entry(&u[1].group).unwrap().index;
                let top = o.messages.get(&Msg::Top(Tree::W)).ok_or_else(|| at("W's tensor digests are not opened".into()))?.chunk(entry / CHUNK_BYTES).map_err(at)?;
                if cv_of(&top[entry % CHUNK_BYTES..entry % CHUNK_BYTES + 32].try_into().unwrap()) != root {
                    return Err(at("the row and its digest's chunk do not hash to the tensor digest in W's list".into()));
                }
                // the token id is the row's index, and out the row
                let mut outputs = vec![(&u[0], 0, read32(&u[0])?[0], index as u32)];
                outputs.extend(read(&u[2])?.into_iter().zip(read(&u[1])?).enumerate().map(|(j, (committed, computed))| (&u[2], j, committed.into(), computed.into())));
                (trace, outputs)
            }
            PocAir::Rms(air) => {
                let rows: Vec<(Vec<u16>, Vec<u16>)> = uses.iter().map(|u| Ok((read(&u[0])?, read(&u[1])?))).collect::<Result<_, Error>>()?;
                let rows: Vec<(&[u16], &[u16])> = rows.iter().map(|(x, w)| (x.as_slice(), w.as_slice())).collect();
                let wit = rmsnorm::trace::<Val>(&rows)?;
                let mut outputs = vec![];
                for (u, y) in uses.iter().zip(wit.y.chunks(air.h)) {
                    outputs.extend(read(&u[2])?.into_iter().zip(y).enumerate().map(|(j, (committed, &computed))| (&u[2], j, committed.into(), computed.into())));
                }
                (wit.trace, outputs)
            }
            PocAir::KWalk(air) => {
                let a: Vec<Vec<u16>> = uses.iter().map(|u| read(&u[0])).collect::<Result<_, _>>()?;
                let b: Vec<Vec<u16>> = uses.iter().map(|u| read(&u[1])).collect::<Result<_, _>>()?;
                let (a, b): (Vec<&[u16]>, Vec<&[u16]>) = (a.iter().map(Vec::as_slice).collect(), b.iter().map(Vec::as_slice).collect());
                let (trace, results) = air.trace::<Val>(&a, &b);
                // a GEMM's BF16 output, or the FP32 score
                let outputs = uses.iter().zip(&results).map(|(u, &r)| {
                    Ok(match air.output {
                        Output::Bf16 => (&u[2], 0, read(&u[2])?[0].into(), fp32_to_bf16_rne(r).into()),
                        Output::Fp32 => (&u[2], 0, read32(&u[2])?[0], r),
                    })
                });
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            PocAir::Point(air) => {
                let inputs: Vec<(u16, u16)> = uses.iter().map(|u| Ok((read(&u[0])?[0], if u.len() > 2 { read(&u[1])?[0] } else { 0 }))).collect::<Result<_, Error>>()?;
                let (trace, results) = air.trace::<Val>(&inputs)?;
                let outputs = uses.iter().zip(&results).map(|(u, &r)| Ok((u.last().unwrap(), 0, read(u.last().unwrap())?[0].into(), r.into())));
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            PocAir::Rope(air) => {
                let inputs: Vec<(u16, u16)> = uses.iter().map(|u| Ok((read(&u[0])?[0], read(&u[1])?[0]))).collect::<Result<_, Error>>()?;
                let (trace, results) = air.trace::<Val>(&inputs)?;
                let outputs = uses.iter().zip(&results).map(|(u, &r)| Ok((&u[2], 0, read(&u[2])?[0].into(), r.into())));
                (trace, outputs.collect::<Result<_, Error>>()?)
            }
            PocAir::Value(air) => {
                let mut opened = Vec::with_capacity(uses.len());
                for (u, blk) in uses.iter().zip(&air.blocks) {
                    let vu = ValueUses::of(u, blk, air.d);
                    let v: Vec<Vec<u16>> = vu.v.iter().map(read).collect::<Result<_, _>>()?;
                    let o_in = vu.o_in.map(read32).transpose()?;
                    let r = vu.r.map(|r| Ok::<_, Error>(read32(r)?[0])).transpose()?;
                    opened.push((read(vu.p)?, v, o_in, r));
                }
                let inputs: Vec<ValueInputs> = opened.iter().map(|(p, v, o_in, r)| ValueInputs { o_in: o_in.as_deref(), r: *r, p, v: v.iter().map(Vec::as_slice).collect() }).collect();
                let (trace, results) = air.trace::<Val>(&inputs)?;
                let mut outputs = vec![];
                for ((u, blk), acc) in uses.iter().zip(&air.blocks).zip(&results) {
                    let out = ValueUses::of(u, blk, air.d).acc;
                    outputs.extend(read32(out)?.into_iter().zip(acc).enumerate().map(|(d, (committed, &computed))| (out, d, committed, computed)));
                }
                (trace, outputs)
            }
            PocAir::State(air) => {
                let mut opened = Vec::with_capacity(uses.len());
                for (u, tile) in uses.iter().zip(&air.tiles) {
                    opened.push((read32(&u[0])?, if tile.rescale { Some(read32(&u[1])?[0]) } else { None }));
                }
                let inputs: Vec<StateInputs> = opened.iter().map(|(scores, prev_max)| StateInputs { scores, prev_max: *prev_max }).collect();
                let (trace, results) = air.trace::<Val>(&inputs)?;
                let mut outputs = vec![];
                for (u, state) in uses.iter().zip(&results) {
                    let out = u.last().unwrap();
                    outputs.extend(read32(out)?.into_iter().zip(state).enumerate().map(|(i, (committed, &computed))| (out, i, committed, computed)));
                }
                (trace, outputs)
            }
            PocAir::Soft(air) => {
                let one = |u: &Use| Ok::<_, Error>(read32(u)?[0]);
                let mut inputs = Vec::with_capacity(uses.len());
                for (u, key) in uses.iter().zip(&air.keys) {
                    let su = SoftUses::of(u, key);
                    inputs.push(SoftInputs { s: one(su.s)?, mx: one(su.mx)?, r: su.r.map(one).transpose()?, l_prev: su.l_prev.map(one).transpose()? });
                }
                let (trace, results) = air.trace::<Val>(&inputs)?;
                let mut outputs = vec![];
                for ((u, key), &(p, l)) in uses.iter().zip(&air.keys).zip(&results) {
                    let su = SoftUses::of(u, key);
                    outputs.extend([(su.p, 0, one(su.p)?, p.into()), (su.l, 0, one(su.l)?, l)]);
                }
                (trace, outputs)
            }
            PocAir::Norm(air) => {
                let mut opened = Vec::with_capacity(uses.len());
                for (u, head) in uses.iter().zip(&air.heads) {
                    let nu = NormUses::of(u, head);
                    let mut lanes = [None; LANES];
                    for (lane, u) in lanes.iter_mut().zip(nu.lanes) {
                        *lane = u.map(|u| Ok::<_, Error>(read32(u)?[0])).transpose()?;
                    }
                    opened.push((read32(nu.o)?, lanes));
                }
                let inputs: Vec<NormInputs> = opened.iter().map(|(o, lanes)| NormInputs { o, lanes: *lanes }).collect();
                let (trace, results) = air.trace::<Val>(&inputs)?;
                let mut outputs = vec![];
                for (u, y) in uses.iter().zip(&results) {
                    let out = u.last().unwrap();
                    outputs.extend(read(out)?.into_iter().zip(y).enumerate().map(|(d, (committed, &computed))| (out, d, committed.into(), computed.into())));
                }
                (trace, outputs)
            }
            PocAir::Open(_) => unreachable!(),
        };
        let relation = match outputs.into_iter().find(|&(_, _, committed, computed)| committed != computed) {
            Some((u, j, committed, computed)) => Err(Error::Relation(format!(
                "value {} of {} is committed as {committed:#06x}, the operation gives {computed:#06x}",
                u.first + j,
                u.group
            ))),
            None => Ok(()),
        };
        Ok((trace, relation))
    }

    /// The elements that cannot be proven, each on its own, and why: out of scope, or a
    /// committed output that is not what the operation computes. Fails as a whole for
    /// openings that are not complete.
    pub fn exclusions(&self, o: &Opened) -> Result<Vec<(Element, Error)>, Error> {
        self.check()?;
        let mut out = vec![];
        for e in &self.elements {
            let one = Statement { elements: vec![e.clone()], ..self.clone() };
            match one.op_trace(o) {
                Ok((_, Ok(()))) => {}
                Ok((_, Err(err))) | Err(err @ Error::OutOfScope(_)) => out.push((e.clone(), err)),
                Err(err) => return Err(err),
            }
        }
        Ok(out)
    }
}

/// The uses of an fa2_value element (`Statement::uses`), by what they are.
pub struct ValueUses<'a> {
    /// The keys' p, the first of the D uses of it (each dimension reads it).
    pub p: &'a Use,
    /// The keys' value rows.
    pub v: &'a [Use],
    /// O_in, unless the block is the first.
    pub o_in: Option<&'a Use>,
    /// r if the block rescales, the first of the D uses of it.
    pub r: Option<&'a Use>,
    /// acc[b], the output.
    pub acc: &'a Use,
}

impl<'a> ValueUses<'a> {
    /// The uses of the element of block `blk`, D values per row: p (D times), the keys' value
    /// rows, O_in, r (D times), acc[b].
    pub fn of(uses: &'a [Use], blk: &ValueBlock, d: usize) -> Self {
        let (v, rest) = uses[d..].split_at(blk.keys);
        let (o_in, rest) = rest.split_at(usize::from(blk.prev.is_some()));
        Self { p: &uses[0], v, o_in: o_in.first(), r: blk.rescale.then(|| &rest[0]), acc: uses.last().unwrap() }
    }
}

/// The uses of an fa2_soft element (`Statement::uses`), by what they are.
pub struct SoftUses<'a> {
    pub s: &'a Use,
    pub mx: &'a Use,
    /// r for `Lane::Rescale`.
    pub r: Option<&'a Use>,
    /// l_prev but for `Lane::First`.
    pub l_prev: Option<&'a Use>,
    /// The record's p and l, the outputs.
    pub p: &'a Use,
    pub l: &'a Use,
}

impl<'a> SoftUses<'a> {
    /// The uses of the element of key `key`: s, mx, r, l_prev, the record's p and l.
    pub fn of(uses: &'a [Use], key: &Key) -> Self {
        let (r, rest) = uses[2..].split_at(usize::from(key.lane == Lane::Rescale));
        let n = uses.len();
        Self { s: &uses[0], mx: &uses[1], r: r.first(), l_prev: key.prev.map(|_| &rest[0]), p: &uses[n - 2], l: &uses[n - 1] }
    }
}

/// The uses of an fa2_norm element (`Statement::uses`), by what they are.
pub struct NormUses<'a> {
    pub o: &'a Use,
    /// Per lane its sum, None for a lane without a key.
    pub lanes: [Option<&'a Use>; LANES],
    /// The head's output row.
    pub out: &'a Use,
}

impl<'a> NormUses<'a> {
    /// The uses of the element of `head`: O, the lane sums of the lanes with a key, out.
    pub fn of(uses: &'a [Use], head: &Head) -> Self {
        let mut sums = uses[1..].iter();
        Self { o: &uses[0], lanes: head.lanes.map(|k| k.and_then(|_| sums.next())), out: uses.last().unwrap() }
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
    /// The GEMMs and FlashAttention's scores.
    KWalk(HiddenKWalkAir),
    Point(PointAir),
    Rope(RopeAir),
    State(StateAir),
    Soft(SoftAir),
    Value(ValueAir),
    Norm(NormAir),
    Open(OpenAir),
}

macro_rules! each_air {
    ($self:expr, $a:ident => $e:expr) => {
        match $self {
            PocAir::Embed($a) => $e,
            PocAir::Rms($a) => $e,
            PocAir::KWalk($a) => $e,
            PocAir::Point($a) => $e,
            PocAir::Rope($a) => $e,
            PocAir::State($a) => $e,
            PocAir::Soft($a) => $e,
            PocAir::Value($a) => $e,
            PocAir::Norm($a) => $e,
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
    // the public rows: per commitment opened, its key commitment and its root
    let trees: Vec<Tree> = st.plan()?.trees().collect();
    let published = open.steps.iter().zip(&compressions).filter_map(|(s, c)| s.public.map(|d| d == c.cv_out()));
    if let Some((i, _)) = published.enumerate().find(|&(_, ok)| !ok) {
        let tree = trees[i / 2];
        return Err(Error::Opening(if i % 2 == 0 { format!("the {tree} key does not match its commitment") } else { format!("the openings do not hash to the {tree} root") }));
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
