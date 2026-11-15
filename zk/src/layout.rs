//! The PoC's commitments as the statements open them (`poc/b3commit.py`, `poc/r1.py`):
//! their groups, in the order of `slices.w_groups`, `r1_groups` and `r2_groups`, and where
//! each value of a group lies in the committed messages.
//!
//! A group is `leaves` leaves of `size` values of one dtype, and value v of a group is
//! value v % size of leaf v / size. A value is a run of 16-bit halves, little-endian as the
//! PoC stores it: a BF16 value one, an FP32 value and a token id two, a soft record
//! (`slices.SOFT`) three, its BF16 probability p and then its FP32 lane sum l.
//!
//! ```text
//! W, R2   hierarchical (`b3commit.Hier`): one message per group, its values (`Values`);
//!         the root hashes the message of the group digests, in group order (`Top`). W's
//!         matrices are in row mode: each row is a message (`Row`), and the group's
//!         message is the rows' digests (`Rows`).
//! R1, R0  flat (`r1.Layout`): one message (`Flat`), token ids (uint32, zero-padded to
//!         whole chunks) ‖ hidden [M, hidden] ‖ K_0 ‖ V_0 ‖ … ‖ K_{L-1} ‖ V_{L-1}, each
//!         [M, kv_heads, head_dim] token-major, without K and V when R2 holds them
//!         (`Dims::kv_rows`). R0 is an earlier request's R1, over the cached positions.
//! ```
//!
//! A layer-0 spot check (`poc/layer0.py`) commits what layer 0 computes for its token's key
//! and value rows in a commitment of its own, which takes R2's place (`l0_groups`).

use std::collections::BTreeMap;
use std::fmt;

use crate::poc::{Dims, PROJ, Token};

/// A commitment of the PoC.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tree {
    W,
    R1,
    R0,
    R2,
}

impl Tree {
    pub const ALL: [Tree; 4] = [Tree::W, Tree::R1, Tree::R0, Tree::R2];

    pub fn name(self) -> &'static str {
        ["W", "R1", "R0", "R2"][self as usize]
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.name() == name)
    }

    pub fn hierarchical(self) -> bool {
        matches!(self, Self::W | Self::R2)
    }
}

impl fmt::Display for Tree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The dtype of a group's values: `slices.U2` (BF16), `U4` (token ids), `F4`, `SOFT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    U32,
    Fp32,
    Soft,
}

impl Dtype {
    pub fn bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::U32 | Self::Fp32 => 4,
            Self::Soft => 6,
        }
    }
}

/// A group: `leaves` leaves of `size` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub leaves: usize,
    pub dtype: Dtype,
    pub size: usize,
}

impl Group {
    fn bf16(leaves: usize, size: usize) -> Self {
        Self { leaves, dtype: Dtype::Bf16, size }
    }

    pub fn values(&self) -> usize {
        self.leaves * self.size
    }

    pub fn leaf_bytes(&self) -> usize {
        self.size * self.dtype.bytes()
    }
}

/// FlashAttention-2's key tile and value block (`slices.TILE`, `BLOCK`).
pub const TILE: usize = 64;
pub const BLOCK: usize = 16;

pub fn n_tiles(m: usize) -> usize {
    m.div_ceil(TILE)
}

pub fn n_blocks(m: usize) -> usize {
    m.div_ceil(BLOCK)
}

/// The blocks of a tile.
pub const TILE_BLOCKS: usize = TILE / BLOCK;

/// The block processed just before block b, None for the first (`slices.prev_block`): tiles
/// go from the last to the first, the blocks of a tile in order, so the first block of tile
/// j comes after the last of tile j + 1.
pub fn prev_block(b: usize, m: usize) -> Option<usize> {
    if !b.is_multiple_of(TILE_BLOCKS) {
        return Some(b - 1);
    }
    let j = b / TILE_BLOCKS;
    (j + 1 < n_tiles(m)).then(|| (TILE_BLOCKS * (j + 2) - 1).min(n_blocks(m) - 1))
}

/// The block FlashAttention processes last, whose accumulators the output divides
/// (`slices.final_block`): the last of tile 0.
pub fn final_block(m: usize) -> usize {
    (TILE_BLOCKS - 1).min(n_blocks(m) - 1)
}

/// The lanes that sum a tile's probabilities (`slices.lane_cols`).
pub const LANES: usize = 4;

/// The columns of a tile that a lane owns, in the order it adds them (`slices.lane_cols`).
pub fn lane_cols(lane: usize) -> [usize; TILE / LANES] {
    std::array::from_fn(|i| 8 * (i / 2) + 2 * lane + i % 2)
}

/// The lane of key n (`slices.lane_of`).
pub fn lane_of(n: usize) -> usize {
    (n % TILE % 8) / 2
}

/// The key the same lane added just before key n, tiles from the last to the first, or None
/// (`slices.lane_prev_key`).
pub fn lane_prev_key(n: usize, m: usize) -> Option<usize> {
    let (j, c) = (n / TILE, n % TILE);
    let cols = lane_cols(lane_of(n));
    let i = cols.iter().position(|&x| x == c).unwrap();
    if i > 0 {
        return Some(TILE * j + cols[i - 1]);
    }
    cols.iter().rev().map(|&cc| TILE * (j + 1) + cc).find(|&k| k < m)
}

/// The key a lane adds last, or None if it adds none (`slices.lane_final_key`).
pub fn lane_final_key(lane: usize, m: usize) -> Option<usize> {
    lane_cols(lane).into_iter().rev().find(|&c| c < m)
}

/// `slices.w_groups`.
pub fn w_groups(d: &Dims) -> Vec<(String, Group)> {
    let mut g = vec![];
    for l in 0..d.layers {
        for p in PROJ {
            g.push((format!("L{l}/{}.w", p.name()), Group::bf16(d.out_dim(p), d.in_dim(p))));
        }
        for (name, size) in [("rms1", d.hidden), ("rms2", d.hidden), ("q_norm", d.head_dim), ("k_norm", d.head_dim)] {
            g.push((format!("L{l}/{name}.w"), Group::bf16(1, size)));
        }
    }
    g.push(("norm.w".into(), Group::bf16(1, d.hidden)));
    g.push(("embed.w".into(), Group::bf16(d.vocab, d.hidden)));
    g
}

/// `slices.r1_groups` of M tokens; kv = false: without the key and value rows.
pub fn r1_groups(d: &Dims, m: usize, kv: bool) -> Vec<(String, Group)> {
    let mut g = vec![("tokens".into(), Group { leaves: m, dtype: Dtype::U32, size: 1 }), ("hidden".into(), Group::bf16(m, d.hidden))];
    for l in 0..if kv { d.layers } else { 0 } {
        for h in 0..d.kv_heads {
            g.push((format!("k/{l}/{h}"), Group::bf16(m, d.head_dim)));
            g.push((format!("v/{l}/{h}"), Group::bf16(m, d.head_dim)));
        }
    }
    g
}

/// `slices.r2_groups` of the token at position t; kv_rows: with the key and value rows of
/// positions 0..=t.
pub fn r2_groups(d: &Dims, t: usize, kv_rows: bool) -> Vec<(String, Group)> {
    let m = t + 1;
    let mut g = vec![("embed".into(), Group::bf16(1, d.hidden))];
    for l in 0..if kv_rows { d.layers } else { 0 } {
        for h in 0..d.kv_heads {
            g.push((format!("k/{l}/{h}"), Group::bf16(m, d.head_dim)));
            g.push((format!("v/{l}/{h}"), Group::bf16(m, d.head_dim)));
        }
    }
    let fp32 = |leaves, size| Group { leaves, dtype: Dtype::Fp32, size };
    for l in 0..d.layers {
        let mut push = |name: String, group| g.push((format!("L{l}/{name}"), group));
        push("rms1".into(), Group::bf16(1, d.hidden));
        push("q_proj".into(), Group::bf16(d.q_dim(), 1));
        push("k_proj".into(), Group::bf16(d.kv_dim(), 1));
        push("q_norm".into(), Group::bf16(d.heads, d.head_dim));
        push("k_norm".into(), Group::bf16(d.kv_heads, d.head_dim));
        push("q_rope".into(), Group::bf16(d.q_dim(), 1));
        for h in 0..d.heads {
            push(format!("fa2/{h}/score"), fp32(m, 1));
            push(format!("fa2/{h}/soft"), Group { leaves: m, dtype: Dtype::Soft, size: 1 });
            push(format!("fa2/{h}/state"), fp32(n_tiles(m), 2));
            push(format!("fa2/{h}/acc"), fp32(n_blocks(m), d.head_dim));
        }
        push("fa2_out".into(), Group::bf16(d.heads, d.head_dim));
        push("o_proj".into(), Group::bf16(d.hidden, 1));
        push("res1".into(), Group::bf16(d.hidden, 1));
        push("rms2".into(), Group::bf16(1, d.hidden));
        for name in ["gate", "up", "silu", "mul"] {
            push(name.into(), Group::bf16(d.ffn, 1));
        }
        push("down".into(), Group::bf16(d.hidden, 1));
        if l + 1 < d.layers {
            push("res2".into(), Group::bf16(d.hidden, 1));
        }
    }
    g.push(("final_norm".into(), Group::bf16(1, d.hidden)));
    g.push(("logits".into(), Group::bf16(d.vocab, 1)));
    g
}

/// `slices.l0_groups`: the commitment of a layer-0 spot check, R2's groups that layer 0's key
/// and value rows are computed through.
pub fn l0_groups(d: &Dims) -> Vec<(String, Group)> {
    vec![
        ("embed".into(), Group::bf16(1, d.hidden)),
        ("L0/rms1".into(), Group::bf16(1, d.hidden)),
        ("L0/k_proj".into(), Group::bf16(d.kv_dim(), 1)),
        ("L0/k_norm".into(), Group::bf16(d.kv_heads, d.head_dim)),
    ]
}

/// A message of a commitment.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Msg {
    /// The message of R1 or R0.
    Flat(Tree),
    /// The values of a group of R2, or of a vector of W.
    Values(Tree, String),
    /// Row n of a matrix of W.
    Row(String, usize),
    /// The row digests of a matrix of W.
    Rows(String),
    /// The group digests of W or R2.
    Top(Tree),
}

impl fmt::Display for Msg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Flat(t) => write!(f, "{t}"),
            Self::Values(_, g) => write!(f, "{g}"),
            Self::Row(g, n) => write!(f, "row {n} of {g}"),
            Self::Rows(g) => write!(f, "the row digests of {g}"),
            Self::Top(t) => write!(f, "{t}'s tensor digests"),
        }
    }
}

/// A group of a layout: its index, shape, and in a flat message the byte of its leaf 0 and
/// the bytes from one leaf to the next.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub index: usize,
    pub group: Group,
    base: usize,
    stride: usize,
}

/// Where the values of one commitment lie.
#[derive(Clone, Debug)]
pub struct Layout {
    pub tree: Tree,
    groups: BTreeMap<String, Entry>,
    /// The number of groups; of a flat message, its bytes.
    size: usize,
}

impl Layout {
    pub fn hierarchical(tree: Tree, groups: Vec<(String, Group)>) -> Self {
        let size = groups.len();
        let groups = groups.into_iter().enumerate().map(|(index, (name, group))| (name, Entry { index, group, base: 0, stride: 0 })).collect();
        Self { tree, groups, size }
    }

    /// `r1.Layout`: `r1.segments` and `r1.leaf_range`.
    pub fn flat(tree: Tree, d: &Dims, m: usize, kv: bool) -> Self {
        let tokens = 4 * m.div_ceil(256) * 256;
        let hidden = 2 * d.hidden * m;
        let kv_bytes = 2 * d.kv_dim() * m;
        let mut groups = BTreeMap::new();
        for (index, (name, group)) in r1_groups(d, m, kv).into_iter().enumerate() {
            let (base, stride) = match name.as_str() {
                "tokens" => (0, 4),
                "hidden" => (tokens, 2 * d.hidden),
                _ => {
                    let [kind, l, h] = [0, 1, 2].map(|i| name.split('/').nth(i).unwrap());
                    let (l, h): (usize, usize) = (l.parse().unwrap(), h.parse().unwrap());
                    let segment = tokens + hidden + kv_bytes * (2 * l + usize::from(kind == "v"));
                    (segment + 2 * d.head_dim * h, 2 * d.kv_dim())
                }
            };
            groups.insert(name, Entry { index, group, base, stride });
        }
        let size = tokens + hidden + if kv { 2 * d.layers * kv_bytes } else { 0 };
        Self { tree, groups, size }
    }

    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.groups.get(name)
    }

    /// What the PoC's layout states of the commitment (`job.rs`): the number of groups of a
    /// hierarchical one, the bytes of a flat one.
    pub fn size(&self) -> usize {
        self.size
    }

    /// What the PoC's layout states of a group: its index in a hierarchical commitment,
    /// the byte of its leaf 0 in a flat one.
    pub fn place(&self, e: &Entry) -> usize {
        if self.tree.hierarchical() { e.index } else { e.base }
    }

    /// W's matrices: each row is a message of its own.
    pub fn row_mode(&self, e: &Entry) -> bool {
        self.tree == Tree::W && e.group.leaves > 1
    }

    /// The message and byte where value v of the group `name` starts.
    pub fn locate(&self, name: &str, e: &Entry, v: usize) -> (Msg, usize) {
        let g = &e.group;
        let (leaf, i) = (v / g.size, v % g.size);
        let bytes = g.dtype.bytes();
        match (self.tree.hierarchical(), self.row_mode(e)) {
            (false, _) => (Msg::Flat(self.tree), e.base + e.stride * leaf + bytes * i),
            (true, true) => (Msg::Row(name.into(), leaf), bytes * i),
            (true, false) => (Msg::Values(self.tree, name.into()), bytes * v),
        }
    }

    /// The bytes of a message of the commitment.
    pub fn len(&self, m: &Msg) -> usize {
        let group = |name: &str| self.groups[name].group;
        match m {
            Msg::Flat(_) => self.size,
            Msg::Values(_, name) => group(name).values() * group(name).dtype.bytes(),
            Msg::Row(name, _) => group(name).leaf_bytes(),
            Msg::Rows(name) => 32 * group(name).leaves,
            Msg::Top(_) => 32 * self.size,
        }
    }
}

/// The layouts of a challenged token's commitments: W, R1, R0 with a cached context, R2 (a
/// layer-0 spot check's commitment for its token).
#[derive(Clone, Debug)]
pub struct Layouts(BTreeMap<Tree, Layout>);

impl Layouts {
    pub fn new(d: &Dims, token: &Token) -> Self {
        let r2 = if token.layer0 { l0_groups(d) } else { r2_groups(d, token.t, d.kv_rows) };
        let mut layouts = BTreeMap::from([
            (Tree::W, Layout::hierarchical(Tree::W, w_groups(d))),
            (Tree::R1, Layout::flat(Tree::R1, d, token.tokens, !d.kv_rows)),
            (Tree::R2, Layout::hierarchical(Tree::R2, r2)),
        ]);
        if token.ctx > 0 {
            layouts.insert(Tree::R0, Layout::flat(Tree::R0, d, token.ctx, true));
        }
        Self(layouts)
    }

    pub fn get(&self, tree: Tree) -> Option<&Layout> {
        self.0.get(&tree)
    }

    /// The bytes of a message.
    pub fn len(&self, m: &Msg) -> usize {
        let tree = match m {
            Msg::Flat(t) | Msg::Values(t, _) | Msg::Top(t) => *t,
            Msg::Row(..) | Msg::Rows(_) => Tree::W,
        };
        self.0[&tree].len(m)
    }
}
