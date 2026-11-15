//! Shared test helpers: keyed BLAKE3 trees with every level kept, the PoC's commitments
//! (`poc/b3commit.py`, `poc/r1.py`) over random data and their openings as the job's
//! witness holds them, and random statements of every operation with their data.

#![allow(dead_code)]

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use p3_field::PrimeCharacteristicRing;
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::b3tree::{self, CHUNK_BYTES, Cv, Message, chunk_cv, cv_bytes, cv_of, parent_cv};
use poc_zk::cols::view_mut;
use poc_zk::epilogue::fp32_to_bf16_rne;
use poc_zk::fa2::{self, ValueAir, ValueBlock, ValueInputs, scale_log2};
use poc_zk::fa2_norm::{Head, NormAir, NormInputs};
use poc_zk::fa2_soft::{Key, SoftAir, SoftInputs};
use poc_zk::fa2_state::{StateAir, StateInputs, Tile};
use poc_zk::hidden::{HiddenKWalkAir, Shape};
use poc_zk::job::{self, PocOpening};
use poc_zk::layout::{Layouts, Msg, TILE, Tree, lane_cols, lane_of};
use poc_zk::plan::{Commitment, Opened, Part, Roots, Use};
use poc_zk::poc::{Dims, Element, NormUses, Op, SoftUses, Statement, Token, ValueUses, bf16_bytes};
use poc_zk::stark::Val;
use poc_zk::{rmsnorm, silu};
use serde_json::{Value, json};

/// A deterministic byte stream (xorshift).
pub fn bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

/// BF16 values with exponents in [-8, 7].
pub fn bf16(seed: u64, n: usize) -> Vec<u16> {
    bytes(seed, 2 * n).chunks(2).map(|b| ((b[0] as u16 & 0x80) << 8) | ((119 + (b[0] as u16 & 15)) << 7) | (b[1] as u16 & 0x7F)).collect()
}

pub fn key(seed: u64) -> Cv {
    cv_of(&bytes(seed, 32).try_into().unwrap())
}

fn widen(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

/// `bf16_add` and `bf16_mul` of `poc/slices.py`, in the machine's FP32.
pub fn add(a: u16, b: u16) -> u16 {
    fp32_to_bf16_rne((widen(a) + widen(b)).to_bits())
}

pub fn mul(a: u16, b: u16) -> u16 {
    fp32_to_bf16_rne((widen(a) * widen(b)).to_bits())
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// BF16 and FP32 patterns from hex, 4 and 8 digits each (the generators' vectors).
pub fn hex16(s: &str) -> Vec<u16> {
    (0..s.len()).step_by(4).map(|i| u16::from_str_radix(&s[i..i + 4], 16).unwrap()).collect()
}

pub fn hex32(s: &str) -> Vec<u32> {
    (0..s.len()).step_by(8).map(|i| u32::from_str_radix(&s[i..i + 8], 16).unwrap()).collect()
}

/// A message and its tree, every level kept.
pub struct FullTree {
    pub bytes: Vec<u8>,
    /// `levels[l][i]`: node i of level l (level 0: the chunks).
    pub levels: Vec<Vec<Cv>>,
}

impl FullTree {
    pub fn new(key: &Cv, bytes: Vec<u8>) -> Self {
        let chunks: Vec<&[u8]> = bytes.chunks(CHUNK_BYTES).collect();
        let single = chunks.len() == 1;
        let mut levels = vec![chunks.iter().enumerate().map(|(i, c)| chunk_cv(key, c, i, single)).collect::<Vec<_>>()];
        while levels.last().unwrap().len() > 1 {
            let cur = levels.last().unwrap();
            let root = cur.len() == 2;
            let next = cur.chunks(2).map(|p| if p.len() == 2 { parent_cv(key, &p[0], &p[1], root) } else { p[0] }).collect();
            levels.push(next);
        }
        Self { bytes, levels }
    }

    pub fn root(&self) -> Cv {
        self.levels.last().unwrap()[0]
    }

    /// The sibling chaining values from chunk i up, `None` where the node is carried up.
    pub fn path(&self, i: usize) -> Vec<Option<Cv>> {
        (0..self.levels.len() - 1).map(|l| self.levels[l].get((i >> l) ^ 1).copied()).collect()
    }

    pub fn chunk_bytes(&self, i: usize) -> &[u8] {
        &self.bytes[CHUNK_BYTES * i..(CHUNK_BYTES * (i + 1)).min(self.bytes.len())]
    }

    /// Chunk i with its path, as an opening lists it.
    pub fn chunk(&self, i: usize) -> Value {
        let path: Vec<Value> = self.path(i).iter().map(|p| p.map_or(Value::Null, |cv| json!(hex(&cv_bytes(&cv))))).collect();
        json!({"index": i, "bytes": hex(self.chunk_bytes(i)), "path": path})
    }

    /// The chunks holding bytes [lo, hi), with their paths.
    pub fn chunks(&self, lo: usize, hi: usize) -> Vec<Value> {
        (lo / CHUNK_BYTES..(hi - 1) / CHUNK_BYTES + 1).map(|c| self.chunk(c)).collect()
    }

    /// The message with every chunk opened.
    pub fn message(&self) -> Message {
        let mut m = Message::new(self.bytes.len());
        for i in 0..self.levels[0].len() {
            m.add(i, self.chunk_bytes(i), &self.path(i)).unwrap();
        }
        m
    }
}

/// The challenged token of the tests: 3 before the last of `tokens`, no cached context,
/// RoPE tables of zeros.
pub fn token(d: &Dims, tokens: usize) -> Token {
    Token { tokens, t: tokens - 3, ctx: 0, cos: vec![0; d.head_dim], sin: vec![0; d.head_dim], layer0: false }
}

pub const TOKENS: usize = 20;

/// A statement of the tests, without roots (`opened` and `setup` add them).
pub fn statement(dims: Dims, op: Op, layer: Option<usize>, elements: Vec<Element>) -> Statement {
    Statement { dims, token: token(&dims, TOKENS), layer, op, elements, roots: Roots::new() }
}

/// One-index elements.
pub fn elements(indices: &[usize]) -> Vec<Element> {
    indices.iter().map(|&i| vec![i]).collect()
}

/// The data of a statement: every message of values it opens (`layout::Msg`).
#[derive(Clone)]
pub struct Data {
    pub layouts: Layouts,
    pub messages: BTreeMap<Msg, Vec<u8>>,
}

impl Data {
    /// Random BF16 values (exponents in [-8, 7]) in every message the uses read.
    pub fn random(layouts: Layouts, uses: &[Use]) -> Self {
        let mut msgs = BTreeSet::new();
        for u in uses {
            let layout = layouts.get(u.tree).unwrap();
            let e = layout.entry(&u.group).unwrap();
            msgs.extend((u.first..u.first + u.count).map(|v| layout.locate(&u.group, e, v).0));
        }
        let messages = msgs.into_iter().enumerate().map(|(i, m)| (m.clone(), bf16_bytes(&bf16(10 + i as u64, layouts.len(&m) / 2)))).collect();
        Self { layouts, messages }
    }

    /// (message, byte) of value i of a use, of its part of a soft record.
    fn at(&self, u: &Use, i: usize) -> (Msg, usize) {
        let layout = self.layouts.get(u.tree).unwrap();
        let (m, b) = layout.locate(&u.group, layout.entry(&u.group).unwrap(), u.first + i);
        (m, b + if u.part == Part::L { 2 } else { 0 })
    }

    /// The values of a use of BF16 values.
    pub fn get(&self, u: &Use) -> Vec<u16> {
        (0..u.count)
            .map(|i| {
                let (m, b) = self.at(u, i);
                u16::from_le_bytes([self.messages[&m][b], self.messages[&m][b + 1]])
            })
            .collect()
    }

    pub fn set(&mut self, u: &Use, values: &[u16]) {
        for (i, v) in values.iter().enumerate() {
            let (m, b) = self.at(u, i);
            self.messages.get_mut(&m).unwrap()[b..b + 2].copy_from_slice(&v.to_le_bytes());
        }
    }

    /// The values of a use of FP32 values, as bits.
    pub fn get32(&self, u: &Use) -> Vec<u32> {
        (0..u.count)
            .map(|i| {
                let (m, b) = self.at(u, i);
                u32::from_le_bytes(self.messages[&m][b..b + 4].try_into().unwrap())
            })
            .collect()
    }

    pub fn set32(&mut self, u: &Use, values: &[u32]) {
        for (i, v) in values.iter().enumerate() {
            let (m, b) = self.at(u, i);
            self.messages.get_mut(&m).unwrap()[b..b + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    /// Flips the lowest bit of value i of a use.
    pub fn flip(&mut self, u: &Use, i: usize) {
        let (m, b) = self.at(u, i);
        self.messages.get_mut(&m).unwrap()[b] ^= 1;
    }
}

/// `rope` of `poc/slices.py` for value j of a head row, given x[j] and x[j ± D/2], in the
/// machine's FP32.
pub fn rope(d: usize, j: usize, x: u16, other: u16, cos: u16, sin: u16) -> u16 {
    let rot = if j < d / 2 { other ^ 0x8000 } else { other };
    add(mul(x, cos), mul(rot, sin))
}

/// The opened inputs of an fa2_value element: p, the keys' value rows, O_in and r.
pub type ValueOpened = (Vec<u16>, Vec<Vec<u16>>, Option<Vec<u32>>, Option<u32>);

/// The opened inputs of an fa2_value element from its uses (`Statement::uses`).
pub fn value_inputs(d: &Data, uses: &[Use], blk: &ValueBlock, dh: usize) -> ValueOpened {
    let vu = ValueUses::of(uses, blk, dh);
    (d.get(vu.p), vu.v.iter().map(|u| d.get(u)).collect(), vu.o_in.map(|u| d.get32(u)), vu.r.map(|u| d.get32(u)[0]))
}

/// acc[b] of an fa2_value element on these inputs (`fa2::ValueAir`).
pub fn value_output(blk: ValueBlock, dh: usize, inputs: &ValueOpened) -> Result<Vec<u32>, String> {
    let (p, v, o_in, r) = inputs;
    let inputs = ValueInputs { o_in: o_in.as_deref(), r: *r, p, v: v.iter().map(Vec::as_slice).collect() };
    let air = ValueAir { d: dh, blocks: vec![blk] };
    air.trace::<Val>(&[inputs]).map(|(_, out)| out[0].clone()).map_err(|e| e.0)
}

/// The block of an fa2_value element of the statement.
pub fn value_block(st: &Statement, e: &[usize]) -> ValueBlock {
    ValueBlock::new(st.dims.heads, st.dims.kv_heads, st.token.t + 1, e[0], e[1])
}

/// Random tensors with the operation's outputs on its elements, computed in element order
/// (so that an fa2_value element reads the output of one listed before it), fa2_state's and
/// fa2_soft's in FlashAttention's: the tiles from the last, a lane's keys in its order.
pub fn data(st: &Statement) -> Data {
    let uses = st.uses();
    let mut d = Data::random(st.layouts(), &uses.concat());
    let (dh, heads, m) = (st.dims.head_dim, st.dims.heads, st.token.t + 1);
    let mut order: Vec<usize> = (0..st.elements.len()).collect();
    order.sort_by_key(|&c| {
        let x = st.elements[c].get(1).copied().unwrap_or_default();
        match st.op {
            Op::Fa2State => (Reverse(x), 0),
            Op::Fa2Soft => (Reverse(x / TILE), lane_cols(lane_of(x)).iter().position(|&c| c == x % TILE).unwrap()),
            _ => (Reverse(0), c),
        }
    });
    match st.op {
        // token id 0, whose row the openings open (`openings`)
        Op::Embed => {
            for u in &uses {
                d.set32(&u[0], &[0]);
                d.set(&u[2], &d.get(&u[1]));
            }
        }
        Op::Rms(_) | Op::FinalNorm | Op::QkNorm => {
            for u in &uses {
                let y = rmsnorm::trace::<Val>(&[(&d.get(&u[0]), &d.get(&u[1]))]).unwrap().y;
                d.set(&u[2], &y);
            }
        }
        Op::Gemm(_) | Op::LmHead => {
            for u in &uses {
                let (a, b) = (d.get(&u[0]), d.get(&u[1]));
                let (_, results) = HiddenKWalkAir::gemm(Shape { k: a.len(), m: 1, n: 1 }).trace::<Val>(&[&a], &[&b]);
                d.set(&u[2], &[fp32_to_bf16_rne(results[0])]);
            }
        }
        Op::Rope => {
            for (u, e) in uses.iter().zip(&st.elements) {
                let j = e[1] % dh;
                let y = rope(dh, j, d.get(&u[0])[0], d.get(&u[1])[0], st.token.cos[j], st.token.sin[j]);
                d.set(&u[2], &[y]);
            }
        }
        Op::Fa2Score => {
            for u in &uses {
                let (q, k) = (d.get(&u[0]), d.get(&u[1]));
                let (_, results) = fa2::score_air(dh, &[(1, 2)]).trace::<Val>(&[&q], &[&k]);
                d.set32(&u[2], &results);
            }
        }
        Op::Fa2State => {
            for (u, e) in order.iter().map(|&c| (&uses[c], &st.elements[c])) {
                let tile = Tile::new(heads, m, e[0], e[1]);
                let (scores, prev_max) = (d.get32(&u[0]), tile.rescale.then(|| d.get32(&u[1])[0]));
                let (_, out) = StateAir { c: scale_log2(dh), tiles: vec![tile] }.trace::<Val>(&[StateInputs { scores: &scores, prev_max }]).unwrap();
                d.set32(u.last().unwrap(), &out[0]);
            }
        }
        Op::Fa2Soft => {
            for (u, e) in order.iter().map(|&c| (&uses[c], &st.elements[c])) {
                let key = Key::new(heads, m, e[0], e[1]);
                let su = SoftUses::of(u, &key);
                let inputs = SoftInputs { s: d.get32(su.s)[0], mx: d.get32(su.mx)[0], r: su.r.map(|u| d.get32(u)[0]), l_prev: su.l_prev.map(|u| d.get32(u)[0]) };
                let (_, out) = SoftAir { c: scale_log2(dh), keys: vec![key] }.trace::<Val>(&[inputs]).unwrap();
                d.set(su.p, &[out[0].0]);
                d.set32(su.l, &[out[0].1]);
            }
        }
        Op::Fa2Norm => {
            for (u, e) in uses.iter().zip(&st.elements) {
                let head = Head::new(heads, m, e[0]);
                let nu = NormUses::of(u, &head);
                let o = d.get32(nu.o);
                let (_, out) = NormAir { d: dh, heads: vec![head] }.trace::<Val>(&[NormInputs { o: &o, lanes: nu.lanes.map(|u| u.map(|u| d.get32(u)[0])) }]).unwrap();
                d.set(nu.out, &out[0]);
            }
        }
        Op::Fa2Value => {
            for (u, e) in uses.iter().zip(&st.elements) {
                let blk = value_block(st, e);
                let out = value_output(blk, dh, &value_inputs(&d, u, &blk, dh)).unwrap();
                d.set32(u.last().unwrap(), &out);
            }
        }
        Op::Silu => uses.iter().for_each(|u| d.set(&u[1], &[silu::silu(d.get(&u[0])[0])])),
        Op::Mul => uses.iter().for_each(|u| d.set(&u[2], &[mul(d.get(&u[0])[0], d.get(&u[1])[0])])),
        Op::Res(_) => uses.iter().for_each(|u| d.set(&u[2], &[add(d.get(&u[0])[0], d.get(&u[1])[0])])),
    }
    d
}

pub const W_KEY: u64 = 1;
pub const R2_KEY: u64 = 2;
pub const R1_KEY: u64 = 3;
pub const R0_KEY: u64 = 4;

fn key_of(tree: Tree) -> Cv {
    key(match tree {
        Tree::W => W_KEY,
        Tree::R2 => R2_KEY,
        Tree::R1 => R1_KEY,
        Tree::R0 => R0_KEY,
    })
}

/// A hierarchical commitment (`b3commit.HierTree`) with some of its groups: their messages
/// (values, or the digests of a matrix's rows, of which those not given are random), and
/// the group digests, of which those of the other groups are random.
pub struct Hier {
    pub groups: BTreeMap<String, FullTree>,
    pub rows: BTreeMap<(String, usize), Vec<u8>>,
    pub top: FullTree,
}

pub enum Commit {
    Flat(FullTree),
    Hier(Hier),
}

/// The commitments to the data, each under its key.
pub struct Committed {
    pub layouts: Layouts,
    pub trees: BTreeMap<Tree, Commit>,
}

pub fn commit(data: &Data) -> Committed {
    let mut trees = BTreeMap::new();
    for tree in Tree::ALL {
        let (key, mut msgs) = (key_of(tree), data.messages.iter().filter(|(m, _)| data_tree(m) == tree));
        let Some(layout) = data.layouts.get(tree) else { continue };
        if !tree.hierarchical() {
            if let Some((_, bytes)) = msgs.next() {
                trees.insert(tree, Commit::Flat(FullTree::new(&key, bytes.clone())));
            }
            continue;
        }
        let mut groups: BTreeMap<String, FullTree> = BTreeMap::new();
        let mut rows: BTreeMap<(String, usize), Vec<u8>> = BTreeMap::new();
        for (m, bytes) in msgs {
            match m {
                Msg::Values(_, g) => {
                    groups.insert(g.clone(), FullTree::new(&key, bytes.clone()));
                }
                Msg::Row(g, n) => {
                    rows.insert((g.clone(), *n), bytes.clone());
                }
                _ => unreachable!(),
            }
        }
        for g in rows.keys().map(|(g, _)| g.clone()).collect::<BTreeSet<_>>() {
            let n = layout.entry(&g).unwrap().group.leaves;
            let mut digests = bytes(7, 32 * n);
            for ((_, r), row) in rows.range((g.clone(), 0)..(g.clone(), n)) {
                digests[32 * r..32 * r + 32].copy_from_slice(&cv_bytes(&FullTree::new(&key, row.clone()).root()));
            }
            groups.insert(g, FullTree::new(&key, digests));
        }
        if groups.is_empty() {
            continue;
        }
        let mut top = bytes(5 + tree as u64, 32 * layout.size());
        for (g, t) in &groups {
            let i = layout.entry(g).unwrap().index;
            top[32 * i..32 * i + 32].copy_from_slice(&cv_bytes(&t.root()));
        }
        trees.insert(tree, Commit::Hier(Hier { groups, rows, top: FullTree::new(&key, top) }));
    }
    Committed { layouts: data.layouts.clone(), trees }
}

fn data_tree(m: &Msg) -> Tree {
    match m {
        Msg::Flat(t) | Msg::Values(t, _) | Msg::Top(t) => *t,
        Msg::Row(..) | Msg::Rows(_) => Tree::W,
    }
}

impl Committed {
    pub fn roots(&self) -> Roots {
        let root = |c: &Commit| match c {
            Commit::Flat(t) => t.root(),
            Commit::Hier(h) => h.top.root(),
        };
        self.trees.iter().map(|(&t, c)| (t, Commitment { root: root(c), key: b3tree::key_commitment(&key_of(t)) })).collect()
    }

    /// `open_hier`, `open_leaves`: leaves [start, start + count) of a group.
    pub fn open(&self, tree: Tree, group: &str, start: usize, count: usize) -> Value {
        let layout = self.layouts.get(tree).unwrap();
        let e = layout.entry(group).unwrap();
        let end = start + count;
        let mut o = json!({"tree": tree.name(), "group": group, "start": start, "count": count, "key": hex(&cv_bytes(&key_of(tree)))});
        match &self.trees[&tree] {
            Commit::Flat(t) => {
                let (lo, hi) = (layout.locate(group, e, e.group.size * start).1, layout.locate(group, e, e.group.size * end - 1).1 + e.group.dtype.bytes());
                o["chunks"] = json!(t.chunks(lo, hi));
            }
            Commit::Hier(h) => {
                let g = &h.groups[group];
                if layout.row_mode(e) {
                    o["chunks"] = json!(g.chunks(32 * start, 32 * end));
                    o["rows"] = json!((start..end).map(|r| hex(&h.rows[&(group.to_string(), r)])).collect::<Vec<_>>());
                } else {
                    o["chunks"] = json!(g.chunks(e.group.leaf_bytes() * start, e.group.leaf_bytes() * end));
                }
                o["top"] = h.top.chunk(32 * e.index / CHUNK_BYTES);
            }
        }
        o
    }

    /// Every message of the commitments, every chunk opened.
    pub fn opened(&self) -> Opened {
        let mut o = Opened::default();
        for (&tree, c) in &self.trees {
            o.keys.insert(tree, key_of(tree));
            match c {
                Commit::Flat(t) => {
                    o.messages.insert(Msg::Flat(tree), t.message());
                }
                Commit::Hier(h) => {
                    let layout = self.layouts.get(tree).unwrap();
                    for (g, t) in &h.groups {
                        let m = if layout.row_mode(layout.entry(g).unwrap()) { Msg::Rows(g.clone()) } else { Msg::Values(tree, g.clone()) };
                        o.messages.insert(m, t.message());
                    }
                    for ((g, n), row) in &h.rows {
                        o.messages.insert(Msg::Row(g.clone(), *n), Message::whole(row));
                    }
                    o.messages.insert(Msg::Top(tree), h.top.message());
                }
            }
        }
        o
    }
}

/// The statement with the roots of `c`.
pub fn with_roots(st: &Statement, c: &Committed) -> Statement {
    Statement { roots: c.roots(), ..st.clone() }
}

/// Each element's openings, as `Prover.prove` makes them: of each of its uses, the leaves
/// that hold it.
pub fn openings(st: &Statement, c: &Committed) -> Vec<(Element, Vec<Value>)> {
    let uses = st.uses();
    st.elements
        .iter()
        .zip(&uses)
        .map(|(e, uses)| {
            let leaves = uses.iter().map(|u| {
                let size = c.layouts.get(u.tree).unwrap().entry(&u.group).unwrap().group.size;
                let start = u.first / size;
                c.open(u.tree, &u.group, start, (u.first + u.count - 1) / size + 1 - start)
            });
            (e.clone(), leaves.collect())
        })
        .collect()
}

pub fn parse(openings: &[(Element, Vec<Value>)]) -> Vec<PocOpening> {
    openings.iter().flat_map(|(_, o)| o).map(|o| serde_json::from_value(o.clone()).unwrap()).collect()
}

/// The statement with the roots of the commitments to `data`, and its openings.
pub fn opened(st: &Statement, data: &Data) -> (Statement, Opened) {
    let c = commit(data);
    let st = with_roots(st, &c);
    let o = job::opened(&st, &parse(&openings(&st, &c))).unwrap();
    (st, o)
}

/// The MUFU ROM's counts of a trace of rows of `width` (`count`), counted again: row s counts
/// how often `segments` hold s.
pub fn recount<C>(trace: &mut RowMajorMatrix<Val>, width: usize, count: fn(&mut C) -> &mut Val, segments: impl IntoIterator<Item = usize>) {
    for t in 0..trace.values.len() / width {
        *count(view_mut(&mut trace.values[t * width..(t + 1) * width])) = Val::ZERO;
    }
    for s in segments {
        *count(view_mut(&mut trace.values[s * width..(s + 1) * width])) += Val::ONE;
    }
}

/// The statement with roots of random data, the data and its openings.
pub fn setup(st: Statement) -> (Statement, Data, Opened) {
    let data = data(&st);
    let (st, o) = opened(&st, &data);
    (st, data, o)
}
