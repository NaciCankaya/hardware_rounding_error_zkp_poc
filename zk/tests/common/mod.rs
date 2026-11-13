//! Shared test helpers: keyed BLAKE3 trees with every level kept, the PoC's hierarchical
//! commitments (`poc/b3commit.py`) and their openings as the job's witness holds them, and
//! random statements of every operation with their data.

#![allow(dead_code)]

use std::collections::BTreeMap;

use poc_zk::b3tree::{self, CHUNK_BYTES, Cv, chunk_cv, cv_bytes, cv_of, parent_cv};
use poc_zk::epilogue::fp32_to_bf16_rne;
use poc_zk::hidden;
use poc_zk::job::{self, PocOpening};
use poc_zk::poc::{Op, Opened, QWEN3_4B, R2, Statement, W, bf16_bytes};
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

/// A message and its tree, every level kept.
pub struct Tree {
    pub bytes: Vec<u8>,
    /// `levels[l][i]`: node i of level l (level 0: the chunks).
    pub levels: Vec<Vec<Cv>>,
}

impl Tree {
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

    /// Chunk i with its path, as an opening lists it.
    pub fn chunk(&self, i: usize) -> Value {
        let path: Vec<Value> = (0..self.levels.len() - 1)
            .map(|l| {
                let j = (i >> l) ^ 1;
                self.levels[l].get(j).map_or(Value::Null, |cv| json!(hex(&cv_bytes(cv))))
            })
            .collect();
        let bytes = &self.bytes[CHUNK_BYTES * i..(CHUNK_BYTES * (i + 1)).min(self.bytes.len())];
        json!({"index": i, "bytes": hex(bytes), "path": path})
    }

    /// The chunks holding bytes [lo, hi), with their paths.
    pub fn chunks(&self, lo: usize, hi: usize) -> Vec<Value> {
        (lo / CHUNK_BYTES..(hi - 1) / CHUNK_BYTES + 1).map(|c| self.chunk(c)).collect()
    }
}

/// One group of a hierarchical commitment: its message's tree, and in row mode its rows
/// (the message is their digests).
pub struct Group {
    pub name: String,
    pub tree: Tree,
    pub rows: Option<Vec<Vec<u8>>>,
}

/// A hierarchical commitment (`b3commit.HierTree`) with some of its groups; the digests of
/// the others are random.
pub struct Hier {
    pub tree: &'static str,
    pub key: Cv,
    pub groups: BTreeMap<usize, Group>,
    pub top: Tree,
}

impl Hier {
    /// `groups`: (index, name, values, values per row in row mode).
    pub fn new(tree: &'static str, key: Cv, n: usize, seed: u64, groups: Vec<(usize, String, Vec<u16>, Option<usize>)>) -> Self {
        let mut top = bytes(seed, 32 * n);
        let groups: BTreeMap<usize, Group> = groups
            .into_iter()
            .map(|(i, name, values, row)| {
                let (tree, rows) = match row {
                    Some(k) => {
                        let rows: Vec<Vec<u8>> = values.chunks(k).map(bf16_bytes).collect();
                        let digests = rows.iter().flat_map(|r| cv_bytes(&Tree::new(&key, r.clone()).root())).collect();
                        (Tree::new(&key, digests), Some(rows))
                    }
                    None => (Tree::new(&key, bf16_bytes(&values)), None),
                };
                top[32 * i..32 * i + 32].copy_from_slice(&cv_bytes(&tree.root()));
                (i, Group { name, tree, rows })
            })
            .collect();
        Self { tree, key, groups, top: Tree::new(&key, top) }
    }

    pub fn root(&self) -> Cv {
        self.top.root()
    }

    /// `open_hier`: leaves [start, start + count) of group i. Values mode: the chunks
    /// holding them (`leaf` bytes each); row mode: the rows, and the chunks of their digests.
    pub fn open(&self, i: usize, start: usize, count: usize, leaf: usize) -> Value {
        let g = &self.groups[&i];
        let end = start + count;
        let (chunks, rows) = match &g.rows {
            Some(rows) => (g.tree.chunks(32 * start, 32 * end), json!(rows[start..end].iter().map(|r| hex(r)).collect::<Vec<_>>())),
            None => (g.tree.chunks(leaf * start, leaf * end), Value::Null),
        };
        json!({"tree": self.tree, "group": g.name, "start": start, "count": count, "key": hex(&cv_bytes(&self.key)),
               "chunks": chunks, "rows": rows, "top": self.top.chunk(32 * i / CHUNK_BYTES)})
    }
}

/// The data of a statement: R2's tensors (`Statement::tensors`) and the weight rows.
#[derive(Clone)]
pub struct Data {
    pub r2: Vec<Vec<u16>>,
    pub rows: BTreeMap<usize, Vec<u16>>,
}

/// Random tensors with the operation's outputs on its elements.
pub fn data(st: &Statement) -> Data {
    let d = st.dims;
    let tensors = st.tensors();
    let mut r2: Vec<Vec<u16>> = tensors.iter().enumerate().map(|(i, &g)| bf16(10 + i as u64, d.r2_values(g))).collect();
    let rows: BTreeMap<usize, Vec<u16>> = st.weights().map_or(BTreeMap::new(), |(w, rows)| rows.iter().map(|&n| (n, bf16(100 + n as u64, d.w_shape(w).1))).collect());
    match &st.op {
        Op::Rms | Op::Rms1 => r2[1] = rmsnorm::trace::<Val>(&r2[0], &rows[&0]).unwrap().y,
        Op::QkNorm(_, e) => {
            for &h in e {
                let (lo, hi) = (d.head_dim * h, d.head_dim * (h + 1));
                let y = rmsnorm::trace::<Val>(&r2[0][lo..hi], &rows[&0]).unwrap().y;
                r2[1][lo..hi].copy_from_slice(&y);
            }
        }
        Op::Gemm(_, e) => {
            let a: Vec<&[u16]> = vec![r2[0].as_slice(); e.len()];
            let b: Vec<&[u16]> = e.iter().map(|n| rows[n].as_slice()).collect();
            let (_, results) = hidden::kwalk_trace::<Val>(&a, &b, 1).unwrap();
            for (&n, &r) in e.iter().zip(&results) {
                r2[1][n] = fp32_to_bf16_rne(r);
            }
        }
        Op::Silu(e) => e.iter().for_each(|&j| r2[1][j] = silu::silu(r2[0][j])),
        Op::Mul(e) => e.iter().for_each(|&j| r2[2][j] = mul(r2[0][j], r2[1][j])),
        Op::Res(e) | Op::Res1(e) => e.iter().for_each(|&j| r2[2][j] = add(r2[0][j], r2[1][j])),
    }
    Data { r2, rows }
}

/// The commitments to the data: R2 with the statement's tensors, W with its tensor (other
/// rows random).
pub struct Committed {
    pub r2: Hier,
    pub w: Option<Hier>,
}

pub const R2_KEY: u64 = 2;
pub const W_KEY: u64 = 1;

pub fn commit(st: &Statement, data: &Data) -> Committed {
    let (d, l) = (st.dims, st.layer);
    let tensors = st.tensors().into_iter().zip(&data.r2).map(|(g, v)| (d.r2_index(l, g), g.name(l), v.clone(), None)).collect();
    let r2 = Hier::new("R2", key(R2_KEY), d.r2_groups(), 5, tensors);
    let w = st.weights().map(|(w, _)| {
        let (n, k) = d.w_shape(w);
        let mut values = bf16(7, n * k);
        for (&r, row) in &data.rows {
            values[r * k..(r + 1) * k].copy_from_slice(row);
        }
        Hier::new("W", key(W_KEY), d.w_groups(), 6, vec![(d.w_index(l, w), w.name(l), values, (n > 1).then_some(k))])
    });
    Committed { r2, w }
}

/// The statement with the roots of `c`.
pub fn with_roots(st: &Statement, c: &Committed) -> Statement {
    Statement { r2_root: c.r2.root(), w_root: c.w.as_ref().map_or([0; 8], Hier::root), ..st.clone() }
}

/// Each element's openings, as `Prover.prove` makes them: the inputs, then the output.
pub fn openings(st: &Statement, c: &Committed) -> Vec<(Option<usize>, Vec<Value>)> {
    let (d, l) = (st.dims, st.layer);
    // the PoC's leaves: one value, except the rows of the norms and their weights
    let r2 = |g: R2, start: usize, count: usize, leaf: usize| c.r2.open(d.r2_index(l, g), start, count, leaf);
    let w = |w: W, start: usize| c.w.as_ref().unwrap().open(d.w_index(l, w), start, 1, 2 * d.w_shape(w).1);
    let one = |g: R2, j: usize| r2(g, j, 1, 2);
    let row = |g: R2| if matches!(g, R2::Rms1 | R2::Rms2) { r2(g, 0, 1, 2 * d.hidden) } else { r2(g, 0, d.r2_values(g), 2) };
    match &st.op {
        Op::Rms => vec![(None, vec![row(R2::Res1), w(W::Rms2, 0), row(R2::Rms2)])],
        Op::Rms1 => vec![(None, vec![row(R2::Prev), w(W::Rms1, 0), row(R2::Rms1)])],
        Op::QkNorm(qk, e) => {
            let ((x, y, weight), n) = (qk.io(), d.head_dim);
            e.iter().map(|&h| (Some(h), vec![r2(x, n * h, n, 2), w(weight, 0), r2(y, h, 1, 2 * n)])).collect()
        }
        Op::Gemm(proj, e) => {
            let (x, out) = proj.io();
            e.iter().map(|&n| (Some(n), vec![row(x), w(proj.w(), n), one(out, n)])).collect()
        }
        Op::Silu(e) => e.iter().map(|&j| (Some(j), vec![one(R2::Gate, j), one(R2::Silu, j)])).collect(),
        Op::Mul(e) => e.iter().map(|&j| (Some(j), vec![one(R2::Silu, j), one(R2::Up, j), one(R2::Mul, j)])).collect(),
        Op::Res(e) => e.iter().map(|&j| (Some(j), vec![one(R2::Res1, j), one(R2::Down, j), one(R2::Res2, j)])).collect(),
        Op::Res1(e) => e.iter().map(|&j| (Some(j), vec![one(R2::Prev, j), one(R2::OProj, j), one(R2::Res1, j)])).collect(),
    }
}

pub fn parse(openings: &[(Option<usize>, Vec<Value>)]) -> Vec<PocOpening> {
    openings.iter().flat_map(|(_, o)| o).map(|o| serde_json::from_value(o.clone()).unwrap()).collect()
}

/// The statement of `op` in layer `layer`, with roots of random data, and its openings.
pub fn setup(layer: usize, op: Op) -> (Statement, Data, Opened) {
    let st = Statement { dims: QWEN3_4B, tokens: 500, layer, op, w_root: [0; 8], w_key: b3tree::key_commitment(&key(W_KEY)), r2_root: [0; 8], r2_key: b3tree::key_commitment(&key(R2_KEY)) };
    let data = data(&st);
    let c = commit(&st, &data);
    let st = with_roots(&st, &c);
    let o = job::opened(&st, &parse(&openings(&st, &c))).unwrap();
    (st, data, o)
}
