//! Shared test helpers: keyed BLAKE3 trees with every level kept, the PoC's hierarchical
//! commitments (`poc/b3commit.py`) and their openings as the job's witness holds them, and
//! random statements of every operation with their data.

#![allow(dead_code)]

use std::collections::BTreeMap;

use poc_zk::b3tree::{self, CHUNK_BYTES, Cv, chunk_cv, cv_bytes, cv_of, parent_cv};
use poc_zk::epilogue::fp32_to_bf16_rne;
use poc_zk::hidden;
use poc_zk::job::{self, PocOpening};
use poc_zk::poc::{Op, Opened, QWEN3_4B, Qk, R2, Statement, W, bf16_bytes};
#[allow(unused_imports)]
pub use poc_zk::poc::Proj;
use poc_zk::rope;
use poc_zk::norm;
use poc_zk::soft;
use poc_zk::splitkv;
use poc_zk::state::{self, TILE, Tile};
use poc_zk::value;
use poc_zk::combine;
use poc_zk::stark::Val;
use poc_zk::{argmax, rmsnorm, rmsnorm_tree, silu};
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

/// The values of a group of a hierarchical commitment: all of them, as one message or in rows of
/// `k` values; or of a matrix of `n` rows of `k` values only the rows given, the digests of the
/// others random (a matrix too large to hash whole in a test: the embedding).
pub enum Content {
    Values(Vec<u16>, Option<usize>),
    Rows { n: usize, k: usize, rows: BTreeMap<usize, Vec<u16>> },
}

impl Hier {
    /// `groups`: (index, name, values, values per row in row mode).
    pub fn new(tree: &'static str, key: Cv, n: usize, seed: u64, groups: Vec<(usize, String, Vec<u16>, Option<usize>)>) -> Self {
        Self::of(tree, key, n, seed, groups.into_iter().map(|(i, name, values, row)| (i, name, Content::Values(values, row))).collect())
    }

    /// `groups`: (index, name, content).
    pub fn of(tree: &'static str, key: Cv, n: usize, seed: u64, groups: Vec<(usize, String, Content)>) -> Self {
        let mut top = bytes(seed, 32 * n);
        let groups: BTreeMap<usize, Group> = groups
            .into_iter()
            .map(|(i, name, content)| {
                let (tree, rows) = match content {
                    Content::Values(values, Some(k)) => {
                        let rows: Vec<Vec<u8>> = values.chunks(k).map(bf16_bytes).collect();
                        let digests = rows.iter().flat_map(|r| cv_bytes(&Tree::new(&key, r.clone()).root())).collect();
                        (Tree::new(&key, digests), Some(rows))
                    }
                    Content::Values(values, None) => (Tree::new(&key, bf16_bytes(&values)), None),
                    Content::Rows { n, k, rows: given } => {
                        let mut digests = bytes(seed + 1, 32 * n);
                        let mut rows = vec![vec![]; n];
                        for (&r, values) in &given {
                            assert_eq!(values.len(), k);
                            rows[r] = bf16_bytes(values);
                            digests[32 * r..32 * r + 32].copy_from_slice(&cv_bytes(&Tree::new(&key, rows[r].clone()).root()));
                        }
                        (Tree::new(&key, digests), Some(rows))
                    }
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

/// A flat commitment (R1 or R0): one message, its tree.
pub struct FlatCommit {
    pub tree: &'static str,
    pub key: Cv,
    pub msg: Tree,
}

impl FlatCommit {
    /// `open_leaves`: the chunks holding bytes [lo, hi), a leaf of `group`.
    pub fn open(&self, group: &str, leaf: usize, lo: usize, hi: usize) -> Value {
        json!({"tree": self.tree, "group": group, "start": leaf, "count": 1, "key": hex(&cv_bytes(&self.key)), "chunks": self.msg.chunks(lo, hi)})
    }
}

/// The data of a statement: R2's tensors (`Statement::tensors`, FP32 values as their halves), the
/// weight rows, and the messages of R1 and R0 (empty if the statement does not read them).
#[derive(Clone)]
pub struct Data {
    pub r2: Vec<Vec<u16>>,
    pub rows: BTreeMap<usize, Vec<u16>>,
    pub r1: Vec<u8>,
    pub r0: Vec<u8>,
}

/// The BF16 values at bytes [offset, offset + 2 * n) of a message.
fn bf16_at(msg: &[u8], offset: usize, n: usize) -> Vec<u16> {
    msg[offset..offset + 2 * n].chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
}

/// The byte of R1 (or R0: true) that holds the first value the statement reads or writes there.
pub fn flat_spot(st: &Statement) -> Option<(bool, usize)> {
    let d = st.dims;
    match &st.op {
        _ if d.kv_rows && matches!(st.op, Op::Score(..) | Op::GemmV(_) | Op::Rope(Qk::K, _) | Op::Value(..)) => None,
        Op::Embed => Some((false, 2 * st.id_value())),
        Op::FinalNorm => Some((false, 2 * st.hidden_value(17))),
        Op::Argmax => Some((false, 2 * st.next_id_value())),
        Op::Res(e) if st.layer + 1 == d.layers => Some((false, 2 * st.hidden_value(e[0]))),
        Op::Score(h, e) => Some(st.kv_row(false, d.kv_group(*h), e[0])),
        Op::GemmV(e) => Some((false, st.kv_row(true, e[0] / d.head_dim, st.token).1 + 2 * (e[0] % d.head_dim))),
        Op::Rope(Qk::K, e) => Some((false, 2 * st.key_value(e[0]))),
        Op::Value(h, e) => Some(st.kv_row(true, d.kv_group(*h), norm::BLOCK * e[0])),
        _ => None,
    }
}

/// Tile j of the token's keys as the statement's AIR has it: 64 keys, or in a split-KV column 128
/// within the tile's split.
pub fn tile_of(st: &Statement, j: usize) -> Tile {
    let keys = st.token + 1;
    match st.schedule() {
        Some(splits) => splits.iter().find(|s| s.tiles.contains(&j)).unwrap().tile(j),
        None => Tile { index: j, keys: TILE.min(keys - TILE * j), prev: j + 1 < keys.div_ceil(TILE) },
    }
}

/// Key n's lane chain as the statement's AIR has it.
pub fn key_of(st: &Statement, n: usize) -> soft::Key {
    match st.schedule() {
        Some(splits) => splits.iter().find(|s| s.tiles.contains(&(n / splitkv::SPLIT_TILE))).unwrap().key(n),
        None => soft::lane(n, st.token + 1),
    }
}

/// Block b as the statement's AIR has it (without its value rows).
pub fn block_of(st: &Statement, b: usize) -> value::Block {
    match st.schedule() {
        Some(splits) => splits.iter().find(|s| s.tiles.contains(&(b / splitkv::TILE_BLOCKS))).unwrap().block(b),
        None => value::block(b, st.token + 1),
    }
}

/// The splits with keys of a split-KV column's head rows.
pub fn filled(st: &Statement) -> usize {
    splitkv::filled(&st.schedule().unwrap())
}

/// An FP32 value's halves at v, v + 1 of a tensor of them.
fn fp32_of(t: &[u16], v: usize) -> u32 {
    u32::from(t[v]) | u32::from(t[v + 1]) << 16
}

fn set_fp32(t: &mut [u16], v: usize, x: u32) {
    (t[v], t[v + 1]) = (x as u16, (x >> 16) as u16);
}

/// The high half of a random FP32 value made a magnitude in [1, 16): a log-sum-exp of a real row.
fn moderate(hi: u16) -> u16 {
    (hi & 0x807F) | ((127 + (hi >> 7 & 3)) << 7)
}

/// RMSNorm's output for a row of x and w on the statement's tree: a column's for fewer than 16
/// tensor rows (`Statement::small_tree`), else `rmsnorm.rs`'s.
pub fn rms_y(st: &Statement, x: &[u16], w: &[u16]) -> Vec<u16> {
    match st.small_tree() {
        Some(rows) => rmsnorm_tree::trace::<Val>(x, w, rows).unwrap().y,
        None => rmsnorm::trace::<Val>(x, w).unwrap().y,
    }
}

/// Random tensors with the operation's outputs on its elements.
pub fn data(st: &Statement) -> Data {
    data_with(st, 0)
}

/// The token id of the embedding lookup's data, by its salt.
pub fn token_id(st: &Statement, salt: u64) -> usize {
    (5807 + 7919 * salt as usize) % st.dims.vocab
}

/// `data` from other random tensors: `salt` = 0 gives `data`'s.
pub fn data_with(st: &Statement, salt: u64) -> Data {
    let bf16 = |seed: u64, n: usize| bf16(seed + 1000 * salt, n);
    let d = st.dims;
    let tensors = st.tensors();
    let mut r2: Vec<Vec<u16>> = tensors.iter().enumerate().map(|(i, &g)| bf16(10 + i as u64, st.bytes(g) / 2)).collect();
    let (b1, b0) = st.flats();
    let mut r1 = b1.map_or(vec![], |n| bf16_bytes(&bf16(21, n / 2)));
    let r0 = b0.map_or(vec![], |n| bf16_bytes(&bf16(22, n / 2)));
    // with the key and value rows in R2: the tensor of a KV head's key or value rows, and where
    // position p's row starts in it
    let kv = |value: bool, g: usize, p: usize| {
        let (tensor, at) = st.kv_tensor(value, g, p);
        (tensors.iter().position(|&t| t == tensor).unwrap(), at)
    };
    let mut rows: BTreeMap<usize, Vec<u16>> = st.weights().map_or(BTreeMap::new(), |(w, rows)| rows.iter().map(|&n| (n, bf16(100 + n as u64, d.w_shape(w).1))).collect());
    match &st.op {
        // T: R1's token section (`commit`)
        Op::Tokens => {}
        Op::Embed => {
            // R1's token id, the row of embed.w at it, and R2's embed that row
            let id = token_id(st, salt);
            let at = 2 * st.id_value();
            r1[at..at + 4].copy_from_slice(&(id as u32).to_le_bytes());
            rows.insert(id, bf16(100 + id as u64, d.hidden));
            r2[0] = rows[&id].clone();
        }
        Op::FinalNorm => {
            let x = bf16_at(&r1, 2 * st.hidden_value(0), d.hidden);
            r2[0] = rms_y(st, &x, &rows[&0]);
        }
        Op::Argmax => {
            // R1's id at the next position: the first index of the maximum of the logits
            let id = argmax::argmax(&r2[0]).unwrap() as u32;
            let at = 2 * st.next_id_value();
            r1[at..at + 4].copy_from_slice(&id.to_le_bytes());
        }
        Op::Res(e) if st.layer + 1 == d.layers => {
            for &j in e {
                let at = 2 * st.hidden_value(j);
                r1[at..at + 2].copy_from_slice(&add(r2[0][j], r2[1][j]).to_le_bytes());
            }
        }
        Op::Rms | Op::Rms1 => r2[1] = rms_y(st, &r2[0], &rows[&0]),
        Op::QkNorm(_, e) => {
            for &h in e {
                let (lo, hi) = (d.head_dim * h, d.head_dim * (h + 1));
                let y = rms_y(st, &r2[0][lo..hi], &rows[&0]);
                r2[1][lo..hi].copy_from_slice(&y);
            }
        }
        Op::Gemm(_, e) if st.splits > 1 => {
            // split-K: the chunks' chains and the partials' sum (`splitk.rs`)
            let b: Vec<&[u16]> = e.iter().map(|n| rows[n].as_slice()).collect();
            let (_, results) = poc_zk::splitk::SplitKAir::new(r2[0].len(), e.len(), st.splits).unwrap().trace::<Val>(&r2[0], &b).unwrap();
            for (&n, r) in e.iter().zip(&results) {
                r2[1][n] = r.bf16;
            }
        }
        Op::Gemm(_, e) | Op::LmHead(e) => {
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
        Op::GemmV(e) => {
            let a: Vec<&[u16]> = vec![r2[0].as_slice(); e.len()];
            let b: Vec<&[u16]> = e.iter().map(|n| rows[n].as_slice()).collect();
            let (_, results) = hidden::kwalk_trace::<Val>(&a, &b, 1).unwrap();
            for (&n, &r) in e.iter().zip(&results) {
                if d.kv_rows {
                    let (t, at) = kv(true, n / d.head_dim, st.token);
                    r2[t][at + n % d.head_dim] = fp32_to_bf16_rne(r);
                    continue;
                }
                let at = st.kv_row(true, n / d.head_dim, st.token).1 + 2 * (n % d.head_dim);
                r1[at..at + 2].copy_from_slice(&fp32_to_bf16_rne(r).to_le_bytes());
            }
        }
        Op::Rope(qk, e) => {
            let n = d.head_dim;
            for &j in e {
                let (i, first) = (j % n, j - j % n);
                let (x, y) = (r2[0][j], r2[0][first + rope::partner(i, n)]);
                let out = add(mul(x, st.cos[i]), mul(y, rope::sine(st.sin[i], i, n)));
                match qk {
                    Qk::Q => r2[1][j] = out,
                    Qk::K if d.kv_rows => {
                        let (t, at) = kv(false, j / n, st.token);
                        r2[t][at + i] = out;
                    }
                    Qk::K => r1[2 * st.key_value(j)..2 * st.key_value(j) + 2].copy_from_slice(&out.to_le_bytes()),
                }
            }
        }
        Op::State(_, e) => {
            // tiles go last to first: a tile reads the state of the one after it
            let w = st.tile();
            let mut tiles = e.clone();
            tiles.sort_unstable_by(|a, b| b.cmp(a));
            let fp32 = |t: &[u16], v: usize| u32::from(t[v]) | u32::from(t[v + 1]) << 16;
            for j in tiles {
                let tile = tile_of(st, j);
                let scores: Vec<u32> = (w * j..w * j + tile.keys).map(|n| fp32(&r2[0], 2 * n)).collect();
                let prev = tile.prev.then(|| fp32(&r2[1], 4 * j + 4));
                let (mx, r) = state::state(&scores, prev, d.scale_log2()).unwrap();
                r2[1][4 * j..4 * j + 4].copy_from_slice(&[mx as u16, (mx >> 16) as u16, r as u16, (r >> 16) as u16]);
            }
        }
        Op::Soft(_, e) => {
            // a lane adds its keys tile by tile from the last one, in the order of `soft::lane`:
            // a key that continues another of the statement takes the sum written there
            let (fp32, w) = (|t: &[u16], v: usize| u32::from(t[v]) | u32::from(t[v + 1]) << 16, st.tile());
            let mut order: Vec<soft::Key> = e.iter().map(|&n| key_of(st, n)).collect();
            order.sort_by_key(|k| (std::cmp::Reverse(k.index / w), k.index % w));
            // the states and sums read are random patterns: make them non-negative normal numbers
            r2[1].iter_mut().skip(1).step_by(2).for_each(|v| *v &= 0x7FFF);
            r2[2].iter_mut().skip(2).step_by(3).for_each(|v| *v &= 0x7FFF);
            for key in order {
                let (n, j) = (key.index, key.index / w);
                let entry = soft::soft(fp32(&r2[0], 2 * n), fp32(&r2[1], 4 * j), fp32(&r2[1], 4 * j + 2), key.prev.map(|q| fp32(&r2[2], 3 * q + 1)), key.fused, d.scale_log2());
                let (p16, l) = entry.unwrap();
                r2[2][3 * n..3 * n + 3].copy_from_slice(&[p16, l as u16, (l >> 16) as u16]);
            }
        }
        Op::Norm(e) => {
            let (n, fp32) = (d.head_dim, |t: &[u16], v: usize| u32::from(t[v]) | u32::from(t[v + 1]) << 16);
            let out = r2.len() - 1;
            for (k, h) in e.iter().map(|&h| norm::head(h, st.token + 1)).enumerate() {
                // the lane sums: non-negative normal numbers
                r2[2 * k + 1].iter_mut().skip(2).step_by(3).for_each(|v| *v &= 0x7FFF);
                let acc: Vec<u32> = (0..n).map(|i| fp32(&r2[2 * k], 2 * (n * h.block + i))).collect();
                let lanes = h.lanes.map(|l| l.map(|q| fp32(&r2[2 * k + 1], 3 * q + 1)));
                let y = norm::norm(&acc, lanes).unwrap();
                r2[out][n * h.head..n * (h.head + 1)].copy_from_slice(&y);
            }
        }
        Op::Value(h, e) => {
            // blocks go tile by tile from the last one: a block of the statement that follows
            // another takes the accumulators written there
            let (n, acc_t, per) = (d.head_dim, r2.len() - 1, st.tile() / norm::BLOCK);
            let fp32 = |t: &[u16], v: usize| u32::from(t[v]) | u32::from(t[v + 1]) << 16;
            let mut order = e.clone();
            order.sort_by_key(|&b| (std::cmp::Reverse(b / per), b));
            for b in order {
                let block = block_of(st, b);
                let row = |i: usize| {
                    if d.kv_rows {
                        let (t, at) = kv(true, d.kv_group(*h), norm::BLOCK * b + i);
                        return r2[t][at..at + n].to_vec();
                    }
                    let (cached, offset) = st.kv_row(true, d.kv_group(*h), norm::BLOCK * b + i);
                    bf16_at(if cached { &r0 } else { &r1 }, offset, n)
                };
                let x = value::Inputs {
                    acc: block.prev.map(|p| (0..n).map(|i| fp32(&r2[acc_t], 2 * (n * p + i))).collect()),
                    r: block.rescale.then(|| fp32(&r2[1], 4 * (b / per) + 2)),
                    p: (0..block.keys).map(|i| r2[0][3 * (norm::BLOCK * b + i)]).collect(),
                    v: (0..block.keys).map(row).collect(),
                };
                for (i, y) in value::value(&x, n).unwrap().into_iter().enumerate() {
                    (r2[acc_t][2 * (n * b + i)], r2[acc_t][2 * (n * b + i) + 1]) = (y as u16, (y >> 16) as u16);
                }
            }
        }
        Op::End(_, e) => {
            // tensors acc, soft, state, o, lse: per split its end from its last block, its
            // lanes' final sums (non-negative normal numbers) and its max
            let (n, splits) = (d.head_dim, st.schedule().unwrap());
            r2[1].iter_mut().skip(2).step_by(3).for_each(|v| *v &= 0x7FFF);
            for &s in e {
                let end = splits[s].split_end();
                let acc: Vec<u32> = (0..n).map(|i| fp32_of(&r2[0], 2 * (n * end.block + i))).collect();
                let lanes = end.lanes.map(|q| q.map(|q| fp32_of(&r2[1], 3 * q + 1)));
                let (o, lse) = splitkv::split_end(&acc, lanes, fp32_of(&r2[2], 4 * end.tile), d.softmax_scale()).unwrap();
                for (i, &y) in o.iter().enumerate() {
                    set_fp32(&mut r2[3], 2 * (n * s + i), y);
                }
                set_fp32(&mut r2[4], 2 * s, lse);
            }
        }
        Op::Weights(e) => {
            // per head row: its lse (tensor 2k), made the log-sum-exps of a real row, and the
            // weights from them (2k + 1)
            let (ns, filled) = (st.kv_split().unwrap().ns, filled(st));
            for k in 0..e.len() {
                r2[2 * k].iter_mut().skip(1).step_by(2).for_each(|v| *v = moderate(*v));
                let lse: Vec<u32> = (0..filled).map(|s| fp32_of(&r2[2 * k], 2 * s)).collect();
                let w = combine::combine_weights(&lse, ns).unwrap();
                for (s, &y) in w.w.iter().enumerate() {
                    set_fp32(&mut r2[2 * k + 1], 2 * s, y);
                }
            }
        }
        Op::Combine(e) => {
            // per head row: its splits' o (tensor 2k) and weights (2k + 1, positive); the outputs
            let (n, filled, out) = (d.head_dim, filled(st), r2.len() - 1);
            for (k, &h) in e.iter().enumerate() {
                r2[2 * k + 1].iter_mut().skip(1).step_by(2).for_each(|v| *v &= 0x7FFF);
                let w: Vec<u32> = (0..filled).map(|s| fp32_of(&r2[2 * k + 1], 2 * s)).collect();
                let o: Vec<Vec<u32>> = (0..filled).map(|s| (0..n).map(|i| fp32_of(&r2[2 * k], 2 * (n * s + i))).collect()).collect();
                let y = combine::combine_out(&w, &o).unwrap();
                r2[out][n * h..n * (h + 1)].copy_from_slice(&y);
            }
        }
        Op::Score(h, e) => {
            let q = r2[0][d.head_dim * h..d.head_dim * (h + 1)].to_vec();
            let keys: Vec<Vec<u16>> = e
                .iter()
                .map(|&key| {
                    if d.kv_rows {
                        let (t, at) = kv(false, d.kv_group(*h), key);
                        return r2[t][at..at + d.head_dim].to_vec();
                    }
                    let (cached, offset) = st.kv_row(false, d.kv_group(*h), key);
                    bf16_at(if cached { &r0 } else { &r1 }, offset, d.head_dim)
                })
                .collect();
            let a: Vec<&[u16]> = vec![q.as_slice(); e.len()];
            let b: Vec<&[u16]> = keys.iter().map(Vec::as_slice).collect();
            let (_, results) = hidden::kwalk_trace::<Val>(&a, &b, 1).unwrap();
            // the scores: the last tensor (after the key rows, with them in R2)
            let out = r2.len() - 1;
            for (&n, &r) in e.iter().zip(&results) {
                (r2[out][2 * n], r2[out][2 * n + 1]) = (r as u16, (r >> 16) as u16);
            }
        }
    }
    Data { r2, rows, r1, r0 }
}

/// The commitments to the data: R2 with the statement's tensors, W with its tensor (other
/// rows random).
pub struct Committed {
    pub r2: Hier,
    pub w: Option<Hier>,
    pub r1: Option<FlatCommit>,
    pub r0: Option<FlatCommit>,
    /// T, the client's commitment of the token ids: R1's token section under its own key.
    pub t: Option<FlatCommit>,
}

pub const R2_KEY: u64 = 2;
pub const W_KEY: u64 = 1;
pub const R1_KEY: u64 = 3;
pub const R0_KEY: u64 = 4;
pub const T_KEY: u64 = 5;

pub fn commit(st: &Statement, data: &Data) -> Committed {
    let (d, l) = (st.dims, st.layer);
    let tensors = st.tensors().into_iter().zip(&data.r2).map(|(g, v)| (st.r2_index(g), g.name(l), v.clone(), None)).collect();
    let r2 = Hier::new("R2", key(R2_KEY), st.r2_groups(), 5, tensors);
    let w = st.weights().map(|(w, _)| {
        let (n, k) = d.w_shape(w);
        // the embedding: the rows read, the other rows' digests random
        if w == W::Embed {
            let content = Content::Rows { n, k, rows: data.rows.clone() };
            return Hier::of("W", key(W_KEY), d.w_groups(), 6, vec![(d.w_index(l, w), w.name(l), content)]);
        }
        let mut values = bf16(7, n * k);
        for (&r, row) in &data.rows {
            values[r * k..(r + 1) * k].copy_from_slice(row);
        }
        Hier::new("W", key(W_KEY), d.w_groups(), 6, vec![(d.w_index(l, w), w.name(l), values, (n > 1).then_some(k))])
    });
    let flat = |tree: &'static str, seed: u64, msg: &Vec<u8>| (!msg.is_empty()).then(|| FlatCommit { tree, key: key(seed), msg: Tree::new(&key(seed), msg.clone()) });
    let t = st.token_flat().map(|n| FlatCommit { tree: "T", key: key(T_KEY), msg: Tree::new(&key(T_KEY), data.r1[..n].to_vec()) });
    Committed { r2, w, r1: flat("R1", R1_KEY, &data.r1), r0: flat("R0", R0_KEY, &data.r0), t }
}

/// The statement with the roots of `c`.
pub fn with_roots(st: &Statement, c: &Committed) -> Statement {
    let flat = |f: &Option<FlatCommit>| f.as_ref().map_or([0; 8], |f| f.msg.root());
    let r2_root = if st.r2_groups() == 0 { [0; 8] } else { c.r2.root() };
    Statement { r2_root, w_root: c.w.as_ref().map_or([0; 8], Hier::root), r1_root: flat(&c.r1), r0_root: flat(&c.r0), t_root: flat(&c.t), ..st.clone() }
}

/// Each element's openings, as `Prover.prove` makes them: the inputs, then the output.
pub fn openings(st: &Statement, c: &Committed) -> Vec<(Option<usize>, Vec<Value>)> {
    let (d, l) = (st.dims, st.layer);
    // the PoC's leaves: one value, except the rows of the norms and their weights
    let r2 = |g: R2, start: usize, count: usize, leaf: usize| c.r2.open(st.r2_index(g), start, count, leaf);
    let w = |w: W, start: usize| c.w.as_ref().unwrap().open(d.w_index(l, w), start, 1, 2 * d.w_shape(w).1);
    let one = |g: R2, j: usize| r2(g, j, 1, 2);
    let row = |g: R2| if matches!(g, R2::Rms1 | R2::Rms2 | R2::FinalNorm) { r2(g, 0, 1, 2 * d.hidden) } else { r2(g, 0, d.r2_values(g), 2) };
    // the token's hidden state in R1, from value j on
    let hidden = |j: usize, n: usize| c.r1.as_ref().unwrap().open("hidden", st.token - st.ctx, 2 * st.hidden_value(j), 2 * st.hidden_value(j + n));
    match &st.op {
        Op::Tokens => {
            // R1's token section and T's message, whole
            let n = st.token_flat().unwrap();
            vec![(None, vec![c.r1.as_ref().unwrap().open("tokens", 0, 0, n), c.t.as_ref().unwrap().open("tokens", 0, 0, n)])]
        }
        Op::Embed => {
            // the row committed whole: the data's, at R1's token id as the prover opens it
            let rows = c.w.as_ref().unwrap().groups[&d.w_index(l, W::Embed)].rows.as_ref().unwrap();
            let id = rows.iter().position(|r| !r.is_empty()).unwrap();
            let (at, r1) = (2 * st.id_value(), c.r1.as_ref().unwrap());
            vec![(None, vec![r1.open("tokens", st.token - st.ctx, at, at + 4), w(W::Embed, id), r2(R2::Prev, 0, 1, 2 * d.hidden)])]
        }
        Op::FinalNorm => vec![(None, vec![hidden(0, d.hidden), w(W::Norm, 0), row(R2::FinalNorm)])],
        Op::Argmax => {
            // every logit, and the token id of the next position in R1
            let at = 2 * st.next_id_value();
            vec![(None, vec![r2(R2::Logits, 0, d.vocab, 2), c.r1.as_ref().unwrap().open("tokens", st.token - st.ctx + 1, at, at + 4)])]
        }
        Op::LmHead(e) => e.iter().map(|&n| (Some(n), vec![row(R2::FinalNorm), w(W::Embed, n), one(R2::Logits, n)])).collect(),
        Op::Res(e) if l + 1 == d.layers => e.iter().map(|&j| (Some(j), vec![one(R2::Res1, j), one(R2::Down, j), hidden(j, 1)])).collect(),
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
        Op::GemmV(e) => {
            let n = d.head_dim;
            let out = |j: usize| {
                if d.kv_rows {
                    return r2(R2::Val(j / n), st.token, 1, 2 * n);
                }
                let at = st.kv_row(true, j / n, st.token).1;
                c.r1.as_ref().unwrap().open(&format!("v/{l}/{}", j / n), st.token - st.ctx, at, at + 2 * n)
            };
            e.iter().map(|&j| (Some(j), vec![row(R2::Rms1), w(W::V, j), out(j)])).collect()
        }
        Op::State(h, e) => {
            let w = st.tile();
            let open = |j: usize| {
                let tile = tile_of(st, j);
                let mut o = vec![r2(R2::Score(*h), w * j, tile.keys, 4)];
                if tile.prev {
                    o.push(r2(R2::State(*h), j + 1, 1, 8));
                }
                o.push(r2(R2::State(*h), j, 1, 8));
                o
            };
            e.iter().map(|&j| (Some(j), open(j))).collect()
        }
        Op::Soft(h, e) => {
            let open = |n: usize| {
                let key = key_of(st, n);
                let mut o = vec![r2(R2::Score(*h), n, 1, 4), r2(R2::State(*h), n / st.tile(), 1, 8)];
                o.extend(key.prev.map(|q| r2(R2::Soft(*h), q, 1, 6)));
                o.push(r2(R2::Soft(*h), n, 1, 6));
                o
            };
            e.iter().map(|&n| (Some(n), open(n))).collect()
        }
        Op::Norm(e) => {
            let open = |h: norm::Head| {
                let mut o = vec![r2(R2::Acc(h.head), h.block, 1, 4 * d.head_dim)];
                o.extend(h.lanes.iter().flatten().map(|&q| r2(R2::Soft(h.head), q, 1, 6)));
                o.push(r2(R2::Fa2Out, h.head, 1, 2 * d.head_dim));
                o
            };
            e.iter().map(|&h| (Some(h), open(norm::head(h, st.token + 1)))).collect()
        }
        Op::Value(h, e) => {
            let (n, g) = (d.head_dim, d.kv_group(*h));
            let open = |b: usize| {
                let block = block_of(st, b);
                let mut o = vec![r2(R2::Soft(*h), norm::BLOCK * b, block.keys, 6)];
                for key in norm::BLOCK * b..norm::BLOCK * b + block.keys {
                    if d.kv_rows {
                        o.push(r2(R2::Val(g), key, 1, 2 * n));
                        continue;
                    }
                    let (cached, at) = st.kv_row(true, g, key);
                    let flat = if cached { c.r0.as_ref() } else { c.r1.as_ref() }.unwrap();
                    o.push(flat.open(&format!("v/{l}/{g}"), if cached { key } else { key - st.ctx }, at, at + 2 * n));
                }
                o.extend(block.prev.map(|p| r2(R2::Acc(*h), p, 1, 4 * n)));
                if block.rescale {
                    o.push(r2(R2::State(*h), b / (st.tile() / norm::BLOCK), 1, 8));
                }
                o.push(r2(R2::Acc(*h), b, 1, 4 * n));
                o
            };
            e.iter().map(|&b| (Some(b), open(b))).collect()
        }
        Op::End(h, e) => {
            // as `decode_column.Column.inputs`: the last block's accumulators, the lanes' final
            // keys, the state of the split's lowest tile; the outputs o and lse
            let (n, splits) = (d.head_dim, st.schedule().unwrap());
            let open = |s: usize| {
                let end = splits[s].split_end();
                let mut o = vec![r2(R2::Acc(*h), end.block, 1, 4 * n)];
                o.extend(end.lanes.iter().flatten().map(|&q| r2(R2::Soft(*h), q, 1, 6)));
                o.extend([r2(R2::State(*h), end.tile, 1, 8), r2(R2::SplitO(*h), s, 1, 4 * n), r2(R2::Lse(*h), s, 1, 4)]);
                o
            };
            e.iter().map(|&s| (Some(s), open(s))).collect()
        }
        Op::Weights(e) => {
            let (ns, filled) = (st.kv_split().unwrap().ns, filled(st));
            e.iter().map(|&h| (Some(h), vec![r2(R2::Lse(h), 0, filled, 4), r2(R2::Weight(h), 0, 1, 4 * ns)])).collect()
        }
        Op::Combine(e) => {
            let (n, ns, filled) = (d.head_dim, st.kv_split().unwrap().ns, filled(st));
            e.iter().map(|&h| (Some(h), vec![r2(R2::Weight(h), 0, 1, 4 * ns), r2(R2::SplitO(h), 0, filled, 4 * n), r2(R2::Fa2Out, h, 1, 2 * n)])).collect()
        }
        Op::Rope(qk, e) => {
            let (n, norm) = (d.head_dim, qk.io().1);
            let out = |j: usize| match qk {
                Qk::Q => one(R2::QRope, j),
                Qk::K if d.kv_rows => r2(R2::Key(j / n), st.token, 1, 2 * n),
                Qk::K => {
                    let at = st.kv_row(false, j / n, st.token).1;
                    c.r1.as_ref().unwrap().open(&format!("k/{l}/{}", j / n), st.token - st.ctx, at, at + 2 * n)
                }
            };
            e.iter().map(|&j| (Some(j), vec![r2(norm, j - j % n, n, 2), out(j)])).collect()
        }
        Op::Score(h, e) => {
            let n = d.head_dim;
            let key = |pos: usize| {
                if d.kv_rows {
                    return r2(R2::Key(d.kv_group(*h)), pos, 1, 2 * n);
                }
                let (cached, at) = st.kv_row(false, d.kv_group(*h), pos);
                let flat = if cached { c.r0.as_ref() } else { c.r1.as_ref() }.unwrap();
                flat.open(&format!("k/{l}/{}", d.kv_group(*h)), if cached { pos } else { pos - st.ctx }, at, at + 2 * n)
            };
            e.iter().map(|&pos| (Some(pos), vec![r2(R2::QRope, n * h, n, 2), key(pos), r2(R2::Score(*h), pos, 1, 4)])).collect()
        }
    }
}

pub fn parse(openings: &[(Option<usize>, Vec<Value>)]) -> Vec<PocOpening> {
    openings.iter().flat_map(|(_, o)| o).map(|o| serde_json::from_value(o.clone()).unwrap()).collect()
}

/// The statement of `op` in layer `layer` for token 385 of 500, with roots of random data, and its
/// openings.
pub fn setup(layer: usize, op: Op) -> (Statement, Data, Opened) {
    setup_at(layer, op, 500, 385, 0)
}

/// A statement of zero roots and the test keys' commitments.
pub fn blank(layer: usize, op: Op, tokens: usize, token: usize, ctx: usize) -> Statement {
    let kc = |seed: u64| b3tree::key_commitment(&key(seed));
    let (cos, sin) = if matches!(op, Op::Rope(..)) { (bf16(31, QWEN3_4B.head_dim), bf16(32, QWEN3_4B.head_dim)) } else { (vec![], vec![]) };
    Statement {
        dims: QWEN3_4B,
        tokens,
        token,
        ctx,
        layer,
        op,
        w_root: [0; 8],
        w_key: kc(W_KEY),
        r2_root: [0; 8],
        r2_key: kc(R2_KEY),
        r1_root: [0; 8],
        r1_key: kc(R1_KEY),
        r0_root: [0; 8],
        r0_key: kc(R0_KEY),
        t_root: [0; 8],
        t_key: kc(T_KEY),
        cos,
        sin,
        layer0: false,
        splits: 1,
        column: None,
    }
}

/// `setup` for token `token` of a request of `tokens` tokens after a cached context of `ctx`.
pub fn setup_at(layer: usize, op: Op, tokens: usize, token: usize, ctx: usize) -> (Statement, Data, Opened) {
    setup_st(&blank(layer, op, tokens, token, ctx))
}

/// `setup` for a statement of zero roots (`blank`, changed).
pub fn setup_st(st: &Statement) -> (Statement, Data, Opened) {
    let st = st.clone();
    let data = data(&st);
    let c = commit(&st, &data);
    let st = with_roots(&st, &c);
    let o = job::opened(&st, &parse(&openings(&st, &c))).unwrap();
    (st, data, o)
}
