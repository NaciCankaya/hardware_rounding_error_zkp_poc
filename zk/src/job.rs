//! Jobs of the command line (`main.rs`, written by `poc/zk.py`): one challenged token's
//! statements as JSON, the prover's witness as the PoC's own openings, one proof file per
//! bundle of statements.
//!
//! A job file:
//!
//! ```text
//! {"dims": {"layers", "hidden", "ffn", "heads", "kv_heads", "head_dim", "vocab", "kv_rows"},   poc::Dims
//!  "tokens": M, "token": t, "ctx": C,                                        the request's tokens, the challenged
//!                                                                            position, the cached context's length
//!  "layer0": bool,                                                           the token's layer-0 spot check: R2 is
//!                                                                            the check's commitment (`poc::L0_GROUPS`)
//!  "scale": c,                                                               the softmax's c, an FP32 pattern
//!  "column": {"rows", "n_tokens", "lm_head",                                 a column of a generated batch
//!             "fa2": {"splits", "t_max", "tile"}},                           (`poc::Column`): the forward's rows,
//!                                                                            R1's token ids, the LM head's run,
//!                                                                            FlashAttention's split-KV schedule
//!                                                                            (null: the standard kernel); absent
//!                                                                            for a prefill token
//!  "bundle": {"rows": R, "parts": P},                                        the caps of `plan`; default `BUNDLE`
//!  "batches": [{"layer": l,
//!               "op": "rms" | "gate" | "up" | "down" | "silu" | "mul" | "res" | "rms1" | "q" | "k" | "v" | "o"
//!                     | "qnorm" | "knorm" | "res1" | "score" | "qrope" | "krope" | "state" | "soft" | "norm" | "value"
//!                     | "embed" | "final_norm" | "lm_head"                  `poc::Op::parse`; the layer of embed
//!                     | "end" | "weights" | "combine" | "argmax",           is 0, of final_norm, lm_head and argmax
//!                                                                            the last
//!               "head": h,                                                   score, state, soft, value, end
//!               "rope": {"cos": [...], "sin": [...]},                        qrope, krope: the position's tables
//!               "splits": s,                                                 a GEMM's split-K (`splitk.rs`): K in
//!                                                                            s chunks; 1 if absent
//!               "elements": [...],                                           none for rms, rms1, embed, final_norm,
//!                                                                            argmax, tokens
//!               "challenge": [...],                                          verify: the challenged elements, if more
//!               "absent": bool,                                              verify: the prover gave no proof of it
//!               "roots": {"W", "Wkey", "R2", "R2key",                        hex, as the PoC publishes them (no R2
//!                         "R1", "R1key", "R0", "R0key", "T", "Tkey"},        for tokens); R1, R0, T if the batch
//!                                                                            reads them
//!               "layout": {"r2_groups", "w_groups",
//!                          "index": {"R2": {tensor: index}, "W": {tensor: index}},
//!                          "flat": {"R1" | "R0" | "T": {"bytes", "leaves": [[group, leaf, offset]]}}},
//!               "proof": path,                                               of a bundle's first batch: written by
//!                                                                            prove, read by verify
//!               "witness": path}]}                                           prove only
//! ```
//!
//! `layout` is the PoC's (`b3commit.Hier`, `r1.Layout`): the number of tensors of R2 and W, the
//! index of every tensor the statement opens, and for R1, R0 and T the message's length and the
//! byte offset of every leaf read. A statement is rejected unless it is what `poc::Dims` gives. A witness file is `{"elements": [{"element", "openings"}]}`: the
//! batch's elements in order (`null` for rms, rms1, embed and final_norm), each with its
//! openings as the placeholder's witness holds them (`b3commit.open_hier`), bytes in hex (the
//! embedding lookup's: the row of `embed.w` at the token id, which only the prover knows):
//!
//! ```text
//! {"tree", "group", "start", "count", "key",
//!  "chunks": [{"index", "bytes", "path"}], "rows", "top": {"index", "bytes", "path"}}     no rows, no top for R1, R0, T
//! ```
//!
//! A path lists the sibling chaining values from the chunk up, `null` where the node is
//! carried up. Paths in a job file are relative to its directory.
//!
//! A batch is one statement. Batches share proofs (`bundle.rs`): `plan` puts them into
//! bundles, from the challenge alone, so that the verifier forms the bundles the prover
//! formed. `prove` excludes the elements that cannot be proven each on their own
//! (`Statement::exclusions`), and proves what is left of a bundle's batches in one proof;
//! `check` does the same but stops before the proof; `verify` takes, for every batch, the
//! elements the proof is for, or that the prover gave none (`absent`). Each gives one JSON
//! result per batch.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::b3tree::{Cv, Message, cv_of};
use crate::bundle::{self, Bundle};
use crate::poc::{self, Dims, Error, Flat, Op, Opened, Statement, Weights};
use crate::stark::{self, HIDDEN_FRI, HiddenProof};

/// The most a bundle holds (`plan`): compressions of its openings, and statements.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub struct Caps {
    pub rows: usize,
    pub parts: usize,
}

/// The caps of a job file that names none: the openings of the largest batches of
/// `poc/zk.py` (4,096 rows), and as many operation AIRs as add about as many columns as the
/// openings have.
pub const BUNDLE: Caps = Caps { rows: 4096, parts: 32 };

#[derive(Deserialize)]
pub struct Jobs {
    pub dims: Dims,
    pub tokens: usize,
    /// The challenged token's position and the cached context's length (`poc::Statement`).
    #[serde(default)]
    pub token: usize,
    #[serde(default)]
    pub ctx: usize,
    /// The token's layer-0 spot check (`poc::Statement::layer0`).
    #[serde(default)]
    pub layer0: bool,
    /// FlashAttention's c as the PoC has it, an FP32 pattern (`poc::Dims::scale_log2`).
    #[serde(default)]
    pub scale: Option<u32>,
    /// The caps of a bundle; `BUNDLE` if none.
    #[serde(default)]
    pub bundle: Option<Caps>,
    /// A column of a generated batch (`poc::Statement::column`); none: a prefill token.
    #[serde(default)]
    pub column: Option<ColumnJob>,
    pub batches: Vec<Batch>,
}

/// A column of a generated batch as `poc/decode_column.py` describes it, from the batch's shape.
#[derive(Deserialize)]
pub struct ColumnJob {
    /// The rows of the forward that computes the column.
    pub rows: usize,
    /// The token ids in R1.
    pub n_tokens: usize,
    /// The LM head runs on the column.
    pub lm_head: bool,
    /// FlashAttention's split-KV schedule; none: the standard kernel.
    #[serde(default)]
    pub fa2: Option<Fa2Job>,
}

/// A decode step's split-KV schedule: its splits, the batch's longest row in keys
/// (params.seqlen_k), and the keys per tile.
#[derive(Deserialize)]
pub struct Fa2Job {
    pub splits: usize,
    pub t_max: usize,
    pub tile: usize,
}

impl ColumnJob {
    pub fn column(&self) -> poc::Column {
        let kv_split = self.fa2.as_ref().map(|f| poc::KvSplit { ns: f.splits, max_keys: f.t_max, tile: f.tile });
        poc::Column { rows: self.rows, ids: self.n_tokens, head: self.lm_head, kv_split }
    }
}

#[derive(Deserialize)]
pub struct Batch {
    pub layer: usize,
    pub op: String,
    /// The head of an operation on one head's tensors.
    #[serde(default)]
    pub head: Option<usize>,
    /// The RoPE tables of the token's position, for the RoPE operations.
    #[serde(default)]
    pub rope: Option<RopeTables>,
    /// A GEMM's split-K: K in this many chunks (`poc::Statement::splits`); none: 1.
    #[serde(default)]
    pub splits: Option<usize>,
    #[serde(default)]
    pub elements: Vec<usize>,
    /// The challenged elements, where `elements` are only those the prover could prove.
    #[serde(default)]
    pub challenge: Option<Vec<usize>>,
    /// The prover gave no proof of the batch: it only has its place in the bundles.
    #[serde(default)]
    pub absent: bool,
    pub roots: Roots,
    pub layout: Layout,
    pub proof: PathBuf,
    #[serde(default)]
    pub witness: Option<PathBuf>,
}

#[derive(Deserialize)]
pub struct RopeTables {
    pub cos: Vec<u16>,
    pub sin: Vec<u16>,
}

#[derive(Deserialize)]
pub struct Roots {
    #[serde(rename = "W")]
    pub w: String,
    #[serde(rename = "Wkey")]
    pub w_key: String,
    /// R2's; none for Tokens, which reads no tensor of R2.
    #[serde(rename = "R2", default)]
    pub r2: Option<String>,
    #[serde(rename = "R2key", default)]
    pub r2_key: Option<String>,
    #[serde(rename = "R1", default)]
    pub r1: Option<String>,
    #[serde(rename = "R1key", default)]
    pub r1_key: Option<String>,
    #[serde(rename = "R0", default)]
    pub r0: Option<String>,
    #[serde(rename = "R0key", default)]
    pub r0_key: Option<String>,
    /// T, the client's commitment of the token ids (`bind.rs`), if the batch reads it.
    #[serde(rename = "T", default)]
    pub t: Option<String>,
    #[serde(rename = "Tkey", default)]
    pub t_key: Option<String>,
}

#[derive(Deserialize)]
pub struct Layout {
    pub r2_groups: usize,
    pub w_groups: usize,
    pub index: BTreeMap<String, BTreeMap<String, usize>>,
    /// Per flat commitment the statement reads ("R1", "R0"): the PoC's message length and the
    /// offsets of the leaves read (`r1.Layout`).
    #[serde(default)]
    pub flat: BTreeMap<String, FlatLayout>,
}

#[derive(Deserialize)]
pub struct FlatLayout {
    pub bytes: usize,
    /// (group, leaf, byte offset)
    pub leaves: Vec<(String, usize, usize)>,
}

#[derive(Deserialize)]
pub struct Witness {
    pub elements: Vec<ElementWitness>,
}

#[derive(Deserialize)]
pub struct ElementWitness {
    pub element: Option<usize>,
    pub openings: Vec<PocOpening>,
}

/// One opening of the PoC (`b3commit.open_hier`).
#[derive(Deserialize)]
pub struct PocOpening {
    pub tree: String,
    pub group: String,
    pub start: usize,
    pub count: usize,
    pub key: String,
    pub chunks: Vec<PocChunk>,
    #[serde(default)]
    pub rows: Option<Vec<String>>,
    #[serde(default)]
    pub top: Option<PocChunk>,
}

#[derive(Deserialize)]
pub struct PocChunk {
    pub index: usize,
    pub bytes: String,
    pub path: Vec<Option<String>>,
}

pub fn hex(s: &str) -> Result<Vec<u8>, String> {
    if !s.is_ascii() || !s.len().is_multiple_of(2) {
        return Err(format!("not hex: {s:.16}"));
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| format!("not hex: {e}"))).collect()
}

/// 32 bytes in hex (a key, a digest, a chaining value) as BLAKE3 reads them.
pub fn hex_cv(s: &str) -> Result<Cv, String> {
    let b: [u8; 32] = hex(s)?.try_into().map_err(|b: Vec<u8>| format!("{} bytes, not 32", b.len()))?;
    Ok(cv_of(&b))
}

impl PocChunk {
    fn add_to(&self, m: &mut Message) -> Result<(), String> {
        let path = self.path.iter().map(|p| p.as_deref().map(hex_cv).transpose()).collect::<Result<Vec<_>, _>>()?;
        m.add(self.index, &hex(&self.bytes)?, &path)
    }
}

impl Batch {
    /// The batch's statement on `elements`, checked against the PoC's layout.
    pub fn statement(&self, jobs: &Jobs, elements: Vec<usize>) -> Result<Statement, Error> {
        let root = |s: &str| hex_cv(s).map_err(|e| Error::Statement(format!("a root or key commitment: {e}")));
        // a flat commitment's root, if the batch names it (zeros otherwise: the statement must not read it)
        let flat = |s: &Option<String>| s.as_deref().map_or(Ok([0; 8]), root);
        let st = Statement {
            dims: jobs.dims,
            tokens: jobs.tokens,
            token: jobs.token,
            ctx: jobs.ctx,
            layer: self.layer,
            op: Op::parse(&self.op, self.head, elements)?,
            w_root: root(&self.roots.w)?,
            w_key: root(&self.roots.w_key)?,
            r2_root: flat(&self.roots.r2)?,
            r2_key: flat(&self.roots.r2_key)?,
            r1_root: flat(&self.roots.r1)?,
            r1_key: flat(&self.roots.r1_key)?,
            r0_root: flat(&self.roots.r0)?,
            r0_key: flat(&self.roots.r0_key)?,
            t_root: flat(&self.roots.t)?,
            t_key: flat(&self.roots.t_key)?,
            cos: self.rope.as_ref().map_or(vec![], |r| r.cos.clone()),
            sin: self.rope.as_ref().map_or(vec![], |r| r.sin.clone()),
            layer0: jobs.layer0,
            splits: self.splits.unwrap_or(1),
            column: jobs.column.as_ref().map(ColumnJob::column),
        };
        st.check()?;
        let (d, l) = (&st.dims, st.layer);
        if jobs.scale.is_some_and(|c| c != d.scale_log2()) {
            return Err(Error::Statement(format!("the softmax's c is {:#010x}, the PoC's {:#010x}", d.scale_log2(), jobs.scale.unwrap())));
        }
        if (self.layout.r2_groups, self.layout.w_groups) != (st.r2_groups(), d.w_groups()) {
            return Err(Error::Statement(format!(
                "the PoC's R2 and W have {} and {} tensors, the statement's {} and {}",
                self.layout.r2_groups,
                self.layout.w_groups,
                st.r2_groups(),
                d.w_groups()
            )));
        }
        let mut tensors: Vec<(&str, String, usize)> = st.tensors().into_iter().map(|g| ("R2", g.name(l), st.r2_index(g))).collect();
        tensors.extend(st.weights().map(|(w, _)| ("W", w.name(l), d.w_index(l, w))));
        for (tree, name, i) in tensors {
            let theirs = self.layout.index.get(tree).and_then(|m| m.get(&name));
            if theirs != Some(&i) {
                return Err(Error::Statement(format!("{tree} tensor {name} is tensor {i}, in the PoC's layout {theirs:?}")));
            }
        }
        // R1 and R0: the roots are named, and the message length and the offsets of the leaves the
        // PoC reads are this crate's
        let (r1, r0) = st.flats();
        for (tree, bytes, ids, tokens, named) in [("R1", r1, st.ids(), st.tokens, &self.roots.r1), ("R0", r0, st.ctx, st.ctx, &self.roots.r0)] {
            let Some(bytes) = bytes else { continue };
            let theirs = self.layout.flat.get(tree).ok_or_else(|| Error::Statement(format!("the statement reads {tree}, the batch has no layout of it")))?;
            if named.is_none() || theirs.bytes != bytes {
                return Err(Error::Statement(format!("{tree} has {bytes} bytes, in the PoC's layout {}; root named: {}", theirs.bytes, named.is_some())));
            }
            for (group, leaf, offset) in &theirs.leaves {
                let parts: Vec<&str> = group.split('/').collect();
                let ours = match parts.as_slice() {
                    ["tokens"] => Some(4 * leaf),
                    ["hidden"] => Some(d.flat_hidden(ids) + 2 * d.hidden * leaf),
                    [kind @ ("k" | "v"), layer, g] => match (layer.parse::<usize>(), g.parse::<usize>()) {
                        (Ok(layer), Ok(g)) => Some(d.flat_kv_offset_of(ids, tokens, layer, *kind == "v", *leaf, g)),
                        _ => None,
                    },
                    _ => None,
                };
                if ours != Some(*offset) {
                    return Err(Error::Statement(format!("leaf {leaf} of {tree}:{group} is at byte {ours:?}, in the PoC's layout at {offset}")));
                }
            }
        }
        // T: R1's token section, its leaves the token ids
        if let Some(bytes) = st.token_flat() {
            let theirs = self.layout.flat.get("T").ok_or_else(|| Error::Statement("the statement reads T, the batch has no layout of it".into()))?;
            if self.roots.t.is_none() || theirs.bytes != bytes {
                return Err(Error::Statement(format!("T has {bytes} bytes, in the PoC's layout {}; root named: {}", theirs.bytes, self.roots.t.is_some())));
            }
            if let Some((group, leaf, offset)) = theirs.leaves.iter().find(|(g, leaf, offset)| g != "tokens" || 4 * leaf != *offset) {
                return Err(Error::Statement(format!("leaf {leaf} of T:{group} is at byte {offset} in the PoC's layout, not a token id's")));
            }
        }
        if st.op != Op::Tokens && (self.roots.r2.is_none() || self.roots.r2_key.is_none()) {
            return Err(Error::Statement("the batch names no R2 root".into()));
        }
        Ok(st)
    }
}

/// The messages of the statement as the openings give them: the union of their chunks,
/// with consistent paths, under one key per commitment.
pub fn opened<'a>(st: &Statement, openings: impl IntoIterator<Item = &'a PocOpening>) -> Result<Opened, Error> {
    let (d, l) = (&st.dims, st.layer);
    let tensors = st.tensors();
    let weights = st.weights().map(|(w, _)| (w, d.w_shape(w)));
    let mut r2: Vec<Message> = tensors.iter().map(|&g| Message::new(st.bytes(g))).collect();
    let (r1, r0) = st.flats();
    let mut r1 = r1.map(|n| Flat { key: [0; 8], msg: Message::new(n) });
    let mut r0 = r0.map(|n| Flat { key: [0; 8], msg: Message::new(n) });
    let mut t = st.token_flat().map(|n| Flat { key: [0; 8], msg: Message::new(n) });
    let mut r2_top = Message::new(32 * st.r2_groups().max(1));        // Tokens: no R2, none read
    let mut w: Option<Weights> = weights.map(|(_, (n, _))| Weights {
        key: [0; 8],
        rows: BTreeMap::new(),
        list: (n > 1).then(|| Message::new(32 * n)),
        top: Message::new(32 * d.w_groups()),
    });
    let mut keys: BTreeMap<&str, Cv> = BTreeMap::new();
    let mut rows: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    for o in openings {
        let at = |e: String| Error::Opening(format!("{}:{}: {e}", o.tree, o.group));
        let key = hex_cv(&o.key).map_err(at)?;
        if *keys.entry(o.tree.as_str()).or_insert(key) != key {
            return Err(at("opened under two keys".into()));
        }
        let top = || o.top.as_ref().ok_or_else(|| at("no chunk of the tensor digests".into()));
        match (o.tree.as_str(), weights, w.as_mut()) {
            ("R1" | "R0" | "T", _, _) => {
                let flat = match o.tree.as_str() {
                    "R1" => r1.as_mut(),
                    "R0" => r0.as_mut(),
                    _ => t.as_mut(),
                }
                .ok_or_else(|| at("the statement does not read it".into()))?;
                for c in &o.chunks {
                    c.add_to(&mut flat.msg).map_err(at)?;
                }
            }
            ("R2", _, _) => {
                let t = tensors.iter().position(|g| g.name(l) == o.group).ok_or_else(|| at("the statement does not read it".into()))?;
                for c in &o.chunks {
                    c.add_to(&mut r2[t]).map_err(at)?;
                }
                top()?.add_to(&mut r2_top).map_err(at)?;
            }
            ("W", Some((t, (n, k))), Some(w)) if t.name(l) == o.group => {
                match &mut w.list {
                    // a matrix: the rows, and the chunks of its row digests
                    Some(list) => {
                        let opened = o.rows.as_ref().ok_or_else(|| at("no rows".into()))?;
                        if o.start + opened.len() != n.min(o.start + o.count) {
                            return Err(at(format!("{} rows from row {}", opened.len(), o.start)));
                        }
                        for (i, row) in opened.iter().enumerate() {
                            let bytes = hex(row).map_err(at)?;
                            if bytes.len() != 2 * k {
                                return Err(at(format!("row {} of {} bytes", o.start + i, bytes.len())));
                            }
                            if *rows.entry(o.start + i).or_insert_with(|| bytes.clone()) != bytes {
                                return Err(at(format!("row {} opened with different bytes", o.start + i)));
                            }
                        }
                        for c in &o.chunks {
                            c.add_to(list).map_err(at)?;
                        }
                    }
                    // a vector: the chunks of its message
                    None => {
                        let m = w.rows.entry(0).or_insert_with(|| Message::new(2 * k));
                        for c in &o.chunks {
                            c.add_to(m).map_err(at)?;
                        }
                    }
                }
                top()?.add_to(&mut w.top).map_err(at)?;
            }
            _ => return Err(at("the statement does not read it".into())),
        }
    }
    let key = |tree: &str| keys.get(tree).copied().ok_or_else(|| Error::Opening(format!("no opening of {tree}")));
    if let Some(w) = w.as_mut() {
        w.key = key("W")?;
        w.rows.extend(rows.iter().map(|(&n, bytes)| (n, Message::whole(bytes))));
    }
    for (tree, flat) in [("R1", r1.as_mut()), ("R0", r0.as_mut()), ("T", t.as_mut())] {
        if let Some(flat) = flat {
            flat.key = key(tree)?;
        }
    }
    let r2_key = if st.op == Op::Tokens { [0; 8] } else { key("R2")? };
    Ok(Opened { r2_key, r2, r2_top, w, r1, r0, t })
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn read_jobs(path: &Path) -> Result<Jobs, String> {
    read_json(path)
}

fn error(e: &Error) -> Value {
    json!({"kind": e.kind(), "reason": e.reason()})
}

/// Runs `f` on a panic-free path: a panic becomes an error of `kind`.
fn guarded<T>(f: impl FnOnce() -> Result<T, Error>, kind: fn(String) -> Error) -> Result<T, Error> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
        Err(kind(format!("panicked: {}", msg.unwrap_or_default())))
    })
}

/// The bundles of the batches: lists of batch indices, each proven by one proof
/// (`bundle.rs`), which is the `proof` of the first batch of the list.
///
/// The verifier must form the prover's bundles without knowing what the prover could
/// prove, so they follow from the challenge alone: the batches in the order of their layers,
/// each with the compressions of its openings on all its challenged elements. A batch joins
/// the bundle before it unless that would exceed the caps; a batch whose statement cannot
/// be built is a bundle of its own. What the prover cannot prove later only leaves its
/// bundle.
pub fn plan(jobs: &Jobs) -> Vec<Vec<usize>> {
    plan_sized(jobs).into_iter().map(|(list, _)| list).collect()
}

/// The bundles of `plan`, each with the compressions of its batches' openings (0 for a batch
/// whose statement cannot be built).
pub fn plan_sized(jobs: &Jobs) -> Vec<(Vec<usize>, usize)> {
    let caps = jobs.bundle.unwrap_or(BUNDLE);
    let mut order: Vec<usize> = (0..jobs.batches.len()).collect();
    order.sort_by_key(|&i| (jobs.batches[i].layer, i));
    let mut bundles: Vec<(Vec<usize>, usize)> = vec![];
    // the compressions of the last bundle; none: it takes no more
    let mut rows = None;
    for i in order {
        let b = &jobs.batches[i];
        let challenge = b.challenge.clone().unwrap_or_else(|| b.elements.clone());
        let size = b.statement(jobs, challenge).and_then(|st| Bundle { parts: vec![st] }.compressions()).ok();
        match (rows, size) {
            (Some(r), Some(n)) if r + n <= caps.rows && bundles.last().is_some_and(|l| l.0.len() < caps.parts) => {
                let last = bundles.last_mut().unwrap();
                last.0.push(i);
                last.1 = r + n;
                rows = Some(r + n);
            }
            _ => {
                bundles.push((vec![i], size.unwrap_or(0)));
                rows = size;
            }
        }
    }
    bundles
}

/// The compressions the bundle `list` would need if its batches shared their openings
/// (`poc::shared_compressions`), on all challenged elements; none if a statement cannot be built.
pub fn shared(jobs: &Jobs, list: &[usize]) -> Option<usize> {
    let statement = |&i: &usize| {
        let b = &jobs.batches[i];
        b.statement(jobs, b.challenge.clone().unwrap_or_else(|| b.elements.clone()))
    };
    let parts: Vec<Statement> = list.iter().map(statement).collect::<Result<_, _>>().ok()?;
    poc::shared_compressions(&parts).ok()
}

/// What batch i can prove: its statement on the elements that can be proven each on their
/// own, and their openings.
struct Prepared {
    st: Statement,
    o: Opened,
    keep: Vec<usize>,
}

fn prepare(jobs: &Jobs, dir: &Path, i: usize, excluded: &mut Vec<(usize, Error)>) -> Result<Prepared, Error> {
    let b = &jobs.batches[i];
    let st = b.statement(jobs, b.elements.clone())?;
    let path = b.witness.as_ref().ok_or_else(|| Error::Opening("no witness".into()))?;
    let witness: Witness = read_json(&dir.join(path)).map_err(Error::Opening)?;
    let listed: Vec<Option<usize>> = witness.elements.iter().map(|e| e.element).collect();
    let want: Vec<Option<usize>> = if b.elements.is_empty() { vec![None] } else { b.elements.iter().copied().map(Some).collect() };
    if listed != want {
        return Err(Error::Opening(format!("the witness is for elements {listed:?}, the batch has {want:?}")));
    }
    let o = opened(&st, witness.elements.iter().flat_map(|e| &e.openings))?;
    *excluded = st.exclusions(&o)?;
    let keep: Vec<usize> = b.elements.iter().copied().filter(|e| excluded.iter().all(|x| x.0 != *e)).collect();
    if keep.is_empty() && !b.elements.is_empty() {
        return Err(excluded[0].1.clone());
    }
    let st = Statement { op: st.op.with_elements(keep.clone()), ..st };
    let o = opened(&st, witness.elements.iter().filter(|e| e.element.is_none_or(|x| keep.contains(&x))).flat_map(|e| &e.openings))?;
    poc::precheck(&st, &o)?;
    Ok(Prepared { st, o, keep })
}

/// "L3" or "L3-5": the layers of the batches `list`.
fn layers(jobs: &Jobs, list: &[usize]) -> String {
    let l = list.iter().map(|&i| jobs.batches[i].layer);
    match (l.clone().min(), l.max()) {
        (Some(a), Some(b)) if a != b => format!("L{a}-{b}"),
        (Some(a), _) => format!("L{a}"),
        _ => String::new(),
    }
}

/// Proves the batches `list`, a bundle of `plan`, in one proof: each batch's elements less
/// those that cannot be proven each on their own. One result per batch, in the order of `list`.
pub fn prove_bundle(jobs: &Jobs, dir: &Path, list: &[usize]) -> Vec<Value> {
    prove_or_check(jobs, dir, list, true)
}

/// The bundle as `prove_bundle` takes it, with every check of the prover, but no proof.
pub fn check_bundle(jobs: &Jobs, dir: &Path, list: &[usize]) -> Vec<Value> {
    prove_or_check(jobs, dir, list, false)
}

fn prove_or_check(jobs: &Jobs, dir: &Path, list: &[usize], prove: bool) -> Vec<Value> {
    let t = Instant::now();
    let mut excluded: Vec<Vec<(usize, Error)>> = vec![vec![]; list.len()];
    // per batch: the elements it proves, or why none
    let mut outcome: Vec<Result<Vec<usize>, Error>> = Vec::with_capacity(list.len());
    let (mut parts, mut openings) = (vec![], vec![]);
    for (&i, excluded) in list.iter().zip(&mut excluded) {
        outcome.push(prepare(jobs, dir, i, excluded).map(|p| {
            parts.push(p.st);
            openings.push(p.o);
            p.keep
        }));
    }
    let (mut size, mut compressions) = (0, 0);
    let proven = parts.len();
    if proven > 0 {
        let bundle = Bundle { parts };
        let proof = (|| -> Result<usize, Error> {
            compressions = bundle.precheck(&openings)?;
            if !prove {
                return Ok(0);
            }
            let proof = guarded(|| bundle::prove(HIDDEN_FRI, &stark::hiding_config(HIDDEN_FRI), &bundle, &openings), Error::Opening)?;
            let bytes = postcard::to_allocvec(&proof).map_err(|e| Error::Proof(e.to_string()))?;
            let out = dir.join(&jobs.batches[list[0]].proof);
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent).map_err(|e| Error::Proof(e.to_string()))?;
            }
            std::fs::write(&out, &bytes).map_err(|e| Error::Proof(format!("{}: {e}", out.display())))?;
            Ok(bytes.len())
        })();
        match proof {
            Ok(n) => size = n,
            // no proof: none of the bundle's batches is proven
            Err(e) => outcome.iter_mut().filter(|o| o.is_ok()).for_each(|o| *o = Err(e.clone())),
        }
    }
    let seconds = t.elapsed().as_secs_f64();
    let what = format!("bundle {} ({}, {} of {} batches, {compressions} compressions)", list[0], layers(jobs, list), proven, list.len());
    if prove && outcome.iter().any(Result::is_ok) {
        eprintln!("{what}: proved in {seconds:.2} s, {:.1} MB", size as f64 / 1e6);
    }
    // the bundle's time and proof size are in the result of its first proven batch
    let mut first = true;
    let mut results = Vec::with_capacity(list.len());
    for ((&i, outcome), excluded) in list.iter().zip(outcome).zip(excluded) {
        let b = &jobs.batches[i];
        let excluded: Vec<Value> = excluded.iter().map(|(e, err)| json!({"element": e, "kind": err.kind(), "reason": err.reason()})).collect();
        results.push(match outcome {
            Ok(elements) => {
                let (seconds, size) = if std::mem::take(&mut first) { (seconds, size) } else { (0.0, 0) };
                json!({"batch": i, "bundle": list[0], "ok": true, "elements": elements, "excluded": excluded, "error": null, "seconds": seconds, "proof_bytes": size})
            }
            Err(e) => {
                eprintln!("batch {i} (L{} {}): {}: {e}", b.layer, b.op, if prove { "not proved" } else { "cannot be proved" });
                json!({"batch": i, "bundle": list[0], "ok": false, "elements": [], "excluded": excluded, "error": error(&e), "seconds": 0.0})
            }
        });
    }
    results
}

/// Verifies the batches `list`, a bundle of `plan`: the proof file against the statements
/// of the batches the prover gave a proof of, which the verifier builds from public data
/// only. One result per batch, in the order of `list`.
pub fn verify_bundle(jobs: &Jobs, dir: &Path, list: &[usize]) -> Vec<Value> {
    let t = Instant::now();
    let mut parts = vec![];
    let mut outcome: Vec<Result<(), Error>> = Vec::with_capacity(list.len());
    for &i in list {
        let b = &jobs.batches[i];
        outcome.push(if b.absent {
            Err(Error::Proof("the prover gave no proof of the batch".into()))
        } else {
            b.statement(jobs, b.elements.clone()).map(|st| parts.push(st))
        });
    }
    if !parts.is_empty() {
        let verified = (|| -> Result<(), Error> {
            let path = dir.join(&jobs.batches[list[0]].proof);
            let bytes = std::fs::read(&path).map_err(|e| Error::Proof(format!("{}: {e}", path.display())))?;
            let proof: HiddenProof = postcard::from_bytes(&bytes).map_err(|e| Error::Proof(format!("malformed proof: {e}")))?;
            let bundle = Bundle { parts };
            guarded(|| bundle::verify(HIDDEN_FRI, &stark::hiding_config(HIDDEN_FRI), &bundle, &proof), Error::Proof)
        })();
        if let Err(e) = verified {
            outcome.iter_mut().filter(|o| o.is_ok()).for_each(|o| *o = Err(e.clone()));
        }
    }
    let seconds = t.elapsed().as_secs_f64();
    let mut first = true;
    let mut results = Vec::with_capacity(list.len());
    for (&i, outcome) in list.iter().zip(outcome) {
        let b = &jobs.batches[i];
        let seconds = if std::mem::take(&mut first) { seconds } else { 0.0 };
        results.push(match outcome {
            Ok(()) => json!({"batch": i, "bundle": list[0], "ok": true, "error": null, "seconds": seconds}),
            Err(e) => {
                if !b.absent {
                    eprintln!("batch {i} (L{} {}): rejected: {e}", b.layer, b.op);
                }
                json!({"batch": i, "bundle": list[0], "ok": false, "error": error(&e), "seconds": seconds})
            }
        });
    }
    results
}

/// Attempts at a proof that does not finish in time (`prove_isolated`).
pub const ATTEMPTS: usize = 3;

/// The time a bundle of `rows` compressions gets, at `per_cap` for one of up to `BUNDLE.rows`:
/// the prover's work grows with the rows of the openings.
pub fn timeout(per_cap: Duration, rows: usize) -> Duration {
    per_cap * rows.div_ceil(BUNDLE.rows).max(1) as u32
}

/// Proves the bundle `list` of the job file `path` in a child process (`poc-zk prove-one`),
/// again if it has not finished after `timeout`. Plonky3 0.8.0's hiding PCS holds a spin
/// lock on its RNG across parallel work (`HidingFriPcs::get_quotient_ldes`), while the
/// prover computes the AIRs' quotients in parallel: rarely, the thread holding the lock
/// took over another AIR's work, which then waited for the lock forever, spinning. The
/// vendored p3-fri (`vendor/p3-fri`) has Plonky3 0.9.0-rc.2's fix; the child process and the
/// timeout stay, against a proof that does not finish for any other reason.
pub fn prove_isolated(path: &Path, list: &[usize], timeout: Duration) -> Vec<Value> {
    let t = Instant::now();
    let failed = |reason: String| -> Vec<Value> {
        eprintln!("bundle {}: not proved: {reason}", list[0]);
        let seconds = t.elapsed().as_secs_f64();
        list.iter().map(|i| json!({"batch": i, "bundle": list[0], "ok": false, "elements": [], "excluded": [], "error": {"kind": "proof", "reason": reason}, "seconds": seconds})).collect()
    };
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => return failed(format!("cannot find poc-zk: {e}")),
    };
    let batches = list.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
    for attempt in 1..=ATTEMPTS {
        let mut child = match Command::new(&exe).arg("prove-one").arg(path).arg(&batches).stdout(Stdio::piped()).spawn() {
            Ok(child) => child,
            Err(e) => return failed(format!("cannot start the prover: {e}")),
        };
        // the child's results, read while it runs (a pipe holds only so much)
        let mut stdout = child.stdout.take().expect("the child's output is piped");
        let reader = std::thread::spawn(move || {
            let mut out = Vec::new();
            std::io::Read::read_to_end(&mut stdout, &mut out).map(|_| out)
        });
        let start = Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let out = reader.join().ok().and_then(Result::ok).unwrap_or_default();
                    if !status.success() {
                        return failed(format!("the prover exited with {status}"));
                    }
                    return match serde_json::from_slice::<Vec<Value>>(&out) {
                        Ok(results) if results.len() == list.len() => results,
                        Ok(results) => failed(format!("the prover gave {} results for {} batches", results.len(), list.len())),
                        Err(e) => failed(format!("the prover's result: {e}")),
                    };
                }
                Ok(None) if start.elapsed() < timeout => std::thread::sleep(Duration::from_millis(20)),
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    eprintln!("bundle {}: no proof after {} s (attempt {attempt} of {ATTEMPTS})", list[0], timeout.as_secs());
                    break;
                }
                Err(e) => return failed(e.to_string()),
            }
        }
    }
    failed(format!("no proof after {ATTEMPTS} attempts of {} s", timeout.as_secs()))
}

/// `f` on every bundle, `workers` at a time, in threads with room for the prover's stack:
/// one result per batch, by batch.
pub fn run(jobs: &Jobs, bundles: &[Vec<usize>], workers: usize, f: &(dyn Fn(&[usize]) -> Vec<Value> + Sync)) -> Vec<Value> {
    let n = bundles.len();
    let next = AtomicUsize::new(0);
    let results = Mutex::new(vec![Value::Null; jobs.batches.len()]);
    std::thread::scope(|s| {
        for _ in 0..workers.clamp(1, n.max(1)) {
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(s, || {
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= n {
                            break;
                        }
                        let r = f(&bundles[k]);
                        let mut results = results.lock().unwrap();
                        for (&i, r) in bundles[k].iter().zip(r) {
                            results[i] = r;
                        }
                    }
                })
                .expect("cannot start a worker");
        }
    });
    results.into_inner().unwrap()
}
