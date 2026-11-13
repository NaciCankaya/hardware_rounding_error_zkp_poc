//! Jobs of the command line (`main.rs`, written by `poc/zk.py`): one challenged token's
//! statements as JSON, the prover's witness as the PoC's own openings, one proof file per
//! statement.
//!
//! A job file:
//!
//! ```text
//! {"dims": {"layers", "hidden", "ffn", "heads", "kv_heads", "head_dim", "kv_rows"},   poc::Dims
//!  "tokens": M, "token": t, "ctx": C,                                        the request's tokens, the challenged
//!                                                                            position, the cached context's length
//!  "scale": c,                                                               the softmax's c, an FP32 pattern
//!  "batches": [{"layer": l,
//!               "op": "rms" | "gate" | "up" | "down" | "silu" | "mul" | "res" | "rms1" | "q" | "k" | "v" | "o"
//!                     | "qnorm" | "knorm" | "res1" | "score" | "qrope" | "krope" | "state" | "soft" | "norm" | "value",   `poc::Op::parse`
//!               "head": h,                                                   score, state, soft, value
//!               "rope": {"cos": [...], "sin": [...]},                        qrope, krope: the position's tables
//!               "elements": [...],                                           none for rms and rms1
//!               "roots": {"W", "Wkey", "R2", "R2key",                        hex, as the PoC publishes them
//!                         "R1", "R1key", "R0", "R0key"},                     if the batch reads them
//!               "layout": {"r2_groups", "w_groups",
//!                          "index": {"R2": {tensor: index}, "W": {tensor: index}},
//!                          "flat": {"R1" | "R0": {"bytes", "leaves": [[group, leaf, offset]]}}},
//!               "proof": path,                                               written by prove, read by verify
//!               "witness": path}]}                                           prove only
//! ```
//!
//! `layout` is the PoC's (`b3commit.Hier`, `r1.Layout`): the number of tensors of R2 and W, the
//! index of every tensor the statement opens, and for R1 and R0 the message's length and the
//! byte offset of every leaf read. A statement is rejected unless it is what `poc::Dims` gives. A witness file is `{"elements": [{"element", "openings"}]}`: the
//! batch's elements in order (`null` for rms), each with its openings as the placeholder's
//! witness holds them (`b3commit.open_hier`), bytes in hex:
//!
//! ```text
//! {"tree", "group", "start", "count", "key",
//!  "chunks": [{"index", "bytes", "path"}], "rows", "top": {"index", "bytes", "path"}}     no rows, no top for R1, R0
//! ```
//!
//! A path lists the sibling chaining values from the chunk up, `null` where the node is
//! carried up. Paths in a job file are relative to its directory.
//!
//! `prove` excludes the elements that cannot be proven each on their own
//! (`Statement::exclusions`) and proves the others; `check` does the same but stops before
//! the proof; `verify` takes the elements the proof is for. Each gives one JSON result per
//! batch.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::b3tree::{Cv, Message, cv_of};
use crate::poc::{self, Dims, Error, Flat, Op, Opened, Statement, Weights};
use crate::stark::{self, HIDDEN_FRI, HiddenProof};

#[derive(Deserialize)]
pub struct Jobs {
    pub dims: Dims,
    pub tokens: usize,
    /// The challenged token's position and the cached context's length (`poc::Statement`).
    #[serde(default)]
    pub token: usize,
    #[serde(default)]
    pub ctx: usize,
    /// FlashAttention's c as the PoC has it, an FP32 pattern (`poc::Dims::scale_log2`).
    #[serde(default)]
    pub scale: Option<u32>,
    pub batches: Vec<Batch>,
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
    #[serde(default)]
    pub elements: Vec<usize>,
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
    #[serde(rename = "R2")]
    pub r2: String,
    #[serde(rename = "R2key")]
    pub r2_key: String,
    #[serde(rename = "R1", default)]
    pub r1: Option<String>,
    #[serde(rename = "R1key", default)]
    pub r1_key: Option<String>,
    #[serde(rename = "R0", default)]
    pub r0: Option<String>,
    #[serde(rename = "R0key", default)]
    pub r0_key: Option<String>,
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
            r2_root: root(&self.roots.r2)?,
            r2_key: root(&self.roots.r2_key)?,
            r1_root: flat(&self.roots.r1)?,
            r1_key: flat(&self.roots.r1_key)?,
            r0_root: flat(&self.roots.r0)?,
            r0_key: flat(&self.roots.r0_key)?,
            cos: self.rope.as_ref().map_or(vec![], |r| r.cos.clone()),
            sin: self.rope.as_ref().map_or(vec![], |r| r.sin.clone()),
        };
        st.check()?;
        let (d, l) = (&st.dims, st.layer);
        if jobs.scale.is_some_and(|c| c != d.scale_log2()) {
            return Err(Error::Statement(format!("the softmax's c is {:#010x}, the PoC's {:#010x}", d.scale_log2(), jobs.scale.unwrap())));
        }
        if (self.layout.r2_groups, self.layout.w_groups) != (d.r2_groups(), d.w_groups()) {
            return Err(Error::Statement(format!(
                "the PoC's R2 and W have {} and {} tensors, the statement's {} and {}",
                self.layout.r2_groups,
                self.layout.w_groups,
                d.r2_groups(),
                d.w_groups()
            )));
        }
        let mut tensors: Vec<(&str, String, usize)> = st.tensors().into_iter().map(|g| ("R2", g.name(l), d.r2_index(l, g))).collect();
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
        for (tree, bytes, tokens, named) in [("R1", r1, st.tokens, &self.roots.r1), ("R0", r0, st.ctx, &self.roots.r0)] {
            let Some(bytes) = bytes else { continue };
            let theirs = self.layout.flat.get(tree).ok_or_else(|| Error::Statement(format!("the statement reads {tree}, the batch has no layout of it")))?;
            if named.is_none() || theirs.bytes != bytes {
                return Err(Error::Statement(format!("{tree} has {bytes} bytes, in the PoC's layout {}; root named: {}", theirs.bytes, named.is_some())));
            }
            for (group, leaf, offset) in &theirs.leaves {
                let parts: Vec<&str> = group.split('/').collect();
                let ours = match parts.as_slice() {
                    [kind @ ("k" | "v"), layer, g] => match (layer.parse::<usize>(), g.parse::<usize>()) {
                        (Ok(layer), Ok(g)) => Some(d.flat_kv_offset(tokens, layer, *kind == "v", *leaf, g)),
                        _ => None,
                    },
                    _ => None,
                };
                if ours != Some(*offset) {
                    return Err(Error::Statement(format!("leaf {leaf} of {tree}:{group} is at byte {ours:?}, in the PoC's layout at {offset}")));
                }
            }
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
    let mut r2_top = Message::new(32 * d.r2_groups());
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
            ("R1" | "R0", _, _) => {
                let flat = if o.tree == "R1" { r1.as_mut() } else { r0.as_mut() }.ok_or_else(|| at("the statement does not read it".into()))?;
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
    for (tree, flat) in [("R1", r1.as_mut()), ("R0", r0.as_mut())] {
        if let Some(flat) = flat {
            flat.key = key(tree)?;
        }
    }
    Ok(Opened { r2_key: key("R2")?, r2, r2_top, w, r1, r0 })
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

/// Proves batch i: its elements less those that cannot be proven each on their own.
pub fn prove_batch(jobs: &Jobs, dir: &Path, i: usize) -> Value {
    prove_or_check(jobs, dir, i, true)
}

/// Batch i as `prove_batch` takes it, with every check of the prover, but no proof.
pub fn check_batch(jobs: &Jobs, dir: &Path, i: usize) -> Value {
    prove_or_check(jobs, dir, i, false)
}

fn prove_or_check(jobs: &Jobs, dir: &Path, i: usize, prove: bool) -> Value {
    let t = Instant::now();
    let b = &jobs.batches[i];
    let mut excluded: Vec<(usize, Error)> = vec![];
    let result = (|| -> Result<(Vec<usize>, usize), Error> {
        let st = b.statement(jobs, b.elements.clone())?;
        let path = b.witness.as_ref().ok_or_else(|| Error::Opening("no witness".into()))?;
        let witness: Witness = read_json(&dir.join(path)).map_err(Error::Opening)?;
        let listed: Vec<Option<usize>> = witness.elements.iter().map(|e| e.element).collect();
        let want: Vec<Option<usize>> = if b.elements.is_empty() { vec![None] } else { b.elements.iter().copied().map(Some).collect() };
        if listed != want {
            return Err(Error::Opening(format!("the witness is for elements {listed:?}, the batch has {want:?}")));
        }
        let o = opened(&st, witness.elements.iter().flat_map(|e| &e.openings))?;
        excluded = st.exclusions(&o)?;
        let keep: Vec<usize> = b.elements.iter().copied().filter(|e| excluded.iter().all(|x| x.0 != *e)).collect();
        if keep.is_empty() && !b.elements.is_empty() {
            return Err(excluded[0].1.clone());
        }
        let st = Statement { op: st.op.with_elements(keep.clone()), ..st };
        let o = opened(&st, witness.elements.iter().filter(|e| e.element.is_none_or(|x| keep.contains(&x))).flat_map(|e| &e.openings))?;
        if !prove {
            poc::witness(&st, &o)?;
            return Ok((keep, 0));
        }
        let proof = guarded(|| poc::prove(HIDDEN_FRI, &stark::hiding_config(HIDDEN_FRI), &st, &o), Error::Opening)?;
        let bytes = postcard::to_allocvec(&proof).map_err(|e| Error::Proof(e.to_string()))?;
        let out = dir.join(&b.proof);
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent).map_err(|e| Error::Proof(e.to_string()))?;
        }
        std::fs::write(&out, &bytes).map_err(|e| Error::Proof(format!("{}: {e}", out.display())))?;
        Ok((keep, bytes.len()))
    })();
    let excluded: Vec<Value> = excluded.iter().map(|(e, err)| json!({"element": e, "kind": err.kind(), "reason": err.reason()})).collect();
    let seconds = t.elapsed().as_secs_f64();
    match result {
        Ok((elements, size)) => {
            if prove {
                eprintln!("batch {i} (L{} {}, {} elements): proved in {seconds:.2} s, {:.1} MB", b.layer, b.op, elements.len().max(1), size as f64 / 1e6);
            }
            json!({"batch": i, "ok": true, "elements": elements, "excluded": excluded, "error": null, "seconds": seconds, "proof_bytes": size})
        }
        Err(e) => {
            eprintln!("batch {i} (L{} {}): {}: {e}", b.layer, b.op, if prove { "not proved" } else { "cannot be proved" });
            json!({"batch": i, "ok": false, "elements": [], "excluded": excluded, "error": error(&e), "seconds": seconds})
        }
    }
}

/// Verifies batch i: the proof file against the statement, which the verifier builds from
/// public data only.
pub fn verify_batch(jobs: &Jobs, dir: &Path, i: usize) -> Value {
    let t = Instant::now();
    let b = &jobs.batches[i];
    let result = (|| -> Result<(), Error> {
        let st = b.statement(jobs, b.elements.clone())?;
        let path = dir.join(&b.proof);
        let bytes = std::fs::read(&path).map_err(|e| Error::Proof(format!("{}: {e}", path.display())))?;
        let proof: HiddenProof = postcard::from_bytes(&bytes).map_err(|e| Error::Proof(format!("malformed proof: {e}")))?;
        guarded(|| poc::verify(HIDDEN_FRI, &stark::hiding_config(HIDDEN_FRI), &st, &proof), Error::Proof)
    })();
    let seconds = t.elapsed().as_secs_f64();
    match result {
        Ok(()) => json!({"batch": i, "ok": true, "error": null, "seconds": seconds}),
        Err(e) => {
            eprintln!("batch {i} (L{} {}): rejected: {e}", b.layer, b.op);
            json!({"batch": i, "ok": false, "error": error(&e), "seconds": seconds})
        }
    }
}

/// Attempts at a proof that does not finish in time (`prove_isolated`).
pub const ATTEMPTS: usize = 3;

/// Proves batch i of the job file `path` in a child process (`poc-zk prove-one`), again if
/// it has not finished after `timeout`. Plonky3 0.8.0's hiding PCS holds a spin lock on its
/// RNG across parallel work (`HidingFriPcs::get_quotient_ldes`), while the prover computes
/// the AIRs' quotients in parallel: rarely, the thread holding the lock takes over another
/// AIR's work, which then waits for the lock forever, spinning.
pub fn prove_isolated(path: &Path, i: usize, timeout: Duration) -> Value {
    let t = Instant::now();
    let failed = |reason: String| {
        eprintln!("batch {i}: not proved: {reason}");
        json!({"batch": i, "ok": false, "elements": [], "excluded": [], "error": {"kind": "proof", "reason": reason}, "seconds": t.elapsed().as_secs_f64()})
    };
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => return failed(format!("cannot find poc-zk: {e}")),
    };
    for attempt in 1..=ATTEMPTS {
        let mut child = match Command::new(&exe).arg("prove-one").arg(path).arg(i.to_string()).stdout(Stdio::piped()).spawn() {
            Ok(child) => child,
            Err(e) => return failed(format!("cannot start the prover: {e}")),
        };
        let start = Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(_)) => {
                    let out = child.wait_with_output().map(|o| (o.status, o.stdout));
                    return match out {
                        Ok((status, stdout)) if status.success() => serde_json::from_slice(&stdout).unwrap_or_else(|e| failed(format!("the prover's result: {e}"))),
                        Ok((status, _)) => failed(format!("the prover exited with {status}")),
                        Err(e) => failed(e.to_string()),
                    };
                }
                Ok(None) if start.elapsed() < timeout => std::thread::sleep(Duration::from_millis(20)),
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    eprintln!("batch {i}: no proof after {} s (attempt {attempt} of {ATTEMPTS})", timeout.as_secs());
                    break;
                }
                Err(e) => return failed(e.to_string()),
            }
        }
    }
    failed(format!("no proof after {ATTEMPTS} attempts of {} s", timeout.as_secs()))
}

/// `f` on every batch, `workers` at a time, in threads with room for the prover's stack.
pub fn run(jobs: &Jobs, dir: &Path, workers: usize, f: &(dyn Fn(&Jobs, &Path, usize) -> Value + Sync)) -> Vec<Value> {
    let n = jobs.batches.len();
    let next = AtomicUsize::new(0);
    let results = Mutex::new(vec![Value::Null; n]);
    std::thread::scope(|s| {
        for _ in 0..workers.clamp(1, n.max(1)) {
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(s, || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let r = f(jobs, dir, i);
                        results.lock().unwrap()[i] = r;
                    }
                })
                .expect("cannot start a worker");
        }
    });
    results.into_inner().unwrap()
}
