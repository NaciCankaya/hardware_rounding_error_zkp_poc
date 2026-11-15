//! Jobs of the command line (`main.rs`, written by `poc/zk.py`): one challenged token's
//! statements as JSON, the prover's witness as the PoC's own openings, one proof file per
//! statement.
//!
//! A job file:
//!
//! ```text
//! {"dims": {"layers", "hidden", "ffn", "heads", "kv_heads", "head_dim", "vocab", "kv_rows"},
//!                                                                            poc::Dims
//!  "token": {"tokens", "t", "ctx", "cos", "sin", "layer0"},                  poc::Token
//!  "batches": [{"layer": l,                                                  null for embed, final_norm,
//!                                                                            lm_head
//!               "op": "embed" | "rms1" | "rms2" | "final_norm" | "q" | "k" | "v" | "o" | "gate"
//!                     | "up" | "down" | "lm_head" | "qk_norm" | "rope" | "fa2_score" | "fa2_state"
//!                     | "fa2_soft" | "fa2_value" | "fa2_norm" | "silu" | "mul" | "res1" | "res2",
//!               "elements": [[...], ...],                                    poc::Element; [[]] for embed
//!                                                                            and RMSNorm
//!               "roots": {tree: hex, tree + "key": hex},                     as the PoC publishes them, of the
//!                                                                            commitments the batch opens (W,
//!                                                                            R1, R0, R2)
//!               "layout": {tree: {"size", "groups": {group: place}}},
//!               "proof": path,                                               written by prove, read by verify
//!               "witness": path}]}                                           prove only
//! ```
//!
//! `layout` is the PoC's (`b3commit.Hier`, `r1.Layout`) of every commitment the statement
//! opens: of W and R2 the number of groups and the index of every group it opens, of R1 and
//! R0 the bytes of the message and the byte of the leaf 0 of every group it opens. A
//! statement is rejected unless it is what `layout.rs` gives. A witness file is
//! `{"elements": [{"element", "openings"}]}`: the batch's elements in order, each with its
//! openings as the placeholder's witness holds them (`b3commit.open_hier`, `open_leaves`),
//! bytes in hex:
//!
//! ```text
//! {"tree", "group", "start", "count", "key",
//!  "chunks": [{"index", "bytes", "path"}], "rows", "top": {"index", "bytes", "path"}}
//! ```
//!
//! (`rows` for a matrix of W, `top` for W and R2.)
//!
//! A path lists the sibling chaining values from the chunk up, `null` where the node is
//! carried up. Paths in a job file are relative to its directory.
//!
//! `prove` excludes the elements that cannot be proven each on their own
//! (`Statement::exclusions`) and proves the others; `check` does the same but stops before
//! the proof; `verify` takes the elements the proof is for. Each gives one JSON result per
//! batch.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::b3tree::{Cv, Message, cv_of};
use crate::layout::{Msg, Tree};
use crate::plan::{Commitment, Opened, Roots};
use crate::poc::{self, Dims, Element, Error, Op, Statement, Token};
use crate::stark::{self, HIDDEN_FRI, HiddenProof};

#[derive(Deserialize)]
pub struct Jobs {
    pub dims: Dims,
    pub token: Token,
    pub batches: Vec<Batch>,
}

#[derive(Deserialize)]
pub struct Batch {
    pub layer: Option<usize>,
    pub op: String,
    pub elements: Vec<Element>,
    pub roots: BTreeMap<String, String>,
    pub layout: BTreeMap<String, Layout>,
    pub proof: PathBuf,
    #[serde(default)]
    pub witness: Option<PathBuf>,
}

/// The PoC's layout of a commitment (`layout::Layout::size`, `place`).
#[derive(Deserialize)]
pub struct Layout {
    pub size: usize,
    pub groups: BTreeMap<String, usize>,
}

#[derive(Deserialize)]
pub struct Witness {
    pub elements: Vec<ElementWitness>,
}

#[derive(Deserialize)]
pub struct ElementWitness {
    pub element: Element,
    pub openings: Vec<PocOpening>,
}

/// One opening of the PoC (`b3commit.open_hier`, `open_leaves`).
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
    /// "L<layer> <op>", or the operation without a layer.
    fn name(&self) -> String {
        self.layer.map_or(self.op.clone(), |l| format!("L{l} {}", self.op))
    }

    /// The batch's statement on `elements`, checked against the PoC's layout.
    pub fn statement(&self, dims: Dims, token: &Token, elements: Vec<Element>) -> Result<Statement, Error> {
        let cv = |s: &str| hex_cv(s).map_err(|e| Error::Statement(format!("a root or key commitment: {e}")));
        let mut roots = Roots::new();
        for tree in Tree::ALL {
            if let (Some(root), Some(key)) = (self.roots.get(tree.name()), self.roots.get(&format!("{tree}key"))) {
                roots.insert(tree, Commitment { root: cv(root)?, key: cv(key)? });
            }
        }
        let st = Statement { dims, token: token.clone(), layer: self.layer, op: Op::parse(&self.op)?, elements, roots };
        let (layouts, plan) = (st.layouts(), st.plan()?);
        for (&tree, groups) in &plan.groups {
            let own = layouts.get(tree).unwrap();
            let theirs = self.layout.get(tree.name()).ok_or_else(|| Error::Statement(format!("no layout of {tree}")))?;
            if theirs.size != own.size() {
                return Err(Error::Statement(format!("the PoC's {tree} has size {}, the statement's {}", theirs.size, own.size())));
            }
            for g in groups {
                let place = own.place(own.entry(g).unwrap());
                if theirs.groups.get(g) != Some(&place) {
                    return Err(Error::Statement(format!("{tree} group {g} is at {place}, in the PoC's layout at {:?}", theirs.groups.get(g))));
                }
            }
        }
        Ok(st)
    }
}

/// The messages of the statement as the openings give them: the union of their chunks,
/// with consistent paths, under one key per commitment.
pub fn opened<'a>(st: &Statement, openings: impl IntoIterator<Item = &'a PocOpening>) -> Result<Opened, Error> {
    let (layouts, plan) = (st.layouts(), st.plan()?);
    let mut o = Opened::default();
    let mut rows: BTreeMap<Msg, Vec<u8>> = BTreeMap::new();
    for p in openings {
        let at = |e: String| Error::Opening(format!("{}:{}: {e}", p.tree, p.group));
        let tree = Tree::parse(&p.tree).filter(|t| plan.groups.get(t).is_some_and(|g| g.contains(&p.group))).ok_or_else(|| at("the statement does not read it".into()))?;
        let key = hex_cv(&p.key).map_err(at)?;
        if *o.keys.entry(tree).or_insert(key) != key {
            return Err(at("opened under two keys".into()));
        }
        let layout = layouts.get(tree).unwrap();
        let e = layout.entry(&p.group).unwrap();
        let mut add = |msg: Msg, chunks: &[PocChunk]| {
            let m = o.messages.entry(msg).or_insert_with_key(|msg| Message::new(layouts.len(msg)));
            chunks.iter().try_for_each(|c| c.add_to(m)).map_err(at)
        };
        if !tree.hierarchical() {
            add(Msg::Flat(tree), &p.chunks)?;
            continue;
        }
        let top = p.top.as_ref().ok_or_else(|| at("no chunk of the tensor digests".into()))?;
        add(Msg::Top(tree), std::slice::from_ref(top))?;
        if !layout.row_mode(e) {
            add(Msg::Values(tree, p.group.clone()), &p.chunks)?;
            continue;
        }
        // a matrix: the rows, and the chunks of its row digests
        add(Msg::Rows(p.group.clone()), &p.chunks)?;
        let opened = p.rows.as_ref().ok_or_else(|| at("no rows".into()))?;
        if p.start + opened.len() != e.group.leaves.min(p.start + p.count) {
            return Err(at(format!("{} rows from row {}", opened.len(), p.start)));
        }
        for (i, row) in opened.iter().enumerate() {
            let bytes = hex(row).map_err(at)?;
            if bytes.len() != e.group.leaf_bytes() {
                return Err(at(format!("row {} of {} bytes", p.start + i, bytes.len())));
            }
            if *rows.entry(Msg::Row(p.group.clone(), p.start + i)).or_insert_with(|| bytes.clone()) != bytes {
                return Err(at(format!("row {} opened with different bytes", p.start + i)));
            }
        }
    }
    o.messages.extend(rows.iter().map(|(m, bytes)| (m.clone(), Message::whole(bytes))));
    Ok(o)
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
    let mut excluded: Vec<(Element, Error)> = vec![];
    let result = (|| -> Result<(Vec<Element>, usize), Error> {
        let st = b.statement(jobs.dims, &jobs.token, b.elements.clone())?;
        let path = b.witness.as_ref().ok_or_else(|| Error::Opening("no witness".into()))?;
        let witness: Witness = read_json(&dir.join(path)).map_err(Error::Opening)?;
        let listed: Vec<&Element> = witness.elements.iter().map(|e| &e.element).collect();
        if listed != b.elements.iter().collect::<Vec<_>>() {
            return Err(Error::Opening(format!("the witness is for elements {listed:?}, the batch has {:?}", b.elements)));
        }
        let o = opened(&st, witness.elements.iter().flat_map(|e| &e.openings))?;
        excluded = st.exclusions(&o)?;
        let keep: Vec<Element> = b.elements.iter().filter(|e| excluded.iter().all(|x| x.0 != **e)).cloned().collect();
        if keep.is_empty() {
            return Err(excluded[0].1.clone());
        }
        let st = Statement { elements: keep.clone(), ..st };
        let o = opened(&st, witness.elements.iter().filter(|e| keep.contains(&e.element)).flat_map(|e| &e.openings))?;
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
                eprintln!("batch {i} ({}, {} elements): proved in {seconds:.2} s, {:.1} MB", b.name(), elements.len(), size as f64 / 1e6);
            }
            json!({"batch": i, "ok": true, "elements": elements, "excluded": excluded, "error": null, "seconds": seconds, "proof_bytes": size})
        }
        Err(e) => {
            eprintln!("batch {i} ({}): {}: {e}", b.name(), if prove { "not proved" } else { "cannot be proved" });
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
        let st = b.statement(jobs.dims, &jobs.token, b.elements.clone())?;
        let path = dir.join(&b.proof);
        let bytes = std::fs::read(&path).map_err(|e| Error::Proof(format!("{}: {e}", path.display())))?;
        let proof: HiddenProof = postcard::from_bytes(&bytes).map_err(|e| Error::Proof(format!("malformed proof: {e}")))?;
        guarded(|| poc::verify(HIDDEN_FRI, &stark::hiding_config(HIDDEN_FRI), &st, &proof), Error::Proof)
    })();
    let seconds = t.elapsed().as_secs_f64();
    match result {
        Ok(()) => json!({"batch": i, "ok": true, "error": null, "seconds": seconds}),
        Err(e) => {
            eprintln!("batch {i} ({}): rejected: {e}", b.name());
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
        // its result, read as it comes: one longer than the pipe holds would block it
        let mut stdout = child.stdout.take().unwrap();
        let reader = std::thread::spawn(move || {
            let mut out = vec![];
            stdout.read_to_end(&mut out).map(|_| out)
        });
        let start = Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let out = reader.join().unwrap_or_else(|_| Err(std::io::Error::other("the reader panicked")));
                    return match out {
                        Ok(stdout) if status.success() => serde_json::from_slice(&stdout).unwrap_or_else(|e| failed(format!("the prover's result: {e}"))),
                        Ok(_) => failed(format!("the prover exited with {status}")),
                        Err(e) => failed(e.to_string()),
                    };
                }
                Ok(None) if start.elapsed() < timeout => std::thread::sleep(Duration::from_millis(20)),
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader.join();
                    eprintln!("batch {i}: no proof after {} s (attempt {attempt} of {ATTEMPTS})", timeout.as_secs());
                    break;
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader.join();
                    return failed(e.to_string());
                }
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
