//! RMSNorm with fewer than 16 rows (`rmsnorm_tree.rs`) on the vectors of
//! `gen_rmsnorm_tree_vectors.py`: rows of 2,560 values on the trees of 1, 2, 4 and 8 rows (512,
//! 256, 128 and 64 threads per row), from `poc/slices.py`'s `rmsnorm` with the emulator's tree
//! and MUFU.RSQ, with the edge cases of `rmsnorm_vectors.json` (subnormal x and squares,
//! squares at 2^-149, zeros, overflowing squares and sums, ±inf x, special weights) and rows
//! whose sum is another on every tree; QK-norm's rows of 128 values at 8 rows (k_norm at
//! batch 1); and two rows of the H100 in a batch of 4.
//!
//! The witness reproduces every sum of squares, var, v, r and output; the statement (the AIR
//! with x, w and y as public values, `public_values`) accepts them; it rejects the 16-row
//! tree's output (rmsnorm.rs's 32 threads) where that differs, with the honest trace and with
//! one whose tail takes the 32 threads' sum, and rmsnorm.rs's AIR rejects the small tree's.
//! Proofs verify, and not for another output.
//!
//!     cargo test --release --test rmsnorm_tree -- --test-threads=1
//!     POC_PYTHON=/data/naci/envs/zkpoc/bin/python POC_TABLES=... HF_HOME=... \
//!         cargo test --release --test rmsnorm_tree h100_rows -- --ignored
//!         (every RMSNorm row of the batch-4 capture, from its pickle: POC_DECODE_DEMO)

mod public_values;

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Instant;

use p3_field::PrimeField64;
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::cols::view;
use poc_zk::rmsnorm::{self, HiddenRmsNormAir, NUM_COLS, RmsNormCols, STREAM_W, STREAM_X, STREAM_Y};
use poc_zk::rmsnorm_tree::{self, RmsNormTreeAir, block_width};
use poc_zk::stark::{self, Val};
use public_values::{WithValues, accepted, prove, security, statement, verify};
use serde::Deserialize;

// ---------------------------------------------------------------- the vectors

#[derive(Deserialize)]
struct Vectors {
    eps: u32,
    block_widths: BTreeMap<String, Vec<usize>>,
    weights: Vec<String>,
    rows: Vec<Row>,
    qk_weights: Vec<String>,
    qk_rows: Vec<Row>,
    gpu_weights: Vec<String>,
    gpu_rows: Vec<GpuRow>,
}

#[derive(Deserialize)]
struct Row {
    name: String,
    x: String,
    w: usize,
    y: String,
    trees: Vec<Tree>,
}

/// A row on the tree of `rows` rows: the reference's intermediates, the outputs that differ
/// from the row's first tree's, and whether the output differs from the 32 threads'.
#[derive(Deserialize)]
struct Tree {
    rows: usize,
    threads: usize,
    total: u32,
    var: u32,
    v: u32,
    r: u32,
    diff: Vec<(usize, u16)>,
    differs_from_32: bool,
}

#[derive(Deserialize)]
struct GpuRow {
    name: String,
    rows: usize,
    x: String,
    w: usize,
    y: String,
}

fn vectors() -> &'static Vectors {
    static V: OnceLock<Vectors> = OnceLock::new();
    V.get_or_init(|| serde_json::from_str(include_str!("rmsnorm_tree_vectors.json")).unwrap())
}

fn hex16(s: &str) -> Vec<u16> {
    (0..s.len()).step_by(4).map(|i| u16::from_str_radix(&s[i..i + 4], 16).unwrap()).collect()
}

/// A row on one tree: (name, x, w, rows, the tree's reference, y).
struct Case {
    name: String,
    x: Vec<u16>,
    w: Vec<u16>,
    tree: &'static Tree,
    y: Vec<u16>,
}

/// Every row on every tree, the QK-norm rows included.
fn cases() -> Vec<Case> {
    let v = vectors();
    let mut out = vec![];
    for (rows, weights) in [(&v.rows, &v.weights), (&v.qk_rows, &v.qk_weights)] {
        for r in rows {
            for tree in &r.trees {
                let mut y = hex16(&r.y);
                for &(j, p) in &tree.diff {
                    y[j] = p;
                }
                out.push(Case { name: format!("{} ({} threads)", r.name, tree.threads), x: hex16(&r.x), w: hex16(&weights[r.w]), tree, y });
            }
        }
    }
    out
}

fn u(x: Val) -> u64 {
    x.as_canonical_u64()
}

/// The statement that RMSNorm of x and w over `air`'s tree is y.
fn values(x: &[u16], w: &[u16], y: &[u16]) -> Vec<[u64; 3]> {
    [(STREAM_X, x), (STREAM_W, w), (STREAM_Y, y)].iter().flat_map(|&(s, v)| v.iter().enumerate().map(move |(j, &p)| [s as u64, j as u64, u64::from(p)])).collect()
}

fn tree_statement(x: &[u16], w: &[u16], y: &[u16], rows: usize) -> [WithValues<RmsNormTreeAir>; 2] {
    statement(RmsNormTreeAir::new(x.len(), rows).unwrap(), values(x, w, y))
}

/// The tail row of a witness: (var, v, r).
fn tail(trace: &RowMajorMatrix<Val>, roles: usize) -> (u32, u32, u32) {
    let c: &RmsNormCols<Val> = view(&trace.values[(roles - 1) * NUM_COLS..roles * NUM_COLS]);
    (u(c.scale.out) as u32, u(c.add.out) as u32, u(c.r) as u32)
}

// ---------------------------------------------------------------- tests

/// `block_width` is the emulator's `compute_block_shape` for H = 2560 and 128 and 1 .. 256
/// rows, and `RmsNormTreeAir::new` takes it.
#[test]
fn block_widths_are_the_emulators() {
    for (h, widths) in &vectors().block_widths {
        let h: usize = h.parse().unwrap();
        for (m, &want) in (1..).zip(widths) {
            assert_eq!(block_width(h, m), want, "H = {h}, {m} rows");
            assert_eq!(RmsNormTreeAir::new(h, m).unwrap().threads, want);
        }
    }
    assert!(RmsNormTreeAir::new(2560, 0).is_err() && RmsNormTreeAir::new(2500, 1).is_err());
    for (m, height) in [(1, 8192), (2, 4096), (4, 4096), (8, 4096), (16, 4096)] {
        assert_eq!(RmsNormTreeAir::new(2560, m).unwrap().height(), height, "{m} rows");
    }
    println!("{NUM_COLS} columns, {} preprocessed", rmsnorm::NUM_HIDDEN_INPUT_COLS);
}

/// The witness reproduces every row on every tree: the sum of squares, var, v, r and the
/// outputs. The vectors take, on every tree, a sum that is subnormal, one that overflows
/// from finite values, +inf, v = eps, r = +0, a sum of its own (another than every other
/// tree's), and an output that the 32 threads' tree would not give.
#[test]
fn vectors_reproduced() {
    let v = vectors();
    assert_eq!(v.eps, rmsnorm::EPS);
    let mut seen = BTreeMap::<(usize, &str), usize>::new();
    for c in cases() {
        let h = c.x.len();
        let roles = rmsnorm_tree::roles(h, c.tree.threads);
        assert_eq!(block_width(h, c.tree.rows), c.tree.threads, "{}", c.name);
        let wit = rmsnorm_tree::trace::<Val>(&c.x, &c.w, c.tree.rows).unwrap_or_else(|e| panic!("{}: {}", c.name, e.0));
        let (var, vv, r) = tail(&wit.trace, roles.len());
        assert_eq!([wit.sumsq, var, vv, r], [c.tree.total, c.tree.var, c.tree.v, c.tree.r], "{}: total, var, v, r", c.name);
        if let Some(j) = (0..h).find(|&j| wit.y[j] != c.y[j]) {
            panic!("{}: y[{j}] = {:#06x}, reference {:#06x}", c.name, wit.y[j], c.y[j]);
        }
        let mut count = |what: &'static str, yes: bool| *seen.entry((c.tree.threads, what)).or_default() += yes as usize;
        let rows: Vec<&RmsNormCols<Val>> = wit.trace.values.chunks(NUM_COLS).map(view).collect();
        for (role, row) in roles.iter().zip(&rows) {
            if role.element.is_some() || role.combine {
                let fin = u(row.add.a.class.fin) * u(row.add.b.class.fin);
                count("a subnormal sum", u(row.add.low) == 1);
                count("a sum that overflows from finite values", u(row.add.of) == 1 && fin == 1);
                count("a combine with a +inf operand", role.combine && fin == 0);
            }
        }
        count("v = eps", vv == rmsnorm::EPS);
        count("v = +inf, r = +0", vv == 0x7F80_0000 && r == 0);
        count("another output than the 32 threads'", c.tree.differs_from_32);
        if h == 2560 {
            let own = v.rows.iter().flat_map(|r| &r.trees).filter(|t| t.total == c.tree.total && t.threads != c.tree.threads).count() == 0;
            count("a sum of its own", own && rmsnorm::trace::<Val>(&c.x, &c.w).unwrap().sumsq != c.tree.total);
        }
    }
    println!("{seen:#?}");
    for threads in [512, 256, 128, 64] {
        for what in ["a subnormal sum", "a sum that overflows from finite values", "a combine with a +inf operand", "v = eps", "v = +inf, r = +0", "another output than the 32 threads'", "a sum of its own"] {
            assert!(seen.get(&(threads, what)).copied().unwrap_or(0) > 0, "{threads} threads: no vector with {what}");
        }
    }
}

/// QK-norm's rows of 128 values: at 8 rows (k_norm at batch 1; the emulator's 64 threads, the
/// H100's 32) and at 1 row (128 threads) the witness and the preprocessed columns are
/// `rmsnorm.rs`'s, and so is the output.
#[test]
fn qk_norm_is_rmsnorm_rs() {
    let v = vectors();
    for r in &v.qk_rows {
        let (x, w) = (hex16(&r.x), hex16(&v.qk_weights[r.w]));
        let theirs = rmsnorm::trace::<Val>(&x, &w).unwrap();
        for rows in [1, 8] {
            let ours = rmsnorm_tree::trace::<Val>(&x, &w, rows).unwrap();
            assert!(ours.trace == theirs.trace && ours.y == theirs.y && ours.y == hex16(&r.y), "{}: {rows} rows", r.name);
        }
    }
    let ours = p3_air::BaseAir::<Val>::preprocessed_trace(&RmsNormTreeAir::new(128, 8).unwrap()).unwrap();
    assert!(ours == p3_air::BaseAir::<Val>::preprocessed_trace(&HiddenRmsNormAir { h: 128 }).unwrap());
}

/// The H100's rows (input norm of layer 0 and final norm, batch 4: 128 threads): the witness
/// gives the GPU's outputs, and the statement accepts them.
#[test]
fn h100_rows_committed() {
    let v = vectors();
    for g in &v.gpu_rows {
        let (x, w, y) = (hex16(&g.x), hex16(&v.gpu_weights[g.w]), hex16(&g.y));
        assert_eq!(block_width(x.len(), g.rows), 128);
        let wit = rmsnorm_tree::trace::<Val>(&x, &w, g.rows).unwrap();
        assert!(wit.y == y, "{}", g.name);
        assert!(accepted(&tree_statement(&x, &w, &y, g.rows), wit.trace), "{}", g.name);
    }
}

/// The statement accepts the witness of every row of 2,560 values on every tree, and of the
/// QK-norm rows.
#[test]
fn constraints_hold() {
    let t0 = Instant::now();
    let all = cases();
    for c in &all {
        let wit = rmsnorm_tree::trace::<Val>(&c.x, &c.w, c.tree.rows).unwrap();
        assert!(accepted(&tree_statement(&c.x, &c.w, &c.y, c.tree.rows), wit.trace), "{}", c.name);
    }
    println!("{} statements ({:.1?})", all.len(), t0.elapsed());
}

/// Where the 16-row tree (rmsnorm.rs's 32 threads) gives another output, the small-row
/// statement rejects it: with the honest trace (its y goes to the bus), and with the trace
/// whose tail takes the 32 threads' sum (the wires do not balance); and rmsnorm.rs's AIR
/// rejects the small tree's output, honestly or with the small tree's sum at its tail.
#[test]
fn the_other_tree_rejected() {
    let mut n = 0;
    for c in cases().into_iter().filter(|c| c.tree.differs_from_32) {
        let rows = c.tree.rows;
        let wide = rmsnorm::trace::<Val>(&c.x, &c.w).unwrap();
        assert!(wide.y != c.y && wide.sumsq != c.tree.total, "{}", c.name);
        let ours = rmsnorm_tree::trace::<Val>(&c.x, &c.w, rows).unwrap();
        let st = tree_statement(&c.x, &c.w, &wide.y, rows);
        let (_, bus) = stark::check_batch_failures(&st, vec![ours.trace, public_values_trace(&st)], &[vec![], vec![]]);
        assert_eq!(bus, Err("commitment data words".into()), "{}: the honest trace", c.name);
        let forged = rmsnorm_tree::trace_with::<Val>(&c.x, &c.w, &rmsnorm_tree::roles(c.x.len(), c.tree.threads), Some(wide.sumsq)).unwrap();
        assert!(forged.y == wide.y, "{}", c.name);
        let (failures, bus) = stark::check_batch_failures(&st, vec![forged.trace, public_values_trace(&st)], &[vec![], vec![]]);
        assert!(failures.iter().all(|f| f.is_empty()) && bus == Err("rmsnorm wires".into()), "{}: the 32 threads' sum: {bus:?}", c.name);

        // rmsnorm.rs's AIR (16 rows and more) and the small tree's output
        let st = statement(HiddenRmsNormAir::new(c.x.len()).unwrap(), values(&c.x, &c.w, &c.y));
        assert!(!accepted(&st, wide.trace), "{}", c.name);
        let forged = rmsnorm::trace_from::<Val>(&c.x, &c.w, Some(c.tree.total)).unwrap();
        assert!(forged.y == c.y, "{}", c.name);
        let (_, bus) = stark::check_batch_failures(&st, vec![forged.trace, public_values_trace(&st)], &[vec![], vec![]]);
        assert_eq!(bus, Err("rmsnorm wires".into()), "{}: rmsnorm.rs with the small tree's sum", c.name);
        n += 1;
    }
    println!("{n} rows on their tree");
    assert!(n >= 4);
}

fn public_values_trace<A>(st: &[WithValues<A>; 2]) -> RowMajorMatrix<Val> {
    match &st[1] {
        WithValues::Values(v) => v.trace(),
        WithValues::Op(_) => unreachable!(),
    }
}

/// A committed output with a flipped bit is rejected: the witness's y goes to the bus.
#[test]
fn wrong_outputs_rejected() {
    for c in cases().into_iter().filter(|c| c.x.len() == 2560 && c.tree.rows == 1).take(6) {
        let wit = rmsnorm_tree::trace::<Val>(&c.x, &c.w, 1).unwrap();
        for (j, bit) in [(5, 0), (2559, 15)] {
            let mut y = c.y.clone();
            y[j] ^= 1 << bit;
            assert!(!accepted(&tree_statement(&c.x, &c.w, &y, 1), wit.trace.clone()), "{}: y[{j}] bit {bit}", c.name);
        }
    }
}

/// NaN in x or w is out of scope (`rmsnorm.rs`'s scope): no witness.
#[test]
fn nan_out_of_scope() {
    let c = &cases()[0];
    for (in_x, nan) in [(true, 0x7FC0u16), (true, 0xFF81), (false, 0x7FC0), (false, 0xFFFF)] {
        let (mut x, mut w) = (c.x.clone(), c.w.clone());
        if in_x { x[100] = nan } else { w[100] = nan }
        for rows in [1, 2, 4, 8] {
            assert!(rmsnorm_tree::trace::<Val>(&x, &w, rows).is_err(), "{nan:#06x}, {rows} rows");
        }
    }
}

/// Proofs of a row at 512 threads (one row: 8,192 trace rows) and at 64 threads verify, and
/// not for the 32 threads' output.
#[test]
fn prove_and_verify() {
    for c in cases().into_iter().filter(|c| c.tree.differs_from_32 && (c.tree.threads == 512 || c.tree.threads == 64)) {
        let rows = c.tree.rows;
        let st = tree_statement(&c.x, &c.w, &c.y, rows);
        let wit = rmsnorm_tree::trace::<Val>(&c.x, &c.w, rows).unwrap();
        let height = wit.trace.values.len() / NUM_COLS;
        let (proof, bytes, took) = prove(&st, wit.trace);
        verify(&st, height, &proof).unwrap();
        println!("{}: {height} rows: prove {took:.2?}, proof {:.1} MB", c.name, bytes as f64 / 1e6);
        let wide = rmsnorm::trace::<Val>(&c.x, &c.w).unwrap();
        assert!(verify(&tree_statement(&c.x, &c.w, &wide.y, rows), height, &proof).is_err(), "{}", c.name);
    }
}

/// 128 bits proven security at one row of 2,560 values (8,192 trace rows) and at 8 rows.
#[test]
fn security_of_the_trees() {
    let c = &cases()[0];
    for rows in [1, 8] {
        let st = tree_statement(&c.x, &c.w, &c.y, rows);
        let bits = security(&st, RmsNormTreeAir::new(2560, rows).unwrap().height());
        println!("{rows} rows: proven {bits} bits");
        assert!(bits >= 128);
    }
}

/// The honest traces for the uniqueness check (`export.rs`), at 512 and 64 threads: the AIR
/// reads x and w and writes y. Its constraints are rmsnorm.rs's; the schedule is new.
#[test]
fn export() {
    if std::env::var("POC_ZK_EXPORT").is_err() {
        return;
    }
    let c = &cases()[0];
    for rows in [1, 8] {
        let air = RmsNormTreeAir::new(2560, rows).unwrap();
        let wit = rmsnorm_tree::trace::<Val>(&c.x, &c.w, rows).unwrap();
        poc_zk::export::export_trace(&format!("op_rmsnorm_tree_{}", air.threads), &air, &wit.trace, "commitment data words", &[STREAM_Y], None);
    }
}

/// Every RMSNorm row of the batch-4 capture (6 tokens: input and post-attention norms of 36
/// layers and the final norm, 128 threads): the witness gives the H100's outputs. Runs
/// `gen_rmsnorm_tree_vectors.py --dump-gpu` with POC_PYTHON (numpy, torch), POC_TABLES,
/// HF_HOME and POC_DECODE_DEMO.
#[test]
#[ignore]
fn h100_rows() {
    let python = std::env::var("POC_PYTHON").unwrap_or("python3".into());
    let dir = std::env::var("TMPDIR").unwrap_or("/tmp".into());
    let out = format!("{dir}/rmsnorm_h100_rows_{}.bin", std::process::id());
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/gen_rmsnorm_tree_vectors.py");
    assert!(std::process::Command::new(python).args([script, "--dump-gpu", &out]).status().unwrap().success());
    let bytes = std::fs::read(&out).unwrap();
    std::fs::remove_file(&out).unwrap();
    let (mut at, mut n) = (0, 0);
    let u16s = |b: &[u8]| b.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<u16>>();
    while at < bytes.len() {
        let h = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let rows = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let (x, w, y) = (u16s(&bytes[at + 8..at + 8 + 2 * h]), u16s(&bytes[at + 8 + 2 * h..at + 8 + 4 * h]), u16s(&bytes[at + 8 + 4 * h..at + 8 + 6 * h]));
        let wit = rmsnorm_tree::trace::<Val>(&x, &w, rows).unwrap();
        assert!(wit.y == y, "row {n}");
        if n % 73 == 0 {
            assert!(accepted(&tree_statement(&x, &w, &y, rows), wit.trace), "row {n}");
        }
        at += 8 + 6 * h;
        n += 1;
    }
    println!("{n} rows of the H100 reproduced");
    assert_eq!(n, 6 * 73);
}
