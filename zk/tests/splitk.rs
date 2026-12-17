//! Split-K GEMM outputs (`splitk.rs`) against the H100's: the vectors of `splitk_vectors.json`,
//! written by `gen_splitk_vectors.py` from real GPU outputs of `o_proj` (s = 2) and `down_proj`
//! (s = 3, and 2 at some batch sizes) of Qwen3-4B at decode batch sizes, normal and wide-range
//! inputs; edge cases at the chunk bounds on a small model; the statements a wrong prover would
//! need (one chain over K, other chunk bounds, the adds in reverse order, partials rounded to
//! BF16, another s) rejected; and a split-K batch in a job file.
//!
//! A record of the vectors is one statement: its input row against the weight rows of its
//! outputs, the GEMM's openings with `Statement::splits` = s.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use common::*;
use p3_field::PrimeCharacteristicRing;
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::b3tree::cv_bytes;
use poc_zk::cols::view_mut;
use poc_zk::epilogue::{self, fp32_to_bf16_rne};
use poc_zk::fma;
use poc_zk::hidden::{self, NUM_HIDDEN_KWALK_COLS};
use poc_zk::job;
use poc_zk::poc::{self, Dims, Error, Op, Opened, PocAir, QWEN3_4B, Statement};
use poc_zk::splitk::{self, NUM_SPLITK_COLS, NUM_SPLITK_SCHEDULE_COLS, ONE, SplitKAir, SplitKCols};
use poc_zk::stark::{self, Challenge, HIDDEN_FRI, Val};
use serde::Deserialize;
use serde_json::{Value, json};

/// The layer of the GPU check's weights.
const LAYER: usize = 18;

#[derive(Deserialize)]
struct Vectors {
    weights: BTreeMap<String, Weights>,
    records: Vec<Record>,
}

#[derive(Deserialize)]
struct Weights {
    k: usize,
    rows: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Record {
    op: String,
    variant: String,
    #[serde(rename = "M")]
    m: usize,
    k: usize,
    splits: usize,
    chunks: Vec<(usize, usize)>,
    wrong_s: usize,
    wrong_chunks: Vec<(usize, usize)>,
    x: String,
    outputs: Vec<Out>,
}

/// One output: the GPU's BF16 value, the emulator's partials and their sum (FP32), and what the
/// wrong models give.
#[derive(Deserialize)]
struct Out {
    n: usize,
    gpu: u16,
    partials: Vec<u32>,
    sum: u32,
    single: u16,
    wrong_s: u16,
    wrong_bounds: u16,
    reversed: u16,
    bf16_partials: u16,
}

fn vectors() -> &'static Vectors {
    static V: OnceLock<Vectors> = OnceLock::new();
    V.get_or_init(|| serde_json::from_str(include_str!("splitk_vectors.json")).unwrap())
}

/// BF16 patterns from hex, little-endian.
fn hex16(s: &str) -> Vec<u16> {
    job::hex(s).unwrap().chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
}

impl Record {
    fn proj(&self) -> Proj {
        match self.op.as_str() {
            "o_proj" => Proj::O,
            "down_proj" => Proj::Down,
            op => panic!("no projection {op}"),
        }
    }

    fn x(&self) -> Vec<u16> {
        let x = hex16(&self.x);
        assert_eq!(x.len(), self.k);
        x
    }

    fn w(&self, n: usize) -> Vec<u16> {
        let w = &vectors().weights[&self.op];
        assert_eq!(w.k, self.k);
        hex16(&w.rows[&n.to_string()])
    }

    fn name(&self) -> String {
        format!("{} {} M={} s={}", self.op, self.variant, self.m, self.splits)
    }
}

fn widen(x: u16) -> u32 {
    u32::from(x) << 16
}

/// ((p0 + p1) + p2) ... in the machine's FP32.
fn serial(p: &[u32]) -> u32 {
    p[1..].iter().fold(f32::from_bits(p[0]), |s, &q| s + f32::from_bits(q)).to_bits()
}

/// The chains of `bounds` over x and w, each from +0 (the K-walk of `hidden.rs`, on a slice).
fn partials(x: &[u16], w: &[u16], bounds: &[(usize, usize)]) -> Vec<u32> {
    bounds.iter().map(|&(lo, hi)| hidden::kwalk_trace::<Val>(&[&x[lo..hi]], &[&w[lo..hi]], 1).unwrap().1[0]).collect()
}

/// The wrong models' FP32 sums: one chain over K, another s, bounds one K-tile early, the adds in
/// reverse order, the partials rounded to BF16.
struct Wrong {
    single: u32,
    wrong_s: u32,
    wrong_bounds: u32,
    reversed: u32,
    bf16_partials: u32,
}

fn wrong(r: &Record, x: &[u16], w: &[u16]) -> Wrong {
    let p = partials(x, w, &r.chunks);
    let reversed: Vec<u32> = p.iter().rev().copied().collect();
    let rounded: Vec<u32> = p.iter().map(|&q| widen(fp32_to_bf16_rne(q))).collect();
    Wrong {
        single: partials(x, w, &[(0, r.k)])[0],
        wrong_s: serial(&partials(x, w, &splitk::chunks(r.k, r.wrong_s).unwrap())),
        wrong_bounds: serial(&partials(x, w, &r.wrong_chunks)),
        reversed: serial(&reversed),
        bf16_partials: serial(&rounded),
    }
}

/// The statement of `outputs` (index, committed BF16 value) of a projection with K values per
/// weight row, on input row `x` and those `rows`, in a model of `dims`; and its openings.
fn statement_of(dims: Dims, proj: Proj, splits: usize, x: &[u16], rows: &BTreeMap<usize, Vec<u16>>, outputs: &[(usize, u16)]) -> (Statement, Opened) {
    let elements: Vec<usize> = outputs.iter().map(|o| o.0).collect();
    let st = Statement { dims, splits, ..blank(LAYER.min(dims.layers - 1), Op::Gemm(proj, elements), 500, 0, 0) };
    let (input, out) = proj.io();
    let mut y = vec![0u16; dims.r2_values(out)];
    for &(n, v) in outputs {
        y[n] = v;
    }
    assert_eq!(x.len(), dims.r2_values(input));
    let data = Data { r2: vec![x.to_vec(), y], rows: outputs.iter().map(|&(n, _)| (n, rows[&n].clone())).collect(), r1: vec![], r0: vec![] };
    let c = commit(&st, &data);
    let st = with_roots(&st, &c);
    let o = job::opened(&st, &parse(&openings(&st, &c))).unwrap();
    (st, o)
}

/// A record's statement with these committed outputs (all of its outputs, or some), and s.
fn statement(r: &Record, splits: usize, outputs: &[(usize, u16)]) -> (Statement, Opened) {
    let rows = outputs.iter().map(|&(n, _)| (n, r.w(n))).collect();
    statement_of(QWEN3_4B, r.proj(), splits, &r.x(), &rows, outputs)
}

fn gpu_outputs(r: &Record) -> Vec<(usize, u16)> {
    r.outputs.iter().map(|o| (o.n, o.gpu)).collect()
}

/// (per AIR the rows that break a constraint, whether the buses balance).
fn check_traces(st: &Statement, traces: Vec<RowMajorMatrix<Val>>) -> (Vec<Vec<usize>>, bool) {
    stark::check_batch(&st.airs().unwrap().0, traces, &[vec![], vec![]])
}

fn holds(st: &Statement, o: &Opened) -> bool {
    check_traces(st, poc::traces(st, o).unwrap().to_vec()) == (vec![vec![], vec![]], true)
}

/// The AIRs reject the statement on these openings, or no traces can be built from them.
fn rejected(st: &Statement, o: &Opened) -> bool {
    let Ok(traces) = poc::traces(st, o) else { return true };
    let (rows, balanced) = check_traces(st, traces.to_vec());
    rows.iter().any(|r| !r.is_empty()) || !balanced
}

fn prove_verify(st: &Statement, o: &Opened) -> poc_zk::stark::HiddenProof {
    let config = stark::hiding_config(HIDDEN_FRI);
    let t = Instant::now();
    let proof = poc::prove(HIDDEN_FRI, &config, st, o).unwrap();
    let proving = t.elapsed();
    poc::verify(HIDDEN_FRI, &config, st, &proof).unwrap();
    println!("{:?} s = {}: proved in {proving:.2?}, {:.1} MB", st.op, st.splits, postcard::to_allocvec(&proof).unwrap().len() as f64 / 1e6);
    proof
}

/// The split-K AIR of a statement and its height.
fn splitk_air(st: &Statement) -> SplitKAir {
    match st.airs().unwrap().0[0].clone() {
        PocAir::SplitK(air) => air,
        other => panic!("not a split-K AIR: {other:?}"),
    }
}

fn cols(t: &mut RowMajorMatrix<Val>, r: usize) -> &mut SplitKCols<Val> {
    view_mut(&mut t.values[r * NUM_SPLITK_COLS..(r + 1) * NUM_SPLITK_COLS])
}

// ---------------------------------------------------------------- the GPU's outputs

/// Every output of the vectors: the crate's split-K gives the GPU's BF16 value, the emulator's
/// partials and their sum, as do the chains of `hidden.rs` and the machine's FP32 adds; and each
/// wrong model gives what the generator found. The vectors cover both projections, both input
/// ranges, s = 2 and 3, several batch sizes, and outputs where one chain over K is wrong.
#[test]
fn vectors_reproduced() {
    let v = vectors();
    let mut seen: BTreeMap<(String, usize), (Vec<usize>, Vec<String>, usize, usize)> = BTreeMap::new();
    for r in &v.records {
        assert_eq!(splitk::chunks(r.k, r.splits).unwrap(), r.chunks, "{}", r.name());
        let x = r.x();
        let rows: Vec<Vec<u16>> = r.outputs.iter().map(|o| r.w(o.n)).collect();
        let air = SplitKAir::new(r.k, rows.len(), r.splits).unwrap();
        let (_, results) = air.trace::<Val>(&x, &rows.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        let entry = seen.entry((r.op.clone(), r.splits)).or_default();
        entry.0.push(r.m);
        entry.1.push(r.variant.clone());
        for ((o, w), got) in r.outputs.iter().zip(&rows).zip(&results) {
            let at = format!("{} output {}", r.name(), o.n);
            assert_eq!((&got.partials, got.sum, got.bf16), (&o.partials, o.sum, o.gpu), "{at}");
            assert_eq!(partials(&x, w, &r.chunks), o.partials, "{at}: the chains of hidden.rs");
            assert_eq!((serial(&o.partials), fp32_to_bf16_rne(serial(&o.partials))), (o.sum, o.gpu), "{at}: the machine's adds");
            let m = wrong(r, &x, w);
            let found = [m.single, m.wrong_s, m.wrong_bounds, m.reversed, m.bf16_partials].map(fp32_to_bf16_rne);
            assert_eq!(found, [o.single, o.wrong_s, o.wrong_bounds, o.reversed, o.bf16_partials], "{at}: the wrong models");
            entry.2 += 1;
            entry.3 += usize::from(o.single != o.gpu);
        }
    }
    for ((op, s), (ms, variants, outputs, single_wrong)) in &seen {
        println!("{op} s = {s}: M {ms:?}, {outputs} outputs, {single_wrong} where one chain over K is wrong");
        assert!(ms.len() >= 2 && variants.iter().any(|v| v == "normal") && variants.iter().any(|v| v == "wide") && *single_wrong >= 2, "{op} s = {s}");
    }
    assert_eq!(seen.keys().cloned().collect::<Vec<_>>(), vec![("down_proj".into(), 2), ("down_proj".into(), 3), ("o_proj".into(), 2)]);
}

/// Each record's outputs as the GPU computed them: the witness holds, the AIRs accept it, and for
/// one record per projection, s and input range a proof verifies. Under today's statement (one
/// chain over K) the outputs where that chain is wrong are rejected.
#[test]
fn gpu_outputs_proven() {
    let mut proven = vec![];
    for r in &vectors().records {
        let (st, o) = statement(r, r.splits, &gpu_outputs(r));
        assert!(poc::witness(&st, &o).is_ok(), "{}", r.name());
        assert!(holds(&st, &o), "{}", r.name());
        let key = (r.op.clone(), r.splits, r.variant.clone());
        if !proven.contains(&key) {
            prove_verify(&st, &o);
            proven.push(key);
        }
        // one chain over K: today's statement, on the same openings
        let single = Statement { splits: 1, ..st.clone() };
        let wrong: Vec<usize> = r.outputs.iter().filter(|o| o.single != o.gpu).map(|o| o.n).collect();
        let excluded: Vec<usize> = single.exclusions(&o).unwrap().iter().map(|e| e.0).collect();
        assert_eq!(excluded, wrong, "{}: one chain over K", r.name());
        if !wrong.is_empty() {
            assert!(matches!(poc::witness(&single, &o), Err(Error::Relation(_))) && rejected(&single, &o), "{}", r.name());
        }
    }
    assert_eq!(proven.len(), 6);
}

/// Per projection and s, the first record's first output where `pick` gives another BF16 value
/// than the GPU: (record, output).
fn first_where(op: &str, s: usize, pick: fn(&Out) -> u16) -> (&'static Record, &'static Out) {
    vectors()
        .records
        .iter()
        .filter(|r| r.op == op && r.splits == s)
        .find_map(|r| r.outputs.iter().find(|o| pick(o) != o.gpu).map(|o| (r, o)))
        .unwrap_or_else(|| panic!("no output of {op} s = {s} tells it apart"))
}

/// The groups of the vectors: (projection, s).
const GROUPS: [(&str, usize); 3] = [("o_proj", 2), ("down_proj", 3), ("down_proj", 2)];

/// A wrong model's output committed in place of the GPU's: the prover finds the relation false,
/// and the AIRs reject the honest witness of the statement (its output is not the committed one).
fn wrong_output_rejected(r: &Record, o: &Out, value: u16, what: &str) {
    let (st, opened) = statement(r, r.splits, &[(o.n, value)]);
    assert!(matches!(poc::witness(&st, &opened), Err(Error::Relation(_))), "{}: {what}", r.name());
    let (rows, balanced) = check_traces(&st, poc::traces(&st, &opened).unwrap().to_vec());
    assert!(rows.iter().all(Vec::is_empty) && !balanced, "{}: {what}: the honest trace sends the true output", r.name());
}

/// A trace whose output's last row claims the FP32 sum `v`: the add made fma(v, 1, +0), the sum
/// and its BF16 rounding v's. The bus then balances with bf16(v) committed; only that row's
/// constraints can fail.
fn claim_on_last_row(t: &mut RowMajorMatrix<Val>, row: usize, v: u32) {
    let c = cols(t, row);
    fma::fill(&mut c.add, v, ONE, 0).unwrap();
    c.sum_out = Val::from_u32(v);
    epilogue::fill(&mut c.epilogue, v);
}

/// A prover that commits the wrong model's output and claims its sum on the output's last row:
/// the bus balances, and only that row fails, where the add's operands are not the running sum
/// and the chain's result.
fn claimed_sum_rejected(r: &Record, o: &Out, v: u32, what: &str) {
    let (st, opened) = statement(r, r.splits, &[(o.n, fp32_to_bf16_rne(v))]);
    let [mut t, open] = poc::traces(&st, &opened).unwrap();
    let last = splitk_air(&st).rows_where(|s| s.end)[0];
    claim_on_last_row(&mut t, last, v);
    assert_eq!(check_traces(&st, vec![t, open]), (vec![vec![last], vec![]], true), "{}: {what}", r.name());
}

/// One chain over all of K, as today's GEMM element computes it: committed under the split-K
/// statement, the relation is false and the AIRs reject it; the chain's own trace (the AIR of one
/// chunk, which sends the single chain's output) fails where the statement's chains start from +0;
/// its sum claimed on the last row fails there.
#[test]
fn single_chain_rejected() {
    for (op, s) in GROUPS {
        let (r, o) = first_where(op, s, |o| o.single);
        wrong_output_rejected(r, o, o.single, "one chain");
        let (st, opened) = statement(r, s, &[(o.n, o.single)]);
        let [_, open] = poc::traces(&st, &opened).unwrap();
        let chain = SplitKAir::with_chunks(r.k, 1, vec![(0, r.k)]).unwrap();
        let (t, out) = chain.trace::<Val>(&r.x(), &[&r.w(o.n)]).unwrap();
        assert_eq!(out[0].bf16, o.single);
        let (rows, balanced) = check_traces(&st, vec![t, open]);
        let air = splitk_air(&st);
        assert!(balanced && rows[1].is_empty(), "{}", r.name());
        // the chunks' first rows after the first one: acc_in is not +0 there
        for start in air.rows_where(|s| s.start).into_iter().skip(1) {
            assert!(rows[0].contains(&start), "{}: row {start}", r.name());
        }
        claimed_sum_rejected(r, o, wrong(r, &r.x(), &r.w(o.n)).single, "one chain's sum");
    }
}

/// Chunk bounds one 64-wide K-tile early: the relation is false; the trace of the AIR with those
/// bounds, honest for them and sending their output, fails under the statement's AIR; and a proof
/// with that AIR does not verify against the statement.
#[test]
fn wrong_chunk_bounds_rejected() {
    let config = stark::hiding_config(HIDDEN_FRI);
    for (op, s) in GROUPS {
        let (r, o) = first_where(op, s, |o| o.wrong_bounds);
        wrong_output_rejected(r, o, o.wrong_bounds, "early bounds");
        let (st, opened) = statement(r, s, &[(o.n, o.wrong_bounds)]);
        let [_, open] = poc::traces(&st, &opened).unwrap();
        let theirs = SplitKAir::with_chunks(r.k, 1, r.wrong_chunks.clone()).unwrap();
        let (t, out) = theirs.trace::<Val>(&r.x(), &[&r.w(o.n)]).unwrap();
        assert_eq!(out[0].bf16, o.wrong_bounds);
        let (rows, balanced) = check_traces(&st, vec![t.clone(), open.clone()]);
        assert!(balanced && !rows[0].is_empty() && rows[1].is_empty(), "{}", r.name());
        // the prover's own AIR: a valid proof of other preprocessed columns
        let airs = [PocAir::SplitK(theirs), st.airs().unwrap().0[1].clone()];
        assert_eq!(stark::check_batch(&airs, vec![t.clone(), open.clone()], &[vec![], vec![]]), (vec![vec![], vec![]], true));
        let proof = stark::prove_hidden_batch(HIDDEN_FRI, &config, &airs, vec![t, open], vec![vec![], vec![]]);
        assert!(poc::verify(HIDDEN_FRI, &config, &st, &proof).is_err(), "{}", r.name());
        claimed_sum_rejected(r, o, wrong(r, &r.x(), &r.w(o.n)).wrong_bounds, "early bounds' sum");
    }
}

/// The partials added last to first, (P2 + P1) + P0 (s = 3; for s = 2 the order does not
/// matter, a + b = b + a): rejected as a committed output, and as a sum claimed on the last row.
#[test]
fn reversed_order_rejected() {
    let (r, o) = first_where("down_proj", 3, |o| o.reversed);
    wrong_output_rejected(r, o, o.reversed, "reversed order");
    claimed_sum_rejected(r, o, wrong(r, &r.x(), &r.w(o.n)).reversed, "reversed order's sum");
    for (op, s) in [("o_proj", 2), ("down_proj", 2)] {
        assert!(vectors().records.iter().filter(|r| r.op == op && r.splits == s).flat_map(|r| &r.outputs).all(|o| o.reversed == o.gpu));
    }
}

/// The partials rounded to BF16 before the adds: rejected as a committed output; and a prover that
/// reduces its rounded partials, with every row's sums fitted to them, fails exactly on the rows
/// that take a partial (chunk ends), where the sum is not the chain's result.
#[test]
fn bf16_partials_rejected() {
    for (op, s) in GROUPS {
        let (r, o) = first_where(op, s, |o| o.bf16_partials);
        wrong_output_rejected(r, o, o.bf16_partials, "BF16 partials");
        let (st, opened) = statement(r, s, &[(o.n, o.bf16_partials)]);
        let [mut t, open] = poc::traces(&st, &opened).unwrap();
        let air = splitk_air(&st);
        // the cheat: the running sum over the rounded partials, on every row of the output
        let (mut sum, mut takes) = (0u32, vec![]);
        for row in 0..air.mmas() {
            let flags = |pick: fn(&splitk::SplitKScheduleCols<bool>) -> bool| air.rows_where(pick).contains(&row);
            let (close, reduce, pass) = (flags(|s| s.close), flags(|s| s.reduce), flags(|s| s.pass));
            let j = air.chunks.iter().position(|&(_, hi)| 16 * row < hi).unwrap();
            let rounded = widen(fp32_to_bf16_rne(o.partials[j]));
            let c = cols(&mut t, row);
            let sum_in = if j > 0 { sum } else { 0 };
            c.sum_in = Val::from_u32(sum_in);
            let added = fma::fill(&mut c.add, if reduce { sum_in } else { 0 }, if reduce { ONE } else { 0 }, if reduce { rounded } else { 0 }).unwrap();
            sum = if close { rounded } else if reduce { added } else if pass { sum_in } else { 0 };
            c.sum_out = Val::from_u32(sum);
            epilogue::fill(&mut c.epilogue, sum);
            if close || reduce {
                takes.push(row);
            }
        }
        assert_eq!(fp32_to_bf16_rne(sum), o.bf16_partials);
        assert_eq!(check_traces(&st, vec![t, open]), (vec![takes, vec![]], true), "{}", r.name());
    }
}

/// Another s than the statement's: the GPU's outputs are not that statement's where the two
/// differ; the trace and the proof of the true s are rejected by the other's AIR and verifier;
/// and the other s's sum claimed on the last row fails there.
#[test]
fn wrong_s_rejected() {
    let config = stark::hiding_config(HIDDEN_FRI);
    for (op, s) in GROUPS {
        let (r, o) = first_where(op, s, |o| o.wrong_s);
        wrong_output_rejected(r, o, o.wrong_s, "another s");
        // the GPU's output under a statement of the other s
        let (st, opened) = statement(r, s, &[(o.n, o.gpu)]);
        let other = Statement { splits: r.wrong_s, ..st.clone() };
        assert!(matches!(poc::witness(&other, &opened), Err(Error::Relation(_))) && rejected(&other, &opened), "{}", r.name());
        // the honest trace of s under the other s's AIR, and a proof of s against the other statement
        let (rows, balanced) = check_traces(&other, poc::traces(&st, &opened).unwrap().to_vec());
        assert!(balanced && !rows[0].is_empty() && rows[1].is_empty(), "{}", r.name());
        if op == "o_proj" {
            let proof = poc::prove(HIDDEN_FRI, &config, &st, &opened).unwrap();
            assert!(poc::verify(HIDDEN_FRI, &config, &other, &proof).is_err() && poc::verify(HIDDEN_FRI, &config, &st, &proof).is_ok());
        }
        claimed_sum_rejected(r, o, wrong(r, &r.x(), &r.w(o.n)).wrong_s, "another s's sum");
    }
}

// ---------------------------------------------------------------- the chunk bounds

/// A model whose `down_proj` has K = 320 (s = 3: chunks of 128, 128 and 64 values; s = 2: 192
/// and 128) and whose `o_proj` has K = 192 (s = 3: one 64-wide K-tile each).
const SMALL: Dims = Dims { layers: 1, hidden: 64, ffn: 320, heads: 1, kv_heads: 1, head_dim: 192, vocab: 64, kv_rows: false, tied: true };

fn bf(v: f32) -> u16 {
    let b = (v.to_bits() >> 16) as u16;
    assert_eq!(widen(b), v.to_bits(), "{v} is no BF16 value");
    b
}

/// The edge cases on K = 320 with x = 1: weight rows of a few non-zero values, each (name, row,
/// the expected BF16 output, the single chain's where it differs).
fn edge_rows() -> Vec<(&'static str, Vec<u16>, u16, Option<u16>)> {
    let p = |e: i32| 2f32.powi(e);
    let row = |entries: &[(usize, f32)]| {
        let mut w = vec![0u16; 320];
        for &(k, v) in entries {
            w[k] = bf(v);
        }
        w
    };
    vec![
        // a chunk's partial cancels the one before exactly: +0, and the last chunk adds to it
        ("cancel", row(&[(5, 3.0), (130, -3.0), (300, 0.5)]), bf(0.5), None),
        ("cancel to +0", row(&[(5, -3.0), (130, 3.0)]), 0, None),
        // a chunk of zeros: its partial is +0
        ("zero chunk", row(&[(0, 1.5), (300, 2.0)]), bf(3.5), None),
        // a partial far below the sum's last place
        ("absorbed", row(&[(0, p(30)), (128, 1.0)]), bf(p(30)), None),
        // 1 + 2^-8 + 0.75 ulp: rounded up by the add, truncated by one chain; the BF16 rounding
        // then breaks the tie of 1 + 2^-8 the other way
        ("round, not truncate", row(&[(127, 1.0), (126, p(-8)), (128, 1.5 * p(-24))]), 0x3F81, Some(0x3F80)),
        // the add's ties to even: 1 + 2^-8 + half an ulp stays (even), and from an odd one rounds up
        ("tie, even", row(&[(0, 1.0), (1, p(-8)), (200, p(-24))]), 0x3F80, None),
        ("tie, odd", row(&[(0, 1.0), (1, p(-8)), (2, p(-23)), (200, p(-24))]), 0x3F81, None),
        // ((1 + 2^-8) + 2^-24) + 2^-24 = 1 + 2^-8 (two ties to even); in reverse, 1 + 2^-8 + 2^-23
        ("order", row(&[(0, 1.0), (1, p(-8)), (200, p(-24)), (300, p(-24))]), 0x3F80, None),
        // FP32 partials 257 and -256 sum to 1 (BF16 partials: 256 - 256 = 0)
        ("FP32 partials", row(&[(0, 256.0), (1, 1.0), (128, -256.0)]), bf(1.0), None),
        // the first value of chunks 1 and 2 against a large pair straddling or after the bound:
        // in one chain the 1 is lost beside 2^40, in chunks it is the partial of its own
        ("bound at 128", row(&[(127, 1.0), (128, p(40)), (129, -p(40))]), bf(1.0), Some(0)),
        ("bound at 256", row(&[(255, -1.0), (256, p(40)), (257, -p(40))]), bf(-1.0), Some(0)),
        // the last value of K, in the short last chunk, and negative sums
        ("last value", row(&[(319, -0.75), (0, -0.25)]), bf(-1.0), None),
    ]
}

/// Each edge case: the split-K output is the expected one and the machine's adds of the chains'
/// partials, one chain over K gives another where noted, and the statement of all of them holds
/// (both s), is proven, and is rejected with the single chain's outputs committed.
#[test]
fn chunk_bound_edges() {
    let cases = edge_rows();
    let x = vec![bf(1.0); 320];
    let rows: BTreeMap<usize, Vec<u16>> = cases.iter().enumerate().map(|(n, c)| (n, c.1.clone())).collect();
    let air = SplitKAir::new(320, cases.len(), 3).unwrap();
    let (_, results) = air.trace::<Val>(&x, &rows.values().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
    let bounds = splitk::chunks(320, 3).unwrap();
    let mut outputs = vec![];
    for ((name, w, expected, single), got) in cases.iter().zip(&results) {
        let p = partials(&x, w, &bounds);
        assert_eq!((got.partials.clone(), got.sum), (p.clone(), serial(&p)), "{name}");
        assert_eq!(got.bf16, *expected, "{name}: {:#010x}", got.sum);
        let chain = fp32_to_bf16_rne(partials(&x, w, &[(0, 320)])[0]);
        assert_eq!(chain != got.bf16, single.is_some(), "{name}: one chain gives {chain:#06x}");
        if let Some(s) = single {
            assert_eq!(chain, *s, "{name}");
        }
        outputs.push(got.bf16);
    }
    // the order case: in reverse the BF16 output differs; FP32 partials against BF16 ones
    let p = partials(&x, &cases[7].1, &bounds);
    assert_eq!(fp32_to_bf16_rne(serial(&[p[2], p[1], p[0]])), 0x3F81);
    let p = partials(&x, &cases[8].1, &bounds);
    assert_eq!(serial(&p.iter().map(|&q| widen(fp32_to_bf16_rne(q))).collect::<Vec<_>>()), 0);

    let committed: Vec<(usize, u16)> = outputs.iter().copied().enumerate().collect();
    let (st, o) = statement_of(SMALL, Proj::Down, 3, &x, &rows, &committed);
    assert!(poc::witness(&st, &o).is_ok() && holds(&st, &o));
    prove_verify(&st, &o);
    // one chain's outputs committed
    let chain: Vec<(usize, u16)> = cases.iter().enumerate().map(|(n, c)| (n, c.3.unwrap_or(c.2))).collect();
    let (st, o) = statement_of(SMALL, Proj::Down, 3, &x, &rows, &chain);
    let excluded: Vec<usize> = st.exclusions(&o).unwrap().iter().map(|e| e.0).collect();
    assert_eq!(excluded, cases.iter().enumerate().filter(|c| c.1.3.is_some()).map(|c| c.0).collect::<Vec<_>>());
    assert!(rejected(&st, &o));
    // s = 2 on the same rows: chunks of 192 and 128, its own outputs
    let two = SplitKAir::new(320, cases.len(), 2).unwrap();
    let (_, results) = two.trace::<Val>(&x, &rows.values().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
    let committed: Vec<(usize, u16)> = results.iter().map(|r| r.bf16).enumerate().collect();
    let (st, o) = statement_of(SMALL, Proj::Down, 2, &x, &rows, &committed);
    assert!(poc::witness(&st, &o).is_ok() && holds(&st, &o));
    // the bound cases tell the two s apart: chunk 1 starts at 192 for s = 2
    assert_eq!(results[cases.iter().position(|c| c.0 == "bound at 128").unwrap()].bf16, 0);
}

/// Chunks of one 64-wide K-tile (o_proj of K = 192, s = 3), a random row: the statement holds and
/// the trace's partials are the chains'.
#[test]
fn one_tile_chunks() {
    assert_eq!(splitk::chunks(192, 3).unwrap(), vec![(0, 64), (64, 128), (128, 192)]);
    let x = bf16(5, 192);
    let rows: BTreeMap<usize, Vec<u16>> = [3usize, 40].into_iter().map(|n| (n, bf16(10 + n as u64, 192))).collect();
    let air = SplitKAir::new(192, 2, 3).unwrap();
    let (_, results) = air.trace::<Val>(&x, &rows.values().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
    for (got, w) in results.iter().zip(rows.values()) {
        assert_eq!(got.partials, partials(&x, w, &air.chunks));
    }
    let committed: Vec<(usize, u16)> = rows.keys().copied().zip(results.iter().map(|r| r.bf16)).collect();
    let (st, o) = statement_of(SMALL, Proj::O, 3, &x, &rows, &committed);
    assert!(poc::witness(&st, &o).is_ok() && holds(&st, &o));
}

/// Outside the add's scope: a chunk whose chain ends in +inf (an overflow in its last block FMA;
/// one before it would be lost, as the block FMA takes an infinite accumulator as zero), and a sum
/// below 2^-126. Each such output is excluded on its own; the rest of its statement holds.
#[test]
fn out_of_scope() {
    let x = vec![bf(1.0); 320];
    let big = f32::from_bits(0x7F7F_0000);
    let mut rows = BTreeMap::new();
    let mut w = vec![0u16; 320];
    (w[126], w[127]) = (bf(big), bf(big));
    rows.insert(0, w);
    let mut w = vec![0u16; 320];
    (w[0], w[200]) = (0x0081, 0x8080); // 1.0078125 · 2^-126 - 2^-126 = 2^-133
    rows.insert(1, w);
    let mut w = vec![0u16; 320];
    w[7] = bf(2.0);
    rows.insert(2, w);
    let (st, o) = statement_of(SMALL, Proj::Down, 3, &x, &rows, &[(0, 0x7F80), (1, 0), (2, bf(2.0))]);
    let excluded: Vec<(usize, &str)> = st.exclusions(&o).unwrap().iter().map(|(e, err)| (*e, err.kind())).collect();
    assert_eq!(excluded, vec![(0, "out_of_scope"), (1, "out_of_scope")]);
    assert!(matches!(poc::witness(&st, &o), Err(Error::OutOfScope(_))));
    let (st, o) = statement_of(SMALL, Proj::Down, 3, &x, &rows, &[(2, bf(2.0))]);
    assert!(poc::witness(&st, &o).is_ok());
}

/// Statements with an s that does not fit: none, more chunks than K has 64-wide tiles for after
/// the rounding, split-K on an operation that is no GEMM.
#[test]
fn malformed_splits() {
    let gemm = |splits: usize| Statement { dims: SMALL, splits, ..blank(0, Op::Gemm(Proj::Down, vec![3]), 500, 0, 0) };
    assert!(gemm(1).check().is_ok() && gemm(2).check().is_ok() && gemm(5).check().is_ok());
    for (what, st) in [
        ("no chunk", gemm(0)),
        ("4 chunks of K = 320 (3 after rounding)", gemm(4)),
        ("6 chunks of K = 320", gemm(6)),
        ("split-K SiLU", Statement { splits: 2, ..blank(0, Op::Silu(vec![3]), 500, 0, 0) }),
        ("split-K value projection", Statement { splits: 2, ..blank(0, Op::GemmV(vec![3]), 500, 0, 0) }),
    ] {
        assert!(matches!(st.check(), Err(Error::Statement(_))), "{what}: {:?}", st.check());
        assert!(matches!(st.airs(), Err(Error::Statement(_))), "{what}: AIRs built");
    }
}

// ---------------------------------------------------------------- jobs, cost, security

/// A batch of a job file for the statement, with its witness written to `dir`.
fn batch(dir: &Path, name: &str, op: &str, st: &Statement, openings: &[(Option<usize>, Vec<Value>)]) -> Value {
    let (d, l) = (st.dims, st.layer);
    let r2: serde_json::Map<String, Value> = st.tensors().into_iter().map(|g| (g.name(l), json!(d.r2_index(l, g)))).collect();
    let w: serde_json::Map<String, Value> = st.weights().map(|(w, _)| (w.name(l), json!(d.w_index(l, w)))).into_iter().collect();
    let witness = json!({"elements": openings.iter().map(|(e, o)| json!({"element": e, "openings": o})).collect::<Vec<_>>()});
    std::fs::write(dir.join(format!("{name}.witness.json")), witness.to_string()).unwrap();
    let hex32 = |cv| hex(&cv_bytes(&cv));
    json!({"layer": l, "op": op, "splits": st.splits, "elements": st.op.elements(),
           "roots": {"W": hex32(st.w_root), "Wkey": hex32(st.w_key), "R2": hex32(st.r2_root), "R2key": hex32(st.r2_key)},
           "layout": {"r2_groups": d.r2_groups(), "w_groups": d.w_groups(), "index": {"R2": r2, "W": w}},
           "proof": format!("proofs/{name}.bin"), "witness": format!("{name}.witness.json")})
}

fn write_jobs(dir: &Path, name: &str, batches: &[Value]) -> job::Jobs {
    let dims = json!({"layers": 36, "hidden": 2560, "ffn": 9728, "heads": 32, "kv_heads": 8, "head_dim": 128, "vocab": 151_936, "kv_rows": false});
    let path = dir.join(name);
    std::fs::write(&path, json!({"dims": dims, "tokens": 500, "batches": batches}).to_string()).unwrap();
    job::read_jobs(&path).unwrap()
}

/// A job of a `down_proj` batch with s = 3 and an `o_proj` batch with s = 2 (`"splits"`), and a
/// gate batch of one chain: proven in one bundle and verified; verified with another s, or with
/// none, the bundle is rejected; a prover told another s excludes the outputs where it matters.
#[test]
fn job_with_splits() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("splitk_job_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut batches = vec![];
    let mut wrong_s = vec![];
    for (name, op, s) in [("down", "down_proj", 3), ("o", "o_proj", 2)] {
        let r = vectors().records.iter().find(|r| r.op == op && r.splits == s && r.outputs.iter().any(|o| o.wrong_s != o.gpu)).unwrap();
        let rows: BTreeMap<usize, Vec<u16>> = r.outputs.iter().map(|o| (o.n, r.w(o.n))).collect();
        let st = Statement { splits: s, ..blank(LAYER, Op::Gemm(r.proj(), r.outputs.iter().map(|o| o.n).collect()), 500, 0, 0) };
        let data = Data { r2: vec![r.x(), (0..QWEN3_4B.hidden).map(|n| r.outputs.iter().find(|o| o.n == n).map_or(0, |o| o.gpu)).collect()], rows, r1: vec![], r0: vec![] };
        let c = commit(&st, &data);
        let st = with_roots(&st, &c);
        batches.push(batch(&dir, name, if op == "o_proj" { "o" } else { "down" }, &st, &openings(&st, &c)));
        wrong_s.push(r.outputs.iter().filter(|o| o.wrong_s != o.gpu).map(|o| o.n).collect::<Vec<_>>());
    }
    let st = blank(LAYER, Op::Gemm(Proj::Gate, vec![3, 700]), 500, 0, 0);
    let c = commit(&st, &data(&st));
    let st = with_roots(&st, &c);
    batches.push(batch(&dir, "gate", "gate", &st, &openings(&st, &c)));

    let jobs = write_jobs(&dir, "prove.json", &batches);
    assert_eq!(job::plan(&jobs), vec![vec![0, 1, 2]]);
    let results = job::prove_bundle(&jobs, &dir, &[0, 1, 2]);
    assert!(results.iter().all(|r| r["ok"] == json!(true) && r["excluded"] == json!([])), "{results:?}");
    let verified = job::verify_bundle(&jobs, &dir, &[0, 1, 2]);
    assert!(verified.iter().all(|r| r["ok"] == json!(true)), "{verified:?}");
    // the verifier's s for the down batch: another one, or none
    for (what, splits) in [("s = 2", json!(2)), ("no s", Value::Null)] {
        let mut other = batches.clone();
        other[0]["splits"] = splits;
        let verified = job::verify_bundle(&write_jobs(&dir, "verify.json", &other), &dir, &[0, 1, 2]);
        let kinds: Vec<&str> = verified.iter().map(|r| r["error"]["kind"].as_str().unwrap_or("")).collect();
        assert_eq!(kinds, vec!["proof"; 3], "{what}: {verified:?}");
    }
    // a prover given the other s: the outputs where it gives another value are excluded
    let mut other = batches.clone();
    (other[0]["splits"], other[1]["splits"]) = (json!(2), json!(3));
    let checked = job::check_bundle(&write_jobs(&dir, "check.json", &other), &dir, &[0, 1, 2]);
    for (k, wrong) in wrong_s.iter().enumerate() {
        let excluded: Vec<usize> = checked[k]["excluded"].as_array().unwrap().iter().map(|e| e["element"].as_u64().unwrap() as usize).collect();
        assert_eq!(&excluded, wrong, "{checked:?}");
        assert!(checked[k]["excluded"].as_array().unwrap().iter().all(|e| e["kind"] == json!("relation")));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What split-K costs against one chain over K, on the same openings: the same rows and
/// compressions, the add's columns and lookups more on every row.
#[test]
fn cost() {
    let r = vectors().records.iter().find(|r| r.op == "down_proj" && r.splits == 3 && r.outputs.len() == 4).unwrap();
    let (st, _) = statement(r, 3, &gpu_outputs(r));
    let single = Statement { splits: 1, ..st.clone() };
    let ([split_air, _], heights) = st.airs().unwrap();
    let ([chain_air, _], heights_single) = single.airs().unwrap();
    assert_eq!(heights, heights_single);
    let compressions = |st: &Statement| poc_zk::bundle::Bundle { parts: vec![st.clone()] }.compressions().unwrap();
    assert_eq!(compressions(&st), compressions(&single));
    let lookups = |a: &PocAir| p3_lookup::Lookups::<Val>::from_air::<Challenge, _>(a).len();
    let width = |a: &PocAir| p3_air::BaseAir::<Val>::width(a);
    let pre = |a: &PocAir| p3_air::BaseAir::<Val>::preprocessed_width(a);
    assert_eq!((width(&split_air), width(&chain_air)), (NUM_SPLITK_COLS, NUM_HIDDEN_KWALK_COLS));
    println!(
        "{} outputs of down_proj: {} rows (height {}), {} compressions; split-K {} columns, {} preprocessed, {} lookups per row; one chain {}, {}, {}",
        r.outputs.len(),
        r.outputs.len() * r.k / 16,
        heights[0],
        compressions(&st),
        width(&split_air),
        pre(&split_air),
        lookups(&split_air),
        width(&chain_air),
        pre(&chain_air),
        lookups(&chain_air)
    );
    assert_eq!(pre(&split_air), NUM_SPLITK_SCHEDULE_COLS);
    assert!(width(&split_air) > width(&chain_air) && lookups(&split_air) > lookups(&chain_air));
}

/// Proving time and size of split-K against one chain, on 4 `down_proj` outputs (`cost`):
/// cargo test --release --test splitk bench -- --ignored --nocapture
#[test]
#[ignore]
fn bench() {
    let config = stark::hiding_config(HIDDEN_FRI);
    let r = vectors().records.iter().find(|r| r.op == "down_proj" && r.splits == 3 && r.outputs.len() == 4).unwrap();
    for splits in [1, 3, 1, 3] {
        // one chain: its own outputs committed
        let outputs: Vec<(usize, u16)> = r.outputs.iter().map(|o| (o.n, if splits == 1 { o.single } else { o.gpu })).collect();
        let (st, o) = statement(r, splits, &outputs);
        let t = Instant::now();
        let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
        let proving = t.elapsed();
        let t = Instant::now();
        poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
        println!("s = {splits}: prove {proving:.2?}, verify {:.2?}, {} bytes", t.elapsed(), postcard::to_allocvec(&proof).unwrap().len());
    }
}

/// 128 bits proven security for split-K statements at the GEMM caps of `poc/zk.py` (16 `o`, 8
/// `down` outputs) and for one output.
#[test]
fn security() {
    let spread = |n: usize| (0..n).map(|i| i * (QWEN3_4B.hidden / n)).collect::<Vec<usize>>();
    for (proj, s, n) in [(Proj::O, 2, 16), (Proj::Down, 3, 8), (Proj::Down, 2, 8), (Proj::Down, 3, 1)] {
        let st = Statement { splits: s, ..blank(LAYER, Op::Gemm(proj, spread(n)), 500, 0, 0) };
        let (airs, heights) = st.airs().unwrap();
        let (proven, _) = stark::security_hidden_batch(HIDDEN_FRI, &airs, &heights).unwrap();
        println!("{proj:?} s = {s}, {n} outputs, heights {heights:?}: proven {} bits", proven.security_bits());
        assert!(proven.security_bits() >= 128, "{proj:?} s = {s}, {n} outputs");
    }
}

// ---------------------------------------------------------------- the uniqueness check

/// The split-K AIR's honest traces for the uniqueness check (`export.rs`,
/// `research/constraint_uniqueness.py`): an `o_proj` statement with s = 2 and a `down_proj` one
/// with s = 3, two GPU outputs each, so that a chain starting after another output's end is a
/// kind of row too. The AIR writes the outputs' stream (1 + N) and reads the rest.
#[test]
fn export() {
    if std::env::var("POC_ZK_EXPORT").is_err() {
        return;
    }
    for (op, s) in [("o_proj", 2), ("down_proj", 3)] {
        let r = vectors().records.iter().find(|r| r.op == op && r.splits == s && r.outputs.len() >= 2).expect("a record with two outputs");
        let outputs: Vec<(usize, u16)> = gpu_outputs(r).into_iter().take(2).collect();
        let (st, o) = statement(r, s, &outputs);
        let ([air, _], _) = st.airs().unwrap();
        assert!(matches!(air, PocAir::SplitK(_)));
        let [trace, _] = poc::traces(&st, &o).unwrap();
        poc_zk::export::export_trace(&format!("splitk_{op}_s{s}"), &air, &trace, "commitment data words", &[1 + outputs.len()], None);
    }
}
