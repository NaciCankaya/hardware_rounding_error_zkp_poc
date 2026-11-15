//! FlashAttention's scores and value blocks on every input: the edge-case vectors of
//! `fa2_vectors.json`, written by `gen_fa2_vectors.py` with the PoC's references on the
//! emulator (scores over the whole BF16 range; value blocks that are the first, continue or
//! rescale, full and partial, with accumulators that are ±0, subnormal, ±inf or NaN, committed
//! or from O_in · r, r of every class, operands of every class). The witness reproduces every
//! accumulator and result, the AIRs accept them and proofs of them verify; a wrong output, an
//! accumulator decoded in another case than `fp32_parts`', a block that skips its rescale or
//! starts from another accumulator, a product of a key above m, and a score's chain that
//! starts from another value or starts again are rejected; two NaN operands of the rescale are
//! out of scope.
//!
//! A statement holds the value blocks of one m, block c on head c (each head its own KV head),
//! or a group of scores, query row on head 0 and key row c at position c.

mod common;

use std::sync::OnceLock;
use std::time::Instant;

use common::*;
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::air::{BlockFmaCols, NFMA, NUM_COLS};
use poc_zk::align::{self, SHIFT_ACC, SHIFT_PROD};
use poc_zk::cols::{view, view_mut};
use poc_zk::fa2::{NUM_VALUE_COLS, ValueCols, score_air};
use poc_zk::hidden::{NUM_SCORE_COLS, ScoreCols, fill_halves};
use poc_zk::plan::Opened;
use poc_zk::poc::{self, Dims, Error, Op, Statement, Token, ValueUses};
use poc_zk::stark::{self, HIDDEN_FRI, Val};
use poc_zk::witness::{self, BlockFmaInput};
use poc_zk::{max_exponent, normalise, product, range};
use serde::Deserialize;

/// A model of one layer with 32 heads of 128 values, each its own KV head.
const DIMS: Dims = Dims { layers: 1, hidden: 128, ffn: 128, heads: 32, kv_heads: 32, head_dim: 128, vocab: 128, kv_rows: false };
const D: usize = 128;
/// Value blocks per statement (`poc/zk.py`'s cap).
const PER_STATEMENT: usize = 8;

#[derive(Deserialize)]
struct Vectors {
    d: usize,
    scores: Vec<ScoreGroup>,
    values: Vec<Block>,
    out_of_scope: Vec<Block>,
}

/// A query row and key rows, each with the accumulator after every block FMA, hex.
#[derive(Deserialize)]
struct ScoreGroup {
    name: String,
    q: String,
    cases: Vec<ScoreCase>,
}

#[derive(Deserialize)]
struct ScoreCase {
    name: String,
    k: String,
    states: String,
}

/// Block b of m keys: its inputs and acc[b], hex.
#[derive(Deserialize)]
struct Block {
    name: String,
    m: usize,
    b: usize,
    o_in: Option<String>,
    r: Option<u32>,
    p: String,
    v: Vec<String>,
    acc: String,
}

impl Block {
    fn o_in(&self) -> Option<Vec<u32>> {
        self.o_in.as_deref().map(hex32)
    }

    fn v(&self) -> Vec<Vec<u16>> {
        self.v.iter().map(|r| hex16(r)).collect()
    }

    fn acc(&self) -> Vec<u32> {
        hex32(&self.acc)
    }

    /// Its input to the block FMA of dimension d: the accumulator and the 16 operand pairs.
    fn fma_input(&self, acc: u32, d: usize) -> BlockFmaInput {
        let (p, v) = (hex16(&self.p), self.v());
        let (mut a, mut b) = ([0; NFMA], [0; NFMA]);
        for i in 0..p.len() {
            (a[i], b[i]) = (p[i], v[i][d]);
        }
        BlockFmaInput { acc, a, b }
    }
}

fn vectors() -> &'static Vectors {
    static V: OnceLock<Vectors> = OnceLock::new();
    V.get_or_init(|| {
        let v: Vectors = serde_json::from_str(include_str!("fa2_vectors.json")).unwrap();
        assert_eq!(v.d, D);
        v
    })
}

fn block(name: &str) -> &'static Block {
    vectors().values.iter().find(|b| b.name == name).unwrap_or_else(|| panic!("no block {name:?}"))
}

fn u(x: Val) -> u64 {
    x.as_canonical_u64()
}

fn check(st: &Statement, traces: Vec<RowMajorMatrix<Val>>) -> (Vec<Vec<usize>>, bool) {
    stark::check_batch(&st.airs().unwrap().0, traces, &[vec![], vec![]])
}

fn rejected(st: &Statement, o: &Opened) -> bool {
    let (rows, balanced) = check(st, poc::traces(st, o).unwrap().to_vec());
    !balanced || rows.iter().any(|r| !r.is_empty())
}

/// The token whose query row has m keys.
fn token(m: usize) -> Token {
    Token { tokens: m + 2, t: m - 1, ctx: 0, cos: vec![0; D], sin: vec![0; D], layer0: false }
}

// ---------------------------------------------------------------- statements

/// The statement of value blocks of m keys, block c on head c, with these committed outputs,
/// and its openings.
fn value_statement(blocks: &[&Block], outputs: &[Vec<u32>]) -> (Statement, Opened) {
    let elements = blocks.iter().enumerate().map(|(h, blk)| vec![h, blk.b]).collect();
    let st = Statement { token: token(blocks[0].m), ..statement(DIMS, Op::Fa2Value, Some(0), elements) };
    let uses = st.uses();
    let mut data = Data::random(st.layouts(), &uses.concat());
    for ((u, (e, blk)), out) in uses.iter().zip(st.elements.iter().zip(blocks)).zip(outputs) {
        let vu = ValueUses::of(u, &value_block(&st, e), D);
        data.set(vu.p, &hex16(&blk.p));
        for (u, row) in vu.v.iter().zip(blk.v()) {
            data.set(u, &row);
        }
        if let Some((u, o_in)) = vu.o_in.zip(blk.o_in()) {
            data.set32(u, &o_in);
        }
        if let Some((u, r)) = vu.r.zip(blk.r) {
            data.set32(u, &[r]);
        }
        data.set32(vu.acc, out);
    }
    opened(&st, &data)
}

/// The value blocks in statements: by m, at most `PER_STATEMENT` each.
fn value_statements() -> Vec<Vec<&'static Block>> {
    let mut out: Vec<Vec<&Block>> = vec![];
    for blk in &vectors().values {
        match out.iter_mut().find(|s| s[0].m == blk.m && s.len() < PER_STATEMENT) {
            Some(s) => s.push(blk),
            None => out.push(vec![blk]),
        }
    }
    out
}

fn outputs(blocks: &[&Block]) -> Vec<Vec<u32>> {
    blocks.iter().map(|b| b.acc()).collect()
}

/// The statement of a group of scores with these committed scores, and its openings.
fn score_statement(g: &ScoreGroup, scores: &[u32]) -> (Statement, Opened) {
    let st = Statement { token: token(98), ..statement(DIMS, Op::Fa2Score, Some(0), (0..g.cases.len()).map(|n| vec![0, n]).collect()) };
    let uses = st.uses();
    let mut data = Data::random(st.layouts(), &uses.concat());
    for ((u, c), &s) in uses.iter().zip(&g.cases).zip(scores) {
        data.set(&u[0], &hex16(&g.q));
        data.set(&u[1], &hex16(&c.k));
        data.set32(&u[2], &[s]);
    }
    opened(&st, &data)
}

fn scores(g: &ScoreGroup) -> Vec<u32> {
    g.cases.iter().map(|c| *hex32(&c.states).last().unwrap()).collect()
}

// ---------------------------------------------------------------- the witness

/// The witness reproduces the emulator: every accumulator of a score's K-walk and every
/// value block's acc[b]; and the blocks' roles are those of `slices.prev_block`.
#[test]
fn vectors_reproduced() {
    for g in &vectors().scores {
        let (q, ks): (Vec<u16>, Vec<Vec<u16>>) = (hex16(&g.q), g.cases.iter().map(|c| hex16(&c.k)).collect());
        let air = score_air(D, &vec![(1, 2); ks.len()]);
        let (trace, results) = air.trace::<Val>(&vec![q.as_slice(); ks.len()], &ks.iter().map(Vec::as_slice).collect::<Vec<_>>());
        for (c, case) in g.cases.iter().enumerate() {
            let states: Vec<u32> = (0..D / NFMA)
                .map(|t| {
                    let r: &ScoreCols<Val> = view(&trace.values[(8 * c + t) * NUM_SCORE_COLS..(8 * c + t + 1) * NUM_SCORE_COLS]);
                    (u(r.out.hi[0]) << 16 | u(r.out.lo[0])) as u32
                })
                .collect();
            assert_eq!((states.clone(), results[c]), (hex32(&case.states), *states.last().unwrap()), "{} / {}", g.name, case.name);
        }
    }
    for blk in &vectors().values {
        let st = Statement { token: token(blk.m), ..statement(DIMS, Op::Fa2Value, Some(0), vec![vec![0, blk.b]]) };
        let vb = value_block(&st, &[0, blk.b]);
        assert_eq!((vb.prev.is_some(), vb.rescale, vb.keys), (blk.o_in.is_some(), blk.r.is_some(), blk.v.len()), "{}: role", blk.name);
        let inputs = (hex16(&blk.p), blk.v(), blk.o_in(), blk.r);
        assert_eq!(value_output(vb, D, &inputs), Ok(blk.acc()), "{}", blk.name);
    }
    println!("{} scores, {} value blocks", vectors().scores.iter().map(|g| g.cases.len()).sum::<usize>(), vectors().values.len());
}

/// Every statement of the vectors holds: the prover's checks pass and the AIRs accept the
/// traces.
#[test]
fn constraints_hold() {
    for g in &vectors().scores {
        let (st, o) = score_statement(g, &scores(g));
        let (traces, _) = poc::witness(&st, &o).unwrap_or_else(|e| panic!("{}: {e}", g.name));
        assert_eq!(check(&st, traces.to_vec()), (vec![vec![], vec![]], true), "{}", g.name);
    }
    for blocks in value_statements() {
        let (st, o) = value_statement(&blocks, &outputs(&blocks));
        let (traces, _) = poc::witness(&st, &o).unwrap_or_else(|e| panic!("m = {}: {e}", blocks[0].m));
        assert_eq!(check(&st, traces.to_vec()), (vec![vec![], vec![]], true), "m = {}", blocks[0].m);
    }
}

/// Proofs of the scores of special patterns and of the first statement of value blocks of
/// each m verify, and not for another committed output.
#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    let g = vectors().scores.iter().find(|g| g.name == "q of special patterns").unwrap();
    let mut statements = vec![(g.name.clone(), score_statement(g, &scores(g)), {
        let mut s = scores(g);
        s[0] ^= 1;
        score_statement(g, &s).0
    })];
    let mut done = vec![];
    for blocks in value_statements() {
        if done.contains(&blocks[0].m) {
            continue;
        }
        done.push(blocks[0].m);
        let mut out = outputs(&blocks);
        out[0][5] ^= 1;
        statements.push((format!("value blocks of m = {}", blocks[0].m), value_statement(&blocks, &outputs(&blocks)), value_statement(&blocks, &out).0));
    }
    for (name, (st, o), other) in statements {
        let t = Instant::now();
        let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
        let proving = t.elapsed();
        poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
        println!("{name}: {} elements, prove {proving:.2?}, proof {:.1} MB", st.elements.len(), postcard::to_allocvec(&proof).unwrap().len() as f64 / 1e6);
        assert!(poc::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "{name}");
    }
}

/// A committed output with a flipped bit has no witness and no accepting traces: a score
/// that overflowed, value blocks on a NaN, infinite or subnormal accumulator, an output of
/// +0 from exact cancellation, ±inf, and the default NaN of inf · 0.
#[test]
fn wrong_outputs_rejected() {
    let g = &vectors().scores[0];
    for bit in [0, 23, 31] {
        let mut s = scores(g);
        s[0] ^= 1 << bit;
        let (st, o) = score_statement(g, &s);
        assert!(matches!(poc::witness(&st, &o), Err(Error::Relation(_))), "{}: bit {bit}", g.name);
        assert!(rejected(&st, &o), "{}: bit {bit}", g.name);
    }
    for name in [
        "continues: O_in NaN",
        "continues: O_in ±inf",
        "continues: O_in subnormal",
        "continues: exact cancellation to +0",
        "continues: O_in near the FP32 maximum, overflow",
        "rescales: r = +0, inf · 0 is the default NaN",
        "rescales: O_in · r subnormal",
    ] {
        let blk = block(name);
        for bit in [0, 22, 31] {
            let mut out = blk.acc();
            out[7] ^= 1 << bit;
            let (st, o) = value_statement(&[blk], &[out]);
            assert!(matches!(poc::witness(&st, &o), Err(Error::Relation(_))), "{name}: bit {bit}");
            assert!(rejected(&st, &o), "{name}: bit {bit}");
        }
    }
}

/// The block FMA's columns for the input with the accumulator decoded as (sign, exp, sig),
/// whatever its pattern: every step after `fp32_parts` follows. Returns the result.
fn fill_decoded(r: &mut BlockFmaCols<Val>, input: &BlockFmaInput, (sign, exp, sig): (i64, i64, i64)) -> u32 {
    let prods: Vec<(i64, i64, i64)> = (0..NFMA).map(|i| product::fill(&mut r.prods[i], input.a[i], input.b[i])).collect();
    let terms: Vec<(i64, i64)> = prods.iter().map(|&(_, e, s)| (e, s)).collect();
    let m = max_exponent::fill(&mut r.max_exponent, (exp, sig), &terms);
    let dist = |e: i64, s: i64| if s != 0 { m - e } else { 0 };
    let mut total = align::fill(&mut r.align_acc, sign, sig, dist(exp, sig), SHIFT_ACC);
    for (i, &(s, e, g)) in prods.iter().enumerate() {
        total += align::fill(&mut r.align_prods[i], s, g, dist(e, g), SHIFT_PROD);
    }
    normalise::fill(&mut r.normalise, total, m)
}

/// A prover that claims another case than the reference's, with the rest of the row made to
/// fit it and the claimed result committed as the output, breaks the one constraint (or
/// range check) that excludes it: the rescale skipped, a continuing block from +0 (with O_in
/// on the bus), the first block from 1.0, a product of a key above m (its two operands), and
/// an accumulator decoded as another class. Disabling that check makes this test fail.
#[test]
fn wrong_cases_rejected() {
    // (block, dimension, what the row claims, the constraints it breaks (0: a range check),
    // the tampering, which returns the claimed result)
    type Tamper = fn(&mut ValueCols<Val>, &Block, usize) -> u32;
    let cases: [(&str, usize, &str, usize, Tamper); 6] = [
        ("rescales", 3, "the accumulator not rescaled", 1, |r, blk, d| witness::fill_row(&mut r.fma, &blk.fma_input(blk.o_in().unwrap()[d], d))),
        ("continues", 6, "a continuing block from +0, not O_in", 1, |r, blk, d| witness::fill_row(&mut r.fma, &blk.fma_input(0, d))),
        ("first block, full", 0, "the first block from 1.0, not +0", 1, |r, blk, d| witness::fill_row(&mut r.fma, &blk.fma_input(0x3F80_0000, d))),
        ("first block, partial: 9 keys", 2, "a product of key 12, above m", 2, |r, blk, d| {
            let mut input = blk.fma_input(0, d);
            (input.a[12], input.b[12]) = (0x3F80, 0x4000);
            witness::fill_row(&mut r.fma, &input)
        }),
        ("continues: O_in NaN", 1, "the NaN 0x7FC00000 as the normal number 1.5 · 2^128", 0, |r, blk, d| {
            assert_eq!(blk.o_in().unwrap()[d], 0x7FC0_0000);
            let a = &mut r.fma.acc_in;
            a.top = Val::ZERO;
            range::fill(&mut a.fp32.above_min, 254);
            a.fp32.below_max = [Val::NEG_ONE]; // 254 - 255 < 0: no limb
            fill_decoded(&mut r.fma, &blk.fma_input(0x7FC0_0000, d), (0, 128, 0xC0_0000))
        }),
        ("continues", 4, "a normal accumulator with the biased exponent 255, a zero term", 1, |r, blk, d| {
            let acc = blk.o_in().unwrap()[d];
            let a = &mut r.fma.acc_in;
            a.top = Val::ONE;
            (a.fp32.above_min, a.fp32.below_max) = ([Val::ZERO], [Val::ZERO]);
            fill_decoded(&mut r.fma, &blk.fma_input(acc, d), ((acc >> 31) as i64, ((acc >> 23) & 0xFF) as i64 - 127, (acc & 0x7F_FFFF) as i64))
        }),
    ];
    let mut wrong = vec![];
    for (name, d, claim, constraints, tamper) in cases {
        let blk = block(name);
        let (st, o) = value_statement(&[blk], &[blk.acc()]);
        let [mut op, _] = poc::traces(&st, &o).unwrap();
        let r: &mut ValueCols<Val> = view_mut(&mut op.values[d * NUM_VALUE_COLS..(d + 1) * NUM_VALUE_COLS]);
        let claimed = tamper(r, blk, d);
        fill_halves(&mut r.out, claimed);
        let mut out = blk.acc();
        out[d] = claimed;
        let (st, o) = value_statement(&[blk], &[out]);
        let [_, open] = poc::traces(&st, &o).unwrap();
        let (failures, buses) = stark::check_batch_failures(&st.airs().unwrap().0, vec![op, open], &[vec![], vec![]]);
        println!("{name}: claims {claim}: {claimed:#010x} (emulator {:#010x}): failing constraints {failures:?}, buses {buses:?}", blk.acc()[d]);
        let ok = if constraints == 0 {
            failures.iter().all(Vec::is_empty) && buses.is_err_and(|e| e.contains("range"))
        } else {
            failures[0].len() == constraints && failures[0].iter().all(|f| f.0 == d) && failures[1].is_empty() && buses.is_ok()
        };
        if !ok {
            wrong.push(claim);
        }
    }
    assert!(wrong.is_empty(), "not rejected as expected: {wrong:?}");
}

/// A score's chain that does not start from +0, or starts again from +0 at MMA 4, with the
/// rest of the chain and the committed score made to fit, breaks the one constraint that
/// excludes it: `start` on the first row, `link` on the row before MMA 4.
#[test]
fn score_chain_rejected() {
    let g = vectors().scores.iter().find(|g| g.name == "q and keys of a layer's range").unwrap();
    let (q, k) = (hex16(&g.q), hex16(&g.cases[0].k));
    let mut wrong = vec![];
    for (from, acc, row, claim) in [(0, 0x3F80_0000, 0, "the chain from 1.0, not +0"), (4, 0, 3, "the chain from +0 again at MMA 4")] {
        let (st, o) = score_statement(g, &scores(g));
        let [mut op, _] = poc::traces(&st, &o).unwrap();
        let mut acc = acc;
        for t in from..D / NFMA {
            let x = NFMA * t..NFMA * (t + 1);
            let (fma, out) = witness::row::<Val>(&BlockFmaInput { acc, a: q[x.clone()].try_into().unwrap(), b: k[x].try_into().unwrap() });
            let r = &mut op.values[t * NUM_SCORE_COLS..(t + 1) * NUM_SCORE_COLS];
            r[..NUM_COLS].copy_from_slice(&fma);
            fill_halves(&mut view_mut::<Val, ScoreCols<Val>>(r).out, out);
            acc = out;
        }
        let mut s = scores(g);
        assert_ne!(s[0], acc, "{claim}: the same score");
        s[0] = acc;
        let (st, o) = score_statement(g, &s);
        let [_, open] = poc::traces(&st, &o).unwrap();
        let (failures, buses) = stark::check_batch_failures(&st.airs().unwrap().0, vec![op, open], &[vec![], vec![]]);
        println!("{claim}: {acc:#010x} (emulator {:#010x}): failing constraints {failures:?}, buses {buses:?}", scores(g)[0]);
        if !(failures[0].len() == 1 && failures[0][0].0 == row && failures[1].is_empty() && buses.is_ok()) {
            wrong.push(claim);
        }
    }
    assert!(wrong.is_empty(), "not rejected as expected: {wrong:?}");
}

/// O_in[d] and r both NaN at a rescaling block are out of scope: no witness, and the element
/// is excluded on its own.
#[test]
fn two_nans_out_of_scope() {
    for blk in &vectors().out_of_scope {
        let normal = block("rescales");
        assert_eq!((blk.m, blk.b), (normal.m, normal.b));
        let (st, o) = value_statement(&[blk, normal], &[blk.acc(), normal.acc()]);
        assert!(matches!(poc::witness(&st, &o), Err(Error::OutOfScope(_))), "{}", blk.name);
        let excluded = st.exclusions(&o).unwrap();
        assert_eq!(excluded.iter().map(|(e, err)| (e.clone(), err.kind())).collect::<Vec<_>>(), vec![(vec![0, blk.b], "out_of_scope")], "{}", blk.name);
    }
}
