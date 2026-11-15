//! FlashAttention's softmax on every input: the running state (`fa2_state`), the probabilities
//! and lane sums (`fa2_soft`) and the final division (`fa2_norm`), on the vectors of
//! `fa2_softmax_vectors.json`, written by `gen_fa2_softmax_vectors.py` with the PoC's
//! `Token.compute` on the emulator (first and later tiles, partial and single-key tiles, equal
//! and infinite scores, a rescale that EX2 flushes to zero and r = 1, the zero maxima of
//! either sign; each lane case, lanes without a key, the rescale of an infinite or negative
//! lane sum, one rounding of fma32; totals of ±0, NaN, ±inf, 2^126 and 2^-126, accumulators of
//! every class), and whole query rows of `fa2_row`. The lane helpers are the PoC's for every m
//! up to 4096; the witness reproduces every output, the AIRs accept them and proofs of them
//! verify. A wrong output, and a prover that claims another case than the reference's, are
//! rejected, each by the one constraint or bus that excludes it; NaN operands, inf − inf, a
//! zero maximum of both signs, a total MUFU.RCP does not take and a conversion that wraps are
//! out of scope.
//!
//! A statement holds elements of one m, element c on head c, or a whole row's on head 0.

mod common;

use std::sync::OnceLock;
use std::time::Instant;

use common::*;
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::cols::view_mut;
use poc_zk::epilogue::{self, fp32_to_bf16_rne};
use poc_zk::fa2::scale_log2;
use poc_zk::fa2_norm::{self, Head, NUM_NORM_COLS, NormAir, NormCols, NormInputs};
use poc_zk::fa2_soft::{Key, Lane, NUM_SOFT_COLS, SoftAir, SoftCols, SoftInputs};
use poc_zk::fa2_state::{BLOCK_ROWS, NUM_STATE_COLS, StateAir, StateCols, StateInputs, Tile};
use poc_zk::fma32;
use poc_zk::fp32;
use poc_zk::hidden::fill_halves;
use poc_zk::layout::{LANES, TILE, Tree, final_block, lane_final_key, lane_prev_key, n_blocks, n_tiles, prev_block};
use poc_zk::mufu_ex2;
use poc_zk::mufu_rcp;
use poc_zk::plan::{Opened, Part, Use, at};
use poc_zk::poc::{self, Dims, Element, Error, NormUses, Op, SoftUses, Statement, Token};
use poc_zk::range;
use poc_zk::stark::{self, Failures, HIDDEN_FRI, Val};
use serde::Deserialize;

/// A model of one layer with 32 heads of 128 values, each its own KV head.
const DIMS: Dims = Dims { layers: 1, hidden: 128, ffn: 128, heads: 32, kv_heads: 32, head_dim: 128, vocab: 128, kv_rows: false };
const D: usize = 128;

#[derive(Deserialize)]
struct Vectors {
    d: usize,
    c: String,
    lanes: Vec<String>,
    states: Vec<StateCase>,
    softs: Vec<SoftCase>,
    norms: Vec<NormCase>,
    rows: Vec<Row>,
    out_of_scope: OutOfScope,
}

/// Tile j of m keys: its scores, prev_max, and (mx, r); hex.
#[derive(Deserialize)]
struct StateCase {
    name: String,
    m: usize,
    j: usize,
    scores: String,
    prev: Option<String>,
    mx: Option<String>,
    r: Option<String>,
}

/// Key n of m keys: s, its tile's (mx, r), l_prev, and the record (p, l); hex.
#[derive(Deserialize)]
struct SoftCase {
    name: String,
    m: usize,
    n: usize,
    lane: String,
    s: String,
    mx: String,
    r: String,
    l_prev: Option<String>,
    p: Option<String>,
    l: Option<String>,
}

/// The final division of m keys: O, the lane sums, and the output row; hex.
#[derive(Deserialize)]
struct NormCase {
    name: String,
    m: usize,
    o: String,
    lanes: Vec<Option<String>>,
    out: Option<String>,
}

/// A query row of m keys (`fa2_row`): every score, state and soft record, the final block's
/// accumulators and the output; hex.
#[derive(Deserialize)]
struct Row {
    m: usize,
    score: String,
    state: String,
    p: String,
    l: String,
    acc: String,
    out: String,
}

#[derive(Deserialize)]
struct OutOfScope {
    states: Vec<StateCase>,
    softs: Vec<SoftCase>,
    norms: Vec<NormCase>,
}

fn vectors() -> &'static Vectors {
    static V: OnceLock<Vectors> = OnceLock::new();
    V.get_or_init(|| {
        let v: Vectors = serde_json::from_str(include_str!("fa2_softmax_vectors.json")).unwrap();
        assert_eq!(v.d, D);
        v
    })
}

fn one32(s: &str) -> u32 {
    hex32(s)[0]
}

fn u(x: Val) -> u64 {
    x.as_canonical_u64()
}

impl StateCase {
    fn state(&self) -> [u32; 2] {
        [one32(self.mx.as_ref().unwrap()), one32(self.r.as_ref().unwrap())]
    }

    fn prev(&self) -> Option<u32> {
        self.prev.as_deref().map(one32)
    }
}

impl SoftCase {
    fn key(&self, h: usize) -> Key {
        Key::new(DIMS.heads, self.m, h, self.n)
    }

    fn inputs(&self, key: &Key) -> SoftInputs {
        SoftInputs { s: one32(&self.s), mx: one32(&self.mx), r: (key.lane == Lane::Rescale).then(|| one32(&self.r)), l_prev: self.l_prev.as_deref().map(one32) }
    }

    fn record(&self) -> (u16, u32) {
        (hex16(self.p.as_ref().unwrap())[0], one32(self.l.as_ref().unwrap()))
    }
}

impl NormCase {
    fn lanes(&self) -> [Option<u32>; LANES] {
        std::array::from_fn(|k| self.lanes[k].as_deref().map(one32))
    }

    fn out(&self) -> Vec<u16> {
        hex16(self.out.as_ref().unwrap())
    }
}

fn state_case(name: &str) -> &'static StateCase {
    vectors().states.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no state case {name:?}"))
}

fn soft_case(name: &str) -> &'static SoftCase {
    vectors().softs.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no soft case {name:?}"))
}

fn norm_case(name: &str) -> &'static NormCase {
    vectors().norms.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no norm case {name:?}"))
}

/// The token whose query row has m keys.
fn token(m: usize) -> Token {
    Token { tokens: m + 2, t: m - 1, ctx: 0, cos: vec![0; D], sin: vec![0; D], layer0: false }
}

fn c() -> u32 {
    scale_log2(D)
}

// ---------------------------------------------------------------- statements

/// The statement of an operation on elements of m keys, with its data: random but what `set`
/// writes for element c.
fn opened_with(op: Op, m: usize, elements: Vec<Element>, set: impl Fn(&mut Data, usize, &[Use])) -> (Statement, Opened) {
    let st = Statement { token: token(m), ..statement(DIMS, op, Some(0), elements) };
    let uses = st.uses();
    let mut data = Data::random(st.layouts(), &uses.concat());
    for (c, u) in uses.iter().enumerate() {
        set(&mut data, c, u);
    }
    opened(&st, &data)
}

/// Tiles of one m, case c on head c, with these committed states.
fn state_statement(cases: &[&StateCase], outputs: &[[u32; 2]]) -> (Statement, Opened) {
    opened_with(Op::Fa2State, cases[0].m, cases.iter().enumerate().map(|(h, c)| vec![h, c.j]).collect(), |data, c, u| {
        data.set32(&u[0], &hex32(&cases[c].scores));
        if let Some(prev) = cases[c].prev() {
            data.set32(&u[1], &[prev]);
        }
        data.set32(u.last().unwrap(), &outputs[c]);
    })
}

/// Keys of one m, case c on head c, with these committed records; each tile's r is written
/// also where it is not read.
fn soft_statement(cases: &[&SoftCase], outputs: &[(u16, u32)]) -> (Statement, Opened) {
    opened_with(Op::Fa2Soft, cases[0].m, cases.iter().enumerate().map(|(h, c)| vec![h, c.n]).collect(), |data, c, u| {
        let (case, key) = (cases[c], cases[c].key(c));
        let su = SoftUses::of(u, &key);
        data.set32(su.s, &[one32(&case.s)]);
        data.set32(su.mx, &[one32(&case.mx)]);
        data.set32(&at(Tree::R2, format!("L0/fa2/{c}/state")).values(key.state() + 1, 1, 0, 0), &[one32(&case.r)]);
        if let Some((u, l)) = su.l_prev.zip(case.l_prev.as_deref()) {
            data.set32(u, &[one32(l)]);
        }
        data.set(su.p, &[outputs[c].0]);
        data.set32(su.l, &[outputs[c].1]);
    })
}

/// Output rows of one m, case c on head c, with these committed outputs.
fn norm_statement(cases: &[&NormCase], outputs: &[Vec<u16>]) -> (Statement, Opened) {
    opened_with(Op::Fa2Norm, cases[0].m, (0..cases.len()).map(|h| vec![h]).collect(), |data, c, u| {
        let nu = NormUses::of(u, &Head::new(DIMS.heads, cases[c].m, c));
        data.set32(nu.o, &hex32(&cases[c].o));
        for (u, l) in nu.lanes.iter().zip(cases[c].lanes()) {
            if let Some((u, l)) = u.zip(l) {
                data.set32(u, &[l]);
            }
        }
        data.set(nu.out, &outputs[c]);
    })
}

/// The cases by m, at most 32 (the heads) each.
fn by_m<T>(cases: &[T], m: impl Fn(&T) -> usize) -> Vec<Vec<&T>> {
    let mut out: Vec<Vec<&T>> = vec![];
    for c in cases {
        match out.iter_mut().find(|s| m(s[0]) == m(c) && s.len() < DIMS.heads) {
            Some(s) => s.push(c),
            None => out.push(vec![c]),
        }
    }
    out
}

/// A row's statements, every element of head 0: its tiles, its keys, its output row.
fn row_statements(row: &Row) -> Vec<(Statement, Opened)> {
    let m = row.m;
    let set = |data: &mut Data, _: usize, _: &[Use]| {
        let fa2 = |g: &str| at(Tree::R2, format!("L0/fa2/0/{g}"));
        let has = |data: &Data, g: &str| data.messages.keys().any(|msg| msg.to_string() == format!("L0/fa2/0/{g}"));
        if has(data, "score") {
            data.set32(&fa2("score").values(0, m, 0, 0), &hex32(&row.score));
        }
        if has(data, "state") {
            data.set32(&fa2("state").values(0, 2 * n_tiles(m), 0, 0), &hex32(&row.state));
        }
        if has(data, "soft") {
            data.set(&fa2("soft").values(0, m, 0, 0), &hex16(&row.p));
            data.set32(&fa2("soft").values(0, m, 0, 0).part(Part::L), &hex32(&row.l));
        }
        if has(data, "acc") {
            data.set32(&fa2("acc").values(D * final_block(m), D, 0, 0), &hex32(&row.acc));
        }
        if data.messages.keys().any(|msg| msg.to_string() == "L0/fa2_out") {
            data.set(&at(Tree::R2, "L0/fa2_out").values(0, D, 0, 0), &hex16(&row.out));
        }
    };
    vec![
        opened_with(Op::Fa2State, m, (0..n_tiles(m)).rev().map(|j| vec![0, j]).collect(), set),
        opened_with(Op::Fa2Soft, m, (0..m).map(|n| vec![0, n]).collect(), set),
        opened_with(Op::Fa2Norm, m, vec![vec![0]], set),
    ]
}

fn check(st: &Statement, o: &Opened) -> (Vec<Vec<usize>>, bool) {
    stark::check_batch(&st.airs().unwrap().0, poc::traces(st, o).unwrap().to_vec(), &[vec![], vec![]])
}

fn rejected(st: &Statement, o: &Opened) -> bool {
    let (rows, balanced) = check(st, o);
    !balanced || rows.iter().any(|r| !r.is_empty())
}

// ---------------------------------------------------------------- the lanes and the witness

/// 64-bit FNV-1a, word by word (the generator's).
fn fnv(words: impl IntoIterator<Item = u64>) -> u64 {
    words.into_iter().fold(0xCBF2_9CE4_8422_2325, |h, w| (h ^ w).wrapping_mul(0x0100_0000_01B3))
}

/// `layout.rs`'s FlashAttention order is `slices.py`'s for every m up to 4096: each key's
/// previous key in its lane, each lane's last key, each block's previous block and the final
/// block, and each key's lane case (`Key::new`); and c is `slices.Dims.scale_log2`.
#[test]
fn order_is_the_pocs() {
    let w = |x: Option<usize>| x.map_or(0, |x| x as u64 + 1);
    for (i, want) in vectors().lanes.iter().enumerate() {
        let m = i + 1;
        let words = (0..m).map(|n| w(lane_prev_key(n, m))).chain((0..LANES).map(|l| w(lane_final_key(l, m)))).chain((0..n_blocks(m)).map(|b| w(prev_block(b, m)))).chain([final_block(m) as u64 + 1]);
        let words = words.chain((0..m).map(|n| Key::new(DIMS.heads, m, 0, n).lane as u64 + 1));
        assert_eq!(format!("{:016x}", fnv(words)), *want, "m = {m}");
    }
    assert_eq!(c(), one32(&vectors().c));
}

/// The witness reproduces the reference: every state, record and output row of the cases and
/// of the rows, the lane cases being the generator's.
#[test]
fn vectors_reproduced() {
    for case in &vectors().states {
        let air = StateAir { c: c(), tiles: vec![Tile::new(DIMS.heads, case.m, 0, case.j)] };
        let scores = hex32(&case.scores);
        let (_, out) = air.trace::<Val>(&[StateInputs { scores: &scores, prev_max: case.prev() }]).unwrap();
        assert_eq!(out[0], case.state(), "{}", case.name);
    }
    for case in &vectors().softs {
        let key = case.key(0);
        assert_eq!(format!("{:?}", key.lane).to_lowercase(), case.lane, "{}", case.name);
        let (_, out) = SoftAir { c: c(), keys: vec![key] }.trace::<Val>(&[case.inputs(&key)]).unwrap();
        assert_eq!(out[0], case.record(), "{}", case.name);
    }
    for case in &vectors().norms {
        let o = hex32(&case.o);
        let air = NormAir { d: D, heads: vec![Head::new(DIMS.heads, case.m, 0)] };
        let (_, out) = air.trace::<Val>(&[NormInputs { o: &o, lanes: case.lanes() }]).unwrap();
        assert_eq!(out[0], case.out(), "{}", case.name);
    }
    println!("{} states, {} records, {} output rows", vectors().states.len(), vectors().softs.len(), vectors().norms.len());
}

/// Every statement of the cases and of the rows holds: the prover's checks pass, the AIRs
/// accept the traces. A row's statements hold every element of its head, which read what the
/// ones before them write: a tile the running max of the one before, a key the lane sum of
/// the key before.
#[test]
fn constraints_hold() {
    let v = vectors();
    let mut statements: Vec<(String, (Statement, Opened))> = vec![];
    for cases in by_m(&v.states, |c| c.m) {
        statements.push((format!("states of m = {}", cases[0].m), state_statement(&cases, &cases.iter().map(|c| c.state()).collect::<Vec<_>>())));
    }
    for cases in by_m(&v.softs, |c| c.m) {
        statements.push((format!("records of m = {}", cases[0].m), soft_statement(&cases, &cases.iter().map(|c| c.record()).collect::<Vec<_>>())));
    }
    for cases in by_m(&v.norms, |c| c.m) {
        statements.push((format!("outputs of m = {}", cases[0].m), norm_statement(&cases, &cases.iter().map(|c| c.out()).collect::<Vec<_>>())));
    }
    for row in &v.rows {
        for (i, st) in row_statements(row).into_iter().enumerate() {
            statements.push((format!("row of m = {}: {}", row.m, ["states", "records", "output"][i]), st));
        }
    }
    for (name, (st, o)) in &statements {
        let (traces, _) = poc::witness(st, o).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]]), (vec![vec![], vec![]], true), "{name}");
    }
    println!("{} statements", statements.len());
}

/// Proofs of a statement of each operation and of a row verify, and not for another committed
/// output.
#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    let v = vectors();
    let states = by_m(&v.states, |c| c.m).into_iter().find(|s| s[0].m == 98).unwrap();
    let softs = by_m(&v.softs, |c| c.m).into_iter().find(|s| s[0].m == 98).unwrap();
    let norms = by_m(&v.norms, |c| c.m).into_iter().find(|s| s[0].m == 98).unwrap();
    let mut out_s: Vec<[u32; 2]> = states.iter().map(|c| c.state()).collect();
    let mut out_p: Vec<(u16, u32)> = softs.iter().map(|c| c.record()).collect();
    let mut out_o: Vec<Vec<u16>> = norms.iter().map(|c| c.out()).collect();
    let statements = [
        ("states", state_statement(&states, &out_s), {
            out_s[0][1] ^= 1;
            state_statement(&states, &out_s).0
        }),
        ("records", soft_statement(&softs, &out_p), {
            out_p[1].1 ^= 1;
            soft_statement(&softs, &out_p).0
        }),
        ("output rows", norm_statement(&norms, &out_o), {
            out_o[2][5] ^= 1;
            norm_statement(&norms, &out_o).0
        }),
    ];
    let row = v.rows.iter().find(|r| r.m == 129).unwrap();
    for (name, (st, o), other) in statements.into_iter().map(|(n, s, o)| (n.to_string(), s, Some(o))).chain(row_statements(row).into_iter().map(|s| ("row of m = 129".into(), s, None))) {
        let t = Instant::now();
        let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
        let proving = t.elapsed();
        poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
        println!("{name}: {:?}, {} elements, prove {proving:.2?}, proof {:.1} MB", st.op, st.elements.len(), postcard::to_allocvec(&proof).unwrap().len() as f64 / 1e6);
        if let Some(other) = other {
            assert!(poc::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "{name}");
        }
    }
}

/// A committed output with a flipped bit has no witness and no accepting traces: a state, a
/// record's p and l, an output row's value.
#[test]
fn wrong_outputs_rejected() {
    for name in ["later tile, its max above prev_max", "+inf score, prev_max finite: r = EX2(-inf) = +0", "first tile, partial: 34 keys"] {
        let case = state_case(name);
        for (i, bit) in [(0, 0), (0, 31), (1, 0), (1, 23)] {
            let mut out = case.state();
            out[i] ^= 1 << bit;
            let (st, o) = state_statement(&[case], &[out]);
            assert!(matches!(poc::witness(&st, &o), Err(Error::Relation(_))), "{name}: {i}, bit {bit}");
            assert!(rejected(&st, &o), "{name}: {i}, bit {bit}");
        }
    }
    for name in ["rescale: lane 0's first key of tile 0", "add: lane 0's second key", "first: s below mx"] {
        let case = soft_case(name);
        for (p, l) in [(1, 0), (0x8000, 0), (0, 1), (0, 1 << 31)] {
            let (mut out_p, mut out_l) = case.record();
            (out_p, out_l) = (out_p ^ p, out_l ^ l);
            let (st, o) = soft_statement(&[case], &[(out_p, out_l)]);
            assert!(matches!(poc::witness(&st, &o), Err(Error::Relation(_))), "{name}: {p:#x}, {l:#x}");
            assert!(rejected(&st, &o), "{name}: {p:#x}, {l:#x}");
        }
    }
    for name in ["all lanes", "total all +0: inv = 1.0", "m = 3: lanes 2 and 3 without a key"] {
        let case = norm_case(name);
        for bit in [0, 15] {
            let mut out = case.out();
            out[9] ^= 1 << bit;
            let (st, o) = norm_statement(&[case], &[out]);
            assert!(matches!(poc::witness(&st, &o), Err(Error::Relation(_))), "{name}: bit {bit}");
            assert!(rejected(&st, &o), "{name}: bit {bit}");
        }
    }
}

/// The out-of-scope inputs: no witness, and the element is excluded on its own beside one
/// that is in scope.
#[test]
fn out_of_scope_excluded() {
    let oos = &vectors().out_of_scope;
    let normal = state_case("later tile, its max above prev_max");
    for case in &oos.states {
        assert_eq!((case.m, case.j), (normal.m, normal.j));
        let (st, o) = state_statement(&[case, normal], &[[0, 0], normal.state()]);
        assert!(matches!(poc::witness(&st, &o), Err(Error::OutOfScope(_))), "{}", case.name);
        let excluded: Vec<(Element, &str)> = st.exclusions(&o).unwrap().iter().map(|(e, err)| (e.clone(), err.kind())).collect();
        assert_eq!(excluded, vec![(vec![0, case.j], "out_of_scope")], "{}", case.name);
    }
    for case in &oos.softs {
        let normal = vectors().softs.iter().find(|c| c.m == case.m).unwrap();
        let (st, o) = soft_statement(&[case, normal], &[(0, 0), normal.record()]);
        assert!(matches!(poc::witness(&st, &o), Err(Error::OutOfScope(_))), "{}", case.name);
        let excluded: Vec<(Element, &str)> = st.exclusions(&o).unwrap().iter().map(|(e, err)| (e.clone(), err.kind())).collect();
        assert_eq!(excluded, vec![(vec![0, case.n], "out_of_scope")], "{}", case.name);
    }
    let normal = norm_case("all lanes");
    for case in &oos.norms {
        let (st, o) = norm_statement(&[case, normal], &[vec![0; D], normal.out()]);
        assert!(matches!(poc::witness(&st, &o), Err(Error::OutOfScope(_))), "{}", case.name);
        let excluded: Vec<(Element, &str)> = st.exclusions(&o).unwrap().iter().map(|(e, err)| (e.clone(), err.kind())).collect();
        assert_eq!(excluded, vec![(vec![0], "out_of_scope")], "{}", case.name);
    }
}

// ---------------------------------------------------------------- forged witnesses

/// What rejects a forged witness: `n` failing constraints, all on `row` of the operation's
/// AIR, the buses balancing; or no failing constraint and the bus `name` not balancing.
#[derive(Clone, Copy, Debug)]
enum Rejection {
    Constraints(usize, usize),
    Bus(&'static str),
}

fn rejected_as(st: &Statement, op: RowMajorMatrix<Val>, committed: &Opened, want: Rejection) -> Result<(), String> {
    let [_, open] = poc::traces(st, committed).unwrap();
    let (failures, buses): (Failures, _) = stark::check_batch_failures(&st.airs().unwrap().0, vec![op, open], &[vec![], vec![]]);
    let ok = match want {
        Rejection::Constraints(n, row) => failures[0].len() == n && failures[0].iter().all(|f| f.0 == row) && failures[1].is_empty() && buses.is_ok(),
        Rejection::Bus(name) => failures.iter().all(Vec::is_empty) && buses.as_ref().is_err_and(|e| e == name),
    };
    if ok { Ok(()) } else { Err(format!("failing constraints {failures:?}, buses {buses:?}")) }
}

fn row_of<C>(op: &mut RowMajorMatrix<Val>, width: usize, t: usize) -> &mut C {
    view_mut(&mut op.values[t * width..(t + 1) * width])
}

/// Range-check limbs [0, x / 2^16] of a negative x: the equality holds, the lookup of the high
/// limb does not.
fn negative_limbs(x: i64) -> [Val; 2] {
    [Val::ZERO, poc_zk::gadgets::fill::fe::<Val>(x) * Val::from_u32(1 << 16).inverse()]
}

/// Y + k of a MUFU interpolator whose C0 a prover takes 4k larger (its sum then k·2^16
/// larger), as a lookup that does not count could: the y limbs of Y − 2^23.
fn bump(c0: &mut Val, y: &mut [Val; 2], k: u32) {
    *c0 += Val::from_u32(4 * k);
    let value = u(y[0]) + (u(y[1]) << 16) + u64::from(k);
    range::fill(y, value as i64);
}

/// A prover that claims another tile's maximum, operand order or rescale factor than the
/// reference's, with the rest of the trace made to fit it and the claim committed, is rejected
/// by the one check that excludes it: a picked score that is not the claimed maximum; a tile
/// without a pick; a score above the claimed maximum (`eval_at_most`'s range check); prev_max
/// taken where it is not greater (`eval_max`'s range check); a score of another tile, picked
/// in its own block or written into this one's (its score on the bus); an EX2 coefficient off
/// its ROM entry where r reads it (the ROM's bus); r read from the first tile's EX2, whose
/// lookup does not count; another max on the tail row than the block's (the max the same on
/// every row); a pick where no key is; picks that do not start at row 0's pick, or jump; mx
/// another than the first tile's max, or than max(mx, prev_max); r from another prev_max, from
/// mx not negated, from 2c, from EX2 of another argument than the product, or another than
/// EX2's result. Disabling that check makes this test fail.
#[test]
fn state_forgeries_rejected() {
    let later = state_case("later tile, its max above prev_max");
    let (s, prev) = (hex32(&later.scores), later.prev());
    let mut by_key: Vec<usize> = (0..s.len()).collect();
    by_key.sort_by_key(|&i| std::cmp::Reverse(fp32::order_key_of(s[i]).unwrap()));
    let (top, second) = (by_key[0], by_key[1]);
    let largest = hex32(&state_case("the largest scores").scores)[0];
    // the tile's max replaced on every row of block 0 and the tail recomputed from it; a score
    // above it is left as the max on its row
    let with_max = |op: &mut RowMajorMatrix<Val>, air: &StateAir, max: u32| -> [u32; 2] {
        let mut state = [0; 2];
        for i in 0..BLOCK_ROWS {
            let score = s.get(i).copied().filter(|&x| fp32::order_key_of(x).unwrap() <= fp32::order_key_of(max).unwrap()).unwrap_or(max);
            state = air.fill_row(row_of::<StateCols<Val>>(op, NUM_STATE_COLS, i), score, max, prev.filter(|_| i == TILE)).unwrap().0;
        }
        state
    };
    let picks = |op: &mut RowMajorMatrix<Val>, at: Option<usize>| {
        for i in 0..BLOCK_ROWS {
            let row: &mut StateCols<Val> = row_of(op, NUM_STATE_COLS, i);
            (row.pick, row.picks) = (Val::from_bool(Some(i) == at), Val::from_bool(at.is_some_and(|a| i >= a)));
        }
    };
    // the tail row's r on these operands: prev_max + neg (−mx's pattern), times c, through EX2
    // of the product moved by `arg`, moved by `off`; with mx
    let chain = |op: &mut RowMajorMatrix<Val>, mx: u32, a: u32, neg: u32, c: u32, arg: u32, off: u32| -> [u32; 2] {
        let row: &mut StateCols<Val> = row_of(op, NUM_STATE_COLS, TILE);
        row.mx = Val::from_u32(mx);
        fill_halves(&mut row.mx_halves, mx);
        let diff = fp32::fill_signed_add(&mut row.diff, a, neg).unwrap();
        let x = fp32::fill_mul(&mut row.scale, diff, c).unwrap();
        let r = mufu_ex2::fill(&mut row.ex2, x + arg).unwrap().0 + off;
        row.r = Val::from_u32(r);
        fill_halves(&mut row.r_halves, r);
        [mx, r]
    };
    let (t, p, sign) = (s[top], prev.unwrap(), 1 << 31);
    type Forge<'a> = Box<dyn Fn(&mut RowMajorMatrix<Val>, &StateAir) -> [u32; 2] + 'a>;
    let neg0 = "-0 max, +0 prev_max: max keeps -0 (operand order), r = 1";
    let cases: Vec<(&str, Vec<&str>, Rejection, Forge)> = vec![
        ("a maximum above every score, picked at the max's row", vec![&later.name], Rejection::Constraints(1, top), Box::new(|op, air| with_max(op, air, s[top] + 1))),
        (
            "a maximum above every score, no pick",
            vec![&later.name],
            Rejection::Constraints(1, TILE),
            Box::new(|op, air| {
                picks(op, None);
                with_max(op, air, s[top] + 1)
            }),
        ),
        (
            "the second largest score as the maximum",
            vec![&later.name],
            Rejection::Bus("range 0..2^16"),
            Box::new(|op, air| {
                let state = with_max(op, air, s[second]);
                picks(op, Some(second));
                let row: &mut StateCols<Val> = row_of(op, NUM_STATE_COLS, top);
                fp32::fill_order(&mut row.score, s[top]).unwrap();
                row.at_most = negative_limbs(fp32::order_key_of(s[second]).unwrap() - fp32::order_key_of(s[top]).unwrap() - i64::from((s[top] ^ s[second]) >> 31));
                state
            }),
        ),
        (
            "prev_max = +0 taken over the tile's -0: max's operands swapped",
            vec![neg0],
            Rejection::Bus("range 0..2^16"),
            Box::new(|op, air| {
                let row: &mut StateCols<Val> = row_of(op, NUM_STATE_COLS, TILE);
                (row.max.gt, row.max.slack) = (Val::ONE, negative_limbs(-1));
                let mx = 0;
                row.mx = Val::from_u32(mx);
                fill_halves(&mut row.mx_halves, mx);
                let diff = fp32::fill_signed_add(&mut row.diff, 0, mx ^ (1 << 31)).unwrap();
                let (r, _) = mufu_ex2::fill(&mut row.ex2, fp32::fill_mul(&mut row.scale, diff, air.c).unwrap()).unwrap();
                [mx, r]
            }),
        ),
        (
            "another tile's score as the maximum, its pick in its own block",
            vec![&later.name, "the largest scores"],
            Rejection::Constraints(1, TILE),
            Box::new(|op, air| {
                picks(op, None);
                with_max(op, air, largest)
            }),
        ),
        (
            "another tile's score as the maximum, written into this tile's row 0",
            vec![&later.name, "the largest scores"],
            Rejection::Bus("commitment data words"),
            Box::new(|op, air| {
                let state = with_max(op, air, largest);
                picks(op, Some(0));
                air.fill_row(row_of::<StateCols<Val>>(op, NUM_STATE_COLS, 0), largest, largest, None).unwrap();
                state
            }),
        ),
        (
            "r from an EX2 coefficient off its ROM entry",
            vec![&later.name],
            Rejection::Bus("MUFU.EX2 ROM"),
            Box::new(|op, _| {
                let row: &mut StateCols<Val> = row_of(op, NUM_STATE_COLS, TILE);
                bump(&mut row.ex2.c0, &mut row.ex2.y, 1);
                let r = u(row.r) as u32 + 1;
                row.r = Val::from_u32(r);
                fill_halves(&mut row.r_halves, r);
                [u(row.mx) as u32, r]
            }),
        ),
        (
            "r read from the first tile's EX2, whose lookup does not count",
            vec!["first tile, partial: 34 keys"],
            Rejection::Constraints(1, TILE),
            Box::new(|op, _| {
                let row: &mut StateCols<Val> = row_of(op, NUM_STATE_COLS, TILE);
                let r = 0x3F80_0000; // the idle EX2's result, EX2(+0)
                row.r = Val::from_u32(r);
                fill_halves(&mut row.r_halves, r);
                [u(row.mx) as u32, r]
            }),
        ),
        (
            "a maximum above every score on the tail row only",
            vec![&later.name],
            Rejection::Constraints(1, TILE - 1),
            Box::new(|op, air| air.fill_row(row_of::<StateCols<Val>>(op, NUM_STATE_COLS, TILE), t + 1, t + 1, prev).unwrap().0),
        ),
        (
            "a maximum above every score, picked on the tail row",
            vec![&later.name],
            Rejection::Constraints(1, TILE),
            Box::new(|op, air| {
                let state = with_max(op, air, t + 1);
                picks(op, None);
                let tail: &mut StateCols<Val> = row_of(op, NUM_STATE_COLS, TILE);
                (tail.pick, tail.picks) = (Val::ONE, Val::ONE);
                state
            }),
        ),
        (
            "a maximum above every score, picks of 1 from row 0 without a pick",
            vec![&later.name],
            Rejection::Constraints(1, 0),
            Box::new(|op, air| {
                let state = with_max(op, air, t + 1);
                picks(op, Some(0));
                row_of::<StateCols<Val>>(op, NUM_STATE_COLS, 0).pick = Val::ZERO;
                state
            }),
        ),
        (
            "a maximum above every score, picks jumping to 1 after row 5 without a pick",
            vec![&later.name],
            Rejection::Constraints(1, 5),
            Box::new(|op, air| {
                let state = with_max(op, air, t + 1);
                picks(op, Some(6));
                row_of::<StateCols<Val>>(op, NUM_STATE_COLS, 6).pick = Val::ZERO;
                state
            }),
        ),
        (
            "mx of the first tile above its max",
            vec!["first tile, partial: 34 keys"],
            Rejection::Constraints(1, TILE),
            Box::new(|op, _| {
                let row: &mut StateCols<Val> = row_of(op, NUM_STATE_COLS, TILE);
                let mx = u(row.mx) as u32 + 1;
                row.mx = Val::from_u32(mx);
                fill_halves(&mut row.mx_halves, mx);
                [mx, 0]
            }),
        ),
        ("mx = prev_max, below the tile's max", vec![&later.name], Rejection::Constraints(1, TILE), Box::new(|op, _| chain(op, p, p, p ^ sign, c(), 0, 0))),
        ("r from the tile's max as prev_max", vec![&later.name], Rejection::Constraints(1, TILE), Box::new(|op, _| chain(op, t, t, t ^ sign, c(), 0, 0))),
        ("r from mx not negated", vec![&later.name], Rejection::Constraints(1, TILE), Box::new(|op, _| chain(op, t, p, t, c(), 0, 0))),
        ("r from 2c", vec![&later.name], Rejection::Constraints(1, TILE), Box::new(|op, _| chain(op, t, p, t ^ sign, c() + (1 << 23), 0, 0))),
        ("r from EX2 of another argument than the product", vec![&later.name], Rejection::Constraints(1, TILE), Box::new(|op, _| chain(op, t, p, t ^ sign, c(), 1 << 20, 0))),
        ("r another than EX2's result", vec![&later.name], Rejection::Constraints(1, TILE), Box::new(|op, _| chain(op, t, p, t ^ sign, c(), 0, 1))),
    ];
    let mut wrong = vec![];
    for (claim, names, want, forge) in cases {
        let cases: Vec<&StateCase> = names.iter().map(|n| state_case(n)).collect();
        let honest: Vec<[u32; 2]> = cases.iter().map(|c| c.state()).collect();
        let (st, o) = state_statement(&cases, &honest);
        let [mut op, _] = poc::traces(&st, &o).unwrap();
        let air = StateAir { c: c(), tiles: cases.iter().enumerate().map(|(h, k)| Tile::new(DIMS.heads, k.m, h, k.j)).collect() };
        let claimed = forge(&mut op, &air);
        let segments: Vec<usize> = air
            .tiles
            .iter()
            .enumerate()
            .filter(|(_, t)| t.rescale)
            .map(|(c, _)| u(row_of::<StateCols<Val>>(&mut op, NUM_STATE_COLS, BLOCK_ROWS * c + TILE).ex2.s[0]) as usize)
            .collect();
        recount::<StateCols<Val>>(&mut op, NUM_STATE_COLS, |r| &mut r.rom_count, segments);
        assert_ne!(claimed, honest[0], "{claim}: the honest state");
        let (st, committed) = state_statement(&cases, &[&[claimed][..], &honest[1..]].concat());
        match rejected_as(&st, op, &committed, want) {
            Ok(()) => println!("{claim}: {claimed:08x?} (reference {:08x?}): rejected as {want:?}", honest[0]),
            Err(e) => wrong.push(format!("{claim}: {e}")),
        }
    }
    assert!(wrong.is_empty(), "not rejected as expected: {wrong:#?}");
}

/// A key's lane sum by another case's step than its own (each of the three as each other), or
/// from the record's BF16 p, with that step's instance filled and the claim committed, breaks
/// the one constraint that excludes it: l = its case's step, the step's addend = the FP32 p.
/// p from an EX2 coefficient off its ROM entry is rejected by the ROM's bus; on a padding row,
/// whose lookup does not count and whose result nothing reads, the same coefficient is
/// accepted. p from 2c in mx · c or in the fma, from F32(mx · c) not negated, from EX2 of
/// another argument than the fma, or another than EX2's result, breaks the constraint that
/// binds that operand. Disabling that check makes this test fail.
#[test]
fn soft_forgeries_rejected() {
    let names = ["first: s below mx", "rescale: lane 0's first key of tile 0", "add: lane 0's second key"];
    let cases: Vec<&SoftCase> = names.iter().map(|n| soft_case(n)).collect();
    let keys: Vec<Key> = cases.iter().enumerate().map(|(h, k)| k.key(h)).collect();
    assert_eq!(keys.iter().map(|k| k.lane).collect::<Vec<_>>(), [Lane::First, Lane::Rescale, Lane::Add]);
    let honest: Vec<(u16, u32)> = cases.iter().map(|k| k.record()).collect();
    // a lane case's step on (l_prev, r, p), its instance filled
    let step = |row: &mut SoftCols<Val>, lane: Lane, l_prev: u32, r: u32, p: u32| match lane {
        Lane::First => p,
        Lane::Rescale => fma32::fill(&mut row.rescaled, l_prev, r, p).unwrap(),
        Lane::Add => fp32::fill_signed_add(&mut row.sum, l_prev, p).unwrap(),
    };
    type Forge = Box<dyn Fn(&mut SoftCols<Val>) -> (u16, u32)>;
    let mut forgeries: Vec<(usize, String, Option<Rejection>, Forge)> = vec![];
    for (c, key) in keys.iter().enumerate() {
        // l_prev (1.0 for the first key, which has none) and its tile's r (0.5 where it is unread)
        let l_prev = cases[c].l_prev.as_deref().map_or(0x3F80_0000, one32);
        let r = if key.lane == Lane::Rescale { one32(&cases[c].r) } else { 0x3F00_0000 };
        for other in [Lane::First, Lane::Rescale, Lane::Add].into_iter().filter(|&l| l != key.lane) {
            let forge: Forge = Box::new(move |row| {
                let p = u(row.p) as u32;
                (fp32_to_bf16_rne(p), step(row, other, l_prev, r, p))
            });
            forgeries.push((c, format!("{:?} key's l by {other:?}'s step", key.lane), Some(Rejection::Constraints(1, c)), forge));
        }
        if key.lane != Lane::First {
            let lane = key.lane;
            forgeries.push((
                c,
                format!("{lane:?} key's l from the record's BF16 p"),
                Some(Rejection::Constraints(1, c)),
                Box::new(move |row| {
                    let pb = fp32_to_bf16_rne(u(row.p) as u32);
                    (pb, step(row, lane, l_prev, r, u32::from(pb) << 16))
                }),
            ));
        }
    }
    let l_prev = one32(cases[2].l_prev.as_ref().unwrap());
    // the add key's record from p = EX2(fma32(s, c_fma, ±F32(mx · c_mul)) + arg) + off
    let (s2, mx2) = (one32(&cases[2].s), one32(&cases[2].mx));
    let prob = move |row: &mut SoftCols<Val>, c_mul: u32, c_fma: u32, negate: bool, arg: u32, off: u32| {
        let mc = fp32::fill_mul(&mut row.scale, mx2, c_mul).unwrap();
        let x = fma32::fill(&mut row.arg, s2, c_fma, if negate { mc ^ (1 << 31) } else { mc }).unwrap();
        let p = mufu_ex2::fill(&mut row.ex2, x + arg).unwrap().0 + off;
        row.p = Val::from_u32(p);
        (epilogue::fill(&mut row.cast, p), step(row, Lane::Add, l_prev, 0, p))
    };
    let two_c = c() + (1 << 23);
    for (claim, c_mul, c_fma, negate, arg, off) in [
        ("p from 2c in mx · c", two_c, c(), true, 0, 0),
        ("p from 2c in the fma", c(), two_c, true, 0, 0),
        ("p from F32(mx · c) not negated", c(), c(), false, 0, 0),
        ("p from EX2 of another argument than the fma", c(), c(), true, 1 << 20, 0),
        ("p another than EX2's result", c(), c(), true, 0, 1 << 16),
    ] {
        forgeries.push((2, claim.into(), Some(Rejection::Constraints(1, 2)), Box::new(move |row| prob(row, c_mul, c_fma, negate, arg, off))));
    }
    forgeries.push((
        2,
        "p from an EX2 coefficient off its ROM entry".into(),
        Some(Rejection::Bus("MUFU.EX2 ROM")),
        Box::new(move |row| {
            // 2^8 units of p, enough to change l
            bump(&mut row.ex2.c0, &mut row.ex2.y, 1 << 8);
            let p = u(row.p) as u32 + (1 << 8);
            row.p = Val::from_u32(p);
            (epilogue::fill(&mut row.cast, p), step(row, Lane::Add, l_prev, 0, p))
        }),
    ));
    forgeries.push((
        keys.len(),
        "a padding row's EX2 coefficient off its ROM entry".into(),
        None,
        Box::new(|row| {
            bump(&mut row.ex2.c0, &mut row.ex2.y, 1);
            (0, 0)
        }),
    ));
    let mut wrong = vec![];
    for (c, claim, want, forge) in forgeries {
        let (st, o) = soft_statement(&cases, &honest);
        let [mut op, _] = poc::traces(&st, &o).unwrap();
        let row: &mut SoftCols<Val> = row_of(&mut op, NUM_SOFT_COLS, c);
        let (p, l) = forge(row);
        let mut outputs = honest.clone();
        if c < keys.len() {
            row.l = Val::from_u32(l);
            fill_halves(&mut row.l_halves, l);
            outputs[c] = (p, l);
            assert_ne!(outputs[c], honest[c], "{claim}: the honest record");
        }
        let segments: Vec<usize> = (0..keys.len()).map(|k| u(row_of::<SoftCols<Val>>(&mut op, NUM_SOFT_COLS, k).ex2.s[0]) as usize).collect();
        recount::<SoftCols<Val>>(&mut op, NUM_SOFT_COLS, |r| &mut r.rom_count, segments);
        let (st, committed) = soft_statement(&cases, &outputs);
        let verdict = match want {
            Some(want) => rejected_as(&st, op, &committed, want).map(|_| format!("rejected as {want:?}")),
            None => {
                let [_, open] = poc::traces(&st, &committed).unwrap();
                let checked = stark::check_batch(&st.airs().unwrap().0, vec![op, open], &[vec![], vec![]]);
                if checked == (vec![vec![], vec![]], true) { Ok("accepted".into()) } else { Err(format!("{checked:?}")) }
            }
        };
        match verdict {
            Ok(v) => println!("{claim}: {:08x?} (reference {:08x?}): {v}", outputs.get(c), honest.get(c)),
            Err(e) => wrong.push(format!("{claim}: {e}")),
        }
    }
    assert!(wrong.is_empty(), "not rejected as expected: {wrong:#?}");
}

/// A prover that claims inv = 1.0 for a total that is not ±0 or NaN, or MUFU.RCP of a zero
/// total, adds the lanes in another order, gives a lane without a key a sum, takes an RCP
/// coefficient off its ROM entry, reads the RCP result where its lookup does not count,
/// divides by MUFU.RCP of another value than the total, adds another value than a lane pair's
/// sum into it, or takes another recip than MUFU.RCP's result, with the rest of the trace made
/// to fit and the outputs committed, is rejected by the one check that excludes it: `one`'s
/// equation; the lane sums' names on the bus; a missing lane's +0; the ROM's bus; inv's
/// selection; RCP's input; the total's operands; recip. Disabling that check makes this test
/// fail.
#[test]
fn norm_forgeries_rejected() {
    type Forge = fn(&mut NormCols<Val>, &NormCase) -> u32;
    // inv = MUFU.RCP of a total of these operands, as the tail row computes it
    fn rcp_of(row: &mut NormCols<Val>, a: u32, b: u32) -> u32 {
        let total = fp32::fill_signed_add(&mut row.total, a, b).unwrap();
        let inv = mufu_rcp::fill(&mut row.rcp, total).unwrap().0;
        (row.recip, row.inv) = (Val::from_u32(inv), Val::from_u32(inv));
        inv
    }
    let cases: [(&str, &str, Rejection, Forge); 10] = [
        ("inv = 1.0 for a total of 8.5", "all lanes", Rejection::Constraints(1, D), |row, _| {
            (row.one, row.inv) = (Val::ONE, Val::from_u32(fa2_norm::ONE));
            fa2_norm::ONE
        }),
        ("MUFU.RCP(+0) = +inf for a zero total", "total all +0: inv = 1.0", Rejection::Constraints(1, D), |row, _| {
            (row.one, row.inv) = (Val::ZERO, row.recip);
            u(row.recip) as u32
        }),
        ("(l_0 + l_1) + (l_2 + l_3)", "the adds' order matters: (1 + 2^-30) + (-1 + 0) = +0", Rejection::Bus("commitment data words"), |row, case| {
            let l = case.lanes().map(Option::unwrap);
            fa2_norm::fill_tail(row, [l[0], l[2], l[1], l[3]]).unwrap().0
        }),
        ("a sum for lane 2, which has no key", "m = 3: lanes 2 and 3 without a key", Rejection::Constraints(1, D), |row, case| {
            let l = case.lanes();
            fa2_norm::fill_tail(row, [l[0].unwrap(), l[1].unwrap(), 0x3F80_0000, 0]).unwrap().0
        }),
        ("inv from an RCP coefficient off its ROM entry", "all lanes", Rejection::Bus("MUFU.RCP ROM"), |row, _| {
            // 2^16 units of Y, enough to change the BF16 outputs
            bump(&mut row.rcp.c0, &mut row.rcp.y, 1 << 16);
            let out_min = u(row.rcp.out_min[0]) + (u(row.rcp.out_min[1]) << 16) + (1 << 16);
            range::fill(&mut row.rcp.out_min, out_min as i64);
            let inv = u(row.recip) as u32 + (1 << 16);
            (row.recip, row.inv) = (Val::from_u32(inv), Val::from_u32(inv));
            inv
        }),
        ("inv read from RCP where its lookup does not count (total +0)", "total all +0: inv = 1.0", Rejection::Constraints(1, D), |row, _| {
            row.inv = row.recip;
            u(row.recip) as u32
        }),
        ("inv = MUFU.RCP(2 · total)", "all lanes", Rejection::Constraints(1, D), |row, _| {
            let inv = mufu_rcp::fill(&mut row.rcp, u(row.total.out) as u32 + (1 << 23)).unwrap().0;
            (row.recip, row.inv) = (Val::from_u32(inv), Val::from_u32(inv));
            inv
        }),
        ("a total of 2 · (l_0 + l_2) and l_1 + l_3", "all lanes", Rejection::Constraints(1, D), |row, _| {
            let (a, b) = (u(row.sum02.out) as u32 + (1 << 23), u(row.sum13.out) as u32);
            rcp_of(row, a, b)
        }),
        ("a total of l_0 + l_2 and 2 · (l_1 + l_3)", "all lanes", Rejection::Constraints(1, D), |row, _| {
            let (a, b) = (u(row.sum02.out) as u32, u(row.sum13.out) as u32 + (1 << 23));
            rcp_of(row, a, b)
        }),
        ("recip another than MUFU.RCP's result", "all lanes", Rejection::Constraints(1, D), |row, _| {
            let inv = u(row.recip) as u32 + (1 << 16);
            (row.recip, row.inv) = (Val::from_u32(inv), Val::from_u32(inv));
            inv
        }),
    ];
    let mut wrong = vec![];
    for (claim, name, want, forge) in cases {
        let case = norm_case(name);
        let (st, o) = norm_statement(&[case], &[case.out()]);
        let [mut op, _] = poc::traces(&st, &o).unwrap();
        let inv = forge(row_of(&mut op, NUM_NORM_COLS, D), case);
        // every row on the claimed inv
        let mut out = vec![];
        for (d, &x) in hex32(&case.o).iter().enumerate() {
            out.push(fa2_norm::fill_dim(row_of::<NormCols<Val>>(&mut op, NUM_NORM_COLS, d), x, inv).unwrap());
        }
        fa2_norm::fill_dim(row_of::<NormCols<Val>>(&mut op, NUM_NORM_COLS, D), 0, inv).unwrap();
        let tail: &mut NormCols<Val> = row_of(&mut op, NUM_NORM_COLS, D);
        let segments = if tail.one == Val::ZERO { vec![u(tail.rcp.hi[0]) as usize] } else { vec![] };
        recount::<NormCols<Val>>(&mut op, NUM_NORM_COLS, |r| &mut r.rom_count, segments);
        assert_ne!(out, case.out(), "{claim}: the honest output");
        let (st, committed) = norm_statement(&[case], &[out.clone()]);
        match rejected_as(&st, op, &committed, want) {
            Ok(()) => println!("{claim}: inv {inv:#010x}, out[0..4] {:04x?} (reference {:04x?}): rejected as {want:?}", &out[..4], &case.out()[..4]),
            Err(e) => wrong.push(format!("{claim}: {e}")),
        }
    }
    assert!(wrong.is_empty(), "not rejected as expected: {wrong:#?}");
}

/// inv on every dimension row another than the tail row's, and one dimension row's product by
/// another value than its inv, with the outputs committed, each break the one constraint that
/// excludes it: inv the same on the rows of the block (on the last dimension row), the
/// product's operand inv (on that row). Disabling that check makes this test fail.
#[test]
fn norm_rows_rejected() {
    let case = norm_case("all lanes");
    let o = hex32(&case.o);
    let mut wrong = vec![];
    for (claim, rows, want) in [("inv on every dimension row", 0..D, Rejection::Constraints(1, D - 1)), ("row 9's product by another inv", 9..10, Rejection::Constraints(1, 9))] {
        let (st, opened) = norm_statement(&[case], &[case.out()]);
        let [mut op, _] = poc::traces(&st, &opened).unwrap();
        let other = u(row_of::<NormCols<Val>>(&mut op, NUM_NORM_COLS, D).inv) as u32 + (1 << 16);
        let mut out = case.out();
        for d in rows.clone() {
            let row: &mut NormCols<Val> = row_of(&mut op, NUM_NORM_COLS, d);
            let inv = row.inv;
            out[d] = fa2_norm::fill_dim(row, o[d], other).unwrap();
            if rows.len() == 1 {
                row.inv = inv;
            }
        }
        let (st, committed) = norm_statement(&[case], &[out.clone()]);
        match rejected_as(&st, op, &committed, want) {
            Ok(()) => println!("{claim}: out[9] {:04x} (reference {:04x}): rejected as {want:?}", out[9], case.out()[9]),
            Err(e) => wrong.push(format!("{claim}: {e}")),
        }
    }
    assert!(wrong.is_empty(), "not rejected as expected: {wrong:#?}");
}
