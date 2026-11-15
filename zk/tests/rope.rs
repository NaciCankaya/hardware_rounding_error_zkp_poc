//! RoPE on every input but two NaN operands: the vectors of `rope_vectors.json`, written by
//! `gen_rope_vectors.py` with the PoC's own `rope` (products that are subnormal or underflow,
//! inf · 0, sums that cancel to ±0, overflow or round to BF16 inf, inf - inf, NaN operands, the
//! sign flip of zeros and infinities), at the tables of a few positions and of special values.
//! The witness reproduces every output, the AIRs accept them and proofs of them verify, for
//! the statement's tables only; a wrong output and a rotation without its sign flip are
//! rejected; two NaN operands are out of scope.
//!
//! A statement holds the rows of one table, row c on q head c, every value of a row an element.

mod common;

use std::sync::OnceLock;
use std::time::Instant;

use common::*;
use p3_field::PrimeCharacteristicRing;
use poc_zk::bf16_add;
use poc_zk::cols::view_mut;
use poc_zk::epilogue;
use poc_zk::fp32;
use poc_zk::plan::Opened;
use poc_zk::poc::{self, Error, Op, QWEN3_4B, Statement, Token};
use poc_zk::rope::{self, NUM_COLS, RopeAir, RopeCols, RopeElement};
use poc_zk::stark::{self, HIDDEN_FRI, Val};
use serde::Deserialize;

const D: usize = 128;

#[derive(Deserialize)]
struct Vectors {
    d: usize,
    tables: Vec<Table>,
    rows: Vec<Row>,
    both_nan: Vec<BothNan>,
}

/// cos and sin at a position, hex.
#[derive(Deserialize)]
struct Table {
    name: String,
    cos: String,
    sin: String,
}

/// A head row, its table and its outputs, hex.
#[derive(Deserialize)]
struct Row {
    name: String,
    table: usize,
    x: String,
    y: String,
}

/// A head row and an output j whose product or add meets two NaN operands.
#[derive(Deserialize)]
struct BothNan {
    x: String,
    table: usize,
    j: usize,
}

fn vectors() -> &'static Vectors {
    static V: OnceLock<Vectors> = OnceLock::new();
    V.get_or_init(|| {
        let v: Vectors = serde_json::from_str(include_str!("rope_vectors.json")).unwrap();
        assert_eq!(v.d, QWEN3_4B.head_dim);
        v
    })
}

fn row(name: &str) -> &'static Row {
    vectors().rows.iter().find(|r| r.name == name).unwrap_or_else(|| panic!("no row {name:?}"))
}

/// The statement of head rows x (row c on q head c) at a table, outputs j of each, with the
/// committed outputs y, and its openings.
fn statement(table: &Table, rows: &[(Vec<u16>, Vec<u16>)], js: &[usize]) -> (Statement, Opened) {
    let token = Token { cos: hex16(&table.cos), sin: hex16(&table.sin), ..token(&QWEN3_4B, TOKENS) };
    let elements = (0..rows.len()).flat_map(|c| js.iter().map(move |&j| vec![0, D * c + j])).collect();
    let st = Statement { token, ..common::statement(QWEN3_4B, Op::Rope, Some(20), elements) };
    let uses = st.uses();
    let mut data = Data::random(st.layouts(), &uses.concat());
    for (u, e) in uses.iter().zip(&st.elements) {
        let ((x, y), j) = (&rows[e[1] / D], e[1] % D);
        data.set(&u[0], &[x[j]]);
        data.set(&u[1], &[x[rope::partner(D, j).0]]);
        data.set(&u[2], &[y[j]]);
    }
    opened(&st, &data)
}

/// Head rows and their outputs: (x, y) each.
type Rows = Vec<(Vec<u16>, Vec<u16>)>;

/// The rows of each table, as (table, [(x, y)]).
fn by_table() -> Vec<(&'static Table, Rows)> {
    let v = vectors();
    let rows = |t: usize| v.rows.iter().filter(|r| r.table == t).map(|r| (hex16(&r.x), hex16(&r.y))).collect::<Vec<_>>();
    v.tables.iter().enumerate().map(|(t, table)| (table, rows(t))).filter(|(_, r)| !r.is_empty()).collect()
}

fn every_j() -> Vec<usize> {
    (0..D).collect()
}

fn rejected(st: &Statement, o: &Opened) -> bool {
    let (rows, balanced) = stark::check_batch(&st.airs().unwrap().0, poc::traces(st, o).unwrap().to_vec(), &[vec![], vec![]]);
    !balanced || rows.iter().any(|r| !r.is_empty())
}

/// The witness reproduces every output of every row, and so does the machine's FP32.
#[test]
fn vectors_reproduced() {
    let v = vectors();
    for r in &v.rows {
        let (x, y, t) = (hex16(&r.x), hex16(&r.y), &v.tables[r.table]);
        let (cos, sin) = (hex16(&t.cos), hex16(&t.sin));
        let air = RopeAir { d: D, elements: (0..D).map(|j| RopeElement { stream: 1, j, cos: cos[j], sin: sin[j] }).collect() };
        let inputs: Vec<(u16, u16)> = (0..D).map(|j| (x[j], x[rope::partner(D, j).0])).collect();
        let (_, out) = air.trace::<Val>(&inputs).unwrap_or_else(|e| panic!("{}: {}", r.name, e.0));
        assert_eq!(out, y, "{} ({})", r.name, t.name);
        let machine: Vec<u16> = (0..D).map(|j| common::rope(D, j, inputs[j].0, inputs[j].1, cos[j], sin[j])).collect();
        assert_eq!(machine, y, "{}: the machine's FP32", r.name);
    }
}

/// Every statement of the vectors holds, and a proof of each verifies; not for other tables
/// (another cos or sin of a value it computes) or another output.
#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    for (table, rows) in by_table() {
        let (st, o) = statement(table, &rows, &every_j());
        let (traces, _) = poc::witness(&st, &o).unwrap_or_else(|e| panic!("{}: {e}", table.name));
        assert_eq!(stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]]), (vec![vec![], vec![]], true), "{}", table.name);
        let t = Instant::now();
        let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
        let proving = t.elapsed();
        poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
        println!("{}: {} elements, prove {proving:.2?}, proof {:.1} MB", table.name, st.elements.len(), postcard::to_allocvec(&proof).unwrap().len() as f64 / 1e6);
        for (which, j) in [(0, 0), (1, 77)] {
            let mut other = st.clone();
            let values = if which == 0 { &mut other.token.cos } else { &mut other.token.sin };
            values[j] ^= 1;
            assert!(poc::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "{}: {} of value {j}", table.name, ["cos", "sin"][which]);
        }
        let mut out = rows.clone();
        out[0].1[9] ^= 1;
        assert!(poc::verify(HIDDEN_FRI, &config, &statement(table, &out, &every_j()).0, &proof).is_err(), "{}", table.name);
    }
}

/// A committed output with a flipped bit has no witness and no accepting traces: NaN from
/// inf · 0 and from a NaN operand, the default NaN of inf - inf, +0 from cancellation, -0,
/// and inf from an overflow or a rounding.
#[test]
fn wrong_outputs_rejected() {
    let v = vectors();
    for (name, want) in [
        ("infinities at position 0: inf · 0", (|y: u16| y & 0x7F80 == 0x7F80 && y & 0x7F != 0) as fn(u16) -> bool),
        ("one NaN operand", |y| y & 0x7F80 == 0x7F80 && y & 0x7F != 0),
        ("exact cancellation where cos = sin", |y| y == 0),
        ("signed zeros", |y| y == 0x8000),
        ("huge x: sums overflow", |y| y & 0x7FFF == 0x7F80),
    ] {
        let r = row(name);
        let (x, y) = (hex16(&r.x), hex16(&r.y));
        let j = (0..D).find(|&j| want(y[j])).unwrap_or_else(|| panic!("{name}: no such output"));
        for bit in [0, 6, 15] {
            let mut bad = y.clone();
            bad[j] ^= 1 << bit;
            let (st, o) = statement(&v.tables[r.table], &[(x.clone(), bad)], &[j]);
            assert!(matches!(poc::witness(&st, &o), Err(Error::Relation(_))), "{name}: y[{j}]: bit {bit}");
            assert!(rejected(&st, &o), "{name}: y[{j}]: bit {bit}");
        }
    }
}

/// A prover that takes rot as x[j + D/2] without flipping its sign (j < D/2), with the
/// products, the sum and the committed output made to fit, sends another value of the head
/// row than the committed one: the bus does not balance.
#[test]
fn unflipped_rotation_rejected() {
    let (r, j) = (row("typical"), 5);
    let table = &vectors().tables[r.table];
    let (x, y) = (hex16(&r.x), hex16(&r.y));
    let (cos, sin) = (hex16(&table.cos)[j], hex16(&table.sin)[j]);
    let (st, o) = statement(table, &[(x.clone(), y.clone())], &[j]);
    let [mut op, _] = poc::traces(&st, &o).unwrap();
    let c: &mut RopeCols<Val> = view_mut(&mut op.values[..NUM_COLS]);
    let rot = x[j + D / 2];
    c.rot = Val::from_u16(rot);
    let rs = epilogue::fill(&mut c.cast_sin, fp32::fill_mul(&mut c.mul_sin, u32::from(rot) << 16, u32::from(sin) << 16).unwrap());
    let xc = epilogue::fill(&mut c.cast_cos, fp32::fill_mul(&mut c.mul_cos, u32::from(x[j]) << 16, u32::from(cos) << 16).unwrap());
    let claimed = bf16_add::fill(&mut c.add, xc, rs).unwrap();
    assert_ne!(claimed, y[j]);
    let mut out = y.clone();
    out[j] = claimed;
    let (st, o) = statement(table, &[(x, out)], &[j]);
    let [_, open] = poc::traces(&st, &o).unwrap();
    let got = stark::check_batch(&st.airs().unwrap().0, vec![op, open], &[vec![], vec![]]);
    assert_eq!(got, (vec![vec![], vec![]], false), "claims {claimed:#06x} (reference {:#06x})", y[j]);
}

/// Two NaN operands of the add are out of scope: no witness, and the element is excluded on
/// its own.
#[test]
fn two_nans_out_of_scope() {
    for b in &vectors().both_nan {
        let x = hex16(&b.x);
        let (st, o) = statement(&vectors().tables[b.table], &[(x, vec![0; D])], &[b.j, b.j + 1]);
        assert!(matches!(poc::witness(&st, &o), Err(Error::OutOfScope(_))));
        let excluded = st.exclusions(&o).unwrap();
        assert_eq!(excluded.iter().map(|(e, err)| (e.clone(), err.kind())).collect::<Vec<_>>(), vec![(vec![0, b.j], "out_of_scope"), (vec![0, b.j + 1], "relation")]);
    }
}
