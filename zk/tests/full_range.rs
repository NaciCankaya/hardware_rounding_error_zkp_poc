//! The GEMM on every BF16 input: the edge-case vectors of `full_range_vectors.json`, written
//! by `gen_full_range_vectors.py` from the emulator (boundary exponents, subnormals, products
//! below 2^-200, cancellation, underflow to +0, overflow to ±inf mid-walk, ±inf and NaN
//! inputs, random patterns). The witness reproduces every accumulator state and result,
//! the AIRs accept them and a proof of them verifies; a wrong output or a wrong case of the
//! block FMA's result is rejected.
//!
//! A group of vectors is one GEMM statement: its `a` is the input row, each `b` a weight
//! row, on a model with K = 64 (`DIMS`).

mod common;

use std::sync::OnceLock;
use std::time::Instant;

use common::*;
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::air::{BlockFmaCols, NFMA};
use poc_zk::align::{self, SHIFT_ACC, SHIFT_PROD};
use poc_zk::b3tree;
use poc_zk::cols::{view, view_mut};
use poc_zk::decode::{self, extract_parts};
use poc_zk::epilogue::{self, fp32_to_bf16_rne};
use poc_zk::hidden::{HiddenKWalkCols, NUM_HIDDEN_KWALK_COLS};
use poc_zk::job;
use poc_zk::max_exponent::{self, FLOOR};
use poc_zk::normalise;
use poc_zk::poc::{self, Dims, Error, Op, Opened, Proj, Statement};
use poc_zk::stark::{self, HIDDEN_FRI, Val};
use poc_zk::witness::{self, BlockFmaInput};
use serde::Deserialize;

/// A model whose gate projection has K = 64 and 64 rows.
const DIMS: Dims = Dims { layers: 1, hidden: 64, ffn: 64, heads: 1, kv_heads: 1, head_dim: 64, kv_rows: false };

#[derive(Deserialize)]
struct Vectors {
    k: usize,
    groups: Vec<Group>,
    /// The emulator's `extract_parts`: (pattern, sign, exp, sig).
    parts: Vec<(u16, i64, i64, i64)>,
}

#[derive(Deserialize)]
struct Group {
    name: String,
    a: Vec<u16>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    b: Vec<u16>,
    /// The FP32 accumulator after each block FMA.
    states: Vec<u32>,
    bf16: u16,
}

fn vectors() -> &'static Vectors {
    static V: OnceLock<Vectors> = OnceLock::new();
    V.get_or_init(|| {
        let v: Vectors = serde_json::from_str(include_str!("full_range_vectors.json")).unwrap();
        assert_eq!(v.k, DIMS.hidden);
        v
    })
}

/// The input of block FMA t of a case.
fn input(g: &Group, c: &Case, t: usize) -> BlockFmaInput {
    let k = NFMA * t..NFMA * (t + 1);
    BlockFmaInput { acc: if t == 0 { 0 } else { c.states[t - 1] }, a: g.a[k.clone()].try_into().unwrap(), b: c.b[k].try_into().unwrap() }
}

/// The statement of a group with these committed outputs, and its openings.
fn statement(g: &Group, outputs: &[u16]) -> (Statement, Opened) {
    let elements: Vec<usize> = (0..g.cases.len()).collect();
    let st = Statement {
        dims: DIMS,
        tokens: 500,
        layer: 0,
        op: Op::Gemm(Proj::Gate, elements),
        w_root: [0; 8],
        w_key: b3tree::key_commitment(&key(W_KEY)),
        r2_root: [0; 8],
        r2_key: b3tree::key_commitment(&key(R2_KEY)),
    };
    let mut out = vec![0; DIMS.ffn];
    out[..outputs.len()].copy_from_slice(outputs);
    let data = Data { r2: vec![g.a.clone(), out], rows: g.cases.iter().enumerate().map(|(n, c)| (n, c.b.clone())).collect() };
    let c = commit(&st, &data);
    let st = with_roots(&st, &c);
    let o = job::opened(&st, &parse(&openings(&st, &c))).unwrap();
    (st, o)
}

fn outputs(g: &Group) -> Vec<u16> {
    g.cases.iter().map(|c| c.bf16).collect()
}

fn check(st: &Statement, traces: Vec<RowMajorMatrix<Val>>) -> (Vec<Vec<usize>>, bool) {
    stark::check_batch(&st.airs().unwrap().0, traces, &[vec![], vec![]])
}

/// The group of a case, and the case's index in it.
fn case(name: &str) -> (&'static Group, usize) {
    let v = vectors();
    v.groups
        .iter()
        .find_map(|g| g.cases.iter().position(|c| c.name == name).map(|i| (g, i)))
        .unwrap_or_else(|| panic!("no case {name:?}"))
}

fn u(x: Val) -> u64 {
    x.as_canonical_u64()
}

/// The witness reproduces the emulator: its `extract_parts`, every accumulator state and
/// every BF16 result. The vectors take every path of the block FMA.
#[test]
fn vectors_reproduced() {
    let v = vectors();
    for &(p, sign, exp, sig) in &v.parts {
        assert_eq!(extract_parts(p), (sign, exp, sig), "extract_parts({p:#06x})");
        assert_eq!(decode::parts_entry(p), [p as u64, sign as u64, (exp + 127) as u64, sig as u64]);
    }

    #[derive(Default, Debug)]
    struct Seen {
        underflow_negative: usize,
        underflow_floor: usize,
        overflow: [usize; 2],
        inf_accumulator: usize,
        distance_above_255: usize,
        nan: usize,
        inf: usize,
        subnormal: usize,
        rounds_to_inf: usize,
    }
    let mut seen = Seen::default();
    let mut cases = 0;
    for g in &v.groups {
        for c in &g.cases {
            let mut acc = 0;
            for t in 0..v.k / NFMA {
                let input = input(g, c, t);
                assert_eq!(input.acc, acc);
                let (row, out) = witness::row::<Val>(&input).unwrap();
                assert_eq!(out, c.states[t], "{} / {}: block {t}: {out:#010x}, emulator {:#010x}", g.name, c.name, c.states[t]);
                acc = out;

                let r: &BlockFmaCols<Val> = view(&row);
                let (n, m) = (&r.normalise, &r.max_exponent);
                seen.underflow_negative += (u(n.uf) == 1 && u(n.sign) == 1) as usize;
                seen.underflow_floor += (u(n.uf) == 1 && u(m.is_floor) == 1) as usize;
                if u(n.of) == 1 {
                    seen.overflow[u(n.sign) as usize] += 1;
                }
                seen.inf_accumulator += u(r.acc_in.inf) as usize;
                let d = core::iter::once(&m.acc).chain(&m.prods).map(|t| u(t.d)).max().unwrap();
                seen.distance_above_255 += (d > 255) as usize;
                for &x in input.a.iter().chain(&input.b) {
                    let biased = (x >> 7) & 0xFF;
                    seen.nan += (biased == 0xFF && x & 0x7F != 0) as usize;
                    seen.inf += (biased == 0xFF && x & 0x7F == 0) as usize;
                    seen.subnormal += (biased == 0 && x & 0x7F != 0) as usize;
                }
            }
            assert_eq!(fp32_to_bf16_rne(acc), c.bf16, "{} / {}", g.name, c.name);
            seen.rounds_to_inf += (acc & 0x7F80_0000 != 0x7F80_0000 && c.bf16 & 0x7F80 == 0x7F80) as usize;
            cases += 1;
        }
    }
    println!("{cases} cases, {} blocks: {seen:?}", cases * v.k / NFMA);
    let s = &seen;
    for (what, n) in [
        ("underflow of a negative sum", s.underflow_negative),
        ("underflow below the floor", s.underflow_floor),
        ("overflow to +inf", s.overflow[0]),
        ("overflow to -inf", s.overflow[1]),
        ("an inf accumulator", s.inf_accumulator),
        ("a distance above 255", s.distance_above_255),
        ("NaN operands", s.nan),
        ("inf operands", s.inf),
        ("subnormal operands", s.subnormal),
        ("FP32 results rounding to BF16 inf", s.rounds_to_inf),
    ] {
        assert!(n > 0, "no vector with {what}");
    }
}

/// Every group's statement holds on its vectors: the prover's checks pass and the AIRs
/// accept the traces.
#[test]
fn constraints_hold() {
    for g in &vectors().groups {
        let (st, o) = statement(g, &outputs(g));
        let (traces, _) = poc::witness(&st, &o).unwrap_or_else(|e| panic!("{}: {e}", g.name));
        assert_eq!(check(&st, traces.to_vec()), (vec![vec![], vec![]], true), "{}", g.name);
    }
}

/// A proof of each group of special cases and of a random group verifies, and not for
/// another committed output.
#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    for g in vectors().groups.iter().filter(|g| !g.name.starts_with("random") || g.name.starts_with("random 0:")) {
        let (st, o) = statement(g, &outputs(g));
        let t = Instant::now();
        let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
        let proving = t.elapsed();
        poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
        println!("{}: {} elements, prove {proving:.2?}, proof {:.1} MB", g.name, g.cases.len(), postcard::to_allocvec(&proof).unwrap().len() as f64 / 1e6);
        let mut out = outputs(g);
        out[0] ^= 1;
        let (other, _) = statement(g, &out);
        assert!(poc::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "{}", g.name);
    }
}

/// A committed output with a flipped bit has no witness and no accepting traces: the
/// infinities, a +0 from a negative sum, an FP32 maximum that rounds to inf, a NaN product.
#[test]
fn wrong_outputs_rejected() {
    for name in [
        "overflow in the last block",
        "overflow in the last block, negative",
        "2^-127 - 2^-126: biased 0, +0 from a negative sum",
        "every product below 2^-200: the floor, +0",
        "FP32 max 0x7F7FFFFF, rounds to BF16 +inf",
        "NaN times 1: exponent 128",
        "the largest distance: 256 against -252",
    ] {
        let (g, i) = case(name);
        for bit in [0, 7, 15] {
            let mut out = outputs(g);
            out[i] ^= 1 << bit;
            let (st, o) = statement(g, &out);
            assert!(matches!(poc::witness(&st, &o), Err(Error::Relation(_))), "{name}: bit {bit}");
            let traces = poc::traces(&st, &o).unwrap();
            let (rows, balanced) = check(&st, traces.to_vec());
            assert!(!balanced || rows.iter().any(|r| !r.is_empty()), "{name}: bit {bit}");
        }
    }
}

/// A prover that picks another case of the result (or of the maximum exponent, or of the
/// accumulator) than the emulator's, with every other column and the committed output made
/// to fit it, breaks a constraint of that row and nothing else.
#[test]
fn wrong_cases_rejected() {
    // (case, what the row claims, the tampering, which returns the claimed result): the
    // last block of the case is the tampered row, except for the accumulator +inf
    type Tamper = fn(&mut HiddenKWalkCols<Val>, &BlockFmaInput) -> u32;
    let cases: [(&str, &str, Tamper); 8] = [
        ("min normal 2^-126: biased 1", "underflow of a normal result", |r, _| {
            let n = &mut r.fma.normalise;
            (n.uf, n.biased_max[0]) = (Val::ONE, Val::ZERO);
            0
        }),
        ("2^-126 - 2^-127: biased 0, +0", "a normal result for an underflow", |r, _| {
            let n = &mut r.fma.normalise;
            n.uf = Val::ZERO;
            n.biased_max[0] = Val::from_u64(254);
            0 // biased 0, fraction 0: the same pattern
        }),
        ("2^127: biased 254, normal", "overflow of a normal result", |r, _| {
            let n = &mut r.fma.normalise;
            (n.of, n.biased_max[0]) = (Val::ONE, Val::ZERO);
            0x7F80_0000
        }),
        ("2^128 exactly: biased 255, +inf", "a normal result for an overflow", |r, _| {
            let n = &mut r.fma.normalise;
            n.of = Val::ZERO;
            n.biased_min[0] = Val::from_u64(254);
            0x7F80_0000 // biased 255, fraction 0: the same pattern
        }),
        ("2^-126 - 2^-127: biased 0, +0", "overflow for an underflow", |r, _| {
            let n = &mut r.fma.normalise;
            (n.uf, n.of) = (Val::ZERO, Val::ONE);
            0x7F80_0000
        }),
        ("every product below 2^-200: the floor, +0", "the largest term as the maximum, below -200", |r, input| {
            refill_with_max(&mut r.fma, input);
            0
        }),
        ("max normals overflow to +inf, then further blocks", "a normal accumulator for +inf", |r, _| {
            r.fma.acc_in.inf = Val::ZERO;
            0 // unused: not the last block
        }),
        ("exact cancellation with the accumulator", "+inf, a zero term, for the accumulator 1.0", |r, input| {
            // the row of the block on a +inf accumulator, with the true accumulator's pattern
            let acc = r.fma.acc_in.fp32.pattern_columns();
            let fake = BlockFmaInput { acc: 0x7F80_0000, ..input.clone() };
            let out = witness::fill_row(&mut r.fma, &fake).unwrap();
            let f = &mut r.fma.acc_in.fp32;
            (f.sign, f.biased, f.frac) = (acc[0], acc[1], [acc[2], acc[3]]);
            (f.nz, f.nz_inv) = (Val::ONE, acc[1].inverse());
            out
        }),
    ];
    let blocks = DIMS.hidden / NFMA;
    for (name, claim, tamper) in cases {
        let (g, i) = case(name);
        let t = if name.starts_with("max normals") { 1 } else { blocks - 1 };
        let row = i * blocks + t;
        let rows = row * NUM_HIDDEN_KWALK_COLS..(row + 1) * NUM_HIDDEN_KWALK_COLS;
        let input = input(g, &g.cases[i], t);

        let (st, o) = statement(g, &outputs(g));
        let [mut op, open] = poc::traces(&st, &o).unwrap();
        let cols: &mut HiddenKWalkCols<Val> = view_mut(&mut op.values[rows]);
        let claimed = tamper(cols, &input);
        // the last block sends the claimed result, committed as the output
        let (st, open) = if t + 1 == blocks {
            let mut out = outputs(g);
            out[i] = epilogue::fill(&mut cols.epilogue, claimed);
            println!("{name}: claims {claim}: {claimed:#010x} (emulator {:#010x}), output {:#06x}", g.cases[i].states[t], out[i]);
            let (st, o) = statement(g, &out);
            let [_, open] = poc::traces(&st, &o).unwrap();
            (st, open)
        } else {
            println!("{name}: claims {claim} in block {t}");
            (st, open)
        };
        let (failing, balanced) = check(&st, vec![op, open]);
        assert_eq!((failing, balanced), (vec![vec![row], vec![]], true), "{name}: {claim}");
    }
}

/// Fills the block FMA's columns as if its maximum exponent were that of its largest
/// non-zero term rather than the floor -200: every distance, alignment and the result
/// follow, only `floor_d` cannot (max_exp + 200 < 0).
fn refill_with_max(r: &mut BlockFmaCols<Val>, input: &BlockFmaInput) {
    let (acc_sign, acc_exp, acc_sig) = decode::fp32_parts(input.acc).unwrap();
    let prods: Vec<(i64, i64, i64)> = (0..NFMA)
        .map(|i| {
            let ((sa, ea, ma), (sb, eb, mb)) = (extract_parts(input.a[i]), extract_parts(input.b[i]));
            (sa ^ sb, ea + eb, ma * mb)
        })
        .collect();
    let terms: Vec<(i64, i64)> = core::iter::once((acc_exp, acc_sig)).chain(prods.iter().map(|&(_, e, s)| (e, s))).collect();
    let (max, at) = terms.iter().enumerate().filter(|(_, t)| t.1 != 0).map(|(i, t)| (t.0, i)).max_by_key(|&(e, i)| (e, std::cmp::Reverse(i))).unwrap();
    assert!(max < FLOOR, "the floor is not what attains the maximum");
    assert_eq!(max_exponent::max_exponent(&terms).1, None);

    let m = &mut r.max_exponent;
    m.max_exp = -Val::from_u64(max.unsigned_abs());
    m.is_floor = Val::ZERO;
    m.floor_d[0] = Val::ZERO; // max_exp + 200 < 0 has no limb
    let dist = |exp: i64, sig: i64| if sig != 0 { max - exp } else { 0 };
    for (i, t) in core::iter::once(&mut m.acc).chain(m.prods.iter_mut()).enumerate() {
        let (exp, sig) = terms[i];
        t.d = Val::from_u64(dist(exp, sig) as u64);
        t.is_max = Val::from_bool(i == at);
    }
    let mut total = align::fill(&mut r.align_acc, acc_sign, acc_sig, dist(acc_exp, acc_sig), SHIFT_ACC);
    for (i, &(sign, exp, sig)) in prods.iter().enumerate() {
        total += align::fill(&mut r.align_prods[i], sign, sig, dist(exp, sig), SHIFT_PROD);
    }
    assert_eq!(normalise::fill(&mut r.normalise, total, max), 0, "still an underflow");
}
