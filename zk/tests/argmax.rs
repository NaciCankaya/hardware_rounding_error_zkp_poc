//! The next token of greedy decoding (`argmax.rs`) on the vectors of `gen_argmax_vectors.py`:
//! two real rows of the LM head's logits from HF's batched generate on the H100 with the token
//! it chose (`argmax_real_rows.bin`), and synthetic rows (`argmax_vectors.json`) with ties at
//! the maximum, at both ends, ±0, subnormals, ±inf and NaN of both signs, rows planted into a
//! real row, and every BF16 pattern in a permuted order. Each row's token was checked three
//! ways in Python (torch.argmax, numpy.argmax, the order key).
//!
//! The witness gives the vectors' token, and the statement (the AIR with the row's logits and
//! the token id as public values, `public_values`) accepts it; every other index the tests
//! try is rejected: a tied later index, a non-NaN index where a NaN exists, the runner-up, the
//! ends of the row, and every index of the small rows. Proofs verify, and not for another token.
//!
//!     cargo test --release --test argmax -- --test-threads=1
//!     POC_PYTHON=/data/naci/envs/zkpoc/bin/python cargo test --release --test argmax real_rows -- --ignored
//!         (every real row of the demo, from its pickles: POC_DECODE_DEMO)

mod public_values;

use std::collections::BTreeSet;
use std::sync::OnceLock;
use std::time::Instant;

use p3_matrix::dense::RowMajorMatrix;
use poc_zk::argmax::{self, ArgmaxAir, ArgmaxCols, ID_STREAM, LOGIT_STREAM, NUM_COLS, order_key};
use poc_zk::cols::view;
use poc_zk::stark::{Challenge, Val};
use public_values::{WithValues, accepted, prove, security, statement, verify};
use serde::Deserialize;

// ---------------------------------------------------------------- the vectors

#[derive(Deserialize)]
struct Vectors {
    real: Vec<Real>,
    rows: Vec<Row>,
}

#[derive(Deserialize)]
struct Real {
    name: String,
    token: usize,
    vocab: usize,
}

/// A synthetic row: its logits (hex), or a real row with values set, or a permutation of
/// every pattern.
#[derive(Deserialize)]
struct Row {
    name: String,
    logits: Option<String>,
    base: Option<usize>,
    set: Option<Vec<(usize, u16)>>,
    perm: Option<(u64, u64, bool)>,
    token: usize,
}

fn vectors() -> &'static Vectors {
    static V: OnceLock<Vectors> = OnceLock::new();
    V.get_or_init(|| serde_json::from_str(include_str!("argmax_vectors.json")).unwrap())
}

/// Rows of the .bin format: per row u32 V, u32 token, V u16 patterns, little-endian.
fn parse_bin(bytes: &[u8]) -> Vec<(Vec<u16>, usize)> {
    let (mut out, mut at) = (vec![], 0);
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    while at < bytes.len() {
        let (vocab, token) = (u32_at(at), u32_at(at + 4));
        let logits = bytes[at + 8..at + 8 + 2 * vocab].chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        out.push((logits, token));
        at += 8 + 2 * vocab;
    }
    out
}

fn real_rows() -> &'static Vec<(Vec<u16>, usize)> {
    static R: OnceLock<Vec<(Vec<u16>, usize)>> = OnceLock::new();
    R.get_or_init(|| parse_bin(include_bytes!("argmax_real_rows.bin")))
}

fn hex16(s: &str) -> Vec<u16> {
    (0..s.len()).step_by(4).map(|i| u16::from_str_radix(&s[i..i + 4], 16).unwrap()).collect()
}

fn perm(a: u64, b: u64, nan: bool) -> Vec<u16> {
    (0..1u64 << 16).map(|i| ((a * i + b) & 0xFFFF) as u16).filter(|&p| nan || p & 0x7FFF <= 0x7F80).collect()
}

impl Row {
    fn logits(&self) -> Vec<u16> {
        if let Some(hex) = &self.logits {
            return hex16(hex);
        }
        if let Some((a, b, nan)) = self.perm {
            return perm(a, b, nan);
        }
        let mut x = real_rows()[self.base.unwrap()].0.clone();
        for &(i, p) in self.set.as_ref().unwrap() {
            x[i] = p;
        }
        x
    }
}

/// Every row with its token: the real rows, then the synthetic ones.
fn all_rows() -> Vec<(String, Vec<u16>, usize)> {
    let v = vectors();
    assert_eq!(v.real.len(), real_rows().len());
    let real = v.real.iter().zip(real_rows()).map(|(r, (x, t))| {
        assert_eq!((r.token, r.vocab), (*t, x.len()), "{}", r.name);
        (format!("real: {}", r.name), x.clone(), *t)
    });
    real.chain(v.rows.iter().map(|r| (r.name.clone(), r.logits(), r.token))).collect()
}

// ---------------------------------------------------------------- statements

/// The statement that the token of `logits` is `token`: the AIR, the logits and the id's
/// halves as public values.
fn argmax_statement(logits: &[u16], token: usize) -> [WithValues<ArgmaxAir>; 2] {
    let mut values: Vec<[u64; 3]> = logits.iter().enumerate().map(|(i, &p)| [LOGIT_STREAM as u64, i as u64, u64::from(p)]).collect();
    values.push([ID_STREAM as u64, 0, token as u64 & 0xFFFF]);
    values.push([ID_STREAM as u64, 1, token as u64 >> 16]);
    statement(ArgmaxAir::new(logits.len()).unwrap(), values)
}

/// The AIR's own checks on a trace, without the bus to the values and without the tables'
/// AIRs: the rows that break a constraint, and the rows with a lookup that is no table entry.
/// A quick `check` for the 2^18 rows of a real row.
fn local(air: &ArgmaxAir, trace: &RowMajorMatrix<Val>) -> (BTreeSet<usize>, BTreeSet<usize>) {
    let constraints = p3_air::check_all_constraints(air, trace, &[], None).failures.iter().map(|f| f.row).collect();
    let lookups = poc_zk::table::misses::<Val, Challenge, ArgmaxAir>(air, trace, &[]).into_iter().map(|(_, r)| r).collect();
    (constraints, lookups)
}

/// The indices to try against a row: its tied later indices, the largest non-NaN value's
/// first index where a NaN is the maximum, the runner-up, the row's ends and its neighbours.
fn others(logits: &[u16], t: usize) -> Vec<usize> {
    let keys: Vec<u64> = logits.iter().map(|&p| order_key(p)).collect();
    let top = keys[t];
    let mut out: BTreeSet<usize> = (t + 1..logits.len()).filter(|&i| keys[i] == top).take(8).collect();
    let below = |k: u64| (0..logits.len()).filter(|&i| keys[i] < k).max_by_key(|&i| (keys[i], std::cmp::Reverse(i)));
    out.extend(below(top));
    if top == argmax::NAN_KEY {
        out.extend(below(argmax::NAN_KEY));
    }
    out.extend([0, logits.len() - 1, t.saturating_sub(1), (t + 1).min(logits.len() - 1)]);
    out.remove(&t);
    out.into_iter().collect()
}

/// The runner-up: the first index of the largest value below the token's.
fn runner_up(logits: &[u16], t: usize) -> usize {
    let top = order_key(logits[t]);
    (0..logits.len()).filter(|&i| order_key(logits[i]) < top).max_by_key(|&i| (order_key(logits[i]), std::cmp::Reverse(i))).unwrap()
}

// ---------------------------------------------------------------- tests

/// The order key's first index of the maximum is the vectors' token on every row, which
/// Python found three ways, and the H100's on the real rows.
#[test]
fn reference_is_the_vectors() {
    let rows = all_rows();
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    for (name, x, t) in &rows {
        assert_eq!(argmax::argmax(x), Some(*t), "{name}");
        let keys: Vec<u64> = x.iter().map(|&p| order_key(p)).collect();
        let ties = keys.iter().filter(|&&k| k == keys[*t]).count();
        let mut count = |what: &'static str, yes: bool| *seen.entry(what).or_default() += yes as usize;
        count("a tie at the maximum", ties > 1);
        count("the token at index 0", *t == 0);
        count("the token at the last index", *t + 1 == x.len() && x.len() > 1);
        count("a NaN wins", keys[*t] == argmax::NAN_KEY);
        count("NaNs of both signs", x.iter().any(|&p| p > 0xFF80) && x.iter().any(|&p| p > 0x7F80 && p < 0x8000));
        count("+inf wins", x[*t] == 0x7F80);
        count("-inf", x.contains(&0xFF80));
        count("a zero wins, -0 among them", keys[*t] == argmax::ZERO_KEY && x.contains(&0x8000));
        count("subnormals", x.iter().any(|&p| p & 0x7F80 == 0 && p & 0x7F != 0));
        count("151,936 logits", x.len() == 151_936);
    }
    println!("{} rows: {seen:#?}", rows.len());
    assert!(seen.len() == 10 && seen.values().all(|&n| n > 0), "{seen:?}");
}

/// The witness's token is the vectors', and the statement accepts it: the AIR, the tables and
/// the bus to the logits and the token id.
#[test]
fn constraints_hold() {
    let t0 = Instant::now();
    for (name, x, t) in all_rows() {
        let wit = argmax::trace::<Val>(&x).unwrap();
        assert_eq!(wit.token, t, "{name}");
        assert!(accepted(&argmax_statement(&x, t), wit.trace), "{name}");
    }
    println!("{:.1?}", t0.elapsed());
}

/// Every other index the tests try is rejected, by the AIR's own checks on the trace that
/// claims it (a range check fails: a value above v_t, or equal to it before t), and by the
/// statement with that token. On the small rows, every index of the trace.
#[test]
fn other_indices_rejected() {
    let t0 = Instant::now();
    let (mut tried, mut tied) = (0, 0);
    for (name, x, t) in all_rows() {
        let air = ArgmaxAir::new(x.len()).unwrap();
        let small = x.len() <= 64;
        let candidates: Vec<usize> = if small { (0..air.height()).filter(|&i| i != t).collect() } else { others(&x, t) };
        for &u in &candidates {
            let forged = argmax::trace_claiming::<Val>(&x, u);
            let (constraints, lookups) = local(&air, &forged);
            assert!(!constraints.is_empty() || !lookups.is_empty(), "{name}: token {u} passes");
            if u < x.len() {
                assert!(constraints.is_empty(), "{name}: token {u}: the trace breaks {constraints:?}, not only range checks");
                tied += usize::from(order_key(x[u]) == order_key(x[t]));
            }
            tried += 1;
        }
        // the statement of another token: with the forged trace, and with the honest one
        if let Some(&u) = candidates.iter().find(|&&u| u < x.len()) {
            if x.len() <= 1 << 16 {
                assert!(!accepted(&argmax_statement(&x, u), argmax::trace_claiming(&x, u)), "{name}: {u}");
                assert!(!accepted(&argmax_statement(&x, u), argmax::trace::<Val>(&x).unwrap().trace), "{name}: {u}");
            }
        }
    }
    println!("{tried} other indices rejected, {tied} of them tied with the token ({:.1?})", t0.elapsed());
    assert!(tied > 0);
}

/// The other tokens of a real row by the statement (bus and tables included): a tied later
/// index, the runner-up and the last index.
#[test]
fn other_tokens_of_a_real_row_rejected() {
    let (x, t) = &real_rows()[0];
    let mut x = x.clone();
    x[151_000] = x[*t];
    for u in [151_000, runner_up(&x, *t), x.len() - 1] {
        assert!(!accepted(&argmax_statement(&x, u), argmax::trace_claiming(&x, u)), "{u}");
    }
    assert!(accepted(&argmax_statement(&x, *t), argmax::trace::<Val>(&x).unwrap().trace));
}

/// A NaN logit that the witness reads as finite (a forged decoding) is not a table entry; the
/// trace's columns are those `argmax.rs` names.
#[test]
fn trace_columns() {
    let x = hex16("3f80ffc04000");
    let wit = argmax::trace::<Val>(&x).unwrap();
    assert_eq!(wit.token, 1);
    let rows: Vec<&ArgmaxCols<Val>> = wit.trace.values.chunks(NUM_COLS).map(view).collect();
    let u = |v: Val| p3_field::PrimeField64::as_canonical_u64(&v);
    assert_eq!((u(rows[1].at), u(rows[1].key), u(rows[0].top), u(rows[2].after)), (1, argmax::NAN_KEY, argmax::NAN_KEY, 1));
    println!("{NUM_COLS} columns, {} preprocessed; {} rows for 151,936 logits", argmax::NUM_SCHEDULE_COLS, ArgmaxAir::new(151_936).unwrap().height());
}

/// Proofs of a real row and of a small one verify, and not for another token.
#[test]
fn prove_and_verify() {
    let (real, t) = &real_rows()[1];
    let small = hex16("3f80ffc07f80ffc0");
    for (name, x, t, other) in [("real row", real.clone(), *t, runner_up(real, *t)), ("NaNs", small.clone(), 1, 3)] {
        let airs = argmax_statement(&x, t);
        let wit = argmax::trace::<Val>(&x).unwrap();
        let height = wit.trace.values.len() / NUM_COLS;
        let (proof, bytes, took) = prove(&airs, wit.trace);
        verify(&airs, height, &proof).unwrap();
        println!("{name}: {} logits, {height} rows: prove {took:.2?}, proof {:.1} MB", x.len(), bytes as f64 / 1e6);
        assert!(verify(&argmax_statement(&x, other), height, &proof).is_err(), "{name}");
    }
}

/// 128 bits proven security at Qwen3-4B's vocabulary.
#[test]
fn security_at_the_vocabulary() {
    let (x, t) = &real_rows()[0];
    let airs = argmax_statement(x, *t);
    let bits = security(&airs, ArgmaxAir::new(x.len()).unwrap().height());
    println!("151,936 logits: proven {bits} bits");
    assert!(bits >= 128);
}

/// The honest traces for the uniqueness check (`export.rs`): the AIR reads the logits and
/// writes the token id. Rows with ties at the maximum (both ends), NaN of both signs that
/// beat +inf, ±0, subnormals, and the token at the first, a middle and the last index.
#[test]
fn export() {
    if std::env::var("POC_ZK_EXPORT").is_err() {
        return;
    }
    let rows: [(&str, &str); 4] = [
        ("argmax_ties", "4000bf8040003f80000080000001800140004000"),
        ("argmax_nan", "7f803f80ffc17f80ffc07fff00008001"),
        ("argmax_zeros", "8000000080000000807f8001"),
        ("argmax_last", "ff80ff7f8000807f0080007f00810082"),
    ];
    for (name, hex) in rows {
        let x = hex16(hex);
        let air = ArgmaxAir::new(x.len()).unwrap();
        let wit = argmax::trace::<Val>(&x).unwrap();
        println!("{name}: token {}", wit.token);
        poc_zk::export::export_trace(&format!("op_{name}"), &air, &wit.trace, "commitment data words", &[ID_STREAM], None);
    }
}

/// Every real row of the demo, from its pickles: the witness gives generate's token, the
/// AIR's own checks pass, and the trace claiming the runner-up fails them. Runs
/// `gen_argmax_vectors.py --dump` with POC_PYTHON (torch and numpy), POC_DECODE_DEMO.
#[test]
#[ignore]
fn real_rows_from_the_pickles() {
    let python = std::env::var("POC_PYTHON").unwrap_or("python3".into());
    let dir = std::env::var("TMPDIR").unwrap_or("/tmp".into());
    let out = format!("{dir}/argmax_real_rows_{}.bin", std::process::id());
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/gen_argmax_vectors.py");
    let status = std::process::Command::new(python).args([script, "--dump", &out]).status().unwrap();
    assert!(status.success());
    let rows = parse_bin(&std::fs::read(&out).unwrap());
    std::fs::remove_file(&out).unwrap();
    assert_eq!(rows.len(), 12);
    for (i, (x, t)) in rows.iter().enumerate() {
        let wit = argmax::trace::<Val>(x).unwrap();
        assert_eq!(wit.token, *t, "row {i}");
        let air = ArgmaxAir::new(x.len()).unwrap();
        assert_eq!(local(&air, &wit.trace), (BTreeSet::new(), BTreeSet::new()), "row {i}");
        let u = runner_up(x, *t);
        assert_ne!(local(&air, &argmax::trace_claiming(x, u)), (BTreeSet::new(), BTreeSet::new()), "row {i}: {u}");
        println!("row {i}: token {t}, runner-up {u} rejected");
    }
}
