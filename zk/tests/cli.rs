//! `poc-zk prove` and `poc-zk verify` on job files: proofs written and accepted, elements
//! out of scope excluded, and statements the proofs are not for rejected; one proof per
//! batch, and batches sharing proofs in bundles.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;
use poc_zk::b3tree::cv_bytes;
use poc_zk::poc::{Op, Statement};
use serde_json::{Value, json};

const LAYER: usize = 4;

fn statement(op: Op) -> Statement {
    blank(LAYER, op, 500, 0, 0)
}

/// A batch of a job file for the statement, its witness written to `dir`.
fn batch(dir: &Path, name: &str, op: &str, elements: &[usize], st: &Statement, openings: &[(Option<usize>, Vec<Value>)]) -> Value {
    let (d, l) = (st.dims, st.layer);
    let mut r2 = serde_json::Map::new();
    for g in st.tensors() {
        r2.insert(g.name(l), json!(d.r2_index(l, g)));
    }
    let w: serde_json::Map<String, Value> = st.weights().map(|(w, _)| (w.name(l), json!(d.w_index(l, w)))).into_iter().collect();
    let witness = json!({"elements": openings.iter().map(|(e, o)| json!({"element": e, "openings": o})).collect::<Vec<_>>()});
    std::fs::write(dir.join(format!("{name}.witness.json")), witness.to_string()).unwrap();
    let hex32 = |cv| hex(&cv_bytes(&cv));
    json!({"layer": l, "op": op, "elements": elements,
           "roots": {"W": hex32(st.w_root), "Wkey": hex32(st.w_key), "R2": hex32(st.r2_root), "R2key": hex32(st.r2_key)},
           "layout": {"r2_groups": d.r2_groups(), "w_groups": d.w_groups(), "index": {"R2": r2, "W": w}},
           "proof": format!("proofs/{name}.bin"), "witness": format!("{name}.witness.json")})
}

/// The exit code, the results per batch, and the bundles.
fn run_all(args: &[&str], jobs: &Path) -> (i32, Vec<Value>, Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_poc-zk")).args(&args[..1]).arg(jobs).args(&args[1..]).output().unwrap();
    let code = out.status.code().unwrap();
    if code != 0 {
        return (code, vec![], Value::Null);
    }
    let out = serde_json::from_slice::<Value>(&out.stdout).unwrap();
    (code, out["results"].as_array().unwrap().clone(), out["bundles"].clone())
}

fn run(args: &[&str], jobs: &Path) -> (i32, Vec<Value>) {
    let (code, results, _) = run_all(args, jobs);
    (code, results)
}

/// One proof per batch.
const ALONE: (usize, usize) = (0, 1);

/// A job file with the caps (rows, parts) of its bundles; none: the default.
fn write_bundled(dir: &Path, name: &str, batches: Vec<Value>, caps: Option<(usize, usize)>) -> PathBuf {
    let path = dir.join(name);
    let dims = json!({"layers": 36, "hidden": 2560, "ffn": 9728, "heads": 32, "kv_heads": 8, "head_dim": 128, "vocab": 151_936, "kv_rows": false});
    let mut jobs = json!({"dims": dims, "tokens": 500, "batches": batches});
    if let Some((rows, parts)) = caps {
        jobs["bundle"] = json!({"rows": rows, "parts": parts});
    }
    std::fs::write(&path, jobs.to_string()).unwrap();
    path
}

fn write_jobs(dir: &Path, name: &str, batches: Vec<Value>) -> PathBuf {
    write_bundled(dir, name, batches, Some(ALONE))
}

/// silu on two elements; res on three, one of them out of scope; rms: the batches with their
/// witnesses in `dir`.
fn three_batches(dir: &Path) -> Vec<Value> {
    let silu = statement(Op::Silu(vec![3, 700]));
    let res = statement(Op::Res(vec![3, 4, 700]));
    let rms = statement(Op::Rms);
    let mut batches = vec![];
    for (name, op, st) in [("silu", "silu", &silu), ("res", "res", &res), ("rms", "rms", &rms)] {
        let mut data = data(st);
        if name == "res" {
            (data.r2[0][4], data.r2[1][4]) = (0x7FC1, 0xFFC2); // two NaNs: out of scope
        }
        let c = commit(st, &data);
        let st = with_roots(st, &c);
        batches.push(batch(dir, name, op, st.op.elements(), &st, &openings(&st, &c)));
    }
    batches
}

/// The verifier's batch: public data only, on `elements`.
fn public(b: &Value, elements: Value) -> Value {
    let mut b = b.clone();
    b.as_object_mut().unwrap().remove("witness");
    b["challenge"] = b["elements"].clone();
    b["elements"] = elements;
    b
}

#[test]
fn prove_and_verify_jobs() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let batches = three_batches(&dir);
    let jobs = write_jobs(&dir, "prove.json", batches.clone());
    let (code, results) = run(&["prove", "--workers", "2"], &jobs);
    assert_eq!(code, 0);
    let proven: Vec<(bool, Value, usize)> = results.iter().map(|r| (r["ok"].as_bool().unwrap(), r["elements"].clone(), r["excluded"].as_array().unwrap().len())).collect();
    assert_eq!(proven, vec![(true, json!([3, 700]), 0), (true, json!([3, 700]), 1), (true, json!([]), 0)], "{results:?}");
    assert_eq!(results[1]["excluded"][0]["element"], json!(4));
    assert_eq!(results[1]["excluded"][0]["kind"], json!("out_of_scope"));

    // the verifier's statements: public data only, res without the excluded element
    let statements = vec![public(&batches[0], json!([3, 700])), public(&batches[1], json!([3, 700])), public(&batches[2], json!([]))];
    let (code, results) = run(&["verify"], &write_jobs(&dir, "verify.json", statements.clone()));
    assert_eq!(code, 0);
    assert!(results.iter().all(|r| r["ok"] == json!(true)), "{results:?}");

    // statements the proofs are not for
    let mut bad = vec![public(&batches[1], json!([3, 4, 700]))];
    let mut replayed = statements[1].clone();
    replayed["proof"] = statements[0]["proof"].clone();
    bad.push(replayed);
    let mut other_layout = statements[0].clone();
    other_layout["layout"]["index"]["R2"]["L4/silu"] = json!(0);
    bad.push(other_layout);
    let mut other_root = statements[2].clone();
    other_root["roots"]["R2"] = statements[2]["roots"]["R2key"].clone();
    bad.push(other_root);
    let mut missing = statements[0].clone();
    missing["proof"] = json!("proofs/none.bin");
    bad.push(missing);
    let (code, results) = run(&["verify", "--workers", "2"], &write_jobs(&dir, "bad.json", bad));
    assert_eq!(code, 0);
    let kinds: Vec<(bool, &str)> = results.iter().map(|r| (r["ok"].as_bool().unwrap(), r["error"]["kind"].as_str().unwrap())).collect();
    assert_eq!(kinds, vec![(false, "proof"), (false, "proof"), (false, "statement"), (false, "proof"), (false, "proof")], "{results:?}");

    // check: what prove proves, without proofs
    let (code, results) = run(&["check"], &jobs);
    assert_eq!(code, 0);
    let checked: Vec<(bool, Value, usize)> = results.iter().map(|r| (r["ok"].as_bool().unwrap(), r["elements"].clone(), r["excluded"].as_array().unwrap().len())).collect();
    assert_eq!(checked, proven);

    // a proof that takes longer than --timeout is given up after its attempts
    let slow = write_jobs(&dir, "slow.json", vec![batches[2].clone()]);
    let (code, results) = run(&["prove", "--timeout", "1"], &slow);
    assert_eq!(code, 0);
    if results[0]["ok"] == json!(false) {
        assert_eq!(results[0]["error"]["reason"], json!("no proof after 3 attempts of 1 s"));
    }

    // usage
    assert_eq!(run(&["lint"], &jobs).0, 2);
    assert_eq!(run(&["prove", "--workers", "0"], &jobs).0, 2);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Batches that share proofs: one proof for the three batches, which is a proof of exactly
/// these batches on these elements, in this order.
#[test]
fn bundles() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("cli_bundles_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let batches = three_batches(&dir);
    let jobs = write_bundled(&dir, "prove.json", batches.clone(), None);
    let (code, results, bundles) = run_all(&["prove"], &jobs);
    assert_eq!(code, 0);
    assert_eq!(bundles, json!([[0, 1, 2]]));
    let proven: Vec<(bool, Value, usize)> = results.iter().map(|r| (r["ok"].as_bool().unwrap(), r["elements"].clone(), r["excluded"].as_array().unwrap().len())).collect();
    assert_eq!(proven, vec![(true, json!([3, 700]), 0), (true, json!([3, 700]), 1), (true, json!([]), 0)], "{results:?}");
    // one proof file, the first batch's, and its size in the first result
    let files: Vec<String> = std::fs::read_dir(dir.join("proofs")).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
    assert_eq!(files, vec!["silu.bin"]);
    let size = std::fs::metadata(dir.join("proofs/silu.bin")).unwrap().len();
    assert_eq!(results.iter().map(|r| r["proof_bytes"].as_u64().unwrap()).collect::<Vec<_>>(), vec![size, 0, 0]);
    let (code, checked, _) = run_all(&["check"], &jobs);
    assert_eq!(code, 0);
    assert_eq!(checked.iter().map(|r| r["elements"].clone()).collect::<Vec<_>>(), results.iter().map(|r| r["elements"].clone()).collect::<Vec<_>>());

    let statements = vec![public(&batches[0], json!([3, 700])), public(&batches[1], json!([3, 700])), public(&batches[2], json!([]))];
    let verdicts = |name: &str, batches: Vec<Value>, caps: Option<(usize, usize)>| -> Vec<(bool, String)> {
        let (code, results) = run(&["verify"], &write_bundled(&dir, name, batches, caps));
        assert_eq!(code, 0);
        results.iter().map(|r| (r["ok"].as_bool().unwrap(), r["error"]["kind"].as_str().unwrap_or("").to_string())).collect()
    };
    let rejected = |v: &[(bool, String)]| v.iter().all(|(ok, kind)| !ok && kind == "proof");
    assert!(verdicts("verify.json", statements.clone(), None).iter().all(|v| v.0));

    // not a proof of: the excluded element too
    let mut all = statements.clone();
    all[1] = public(&batches[1], json!([3, 4, 700]));
    assert!(rejected(&verdicts("all.json", all, None)));
    // fewer batches than the prover proved
    let mut fewer = statements.clone();
    fewer[0]["absent"] = json!(true);
    assert!(rejected(&verdicts("fewer.json", fewer, None)));
    // the batches in another order
    let mut order = vec![statements[2].clone(), statements[1].clone(), statements[0].clone()];
    order[0]["proof"] = statements[0]["proof"].clone();
    assert!(rejected(&verdicts("order.json", order, None)));
    // other bundles: one proof per batch
    assert!(rejected(&verdicts("alone.json", statements.clone(), Some(ALONE))));
    // another root in one batch
    let mut root = statements.clone();
    root[2]["roots"]["R2"] = statements[2]["roots"]["R2key"].clone();
    assert!(rejected(&verdicts("root.json", root, None)));
    // a statement that cannot be built is a bundle of its own, and the others are not what was proven
    let mut layout = statements.clone();
    layout[1]["layout"]["index"]["R2"]["L4/res1"] = json!(0);
    assert_eq!(verdicts("layout.json", layout, None).iter().map(|v| v.1.as_str()).collect::<Vec<_>>(), vec!["proof", "statement", "proof"]);

    // caps of two statements: two bundles, two proofs, which the default caps do not accept
    let two = write_bundled(&dir, "two.json", batches.clone(), Some((4096, 2)));
    std::fs::remove_dir_all(dir.join("proofs")).unwrap();
    let (code, results, bundles) = run_all(&["prove", "--workers", "2"], &two);
    assert_eq!((code, bundles), (0, json!([[0, 1], [2]])));
    assert!(results.iter().all(|r| r["ok"] == json!(true)));
    assert_eq!(results.iter().map(|r| r["bundle"].as_u64().unwrap()).collect::<Vec<_>>(), vec![0, 0, 2]);
    assert!(verdicts("verify_two.json", statements.clone(), Some((4096, 2))).iter().all(|v| v.0));
    assert!(rejected(&verdicts("verify_default.json", statements.clone(), None)));

    // a batch the prover cannot prove leaves its bundle: the others are proven without it
    let mut broken = batches.clone();
    broken[1]["witness"] = json!("none.json");
    std::fs::remove_dir_all(dir.join("proofs")).unwrap();
    let (code, results, bundles) = run_all(&["prove"], &write_bundled(&dir, "broken.json", broken, None));
    assert_eq!((code, bundles), (0, json!([[0, 1, 2]])));
    assert_eq!(results.iter().map(|r| r["ok"].as_bool().unwrap()).collect::<Vec<_>>(), vec![true, false, true]);
    let mut without = statements.clone();
    without[1]["absent"] = json!(true);
    assert_eq!(verdicts("without.json", without, None).iter().map(|v| v.0).collect::<Vec<_>>(), vec![true, false, true]);
    assert!(rejected(&verdicts("with.json", statements, None)));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A job file of token 385, with the default caps of its bundles.
fn write_token(dir: &Path, name: &str, batches: Vec<Value>) -> PathBuf {
    let path = write_bundled(dir, name, batches, None);
    let mut jobs: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    jobs["token"] = json!(385);
    std::fs::write(&path, jobs.to_string()).unwrap();
    path
}

/// A batch of a job file for a statement that reads R1 as well: its roots, and the PoC's offsets
/// of the leaves it reads there (`r1.Layout`): (group, leaf, byte offset).
fn batch_r1(dir: &Path, name: &str, st: &Statement, openings: &[(Option<usize>, Vec<Value>)], leaves: Vec<(String, usize, usize)>) -> Value {
    let mut b = batch(dir, name, st.op.name(), st.op.elements(), st, openings);
    let hex32 = |cv| hex(&cv_bytes(&cv));
    b["roots"]["R1"] = json!(hex32(st.r1_root));
    b["roots"]["R1key"] = json!(hex32(st.r1_key));
    b["layout"]["flat"] = json!({"R1": {"bytes": st.dims.flat_bytes(st.tokens, true), "leaves": leaves}});
    b
}

/// The elements around the layers as jobs: the embedding lookup (layer 0, no elements; its row
/// is the prover's), the last layer's residual add into R1's hidden state, the final norm of it
/// and the LM head (the last layer's), proven in one bundle and verified from public data; a job
/// whose R1 layout puts the token id or the hidden state elsewhere is not a statement.
#[test]
fn around_the_layers() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("cli_around_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let last = poc_zk::poc::QWEN3_4B.layers - 1;
    let mut batches = vec![];
    for (name, layer, op) in [("embed", 0, Op::Embed), ("res", last, Op::Res(vec![3, 700])), ("final_norm", last, Op::FinalNorm), ("lm_head", last, Op::LmHead(vec![3, 151_935]))] {
        let st = blank(layer, op, 500, 385, 0);
        let c = commit(&st, &data(&st));
        let st = with_roots(&st, &c);
        let (d, leaf) = (st.dims, st.token - st.ctx);
        let hidden = d.flat_hidden(st.tokens) + 2 * d.hidden * leaf;
        let leaves = match &st.op {
            Op::Embed => vec![("tokens".into(), leaf, 4 * leaf)],
            Op::LmHead(_) => vec![],
            _ => vec![("hidden".into(), leaf, hidden)],
        };
        let b = if leaves.is_empty() { batch(&dir, name, name, st.op.elements(), &st, &openings(&st, &c)) } else { batch_r1(&dir, name, &st, &openings(&st, &c), leaves) };
        batches.push(b);
    }
    let jobs = write_token(&dir, "prove.json", batches.clone());
    let (code, results, bundles) = run_all(&["prove"], &jobs);
    assert_eq!((code, bundles), (0, json!([[0, 1, 2, 3]])));
    assert!(results.iter().all(|r| r["ok"] == json!(true)), "{results:?}");
    let statements: Vec<Value> = batches.iter().map(|b| public(b, b["elements"].clone())).collect();
    let (code, results) = run(&["verify"], &write_token(&dir, "verify.json", statements.clone()));
    assert_eq!(code, 0);
    assert!(results.iter().all(|r| r["ok"] == json!(true)), "{results:?}");
    // R1's token id and hidden state elsewhere than the PoC's layout puts them
    let mut moved = statements.clone();
    moved[0]["layout"]["flat"]["R1"]["leaves"][0][2] = json!(4 * 386);
    moved[2]["layout"]["flat"]["R1"]["leaves"][0][2] = json!(2048 + 5120 * 384);
    let (code, results) = run(&["verify"], &write_token(&dir, "moved.json", moved));
    assert_eq!(code, 0);
    let kinds: Vec<&str> = results.iter().map(|r| r["error"]["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, vec!["statement", "proof", "statement", "proof"], "{results:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}
