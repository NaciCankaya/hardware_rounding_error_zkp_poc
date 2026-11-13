//! `poc-zk prove` and `poc-zk verify` on job files: proofs written and accepted, elements
//! out of scope excluded, and statements the proofs are not for rejected.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;
use poc_zk::b3tree::{self, cv_bytes};
use poc_zk::poc::{Op, QWEN3_4B, Statement};
use serde_json::{Value, json};

const LAYER: usize = 4;

fn statement(op: Op) -> Statement {
    Statement { dims: QWEN3_4B, tokens: 500, layer: LAYER, op, w_root: [0; 8], w_key: b3tree::key_commitment(&key(W_KEY)), r2_root: [0; 8], r2_key: b3tree::key_commitment(&key(R2_KEY)) }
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

fn run(args: &[&str], jobs: &Path) -> (i32, Vec<Value>) {
    let out = Command::new(env!("CARGO_BIN_EXE_poc-zk")).args(&args[..1]).arg(jobs).args(&args[1..]).output().unwrap();
    let code = out.status.code().unwrap();
    let results = if code == 0 { serde_json::from_slice::<Value>(&out.stdout).unwrap()["results"].as_array().unwrap().clone() } else { vec![] };
    (code, results)
}

fn write_jobs(dir: &Path, name: &str, batches: Vec<Value>) -> PathBuf {
    let path = dir.join(name);
    let dims = json!({"layers": 36, "hidden": 2560, "ffn": 9728, "heads": 32, "kv_heads": 8, "head_dim": 128, "kv_rows": false});
    std::fs::write(&path, json!({"dims": dims, "tokens": 500, "batches": batches}).to_string()).unwrap();
    path
}

#[test]
fn prove_and_verify_jobs() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // silu on two elements; res on three, one of them out of scope; rms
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
        batches.push(batch(&dir, name, op, st.op.elements(), &st, &openings(&st, &c)));
    }
    let jobs = write_jobs(&dir, "prove.json", batches.clone());
    let (code, results) = run(&["prove", "--workers", "2"], &jobs);
    assert_eq!(code, 0);
    let proven: Vec<(bool, Value, usize)> = results.iter().map(|r| (r["ok"].as_bool().unwrap(), r["elements"].clone(), r["excluded"].as_array().unwrap().len())).collect();
    assert_eq!(proven, vec![(true, json!([3, 700]), 0), (true, json!([3, 700]), 1), (true, json!([]), 0)], "{results:?}");
    assert_eq!(results[1]["excluded"][0]["element"], json!(4));
    assert_eq!(results[1]["excluded"][0]["kind"], json!("out_of_scope"));

    // the verifier's statements: public data only, res without the excluded element
    let public = |b: &Value, elements: Value| {
        let mut b = b.clone();
        b.as_object_mut().unwrap().remove("witness");
        b["elements"] = elements;
        b
    };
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
