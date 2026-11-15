//! `poc-zk prove` and `poc-zk verify` on job files: proofs written and accepted, elements
//! out of scope excluded, and statements the proofs are not for rejected.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;
use poc_zk::b3tree::cv_bytes;
use poc_zk::poc::{Element, Op, QWEN3_4B, Statement};
use serde_json::{Value, json};

const LAYER: usize = 4;

/// A batch of a job file for the statement, its witness written to `dir`.
fn batch(dir: &Path, name: &str, op: &str, st: &Statement, openings: &[(Element, Vec<Value>)]) -> Value {
    let (layouts, plan) = (st.layouts(), st.plan().unwrap());
    let mut layout = serde_json::Map::new();
    for (&tree, groups) in &plan.groups {
        let l = layouts.get(tree).unwrap();
        let places: serde_json::Map<String, Value> = groups.iter().map(|g| (g.clone(), json!(l.place(l.entry(g).unwrap())))).collect();
        layout.insert(tree.name().into(), json!({"size": l.size(), "groups": places}));
    }
    let mut roots = serde_json::Map::new();
    for (tree, c) in &st.roots {
        roots.insert(tree.name().into(), json!(hex(&cv_bytes(&c.root))));
        roots.insert(format!("{tree}key"), json!(hex(&cv_bytes(&c.key))));
    }
    let witness = json!({"elements": openings.iter().map(|(e, o)| json!({"element": e, "openings": o})).collect::<Vec<_>>()});
    std::fs::write(dir.join(format!("{name}.witness.json")), witness.to_string()).unwrap();
    json!({"layer": st.layer, "op": op, "elements": st.elements, "roots": roots, "layout": layout,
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
    let dims = json!({"layers": 36, "hidden": 2560, "ffn": 9728, "heads": 32, "kv_heads": 8, "head_dim": 128, "vocab": 151936, "kv_rows": false});
    let t = token(&QWEN3_4B, TOKENS);
    let token = json!({"tokens": t.tokens, "t": t.t, "ctx": t.ctx, "cos": t.cos, "sin": t.sin});
    std::fs::write(&path, json!({"dims": dims, "token": token, "batches": batches}).to_string()).unwrap();
    path
}

#[test]
fn prove_and_verify_jobs() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // silu on two elements; res2 on three, one of them out of scope; rms2; the last layer's
    // res2, which writes R1's hidden state
    let silu = statement(QWEN3_4B, Op::Silu, Some(LAYER), elements(&[3, 700]));
    let res = statement(QWEN3_4B, Op::Res(2), Some(LAYER), elements(&[3, 4, 700]));
    let rms = statement(QWEN3_4B, Op::Rms(2), Some(LAYER), vec![vec![]]);
    let last = statement(QWEN3_4B, Op::Res(2), Some(35), elements(&[3]));
    let mut batches = vec![];
    for (name, op, st) in [("silu", "silu", &silu), ("res", "res2", &res), ("rms", "rms2", &rms), ("last", "res2", &last)] {
        let mut data = data(st);
        if name == "res" {
            let uses = st.uses();
            data.set(&uses[1][0], &[0x7FC1]); // two NaNs: out of scope
            data.set(&uses[1][1], &[0xFFC2]);
        }
        let c = commit(&data);
        let st = with_roots(st, &c);
        batches.push(batch(&dir, name, op, &st, &openings(&st, &c)));
    }
    let jobs = write_jobs(&dir, "prove.json", batches.clone());
    let (code, results) = run(&["prove", "--workers", "2"], &jobs);
    assert_eq!(code, 0);
    let proven: Vec<(bool, Value, usize)> = results.iter().map(|r| (r["ok"].as_bool().unwrap(), r["elements"].clone(), r["excluded"].as_array().unwrap().len())).collect();
    assert_eq!(proven, vec![(true, json!([[3], [700]]), 0), (true, json!([[3], [700]]), 1), (true, json!([[]]), 0), (true, json!([[3]]), 0)], "{results:?}");
    assert_eq!(results[1]["excluded"][0]["element"], json!([4]));
    assert_eq!(results[1]["excluded"][0]["kind"], json!("out_of_scope"));

    // the verifier's statements: public data only, res2 without the excluded element
    let public = |b: &Value, elements: Value| {
        let mut b = b.clone();
        b.as_object_mut().unwrap().remove("witness");
        b["elements"] = elements;
        b
    };
    let statements = vec![public(&batches[0], json!([[3], [700]])), public(&batches[1], json!([[3], [700]])), public(&batches[2], json!([[]])), public(&batches[3], json!([[3]]))];
    let (code, results) = run(&["verify"], &write_jobs(&dir, "verify.json", statements.clone()));
    assert_eq!(code, 0);
    assert!(results.iter().all(|r| r["ok"] == json!(true)), "{results:?}");

    // statements the proofs are not for
    let mut bad = vec![public(&batches[1], json!([[3], [4], [700]]))];
    let mut replayed = statements[1].clone();
    replayed["proof"] = statements[0]["proof"].clone();
    bad.push(replayed);
    let mut other_layout = statements[0].clone();
    other_layout["layout"]["R2"]["groups"]["L4/silu"] = json!(0);
    bad.push(other_layout);
    let mut other_root = statements[2].clone();
    other_root["roots"]["R2"] = statements[2]["roots"]["R2key"].clone();
    bad.push(other_root);
    let mut missing = statements[0].clone();
    missing["proof"] = json!("proofs/none.bin");
    bad.push(missing);
    let mut other_r1 = statements[3].clone();
    other_r1["roots"]["R1"] = statements[3]["roots"]["R1key"].clone();
    bad.push(other_r1);
    let mut other_size = statements[3].clone();
    other_size["layout"]["R1"]["size"] = json!(other_size["layout"]["R1"]["size"].as_u64().unwrap() + 1024);
    bad.push(other_size);
    let (code, results) = run(&["verify", "--workers", "2"], &write_jobs(&dir, "bad.json", bad));
    assert_eq!(code, 0);
    let kinds: Vec<(bool, &str)> = results.iter().map(|r| (r["ok"].as_bool().unwrap(), r["error"]["kind"].as_str().unwrap())).collect();
    let want = vec![(false, "proof"), (false, "proof"), (false, "statement"), (false, "proof"), (false, "proof"), (false, "proof"), (false, "statement")];
    assert_eq!(kinds, want, "{results:?}");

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
