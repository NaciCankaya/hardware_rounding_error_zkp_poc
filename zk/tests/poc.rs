//! The MLP's elements against the PoC's commitments, paths inside the proof.

mod common;

use std::time::Instant;

use common::*;
use poc_zk::b3tree::{self, cv_bytes, cv_of};
use poc_zk::job;
use poc_zk::poc::{self, Dims, Error, Kind, Op, Opened, PointAir, Proj, QWEN3_4B, Qk, R2, Statement, W};
use poc_zk::stark::{self, HIDDEN_FRI, Val};
use serde_json::{Value, json};

#[test]
fn tree_matches_blake3() {
    for len in [1, 32, 64, 65, 1023, 1024, 1025, 2048, 3 * 1024 + 7, 5120, 12736, 19456, 165_952] {
        let key: [u8; 32] = bytes(len as u64, 32).try_into().unwrap();
        let data = bytes(len as u64 + 1, len);
        let t = Tree::new(&cv_of(&key), data.clone());
        assert_eq!(cv_bytes(&t.root()), *blake3::keyed_hash(&key, &data).as_bytes(), "len {len}");
        assert_eq!(cv_bytes(&b3tree::key_commitment(&cv_of(&key))), *blake3::hash(&key).as_bytes());
    }
}

/// The add gadget's result is the machine's, on every pair of exponents in [-40, 40] and
/// signs with a few significands each, and on zeros (every pattern: `tests/pointwise.rs`).
#[test]
fn add_matches_fp32() {
    let air = PointAir { kind: Kind::Add, n: 1 };
    let sigs = [0u16, 1, 0x3F, 0x40, 0x7E, 0x7F];
    let mut patterns = vec![0u16, 0x8000];
    for sign in [0u16, 0x8000] {
        for biased in 87u16..=167 {
            patterns.extend(sigs.iter().map(|m| sign | (biased << 7) | m));
        }
    }
    let mut checked = 0;
    for &a in &patterns {
        for &b in &patterns {
            // a narrower band of exponent differences, every significand
            if (a >> 7 & 0xFF).abs_diff(b >> 7 & 0xFF) > 14 && a & 0x7F != 0x7F && a != 0 {
                continue;
            }
            let (_, out) = air.trace::<Val>(&[(a, b)]).unwrap();
            assert_eq!(out[0], add(a, b), "{a:#06x} + {b:#06x}");
            checked += 1;
        }
    }
    for (a, b) in bf16(11, 20000).into_iter().zip(bf16(12, 20000)) {
        assert_eq!(air.trace::<Val>(&[(a, b)]).unwrap().1[0], add(a, b), "{a:#06x} + {b:#06x}");
        // near-cancellation: the same exponent, the other sign
        let c = (a ^ 0x8000) & !0x7F | (b & 0x7F);
        assert_eq!(air.trace::<Val>(&[(a, c)]).unwrap().1[0], add(a, c), "{a:#06x} + {c:#06x}");
    }
    println!("{checked} structured pairs");
}

/// The tensors of R2 and W in the order of `slices.r2_groups` and `slices.w_groups`.
fn layouts(d: &Dims) -> (Vec<String>, Vec<String>) {
    let mut r2 = vec!["embed".to_string()];
    for l in 0..if d.kv_rows { d.layers } else { 0 } {
        for h in 0..d.kv_heads {
            r2.extend([format!("k/{l}/{h}"), format!("v/{l}/{h}")]);
        }
    }
    for l in 0..d.layers {
        r2.extend(["rms1", "q_proj", "k_proj", "q_norm", "k_norm", "q_rope"].map(|g| format!("L{l}/{g}")));
        for h in 0..d.heads {
            r2.extend(["score", "soft", "state", "acc"].map(|g| format!("L{l}/fa2/{h}/{g}")));
        }
        r2.extend(["fa2_out", "o_proj", "res1", "rms2", "gate", "up", "silu", "mul", "down"].map(|g| format!("L{l}/{g}")));
        if l + 1 < d.layers {
            r2.push(format!("L{l}/res2"));
        }
    }
    r2.extend(["final_norm".into(), "logits".into()]);
    let mut w = vec![];
    for l in 0..d.layers {
        w.extend(["q", "k", "v", "o", "gate", "up", "down", "rms1", "rms2", "q_norm", "k_norm"].map(|g| format!("L{l}/{g}.w")));
    }
    w.extend(["norm.w".into(), "embed.w".into()]);
    (r2, w)
}

#[test]
fn index_formulas() {
    for kv_rows in [false, true] {
        let d = Dims { kv_rows, ..QWEN3_4B };
        let (r2, w) = layouts(&d);
        assert_eq!((r2.len(), w.len()), (d.r2_groups(), d.w_groups()));
        for l in 0..d.layers {
            use R2::*;
            for g in [Prev, Rms1, QProj, KProj, QNorm, KNorm, QRope, Fa2Out, OProj, Res1, Rms2, Gate, Up, Silu, Mul, Down, Res2] {
                if g != R2::Res2 || l + 1 < d.layers {
                    assert_eq!(r2[d.r2_index(l, g)], g.name(l));
                }
            }
            assert_eq!(R2::Prev.name(l), if l == 0 { "embed".to_string() } else { format!("L{}/res2", l - 1) });
            for t in [W::Q, W::K, W::V, W::O, W::Gate, W::Up, W::Down, W::Rms1, W::Rms2, W::QNorm, W::KNorm] {
                assert_eq!(w[d.w_index(l, t)], t.name(l));
            }
        }
    }
}

fn check(st: &Statement, o: &Opened) -> (Vec<Vec<usize>>, bool) {
    let traces = poc::traces(st, o).unwrap();
    stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]])
}

/// The AIRs reject the statement on these openings, or no traces can be built from them.
fn rejected(st: &Statement, o: &Opened) -> bool {
    let Ok(traces) = poc::traces(st, o) else { return true };
    let (rows, balanced) = stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]]);
    rows.iter().any(|r| !r.is_empty()) || !balanced
}

/// The operations of the tests: two elements in one block, two in one chunk, others apart.
fn ops() -> Vec<Op> {
    let e = vec![3, 4, 40, 700, 2559];
    vec![
        Op::Rms,
        Op::Gemm(Proj::Gate, vec![3, 700]),
        Op::Gemm(Proj::Up, vec![9727]),
        Op::Gemm(Proj::Down, vec![5, 6]),
        Op::Silu(e.clone()),
        Op::Mul(e.clone()),
        Op::Res(e.clone()),
        Op::Rms1,
        Op::Gemm(Proj::Q, vec![3, 4095]),
        Op::Gemm(Proj::K, vec![1023]),
        Op::Gemm(Proj::O, vec![5, 6]),
        Op::Res1(e),
        Op::QkNorm(Qk::Q, vec![5]),
        Op::QkNorm(Qk::K, vec![7]),
    ]
}

/// The openings of `data`, committed with its own roots.
fn open(st: &Statement, data: &Data) -> (Statement, Opened) {
    let c = commit(st, data);
    (with_roots(st, &c), job::opened(st, &parse(&openings(st, &c))).unwrap())
}

#[test]
fn constraints_and_tampering() {
    for op in ops() {
        let (st, data, o) = setup(20, op.clone());
        assert_eq!(check(&st, &o), (vec![vec![], vec![]], true), "{op:?}");
        assert!(poc::witness(&st, &o).is_ok(), "{op:?}");

        // another value of an input or of the output on an element
        let j = match &op {
            Op::QkNorm(_, e) => st.dims.head_dim * e[0] + 17,
            _ => op.elements().last().copied().unwrap_or(17),
        };
        for t in 0..data.r2.len() {
            let mut bad = data.clone();
            let j = j % bad.r2[t].len();
            bad.r2[t][j] ^= 1;
            let (own, o_bad) = open(&st, &bad);
            // under the statement's roots
            assert!(poc::witness(&st, &o_bad).is_err(), "{op:?}: tensor {t}");
            assert!(rejected(&st, &o_bad), "{op:?}: tensor {t}");
            // committed as such: the output no longer is the relation's
            if t + 1 == data.r2.len() {
                assert!(matches!(poc::witness(&own, &o_bad), Err(Error::Relation(_))), "{op:?}");
                assert!(rejected(&own, &o_bad), "{op:?}: output committed as such");
            }
        }
        // a key that is not the committed one
        let mut bad = o.clone();
        bad.r2_key[0] ^= 1;
        assert!(matches!(poc::witness(&st, &bad), Err(Error::Opening(_))), "{op:?}: key");
        assert!(rejected(&st, &bad), "{op:?}: key");
        // a weight row that is not the committed one
        if let Some(&n) = data.rows.keys().next() {
            let mut bad = data.clone();
            bad.rows.get_mut(&n).unwrap()[0] ^= 1;
            let (_, o_bad) = open(&st, &bad);
            assert!(poc::witness(&st, &o_bad).is_err(), "{op:?}: weight row");
            assert!(rejected(&st, &o_bad), "{op:?}: weight row");
        }
        // the statement of another layer, root or operation
        let mut other = vec![Statement { layer: 21, ..st.clone() }, Statement { r2_root: st.r2_key, ..st.clone() }];
        if o.w.is_some() {
            other.push(Statement { w_root: st.w_key, ..st.clone() });
        }
        other.push(Statement {
            op: match &op {
                Op::Rms => Op::Rms,
                Op::Rms1 => Op::Rms1,
                Op::Res1(e) => Op::Res1(e.iter().map(|n| n ^ 1).collect()),
                Op::QkNorm(qk, e) => Op::QkNorm(*qk, e.iter().map(|n| n ^ 1).collect()),
                Op::Gemm(Proj::Gate, e) => Op::Gemm(Proj::Up, e.clone()),
                Op::Gemm(p, e) => Op::Gemm(*p, e.iter().map(|n| n ^ 1).collect()),
                Op::Silu(e) => Op::Silu(e.iter().map(|n| n ^ 1).collect()),
                Op::Mul(e) => Op::Res(e.clone()),
                Op::Res(e) => Op::Res(e.iter().map(|n| n ^ 1).collect()),
            },
            ..st.clone()
        });
        for (i, other) in other.iter().enumerate() {
            assert!(*other == st || rejected(other, &o), "{op:?}: statement {i}");
        }
    }
}

/// Each element's openings (`common::openings`), and a change to them.
type Openings = Vec<(Option<usize>, Vec<Value>)>;
type Change<'a> = Box<dyn Fn(&mut Openings) + 'a>;

/// Openings that are malformed, inconsistent or incomplete: an error, never a panic.
#[test]
fn malformed_openings() {
    // 3 and 4 share a chunk of every tensor, 700 lies in the next one
    let (st, data, _) = setup(20, Op::Mul(vec![3, 4, 700]));
    let c = commit(&st, &data);
    let good = openings(&st, &c);
    let attempt = |f: &dyn Fn(&mut Openings)| {
        let mut o = good.clone();
        f(&mut o);
        let parsed: Vec<job::PocOpening> = o.iter().flat_map(|(_, x)| x).map(|x| serde_json::from_value(x.clone()).unwrap()).collect();
        job::opened(&st, &parsed).and_then(|o| poc::witness(&st, &o).map(|_| ()))
    };
    assert_eq!(attempt(&|_| {}), Ok(()));
    let flip = |s: &mut Value| {
        let h = s.as_str().unwrap().to_string();
        *s = json!(format!("{}{}", if &h[..1] == "0" { "1" } else { "0" }, &h[1..]));
    };
    // every opening of a tensor, in every element's
    let every = |o: &mut Openings, g: R2, f: &dyn Fn(&mut Value)| {
        for x in o.iter_mut().flat_map(|(_, x)| x).filter(|x| x["group"] == json!(g.name(20))) {
            f(x);
        }
    };
    let digest = 2 * (32 * st.dims.r2_index(20, R2::Mul) % 1024);
    let cases: Vec<(&str, Change)> = vec![
        ("a shared chunk with other bytes", Box::new(|o| flip(&mut o[0].1[2]["chunks"][0]["bytes"]))),
        ("a shared path with another sibling", Box::new(|o| flip(&mut o[0].1[2]["chunks"][0]["path"][1]))),
        ("a sibling the opened chunks contradict", Box::new(|o| every(o, R2::Silu, &|x| if x["start"] != json!(700) { flip(&mut x["chunks"][0]["path"][0]) }))),
        ("a path of the wrong length", Box::new(|o| o[2].1[1]["chunks"][0]["path"].as_array_mut().unwrap().pop().map(drop).unwrap())),
        ("a chunk of the wrong length", Box::new(|o| o[2].1[1]["chunks"][0]["bytes"] = json!("00"))),
        ("a group the statement does not read", Box::new(|o| o[2].1[1]["group"] = json!("L20/gate"))),
        ("another tree", Box::new(|o| o[2].1[1]["tree"] = json!("R1"))),
        ("two keys", Box::new(|o| flip(&mut o[2].1[1]["key"]))),
        ("an element without its openings", Box::new(|o| drop(o.remove(2)))),
        ("another digest of the tensor in the list", Box::new(|o| {
            for g in [R2::Silu, R2::Up, R2::Mul] {
                every(o, g, &|x| {
                    let h = x["top"]["bytes"].as_str().unwrap().to_string();
                    let c = if &h[digest..digest + 1] == "0" { "1" } else { "0" };
                    x["top"]["bytes"] = json!(format!("{}{c}{}", &h[..digest], &h[digest + 1..]));
                })
            }
        })),
        ("not hex", Box::new(|o| o[1].1[0]["chunks"][0]["bytes"] = json!("zz"))),
    ];
    for (what, f) in cases {
        let r = attempt(&*f);
        println!("{what}: {r:?}");
        assert!(matches!(r, Err(Error::Opening(_))), "{what}: {r:?}");
    }
}

/// Elements that cannot be proven are found each on its own.
#[test]
fn exclusions() {
    let st = Statement { dims: QWEN3_4B, tokens: 500, layer: 3, op: Op::Res(vec![3, 4, 700]), w_root: [0; 8], w_key: [0; 8], r2_root: [0; 8], r2_key: b3tree::key_commitment(&key(R2_KEY)) };
    let mut data = data(&st);
    (data.r2[0][4], data.r2[1][4]) = (0x7FC1, 0xFFC2); // two NaNs: out of scope
    data.r2[2][700] ^= 1; // not the sum
    let (st, o) = open(&st, &data);
    let excluded = st.exclusions(&o).unwrap();
    assert_eq!(excluded.iter().map(|(e, err)| (*e, err.kind())).collect::<Vec<_>>(), vec![(4, "out_of_scope"), (700, "relation")]);
    assert!(matches!(poc::witness(&st, &o), Err(Error::OutOfScope(_))));
    let rest = Statement { op: Op::Res(vec![3]), ..st.clone() };
    assert!(poc::witness(&rest, &o).is_ok());
    // RMSNorm over fewer than 16 tokens takes another tree
    let (st, _, o) = setup(3, Op::Rms);
    assert!(matches!(Statement { tokens: 15, ..st }.exclusions(&o), Err(Error::OutOfScope(_))));
}

fn run(op: Op) -> Statement {
    let config = stark::hiding_config(HIDDEN_FRI);
    let (st, _, o) = setup(20, op);
    let (_, compressions) = poc::witness(&st, &o).unwrap();
    let t = Instant::now();
    let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
    let proving = t.elapsed();
    let t = Instant::now();
    poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
    let size = postcard::to_allocvec(&proof).unwrap().len();
    println!("{:?}: {compressions} compressions, prove {proving:.2?}, verify {:.2?}, proof {:.1} MB", st.op, t.elapsed(), size as f64 / 1e6);
    let mut bad = st.clone();
    bad.r2_root[0] ^= 1;
    assert!(poc::verify(HIDDEN_FRI, &config, &bad, &proof).is_err());
    let bad = Statement { layer: 19, ..st.clone() };
    assert!(poc::verify(HIDDEN_FRI, &config, &bad, &proof).is_err());
    // the proof of other elements of the same operation and shape
    if !st.op.elements().is_empty() {
        let bad = Statement { op: st.op.with_elements(st.op.elements().iter().map(|e| e ^ 1).collect()), ..st.clone() };
        assert!(poc::verify(HIDDEN_FRI, &config, &bad, &proof).is_err());
    }
    st
}

#[test]
fn prove_and_verify() {
    for op in ops() {
        run(op);
    }
}

/// 128 bits proven security for every operation at the batch sizes of `poc/zk.py`.
#[test]
fn security() {
    let d = QWEN3_4B;
    let spread = |n: usize, len: usize| (0..n).map(|i| i * (len / n)).collect::<Vec<usize>>();
    for op in [
        Op::Rms,
        Op::Gemm(Proj::Gate, spread(32, d.ffn)),
        Op::Gemm(Proj::Down, spread(8, d.hidden)),
        Op::Gemm(Proj::Down, spread(1, d.hidden)),
        Op::Silu(spread(64, d.ffn)),
        Op::Mul(spread(64, d.ffn)),
        Op::Res(spread(64, d.hidden)),
        Op::Res(spread(1, d.hidden)),
        Op::Rms1,
        Op::Gemm(Proj::Q, spread(32, d.q_dim())),
        Op::Gemm(Proj::K, spread(32, d.kv_dim())),
        Op::Gemm(Proj::O, spread(16, d.hidden)),
        Op::Res1(spread(64, d.hidden)),
        Op::QkNorm(Qk::Q, vec![31]),
        Op::QkNorm(Qk::K, vec![0]),
    ] {
        let st = Statement { dims: d, tokens: 500, layer: 0, op, w_root: [0; 8], w_key: [0; 8], r2_root: [0; 8], r2_key: [0; 8] };
        let (airs, heights) = st.airs().unwrap();
        let (proven, conjectured) = stark::security_hidden_batch(HIDDEN_FRI, &airs, &heights).unwrap();
        println!("{:?} ({} elements), heights {heights:?}: proven {} bits, conjectured {}", poc_name(&st.op), st.op.elements().len(), proven.security_bits(), conjectured.security_bits);
        assert!(proven.security_bits() >= 128, "{:?}", st.op);
    }
}

fn poc_name(op: &Op) -> &'static str {
    match op {
        Op::Rms => "rms",
        Op::Gemm(Proj::Gate, _) => "gate",
        Op::Gemm(Proj::Up, _) => "up",
        Op::Gemm(Proj::Down, _) => "down",
        Op::Silu(_) => "silu",
        Op::Mul(_) => "mul",
        Op::Res(_) => "res",
        Op::Rms1 => "rms1",
        Op::Gemm(Proj::Q, _) => "q",
        Op::Gemm(Proj::K, _) => "k",
        Op::Gemm(Proj::O, _) => "o",
        Op::Res1(_) => "res1",
        Op::QkNorm(Qk::Q, _) => "qnorm",
        Op::QkNorm(Qk::K, _) => "knorm",
    }
}

/// POC_OP=silu POC_N=16 cargo test --release --test poc bench -- --ignored --nocapture
#[test]
#[ignore]
fn bench() {
    let n: usize = std::env::var("POC_N").map_or(16, |s| s.parse().unwrap());
    let spread = |len: usize| (0..n).map(|i| 3 + (len - 4) / n * i).collect::<Vec<usize>>();
    let d = QWEN3_4B;
    let op = match std::env::var("POC_OP").as_deref().unwrap_or("gate") {
        "rms" => Op::Rms,
        "gate" => Op::Gemm(Proj::Gate, spread(d.ffn)),
        "up" => Op::Gemm(Proj::Up, spread(d.ffn)),
        "down" => Op::Gemm(Proj::Down, spread(d.hidden)),
        "silu" => Op::Silu(spread(d.ffn)),
        "mul" => Op::Mul(spread(d.ffn)),
        "res" => Op::Res(spread(d.hidden)),
        "rms1" => Op::Rms1,
        "q" => Op::Gemm(Proj::Q, spread(d.q_dim())),
        "k" => Op::Gemm(Proj::K, spread(d.kv_dim())),
        "o" => Op::Gemm(Proj::O, spread(d.hidden)),
        "res1" => Op::Res1(spread(d.hidden)),
        "qnorm" => Op::QkNorm(Qk::Q, vec![n % d.heads]),
        "knorm" => Op::QkNorm(Qk::K, vec![n % d.kv_heads]),
        other => panic!("POC_OP={other}"),
    };
    run(op);
}
