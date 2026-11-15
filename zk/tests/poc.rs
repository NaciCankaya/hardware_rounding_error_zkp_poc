//! The elements against the PoC's commitments, paths inside the proof.

mod common;

use std::time::Instant;

use common::*;
use poc_zk::b3tree::{self, cv_bytes, cv_of};
use poc_zk::job;
use poc_zk::layout::{self, BLOCK, Layout, Msg, Tree, n_blocks, n_tiles};
use poc_zk::plan::{Commitment, Opened};
use poc_zk::poc::{self, Dims, Error, Kind, Op, PointAir, Proj, QWEN3_4B, Statement, Token};
use poc_zk::stark::{self, HIDDEN_FRI, Val};
use serde_json::{Value, json};

#[test]
fn tree_matches_blake3() {
    for len in [1, 32, 64, 65, 1023, 1024, 1025, 2048, 3 * 1024 + 7, 5120, 12736, 19456, 165_952] {
        let key: [u8; 32] = bytes(len as u64, 32).try_into().unwrap();
        let data = bytes(len as u64 + 1, len);
        let t = FullTree::new(&cv_of(&key), data.clone());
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

/// The group tables are the PoC's, and so is R1's layout: a value row of the test vectors'
/// run (`zk_poc_vectors_Qwen3-4B_H100`, `honest_500`: v/1/0 of token 385, 500 tokens).
#[test]
fn group_tables() {
    for kv_rows in [false, true] {
        let d = Dims { kv_rows, ..QWEN3_4B };
        let (r2, w) = layouts(&d);
        let names = |g: Vec<(String, layout::Group)>| g.into_iter().map(|(n, _)| n).collect::<Vec<_>>();
        assert_eq!((names(layout::r2_groups(&d, 499, kv_rows)), names(layout::w_groups(&d))), (r2, w));
    }
    let r1 = Layout::flat(Tree::R1, &QWEN3_4B, 500, true);
    let e = r1.entry("v/1/0").unwrap();
    assert_eq!((r1.size(), r1.locate("v/1/0", e, 128 * 385)), (76_290_048, (Msg::Flat(Tree::R1), 6_422_528)));
    let e = r1.entry("hidden").unwrap();
    assert_eq!(r1.locate("hidden", e, 2560 * 3 + 7), (Msg::Flat(Tree::R1), 2048 + 5120 * 3 + 14));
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

/// The token of the FlashAttention cases: position 97 of 100, two tiles; the second (keys
/// 64..98) is processed first, and its last block has 2 keys.
fn fa2_token(d: &Dims) -> Token {
    token(d, 100)
}

/// The token of the cases with a cached context: position 200, the 9th of a request of 16
/// after 192 cached positions; four tiles, the last a partial block of 9 keys in R1.
fn cached_token(d: &Dims) -> Token {
    Token { tokens: 16, t: 200, ctx: 192, cos: vec![0; d.head_dim], sin: vec![0; d.head_dim], layer0: false }
}

/// RoPE tables at a position: BF16 values in [-1, 1] and some ±0.
fn tables(d: &Dims) -> (Vec<u16>, Vec<u16>) {
    let unit = |seed| bf16(seed, d.head_dim).into_iter().map(|x| if x & 0x7F == 1 { x & 0x8000 } else { x & 0x807F | 0x3F00 }).collect();
    (unit(30), unit(31))
}

/// The statements of the tests: every operation, in layer 20 and where they read or write
/// elsewhere (the first layer, the last), the value rows in R1 and in R2, the key and value
/// rows of a cached context in R0; two elements in one block, two in one chunk, others apart.
fn cases() -> Vec<Statement> {
    let st = |op, layer, e: Vec<Vec<usize>>| statement(QWEN3_4B, op, layer, e);
    let point = elements(&[3, 4, 40, 700, 2559]);
    let kv_rows = Dims { kv_rows: true, ..QWEN3_4B };
    let (cos, sin) = tables(&QWEN3_4B);
    let rope = |d: Dims, e| Statement { token: Token { cos: cos.clone(), sin: sin.clone(), ..token(&d, TOKENS) }, ..statement(d, Op::Rope, Some(20), e) };
    let fa2 = |d: Dims, op, e| Statement { token: fa2_token(&d), ..statement(d, op, Some(20), e) };
    let cached = |op, layer, e| Statement { token: cached_token(&QWEN3_4B), ..statement(QWEN3_4B, op, layer, e) };
    vec![
        // q heads 3 and 31 and k heads 7 and 0, apart and in one chunk of k_proj
        st(Op::QkNorm, Some(20), vec![vec![0, 3], vec![1, 7], vec![0, 31], vec![1, 0], vec![1, 1]]),
        st(Op::QkNorm, Some(0), vec![vec![1, 2]]),
        // values 3 and 67 of a q head read the same two values; k's outputs in t's key rows
        rope(QWEN3_4B, vec![vec![0, 3], vec![0, 67], vec![0, 4095], vec![1, 5], vec![1, 1023]]),
        rope(kv_rows, vec![vec![1, 5], vec![1, 700], vec![0, 64]]),
        // heads 0 and 1 read one key row, head 5 another KV head's
        fa2(QWEN3_4B, Op::Fa2Score, vec![vec![0, 0], vec![1, 0], vec![0, 97], vec![5, 3], vec![31, 97]]),
        fa2(kv_rows, Op::Fa2Score, vec![vec![0, 0], vec![9, 50]]),
        // in FlashAttention's order: the first block, the next, which reads its result, the
        // partial last one, the rescaled one after it; another head's
        fa2(QWEN3_4B, Op::Fa2Value, vec![vec![2, 4], vec![2, 5], vec![2, 6], vec![2, 0], vec![9, 1]]),
        // heads 0 and 1 of KV head 0: both read the value rows of block 3
        fa2(QWEN3_4B, Op::Fa2Value, vec![vec![0, 3], vec![1, 3]]),
        fa2(kv_rows, Op::Fa2Value, vec![vec![6, 4], vec![6, 2]]),
        // the first tile FlashAttention processes and the one after it, which reads its running
        // max; another head's
        fa2(QWEN3_4B, Op::Fa2State, vec![vec![2, 1], vec![2, 0], vec![9, 0]]),
        fa2(kv_rows, Op::Fa2State, vec![vec![6, 1]]),
        // lane 0's key 97, key 0, which rescales 97's sum, and key 1 after it, each reading the
        // sum of the one before; lane 1's first key; another head's
        fa2(QWEN3_4B, Op::Fa2Soft, vec![vec![3, 97], vec![3, 0], vec![3, 1], vec![3, 66], vec![5, 64]]),
        fa2(kv_rows, Op::Fa2Soft, vec![vec![6, 2]]),
        fa2(QWEN3_4B, Op::Fa2Norm, vec![vec![0], vec![31], vec![7]]),
        // a query row of 3 keys: lanes 2 and 3 have none
        Statement { token: Token { t: 2, ..fa2_token(&QWEN3_4B) }, ..statement(QWEN3_4B, Op::Fa2Norm, Some(20), vec![vec![4]]) },
        cached(Op::Embed, None, vec![vec![]]),
        cached(Op::FinalNorm, None, vec![vec![]]),
        cached(Op::Gemm(Proj::V), Some(35), elements(&[5, 1000])),
        cached(Op::Res(2), Some(35), elements(&[3, 700])),
        cached(Op::Rope, Some(20), vec![vec![1, 5]]),
        // a key row in R0, one in R1; the first block (partial, in R1), and a rescaled one in R0
        cached(Op::Fa2Score, Some(20), vec![vec![0, 5], vec![0, 200]]),
        cached(Op::Fa2Value, Some(20), vec![vec![1, 12], vec![1, 8]]),
        // the last tile (9 keys), the next and tile 0; a key of the last tile, and of tile 0
        cached(Op::Fa2State, Some(20), vec![vec![1, 3], vec![1, 2], vec![1, 0]]),
        cached(Op::Fa2Soft, Some(20), vec![vec![1, 200], vec![1, 8], vec![1, 0]]),
        cached(Op::Fa2Norm, Some(20), vec![vec![1]]),
        st(Op::Embed, None, vec![vec![]]),
        statement(kv_rows, Op::Embed, None, vec![vec![]]),
        st(Op::Rms(1), Some(0), vec![vec![]]),
        st(Op::Rms(1), Some(20), vec![vec![]]),
        st(Op::Rms(2), Some(20), vec![vec![]]),
        st(Op::FinalNorm, None, vec![vec![]]),
        st(Op::Gemm(Proj::Q), Some(20), elements(&[3, 4095])),
        st(Op::Gemm(Proj::K), Some(20), elements(&[700])),
        // heads 0 and 7
        st(Op::Gemm(Proj::V), Some(20), elements(&[5, 1000])),
        statement(kv_rows, Op::Gemm(Proj::V), Some(20), elements(&[5, 1000])),
        st(Op::Gemm(Proj::O), Some(20), elements(&[3, 2559])),
        st(Op::Gemm(Proj::Gate), Some(20), elements(&[3, 700])),
        st(Op::Gemm(Proj::Up), Some(20), elements(&[9727])),
        st(Op::Gemm(Proj::Down), Some(20), elements(&[5, 6])),
        st(Op::LmHead, None, elements(&[3, 151_935])),
        st(Op::Silu, Some(20), point.clone()),
        st(Op::Mul, Some(20), point.clone()),
        st(Op::Res(1), Some(0), point.clone()),
        st(Op::Res(1), Some(20), point.clone()),
        st(Op::Res(2), Some(20), point.clone()),
        st(Op::Res(2), Some(35), point),
    ]
}

fn name(st: &Statement) -> String {
    let layer = st.layer.map_or(String::new(), |l| format!(" in layer {l}"));
    let cached = if st.token.ctx > 0 { format!(" ({} cached)", st.token.ctx) } else { String::new() };
    format!("{:?}{layer}{}{cached}", st.op, if st.dims.kv_rows { " (kv rows in R2)" } else { "" })
}

/// The statement at another position of R1 and R0: t - 1, and with a cached context the
/// same position after one block less of it.
fn positions(st: &Statement) -> Vec<Statement> {
    let k = &st.token;
    let mut out = vec![Statement { token: Token { t: k.t - 1, ..k.clone() }, ..st.clone() }];
    if k.ctx > 0 {
        out.push(Statement { token: Token { ctx: k.ctx - BLOCK, tokens: k.tokens + BLOCK, ..k.clone() }, ..st.clone() });
    }
    out
}

/// The same statement on other elements (the first moved to the next index that is none),
/// or for a row of RMSNorm another one.
fn others(st: &Statement) -> Option<Statement> {
    match st.op {
        Op::Rms(which) => Some(Statement { op: Op::Rms(3 - which), ..st.clone() }),
        Op::Embed | Op::FinalNorm => None,
        _ => {
            let moved = |k| {
                let mut e = st.elements[0].clone();
                *e.last_mut().unwrap() += k;
                e
            };
            let mut elements = st.elements.clone();
            elements[0] = (1..).map(moved).find(|e| !st.elements.contains(e)).unwrap();
            Some(Statement { elements, ..st.clone() })
        }
    }
}

#[test]
fn constraints_and_tampering() {
    for st in cases() {
        let (st, data, o) = setup(st);
        let what = name(&st);
        assert_eq!(check(&st, &o), (vec![vec![], vec![]], true), "{what}");
        assert!(poc::witness(&st, &o).is_ok(), "{what}");

        // another value of an input or of the output of an element (a weight row's too),
        // once for uses that several rows consume
        let last = st.uses().pop().unwrap();
        for (i, u) in last.iter().enumerate() {
            if last[..i].contains(u) {
                continue;
            }
            let mut bad = data.clone();
            bad.flip(u, u.count - 1);
            let (own, o_bad) = opened(&st, &bad);
            // under the statement's roots
            assert!(poc::witness(&st, &o_bad).is_err(), "{what}: use {i}");
            assert!(rejected(&st, &o_bad), "{what}: use {i}");
            // committed as such: the output no longer is the relation's
            if i + 1 == last.len() {
                assert!(matches!(poc::witness(&own, &o_bad), Err(Error::Relation(_))), "{what}");
                assert!(rejected(&own, &o_bad), "{what}: output committed as such");
            }
        }
        // a key that is not the committed one
        for &tree in o.keys.keys() {
            let mut bad = o.clone();
            bad.keys.get_mut(&tree).unwrap()[0] ^= 1;
            assert!(matches!(poc::witness(&st, &bad), Err(Error::Opening(_))), "{what}: {tree} key");
            assert!(rejected(&st, &bad), "{what}: {tree} key");
        }
        // the statement of another layer, root, position or operation
        let mut other: Vec<Statement> = st.layer.map(|l| Statement { layer: Some(l ^ 1), ..st.clone() }).into_iter().collect();
        for &tree in st.roots.keys() {
            let mut s = st.clone();
            let c = s.roots.get_mut(&tree).unwrap();
            *c = Commitment { root: c.key, ..*c };
            other.push(s);
        }
        if [Tree::R1, Tree::R0].iter().any(|t| st.plan().unwrap().groups.contains_key(t)) {
            other.extend(positions(&st));
        }
        other.extend(others(&st));
        for (i, other) in other.iter().enumerate() {
            assert!(rejected(other, &o), "{what}: statement {i}");
        }
    }
}

/// Each element's openings (`common::openings`), and a change to them.
type Openings = Vec<(Vec<usize>, Vec<Value>)>;
type Change<'a> = Box<dyn Fn(&mut Openings) + 'a>;

/// Openings that are malformed, inconsistent or incomplete: an error, never a panic.
#[test]
fn malformed_openings() {
    // 3 and 4 share a chunk of every tensor, 700 lies in the next one
    let (st, data, _) = setup(statement(QWEN3_4B, Op::Mul, Some(20), elements(&[3, 4, 700])));
    let c = commit(&data);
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
    let every = |o: &mut Openings, g: &str, f: &dyn Fn(&mut Value)| {
        for x in o.iter_mut().flat_map(|(_, x)| x).filter(|x| x["group"] == json!(format!("L20/{g}"))) {
            f(x);
        }
    };
    let digest = 2 * (32 * st.layouts().get(Tree::R2).unwrap().entry("L20/mul").unwrap().index % 1024);
    let cases: Vec<(&str, Change)> = vec![
        ("a shared chunk with other bytes", Box::new(|o| flip(&mut o[0].1[2]["chunks"][0]["bytes"]))),
        ("a shared path with another sibling", Box::new(|o| flip(&mut o[0].1[2]["chunks"][0]["path"][1]))),
        ("a sibling the opened chunks contradict", Box::new(|o| every(o, "silu", &|x| if x["start"] != json!(700) { flip(&mut x["chunks"][0]["path"][0]) }))),
        ("a path of the wrong length", Box::new(|o| o[2].1[1]["chunks"][0]["path"].as_array_mut().unwrap().pop().map(drop).unwrap())),
        ("a chunk of the wrong length", Box::new(|o| o[2].1[1]["chunks"][0]["bytes"] = json!("00"))),
        ("a group the statement does not read", Box::new(|o| o[2].1[1]["group"] = json!("L20/gate"))),
        ("another tree", Box::new(|o| o[2].1[1]["tree"] = json!("R1"))),
        ("two keys", Box::new(|o| flip(&mut o[2].1[1]["key"]))),
        ("an element without its openings", Box::new(|o| drop(o.remove(2)))),
        ("another digest of the tensor in the list", Box::new(|o| {
            for g in ["silu", "up", "mul"] {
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
    let st = statement(QWEN3_4B, Op::Res(2), Some(3), elements(&[3, 4, 700]));
    let mut data = data(&st);
    let uses = st.uses();
    data.set(&uses[1][0], &[0x7FC1]); // two NaNs: out of scope
    data.set(&uses[1][1], &[0xFFC2]);
    data.flip(&uses[2][2], 0); // not the sum
    let (st, o) = opened(&st, &data);
    let excluded = st.exclusions(&o).unwrap();
    assert_eq!(excluded.iter().map(|(e, err)| (e.clone(), err.kind())).collect::<Vec<_>>(), vec![(vec![4], "out_of_scope"), (vec![700], "relation")]);
    assert!(matches!(poc::witness(&st, &o), Err(Error::OutOfScope(_))));
    let rest = Statement { elements: vec![vec![3]], ..st.clone() };
    assert!(poc::witness(&rest, &o).is_ok());
    // RMSNorm over fewer than 16 tokens takes another tree
    let (st, _, o) = setup(statement(QWEN3_4B, Op::Rms(2), Some(3), vec![vec![]]));
    assert!(matches!(Statement { token: Token { tokens: 15, t: 10, ..st.token.clone() }, ..st }.exclusions(&o), Err(Error::OutOfScope(_))));
}

/// Statements that are not the PoC's are rejected before anything is opened, and before
/// their AIRs are built (`Statement::airs`, which the verifier calls on a statement it is given).
#[test]
fn malformed_statements() {
    let (st, _, _) = setup(statement(QWEN3_4B, Op::Gemm(Proj::V), Some(20), elements(&[5])));
    let bad = [
        Statement { layer: None, ..st.clone() },
        Statement { layer: Some(36), ..st.clone() },
        Statement { op: Op::LmHead, ..st.clone() },
        Statement { elements: vec![], ..st.clone() },
        Statement { elements: elements(&[5, 5]), ..st.clone() },
        Statement { elements: elements(&[1024]), ..st.clone() },
        Statement { elements: vec![vec![5, 0]], ..st.clone() },
        Statement { op: Op::Res(3), elements: elements(&[5]), ..st.clone() },
        // the embedding lookup of a layer, of an index
        Statement { op: Op::Embed, elements: vec![vec![]], ..st.clone() },
        Statement { op: Op::Embed, layer: None, elements: vec![vec![5]], ..st.clone() },
        // a layer-0 spot check after a cached context, or with the key and value rows in R2
        Statement { token: Token { ctx: 16, t: 33, layer0: true, ..st.token.clone() }, ..st.clone() },
        Statement { dims: Dims { kv_rows: true, ..QWEN3_4B }, token: Token { layer0: true, ..st.token.clone() }, ..st.clone() },
        Statement { roots: st.roots.iter().filter(|(t, _)| **t != Tree::R1).map(|(t, c)| (*t, *c)).collect(), ..st.clone() },
        // the position outside the request, a cached context with the key and value rows in R2, RoPE tables of another length
        Statement { token: Token { t: 20, ..st.token.clone() }, ..st.clone() },
        Statement { dims: Dims { kv_rows: true, ..QWEN3_4B }, token: Token { ctx: 16, t: 33, ..st.token.clone() }, ..st.clone() },
        Statement { token: Token { cos: vec![0; 64], ..st.token.clone() }, ..st.clone() },
        // shapes no layout holds: an empty head, KV heads that do not divide the heads, rows too long
        Statement { dims: Dims { head_dim: 0, ..QWEN3_4B }, token: Token { cos: vec![], sin: vec![], ..st.token.clone() }, ..st.clone() },
        Statement { dims: Dims { kv_heads: 5, ..QWEN3_4B }, ..st.clone() },
        Statement { dims: Dims { vocab: 1 << 40, ..QWEN3_4B }, ..st.clone() },
        // a k head or value of k beyond the KV heads, q and k as other than 0 and 1, a key past t, a block past m
        Statement { op: Op::QkNorm, elements: vec![vec![1, 8]], ..st.clone() },
        Statement { op: Op::Rope, elements: vec![vec![1, 1024]], ..st.clone() },
        Statement { op: Op::QkNorm, elements: vec![vec![2, 0]], ..st.clone() },
        Statement { op: Op::Fa2Score, elements: vec![vec![0, st.token.t + 1]], ..st.clone() },
        Statement { op: Op::Fa2Value, elements: vec![vec![0, n_blocks(st.token.t + 1)]], ..st.clone() },
        // a tile past m, a head past the heads, an output row of two indices
        Statement { op: Op::Fa2State, elements: vec![vec![0, n_tiles(st.token.t + 1)]], ..st.clone() },
        Statement { op: Op::Fa2Soft, elements: vec![vec![32, 0]], ..st.clone() },
        Statement { op: Op::Fa2Norm, elements: vec![vec![0, 0]], ..st.clone() },
        // the same for operations whose AIR reads them: RoPE tables too short for j, more KV
        // heads than heads, a block past m
        Statement { op: Op::Rope, elements: vec![vec![0, 127]], token: Token { cos: vec![0; 64], sin: vec![0; 64], ..st.token.clone() }, ..st.clone() },
        Statement { op: Op::Fa2Score, elements: vec![vec![0, 0]], dims: Dims { kv_heads: 64, ..QWEN3_4B }, ..st.clone() },
        Statement { op: Op::Fa2Value, elements: vec![vec![0, 0]], dims: Dims { kv_heads: 64, ..QWEN3_4B }, ..st.clone() },
        Statement { op: Op::Fa2Value, elements: vec![vec![0, n_blocks(st.token.t + 1) + 3]], ..st.clone() },
    ];
    for (i, b) in bad.iter().enumerate() {
        assert!(matches!(b.check(), Err(Error::Statement(_))), "{i}: {:?}", b.check());
        assert!(matches!(b.airs(), Err(Error::Statement(_))), "{i}: AIRs built");
    }
}

fn run(st: Statement) -> Statement {
    let config = stark::hiding_config(HIDDEN_FRI);
    let (st, _, o) = setup(st);
    let (_, compressions) = poc::witness(&st, &o).unwrap();
    let t = Instant::now();
    let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
    let proving = t.elapsed();
    let t = Instant::now();
    poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
    let size = postcard::to_allocvec(&proof).unwrap().len();
    println!("{} ({} elements): {compressions} compressions, prove {proving:.2?}, verify {:.2?}, proof {:.1} MB", name(&st), st.elements.len(), t.elapsed(), size as f64 / 1e6);
    for &tree in st.roots.keys() {
        let mut bad = st.clone();
        bad.roots.get_mut(&tree).unwrap().root[0] ^= 1;
        assert!(poc::verify(HIDDEN_FRI, &config, &bad, &proof).is_err(), "{tree}");
    }
    if let Some(l) = st.layer {
        assert!(poc::verify(HIDDEN_FRI, &config, &Statement { layer: Some(l ^ 1), ..st.clone() }, &proof).is_err());
    }
    // the proof of other elements of the same operation and shape
    if let Some(other) = others(&st) {
        assert!(poc::verify(HIDDEN_FRI, &config, &other, &proof).is_err());
    }
    // the token at another position of R1 and R0
    if [Tree::R1, Tree::R0].iter().any(|t| st.plan().unwrap().groups.contains_key(t)) {
        for other in positions(&st) {
            assert!(poc::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "{:?}", other.token);
        }
    }
    st
}

#[test]
fn prove_and_verify() {
    for st in cases() {
        run(st);
    }
}

/// The operations at the batch sizes of `poc/zk.py` (the elements spread over the outputs).
fn at_caps() -> Vec<Statement> {
    let d = QWEN3_4B;
    let spread = |n: usize, len: usize| elements(&(0..n).map(|i| i * (len / n)).collect::<Vec<_>>());
    let st = |op, layer, e| Statement { token: token(&d, 500), ..statement(d, op, layer, e) };
    let mut out = vec![
        st(Op::Embed, None, vec![vec![]]),
        st(Op::Rms(1), Some(0), vec![vec![]]),
        st(Op::Rms(2), Some(0), vec![vec![]]),
        st(Op::FinalNorm, None, vec![vec![]]),
        st(Op::Gemm(Proj::Q), Some(0), spread(32, d.q_dim())),
        st(Op::Gemm(Proj::K), Some(0), spread(32, d.kv_dim())),
        st(Op::Gemm(Proj::V), Some(0), spread(32, d.kv_dim())),
        Statement { dims: Dims { kv_rows: true, ..d }, ..st(Op::Gemm(Proj::V), Some(0), spread(32, d.kv_dim())) },
        st(Op::Gemm(Proj::O), Some(0), spread(16, d.hidden)),
        st(Op::Gemm(Proj::Gate), Some(0), spread(32, d.ffn)),
        st(Op::Gemm(Proj::Down), Some(0), spread(8, d.hidden)),
        st(Op::Gemm(Proj::Down), Some(0), spread(1, d.hidden)),
        st(Op::LmHead, None, spread(28, d.vocab)),
        st(Op::Silu, Some(0), spread(64, d.ffn)),
        st(Op::Mul, Some(0), spread(64, d.ffn)),
        st(Op::Res(1), Some(0), spread(64, d.hidden)),
        st(Op::Res(2), Some(0), spread(64, d.hidden)),
        st(Op::Res(2), Some(0), spread(1, d.hidden)),
        st(Op::Res(2), Some(35), spread(64, d.hidden)),
        st(Op::QkNorm, Some(0), (0..d.heads).map(|h| vec![0, h]).chain((0..d.kv_heads).map(|g| vec![1, g])).collect()),
        st(Op::Rope, Some(0), (0..1024).map(|i| if i % 2 == 0 { vec![0, 2 * i] } else { vec![1, i] }).collect()),
        st(Op::Fa2Score, Some(0), (0..64).map(|i| vec![i % d.heads, 7 * i]).collect()),
        st(Op::Fa2Value, Some(0), (0..8).map(|i| vec![4 * i, 4 * i]).collect()),
        // the package's cached context: position 20,663 after 20,000 cached ones, keys and
        // value rows far apart in R0
        Statement { token: Token { tokens: 2000, t: 20_663, ctx: 20_000, ..cached_token(&d) }, ..st(Op::Fa2Score, Some(0), (0..64).map(|i| vec![i % d.heads, 322 * i]).collect()) },
        Statement { token: Token { tokens: 2000, t: 20_663, ctx: 20_000, ..cached_token(&d) }, ..st(Op::Fa2Value, Some(0), (0..8).map(|i| vec![4 * i, 161 * i]).collect()) },
        // tiles and keys of every head far apart; the keys first of their lane in a tile, whose
        // rescale reads the lane sum of another tile
        st(Op::Fa2State, Some(0), (0..64).map(|i| vec![i % d.heads, (i / d.heads + i) % 8]).collect()),
        st(Op::Fa2Soft, Some(0), (0..48).map(|i| vec![i % d.heads, 64 * (i % 7)]).collect()),
        st(Op::Fa2Norm, Some(0), (0..d.heads).map(|h| vec![h]).collect()),
        Statement { token: Token { tokens: 2000, t: 20_663, ctx: 20_000, ..cached_token(&d) }, ..st(Op::Fa2State, Some(0), (0..64).map(|i| vec![i % d.heads, 161 * i % 323]).collect()) },
        Statement { token: Token { tokens: 2000, t: 20_663, ctx: 20_000, ..cached_token(&d) }, ..st(Op::Fa2Soft, Some(0), (0..48).map(|i| vec![i % d.heads, 64 * (13 * i % 322)]).collect()) },
        Statement { token: Token { tokens: 2000, t: 20_663, ctx: 20_000, ..cached_token(&d) }, ..st(Op::Fa2Norm, Some(0), (0..d.heads).map(|h| vec![h]).collect()) },
    ];
    let zero = Commitment { root: [0; 8], key: [0; 8] };
    for s in &mut out {
        s.roots = Tree::ALL.map(|t| (t, zero)).into();
    }
    out
}

/// 128 bits proven security for every operation at the batch sizes of `poc/zk.py`.
#[test]
fn security() {
    for st in at_caps() {
        let (airs, heights) = st.airs().unwrap();
        let (proven, conjectured) = stark::security_hidden_batch(HIDDEN_FRI, &airs, &heights).unwrap();
        println!("{} ({} elements), heights {heights:?}: proven {} bits, conjectured {}", name(&st), st.elements.len(), proven.security_bits(), conjectured.security_bits);
        assert!(proven.security_bits() >= 128, "{}", name(&st));
    }
}

/// POC_OP=fa2_soft cargo test --release --test poc bench_at_caps -- --ignored --nocapture: the
/// operation's statements of `security`, on random data, proven and verified.
#[test]
#[ignore]
fn bench_at_caps() {
    let op = Op::parse(&std::env::var("POC_OP").unwrap_or("fa2_soft".into())).unwrap();
    for st in at_caps().into_iter().filter(|s| s.op == op) {
        run(st);
    }
}

/// POC_OP=silu POC_N=16 [POC_LAYER=20] cargo test --release --test poc bench -- --ignored --nocapture
/// (POC_OP as `poc/zk.py` names the operations), on a request of 500 tokens.
#[test]
#[ignore]
fn bench() {
    let n: usize = std::env::var("POC_N").map_or(16, |s| s.parse().unwrap());
    let d = QWEN3_4B;
    let op = Op::parse(&std::env::var("POC_OP").unwrap_or("gate".into())).unwrap();
    let layer = op.layered().then(|| std::env::var("POC_LAYER").map_or(20, |s| s.parse().unwrap()));
    let m = token(&d, 500).t + 1;
    let len = match op {
        Op::Embed | Op::Rms(_) | Op::FinalNorm => 0,
        Op::Gemm(p) => d.out_dim(p),
        Op::LmHead => d.vocab,
        Op::QkNorm => d.heads + d.kv_heads,
        Op::Rope => d.q_dim() + d.kv_dim(),
        Op::Fa2Score | Op::Fa2Soft => d.heads * m,
        Op::Fa2State => d.heads * n_tiles(m),
        Op::Fa2Value => d.heads * n_blocks(m),
        Op::Fa2Norm => d.heads,
        Op::Silu | Op::Mul => d.ffn,
        Op::Res(_) => d.hidden,
    };
    // the element of index x of q's then k's, or of a head and a position or block
    let element = |x: usize| match op {
        Op::QkNorm | Op::Rope => {
            let q = if op == Op::Rope { d.q_dim() } else { d.heads };
            if x < q { vec![0, x] } else { vec![1, x - q] }
        }
        Op::Fa2Score | Op::Fa2State | Op::Fa2Soft | Op::Fa2Value => vec![x % d.heads, x / d.heads],
        _ => vec![x],
    };
    let spread: Vec<usize> = if n >= len { (0..len).collect() } else { (0..n).map(|i| 3 + (len - 4) / n * i).collect() };
    let e = if len == 0 { vec![vec![]] } else { spread.into_iter().map(element).collect() };
    run(Statement { token: token(&d, 500), ..statement(d, op, layer, e) });
}
