//! The elements against the PoC's commitments, paths inside the proof: the MLP's, the attention
//! block's, and those around the layers (the embedding lookup, the last layer's residual add,
//! the final norm, the LM head), also as elements of a layer-0 spot check.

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
            for h in [0, 7, d.heads - 1] {
                for g in [R2::Score(h), R2::Soft(h), R2::State(h), R2::Acc(h)] {
                    assert_eq!(r2[d.r2_index(l, g)], g.name(l));
                }
            }
            for t in [W::Q, W::K, W::V, W::O, W::Gate, W::Up, W::Down, W::Rms1, W::Rms2, W::QNorm, W::KNorm, W::Norm, W::Embed] {
                assert_eq!(w[d.w_index(l, t)], t.name(l));
            }
            for g in [R2::FinalNorm, R2::Logits] {
                assert_eq!(r2[d.r2_index(l, g)], g.name(l));
            }
        }
        assert_eq!((d.w_shape(W::Embed), d.w_shape(W::Norm)), ((d.vocab, d.hidden), (1, d.hidden)));
        assert_eq!((d.r2_values(R2::FinalNorm), d.r2_values(R2::Logits)), (d.hidden, d.vocab));
    }
    // a layer-0 spot check's commitment: `slices.l0_groups`
    let st = Statement { layer0: true, ..blank(0, Op::Rms1, 500, 385, 0) };
    assert_eq!(st.r2_groups(), 4);
    for (i, g) in ["embed", "L0/rms1", "L0/k_proj", "L0/k_norm"].iter().enumerate() {
        assert_eq!(poc::L0_GROUPS[i].name(0), *g);
        assert_eq!(st.r2_index(poc::L0_GROUPS[i]), i);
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

/// `ops`, or with POC_OPS=state,soft only those operations (`Op::name`): a quick run of the
/// tests on one AIR.
fn only(ops: Vec<Op>) -> Vec<Op> {
    match std::env::var("POC_OPS") {
        Ok(names) => ops.into_iter().filter(|op| names.split(',').any(|n| n == op.name())).collect(),
        Err(_) => ops,
    }
}

/// The operations of the tests: two elements in one block, two in one chunk, others apart.
fn ops() -> Vec<Op> {
    let e = vec![3, 4, 40, 700, 2559];
    only(vec![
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
        Op::GemmV(vec![5, 133, 1023]),
        Op::Score(7, vec![0, 3, 200, 385]),
        // 3 and 67 are rotated with each other: each value is read twice
        Op::Rope(Qk::Q, vec![3, 67, 200, 4095]),
        Op::Rope(Qk::K, vec![5, 69, 1023]),
        // of token 385's 7 tiles: the last (2 keys, none before it), the one that reads its state, the first
        Op::State(7, vec![6, 5, 0]),
        // of token 385's keys: a lane's first key overall (384, in the last tile) and its second (385),
        // the first key of that lane in the tile before (320, fused), one that continues another
        // of the statement (17 after 16), and one in the first tile
        Op::Soft(7, vec![384, 385, 320, 16, 17, 5]),
        Op::Norm(vec![7, 0, 31]),
        // of token 385's 25 blocks: the first processed (24: two keys, nothing before it), the
        // one after it (20: a tile's first, rescaled), the next (21), and the first tile's first
        Op::Value(7, vec![24, 20, 21, 0]),
    ])
}

/// The elements around the layers, at the layers they take: the embedding lookup, the last
/// layer's residual add into R1's hidden state, the final norm of it, and the LM head (the first
/// and the last row of the embedding).
fn around() -> Vec<(usize, Op)> {
    let last = QWEN3_4B.layers - 1;
    let all = vec![(0, Op::Embed), (last, Op::Res(vec![3, 4, 40, 700, 2559])), (last, Op::FinalNorm), (last, Op::LmHead(vec![0, 3, 151_935]))];
    let names = std::env::var("POC_OPS");
    all.into_iter().filter(|(_, op)| names.as_ref().is_err() || names.as_ref().unwrap().split(',').any(|n| n == op.name())).collect()
}

/// The statements of the tests: the operations in layer 20, those around the layers, and those
/// that read or write the key and value rows with them in R2 (the protocol variant without them
/// in round one).
fn cases() -> Vec<Statement> {
    let kv_rows = |op| Statement { dims: Dims { kv_rows: true, ..QWEN3_4B }, ..blank(20, op, 500, 385, 0) };
    let in_r2 = only(vec![Op::GemmV(vec![5, 133, 1023]), Op::Score(7, vec![0, 3, 200, 385]), Op::Rope(Qk::K, vec![5, 69, 1023]), Op::Value(7, vec![24, 20, 21, 0])]);
    let at = |(layer, op)| blank(layer, op, 500, 385, 0);
    ops().into_iter().map(|op| (20, op)).chain(around()).map(at).chain(in_r2.into_iter().map(kv_rows)).collect()
}

/// The openings of `data`, committed with its own roots.
fn open(st: &Statement, data: &Data) -> (Statement, Opened) {
    let c = commit(st, data);
    (with_roots(st, &c), job::opened(st, &parse(&openings(st, &c))).unwrap())
}

#[test]
fn constraints_and_tampering() {
    for blank in cases() {
        let (layer, op) = (blank.layer, blank.op.clone());
        let (st, data, o) = setup_st(&blank);
        assert_eq!(check(&st, &o), (vec![vec![], vec![]], true), "{op:?}");
        assert!(poc::witness(&st, &o).is_ok(), "{op:?}");

        // another value of an input or of the output on an element
        let j = match &op {
            Op::QkNorm(_, e) => st.dims.head_dim * e[0] + 17,
            Op::Score(_, e) => 2 * e[e.len() - 1], // the low half of the last score
            Op::State(_, e) => 4 * e[e.len() - 1], // the low half of the last tile's maximum
            Op::Soft(_, e) => 3 * e[e.len() - 1],  // the last key's probability
            Op::Norm(e) => st.dims.head_dim * e[e.len() - 1] + 17,
            Op::Value(_, e) => 2 * st.dims.head_dim * e[e.len() - 1] + 34, // a half of the last block's accumulators
            _ => op.elements().last().copied().unwrap_or(17),
        };
        // (tensor, value): for the scores also a value of the opened query row, and the high half
        let mut spots: Vec<(usize, usize)> = (0..data.r2.len()).map(|t| (t, j % data.r2[t].len())).collect();
        if let Op::Score(h, _) = &op {
            spots.extend([(0, st.dims.head_dim * h + 5), (1, j + 1)]);
        }
        for (t, j) in spots {
            let mut bad = data.clone();
            bad.r2[t][j] ^= 1;
            let (own, o_bad) = open(&st, &bad);
            // under the statement's roots
            assert!(poc::witness(&st, &o_bad).is_err(), "{op:?}: tensor {t}");
            assert!(rejected(&st, &o_bad), "{op:?}: tensor {t}");
            // committed as such: the output no longer is the relation's (the outputs of the value
            // projection, of the keys' RoPE and of the last layer's residual add are in R1: below;
            // a change to the embedding lookup's input row is one to its output)
            if t + 1 == data.r2.len() && !matches!(op, Op::GemmV(_) | Op::Rope(Qk::K, _)) {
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
        // a value of R1 that is not the committed one: under the statement's root, and committed as such
        if let Some((cached, at)) = flat_spot(&st) {
            let mut bad = data.clone();
            if cached { bad.r0[at] ^= 1 } else { bad.r1[at] ^= 1 };
            let (own, o_bad) = open(&st, &bad);
            assert!(poc::witness(&st, &o_bad).is_err() && rejected(&st, &o_bad), "{op:?}: R1 value");
            assert!(matches!(poc::witness(&own, &o_bad), Err(Error::Relation(_))) && rejected(&own, &o_bad), "{op:?}: R1 value committed as such");
            let mut bad = o.clone();
            bad.r1.as_mut().unwrap().key[0] ^= 1;
            assert!(matches!(poc::witness(&st, &bad), Err(Error::Opening(_))) && rejected(&st, &bad), "{op:?}: R1 key");
        }
        // the statement of another layer, root, token or operation
        let mut other = vec![Statement { layer: layer ^ 1, ..st.clone() }, Statement { r2_root: st.r2_key, ..st.clone() }];
        if o.w.is_some() {
            other.push(Statement { w_root: st.w_key, ..st.clone() });
        }
        if let Op::Rope(_, e) = &op {
            // an element's cosine or sine with the other sign, or both (the output's sign then):
            // a statement the openings do not satisfy wherever that changes the reference's output
            let i = e[0] % st.dims.head_dim;
            let flip = |table: &[u16]| table.iter().enumerate().map(|(k, &v)| if k == i { v ^ 0x8000 } else { v }).collect::<Vec<u16>>();
            let variants = [
                Statement { cos: flip(&st.cos), ..st.clone() },
                Statement { sin: flip(&st.sin), ..st.clone() },
                Statement { cos: flip(&st.cos), sin: flip(&st.sin), ..st.clone() },
            ];
            let changed: Vec<Statement> = variants.into_iter().filter(|v| common::data(v).r2 != data.r2 || common::data(v).r1 != data.r1).collect();
            assert!(changed.len() >= 2, "{op:?}: the constants' signs change the output");
            other.extend(changed);
        }
        if o.r1.is_some() {
            other.push(Statement { r1_root: st.r1_key, ..st.clone() });
            other.push(Statement { token: st.token + 1, ..st.clone() });
            // the request's length places the key and value rows; the hidden states only from
            // one chunk of token ids to the next (`Dims::flat_hidden`), and the token ids not at
            // all: for the embedding lookup it is the same claim on the same message, whose
            // length BLAKE3 binds only through the right edge of its tree
            match &op {
                Op::Embed => {}
                Op::FinalNorm | Op::Res(_) if layer + 1 == st.dims.layers => other.push(Statement { tokens: st.tokens + 256, ..st.clone() }),
                _ => other.push(Statement { tokens: st.tokens + 1, ..st.clone() }),
            }
        }
        other.push(Statement {
            op: match &op {
                Op::Rms => Op::Rms,
                Op::Rms1 => Op::Rms1,
                Op::GemmV(e) => Op::GemmV(e.iter().map(|n| n ^ 1).collect()),
                Op::Score(h, e) => Op::Score(*h, e.iter().map(|n| n ^ 1).collect()),
                Op::Rope(qk, e) => Op::Rope(*qk, e.iter().map(|n| n ^ 1).collect()),
                Op::State(h, e) => Op::State(*h, e.iter().map(|n| n ^ 1).collect()),
                Op::Soft(h, e) => Op::Soft(*h, e.iter().map(|n| n ^ 2).collect()),
                Op::Norm(e) => Op::Norm(e.iter().map(|n| n ^ 1).collect()),
                Op::Value(h, e) => Op::Value(*h, e.iter().map(|n| n ^ 1).collect()),
                Op::Res1(e) => Op::Res1(e.iter().map(|n| n ^ 1).collect()),
                Op::QkNorm(qk, e) => Op::QkNorm(*qk, e.iter().map(|n| n ^ 1).collect()),
                Op::Gemm(Proj::Gate, e) => Op::Gemm(Proj::Up, e.clone()),
                Op::Gemm(p, e) => Op::Gemm(*p, e.iter().map(|n| n ^ 1).collect()),
                Op::Silu(e) => Op::Silu(e.iter().map(|n| n ^ 1).collect()),
                Op::Mul(e) => Op::Res(e.clone()),
                Op::Res(e) => Op::Res(e.iter().map(|n| n ^ 1).collect()),
                Op::Embed => Op::Embed,
                Op::FinalNorm => Op::LmHead(vec![3]),
                Op::LmHead(e) => Op::LmHead(e.iter().map(|n| n ^ 1).collect()),
                Op::End(h, e) => Op::End(*h, e.iter().map(|n| n ^ 1).collect()),
                Op::Weights(e) => Op::Weights(e.iter().map(|n| n ^ 1).collect()),
                Op::Combine(e) => Op::Combine(e.iter().map(|n| n ^ 1).collect()),
                Op::Argmax => Op::Argmax,
                Op::Tokens => Op::Tokens,
            },
            ..st.clone()
        });
        // the key and value rows in the other commitment: R2 rather than R1, or R1 rather than R2
        if matches!(op, Op::GemmV(_) | Op::Score(..) | Op::Rope(Qk::K, _) | Op::Value(..)) {
            other.push(Statement { dims: Dims { kv_rows: !st.dims.kv_rows, ..st.dims }, ..st.clone() });
        }
        for (i, other) in other.iter().enumerate() {
            assert!(*other == st || rejected(other, &o), "{op:?}: statement {i}");
        }
    }
}

/// A prover that commits another score and sends the halves of that one, with the columns that
/// split the result's pattern made to fit: the bus balances, and only the split of the pattern
/// of the K-walk's result fails, on that chain's last row. Disabling that constraint
/// (`epilogue::eval_split`) makes this test fail.
#[test]
fn score_cheat_rejected() {
    use p3_field::PrimeCharacteristicRing;
    use poc_zk::cols::view_mut;
    use poc_zk::hidden::HiddenKWalkCols;
    use poc_zk::range;
    let (st, data, o) = setup(20, Op::Score(7, vec![3, 200]));
    let [honest, _] = poc::traces(&st, &o).unwrap();
    for (half, column) in [(0usize, "lo"), (1, "hi")] {
        let mut bad = data.clone();
        bad.r2[1][2 * 200 + half] ^= 2; // the committed score of key 200, chain 1
        let (own, o_bad) = open(&st, &bad);
        let airs = own.airs().unwrap().0;
        // the honest trace sends the halves of the true result: the bus does not balance
        let [_, opened] = poc::traces(&own, &o_bad).unwrap();
        let (rows, balanced) = stark::check_batch(&airs, vec![honest.clone(), opened.clone()], &[vec![], vec![]]);
        assert!(rows.iter().all(Vec::is_empty) && !balanced, "{column}: honest trace");
        // the cheating trace sends the committed halves
        let mut op = honest.clone();
        let (row, width) = (2 * st.dims.head_dim / 16 - 1, op.width);
        let cols: &mut HiddenKWalkCols<Val> = view_mut(&mut op.values[row * width..(row + 1) * width]);
        let (lo, hi) = (u32::from(bad.r2[1][400]), u32::from(bad.r2[1][401]));
        let sum = lo + 0x7FFF + (hi & 1);
        range::fill(&mut cols.epilogue.h, i64::from(hi >> 1));
        cols.epilogue.lsb = Val::from_u32(hi & 1);
        range::fill(&mut cols.epilogue.lo, i64::from(lo));
        cols.epilogue.carry = Val::from_u32(sum >> 16);
        range::fill(&mut cols.epilogue.rest, i64::from(sum & 0xFFFF));
        let (rows, balanced) = stark::check_batch(&airs, vec![op, opened], &[vec![], vec![]]);
        assert!(balanced, "{column}: the halves sent are the committed ones");
        assert_eq!(rows, vec![vec![row], vec![]], "{column}: only the split of the result's pattern fails");
    }
}

/// RoPE against a prover that ignores its checks. The witness of the true tables does not satisfy
/// the statement of another cosine or sine: the bus balances (the values are the committed ones),
/// and the element's row fails, where its multiplier is not the public one. And a NaN in the head
/// row, filled as the gadgets fill it, fails on the row that pins the operand not to be one.
/// Disabling those constraints (`rope.rs`: the operands of the products, `nan_a`) makes this fail.
#[test]
fn rope_cheats_rejected() {
    use poc_zk::rope::{RopeAir, RopeRow};
    let (st, _, o) = setup(20, Op::Rope(Qk::Q, vec![3, 200]));
    let traces = poc::traces(&st, &o).unwrap();
    let flip = |table: &[u16]| table.iter().enumerate().map(|(k, &v)| if k == 3 { v ^ 0x8000 } else { v }).collect::<Vec<u16>>();
    for other in [Statement { cos: flip(&st.cos), ..st.clone() }, Statement { sin: flip(&st.sin), ..st.clone() }] {
        let (rows, balanced) = stark::check_batch(&other.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]]);
        assert!(balanced);
        assert_eq!(rows, vec![vec![0], vec![]]);
    }
    let one = 0x3F80;
    let air = RopeAir { rows: vec![RopeRow { cos: one, sin: one, x: 0, y: 1 }] };
    for (x, y) in [(0x7FC1, one), (one, 0xFFC1), (0x7F81, one)] {
        assert!(air.trace::<Val>(&[(x, y)]).is_err());
        let (trace, _) = air.trace_any::<Val>(&[(x, y)]).unwrap();
        let (rows, _) = stark::check_batch(&[poc::PocAir::Rope(air.clone())], vec![trace], &[vec![]]);
        assert_eq!(rows, vec![vec![0]], "NaN {x:#06x}, {y:#06x}");
    }
    // without a NaN the same check passes
    let (x, y) = (0x4012, 0xBF93);
    let rows_of = |trace| stark::check_batch(&[poc::PocAir::Rope(air.clone())], vec![trace], &[vec![]]).0;
    let (honest, _) = air.trace_any::<Val>(&[(x, y)]).unwrap();
    assert_eq!(rows_of(honest.clone()), vec![Vec::<usize>::new()]);
    // the values a row sends are the operands of its products; the sum is of its products
    for (sx, sy) in [(x ^ 1, y), (x, y ^ 1)] {
        let mut trace = honest.clone();
        poc_zk::rope::set_sent(&mut trace, 0, sx, sy);
        assert_eq!(rows_of(trace), vec![vec![0]], "sent {sx:#06x}, {sy:#06x}");
    }
    let (p, q) = (mul(x, one), mul(y, one));
    for (sp, sq) in [(p ^ 1, q), (p, q ^ 1)] {
        let mut trace = honest.clone();
        poc_zk::rope::set_sum(&mut trace, 0, sp, sq);
        assert_eq!(rows_of(trace), vec![vec![0]], "sum of {sp:#06x}, {sq:#06x}");
    }
}

/// Small statements of the attention block's operations, for `column_splices`.
/// The operations' honest traces for the uniqueness check (`export.rs`): on the bus of
/// committed values, which streams (and which of their values) an operation writes.
#[test]
fn export() {
    if std::env::var("POC_ZK_EXPORT").is_err() {
        return;
    }
    for (i, op) in ops().into_iter().enumerate() {
        let (st, _, o) = setup(20, op.clone());
        let ([air, _], _) = st.airs().unwrap();
        let [trace, _] = poc::traces(&st, &o).unwrap();
        let n = st.dims.head_dim;
        let all = |stream: usize| (vec![stream], None);
        let (streams, ranges): (Vec<usize>, Option<Vec<(usize, usize)>>) = match &op {
            Op::Rms | Op::Rms1 | Op::QkNorm(..) => all(poc_zk::rmsnorm::STREAM_Y),
            Op::Gemm(_, e) | Op::GemmV(e) | Op::Score(_, e) => all(1 + e.len()),
            Op::Rope(..) | Op::Silu(_) => all(1),
            Op::Mul(_) | Op::Res(_) | Op::Res1(_) => all(2),
            Op::Norm(_) => all(0),
            Op::State(_, e) => (vec![1], Some(e.iter().map(|&t| (4 * t, 4 * t + 4)).collect())),
            Op::Soft(_, e) => (vec![2], Some(e.iter().map(|&k| (3 * k, 3 * k + 3)).collect())),
            Op::Value(_, e) => (vec![0], Some(e.iter().map(|&b| (2 * n * b, 2 * n * (b + 1))).collect())),
            // not among `ops`: the BLAKE3 rows of the embedding lookup are an opening's
            Op::FinalNorm => all(poc_zk::rmsnorm::STREAM_Y),
            Op::LmHead(e) => all(1 + e.len()),
            // a decode column's (`tests/decode.rs`); the binding of the token ids, which writes nothing (`tests/bind.rs`)
            Op::Embed | Op::End(..) | Op::Weights(_) | Op::Combine(_) | Op::Argmax | Op::Tokens => continue,
        };
        poc_zk::export::export_trace(&format!("op_{i:02}_{}", op.name()), &air, &trace, "commitment data words", &streams, ranges.as_deref());
    }
}

fn small_ops() -> Vec<Op> {
    only(vec![
        Op::Rope(Qk::Q, vec![3, 200]),
        Op::Rope(Qk::K, vec![5, 69]),
        Op::State(7, vec![6, 5]),
        Op::Soft(7, vec![384, 385, 320, 17]),
        Op::Norm(vec![7]),
        Op::Value(7, vec![24, 20]),
        Op::Score(7, vec![3, 385]),
    ])
}

/// Traces spliced by columns from two honest ones of the same statement on other data: the
/// columns before a cut from one, those from the cut on from the other, on every row. The
/// columns are in the order they are derived, so a splice holds every constraint within either
/// part; it is a consistent trace only if no constraint links the parts. Every splice must break
/// a row constraint of the operation's AIR (but for the cuts inside the first operand's table
/// entry, which its lookup rejects). A splice is usually rejected by several constraints at once,
/// so this does not show that each of them is needed: that is what the `tests` module of every
/// AIR is for (`faults.rs`).
#[test]
fn column_splices() {
    use p3_matrix::dense::RowMajorMatrix;
    for op in small_ops() {
        let st = blank(20, op.clone(), 500, 385, 0);
        let traces: Vec<RowMajorMatrix<Val>> = (0..2)
            .map(|salt| {
                let (own, o) = open(&st, &data_with(&st, salt));
                let [t, _] = poc::traces(&own, &o).unwrap();
                t
            })
            .collect();
        let air = st.airs().unwrap().0[0].clone();
        let (w, a, b) = (traces[0].width, &traces[0].values, &traces[1].values);
        let mut holds = vec![];
        let mut tried = 0;
        for cut in 1..w {
            let mut values = a.clone();
            for (row, other) in values.chunks_mut(w).zip(b.chunks(w)) {
                row[cut..].copy_from_slice(&other[cut..]);
            }
            if values == *a || values == *b {
                continue;
            }
            tried += 1;
            if stark::check_batch(&[air.clone()], vec![RowMajorMatrix::new(values, w)], &[vec![]]).0[0].is_empty() {
                holds.push(cut);
            }
        }
        println!("{op:?}: {tried} of {} cuts differ from both traces; every row constraint holds at {holds:?}", w - 1);
        // the cuts inside the first operand's table entry (pattern, sign, exponent, significand):
        // the lookup of that entry rejects them, not a row constraint
        assert!(tried > 100 && holds.iter().all(|&cut| cut <= 3), "{op:?}: {holds:?}");
    }
}

/// Scores against a cached context: the keys before it are opened from R0, the others from R1.
#[test]
fn cached_context() {
    let op = Op::Score(7, vec![0, 3, 200, 385]);
    let (st, data, o) = setup_at(20, op.clone(), 200, 385, 256);
    assert!(o.r0.is_some() && o.r1.is_some());
    assert_eq!(check(&st, &o), (vec![vec![], vec![]], true));
    assert!(poc::witness(&st, &o).is_ok());
    // a cached key row that is not the committed one, another R0 root or key, another context
    let mut bad = data.clone();
    bad.r0[flat_spot(&st).unwrap().1] ^= 1;
    let (own, o_bad) = open(&st, &bad);
    assert!(poc::witness(&st, &o_bad).is_err() && rejected(&st, &o_bad));
    assert!(matches!(poc::witness(&own, &o_bad), Err(Error::Relation(_))) && rejected(&own, &o_bad));
    let mut bad = o.clone();
    bad.r0.as_mut().unwrap().key[0] ^= 1;
    assert!(matches!(poc::witness(&st, &bad), Err(Error::Opening(_))) && rejected(&st, &bad));
    for other in [Statement { r0_root: st.r0_key, ..st.clone() }, Statement { r1_root: st.r0_root, ..st.clone() }, Statement { ctx: 240, tokens: 216, ..st.clone() }] {
        assert!(rejected(&other, &o), "{other:?}");
    }
    let config = stark::hiding_config(HIDDEN_FRI);
    let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
    poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
    assert!(poc::verify(HIDDEN_FRI, &config, &Statement { r0_root: st.r1_root, ..st.clone() }, &proof).is_err());
    assert!(poc::verify(HIDDEN_FRI, &config, &Statement { ctx: 0, tokens: 456, ..st.clone() }, &proof).is_err());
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
    let st = blank(3, Op::Res(vec![3, 4, 700]), 500, 0, 0);
    let mut data = data(&st);
    (data.r2[0][4], data.r2[1][4]) = (0x7FC1, 0xFFC2); // two NaNs: out of scope
    data.r2[2][700] ^= 1; // not the sum
    let (st, o) = open(&st, &data);
    let excluded = st.exclusions(&o).unwrap();
    assert_eq!(excluded.iter().map(|(e, err)| (*e, err.kind())).collect::<Vec<_>>(), vec![(4, "out_of_scope"), (700, "relation")]);
    assert!(matches!(poc::witness(&st, &o), Err(Error::OutOfScope(_))));
    let rest = Statement { op: Op::Res(vec![3]), ..st.clone() };
    assert!(poc::witness(&rest, &o).is_ok());
    // elements with tensors of their own (a head's accumulators and sums): each is checked on its
    // own tensors, and a false output is found in its head only
    let (st, mut data, o) = setup(3, Op::Norm(vec![5, 16, 31]));
    assert_eq!(st.exclusions(&o), Ok(vec![]));
    let out = data.r2.len() - 1;
    data.r2[out][st.dims.head_dim * 16 + 3] ^= 1;
    let (st, o) = open(&st, &data);
    assert_eq!(st.exclusions(&o).unwrap().iter().map(|(e, err)| (*e, err.kind())).collect::<Vec<_>>(), vec![(16, "relation")]);
    // RMSNorm over fewer than 16 tokens takes another tree
    let (st, _, o) = setup(3, Op::Rms);
    assert!(matches!(Statement { tokens: 15, ..st }.exclusions(&o), Err(Error::OutOfScope(_))));
}

fn run_at(layer: usize, op: Op) -> Statement {
    run_st(&blank(layer, op, 500, 385, 0))
}

fn run_st(blank: &Statement) -> Statement {
    let config = stark::hiding_config(HIDDEN_FRI);
    let (st, _, o) = setup_st(blank);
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
    let bad = Statement { layer: st.layer ^ 1, ..st.clone() };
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
    for st in cases() {
        run_st(&st);
    }
}

/// 128 bits proven security for every operation at the batch sizes of `poc/zk.py`.
#[test]
fn security() {
    let d = QWEN3_4B;
    let spread = |n: usize, len: usize| (0..n).map(|i| i * (len / n)).collect::<Vec<usize>>();
    for st in [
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
        Op::GemmV(spread(32, d.kv_dim())),
        Op::Score(31, spread(64, 500)),
        Op::Score(0, vec![499]),
        Op::Rope(Qk::Q, spread(64, d.q_dim())),
        Op::Rope(Qk::K, spread(64, d.kv_dim())),
        Op::State(31, (0..8).collect()),
        Op::Soft(31, spread(48, 500)),
        Op::Norm(spread(16, d.heads)),
        Op::Value(31, (0..8).collect()),
        Op::Embed,
    ]
    .into_iter()
    .map(|op| (0, op))
    // the operations of the last layer: the residual add into R1's hidden state, the final
    // norm and the LM head
    .chain([Op::Res(spread(64, d.hidden)), Op::Res(vec![2559]), Op::FinalNorm, Op::LmHead(spread(28, d.vocab)), Op::LmHead(spread(1, d.vocab))].map(|op| (d.layers - 1, op)))
    .map(|(layer, op)| blank(layer, op, 500, 499, 0))
    // the key and value rows in R2
    .chain(
        [Op::GemmV(spread(32, d.kv_dim())), Op::Score(31, spread(64, 500)), Op::Rope(Qk::K, spread(64, d.kv_dim())), Op::Value(31, (0..8).collect())]
            .map(|op| Statement { dims: Dims { kv_rows: true, ..d }, ..blank(0, op, 500, 499, 0) }),
    ) {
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
        Op::GemmV(_) => "v",
        Op::Score(..) => "score",
        Op::Rope(Qk::Q, _) => "qrope",
        Op::Rope(Qk::K, _) => "krope",
        Op::State(..) => "state",
        Op::Soft(..) => "soft",
        Op::Norm(_) => "norm",
        Op::Value(..) => "value",
        Op::Embed => "embed",
        Op::FinalNorm => "final_norm",
        Op::LmHead(_) => "lm_head",
        Op::End(..) => "end",
        Op::Weights(_) => "weights",
        Op::Combine(_) => "combine",
        Op::Argmax => "argmax",
        Op::Tokens => "tokens",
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
        "v" => Op::GemmV(spread(d.kv_dim())),
        "score" => Op::Score(5, spread(386)),
        "state" => Op::State(5, (0..n.min(7)).collect()),
        "soft" => Op::Soft(5, spread(386)),
        "norm" => Op::Norm(spread(d.heads)),
        "value" => Op::Value(5, (0..n.min(24)).collect()),
        "qrope" => Op::Rope(Qk::Q, spread(d.q_dim())),
        "krope" => Op::Rope(Qk::K, spread(d.kv_dim())),
        "qnorm" => Op::QkNorm(Qk::Q, vec![n % d.heads]),
        "knorm" => Op::QkNorm(Qk::K, vec![n % d.kv_heads]),
        "embed" => Op::Embed,
        "final_norm" => Op::FinalNorm,
        "lm_head" => Op::LmHead(spread(d.vocab)),
        // the last layer's: into R1's hidden state
        "res2last" => return drop(run_at(d.layers - 1, Op::Res(spread(d.hidden)))),
        other => panic!("POC_OP={other}"),
    };
    let layer = if matches!(op, Op::FinalNorm | Op::LmHead(_)) { d.layers - 1 } else if op == Op::Embed { 0 } else { 20 };
    run_at(layer, op);
}

/// The elements of a layer-0 spot check (`Statement::layer0`): R2 is the check's commitment of
/// four tensors (embed, rms1, k_proj, k_norm), which the statements open at their places there,
/// and the key and value rows are R1's. Each holds and is proven; the proof is not one of the
/// token's statement (R2 of all the token's tensors). Other operations, layers, a cached
/// context or the key and value rows in R2 are no element of a check.
#[test]
fn layer0_check() {
    let config = stark::hiding_config(HIDDEN_FRI);
    let ops = [Op::Embed, Op::Rms1, Op::Gemm(Proj::K, vec![5, 1023]), Op::GemmV(vec![5, 1023]), Op::QkNorm(Qk::K, vec![7]), Op::Rope(Qk::K, vec![5, 1023])];
    for op in only(ops.to_vec()) {
        let st = Statement { layer0: true, ..blank(0, op.clone(), 500, 385, 0) };
        let (st, o) = open(&st, &data(&st));
        assert_eq!(check(&st, &o), (vec![vec![], vec![]], true), "{op:?}");
        assert!(st.tensors().iter().all(|g| poc::L0_GROUPS.contains(g)) && o.r2_top.len() == 32 * 4, "{op:?}");
        let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
        poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
        let token = Statement { layer0: false, ..st.clone() };
        assert!(rejected(&token, &o) && poc::verify(HIDDEN_FRI, &config, &token, &proof).is_err(), "{op:?}: the token's R2");
        assert!(poc::verify(HIDDEN_FRI, &config, &Statement { r2_root: st.r2_key, ..st.clone() }, &proof).is_err(), "{op:?}: another root");
    }
    let spot = |layer: usize, op: Op, ctx: usize, kv_rows: bool| Statement { layer0: true, dims: Dims { kv_rows, ..QWEN3_4B }, ..blank(layer, op, 500, 385, ctx) };
    for (what, st) in [
        ("q", spot(0, Op::Gemm(Proj::Q, vec![3]), 0, false)),
        ("the queries' RoPE", spot(0, Op::Rope(Qk::Q, vec![3]), 0, false)),
        ("rms1 of layer 1", spot(1, Op::Rms1, 0, false)),
        ("a cached context", spot(0, Op::Rms1, 16, false)),
        ("the key and value rows in R2", spot(0, Op::Rms1, 0, true)),
        ("the LM head", spot(QWEN3_4B.layers - 1, Op::LmHead(vec![3]), 0, false)),
    ] {
        assert!(matches!(st.check(), Err(Error::Statement(_))), "{what}");
    }
}

/// Statements around the layers that are not the PoC's: the embedding lookup of another layer
/// than 0 or of a vocabulary the AIR does not take (more than 2^20 rows), the final norm and the
/// LM head of another layer than the last, an LM head row past the vocabulary.
#[test]
fn malformed_statements_around() {
    let last = QWEN3_4B.layers - 1;
    for (what, st) in [
        ("embed in layer 1", blank(1, Op::Embed, 500, 385, 0)),
        ("embed of 2^20 + 1 rows", Statement { dims: Dims { vocab: (1 << 20) + 1, ..QWEN3_4B }, ..blank(0, Op::Embed, 500, 385, 0) }),
        ("embed of no row", Statement { dims: Dims { vocab: 0, ..QWEN3_4B }, ..blank(0, Op::Embed, 500, 385, 0) }),
        ("embed after the request", blank(0, Op::Embed, 500, 500, 0)),
        ("final_norm in layer 34", blank(last - 1, Op::FinalNorm, 500, 385, 0)),
        ("lm_head in layer 0", blank(0, Op::LmHead(vec![3]), 500, 385, 0)),
        ("lm_head past the vocabulary", blank(last, Op::LmHead(vec![151_936]), 500, 385, 0)),
        ("lm_head of no row", blank(last, Op::LmHead(vec![]), 500, 385, 0)),
        ("res2 of the last layer after the request", blank(last, Op::Res(vec![3]), 500, 500, 0)),
    ] {
        assert!(matches!(st.check(), Err(Error::Statement(_))), "{what}: {:?}", st.check());
        assert!(matches!(st.airs(), Err(Error::Statement(_))), "{what}: AIRs built");
    }
    assert!(matches!(blank(last, Op::FinalNorm, 15, 10, 0).check(), Err(Error::OutOfScope(_))));
}
