//! Bundles (`bundle.rs`): several statements of a token in one proof, the operations around the
//! layers among them (the embedding lookup, whose AIR opens a row of W itself).

mod common;

use std::time::Instant;

use common::*;
use poc_zk::bundle::{self, Bundle};
use poc_zk::poc::{Op, Opened, PART_STREAMS, PocAir, Proj, QWEN3_4B, Qk, Statement};
use poc_zk::rmsnorm;
use poc_zk::stark::{self, HIDDEN_FRI, Val};

/// The statements of `ops` (layer, operation) for token 385 of 500, each with roots of its own
/// random data (other data for every part), and their openings.
fn bundle(ops: Vec<(usize, Op)>) -> (Bundle, Vec<Opened>) {
    let part = |(k, (l, op)): (usize, (usize, Op))| {
        let st = blank(l, op, 500, 385, 0);
        let c = commit(&st, &data_with(&st, k as u64));
        let st = with_roots(&st, &c);
        let o = poc_zk::job::opened(&st, &parse(&openings(&st, &c))).unwrap();
        (st, o)
    };
    let (parts, opened) = ops.into_iter().enumerate().map(part).unzip();
    (Bundle { parts }, opened)
}

/// Every operation, in two layers; the two SiLUs and the RMSNorms have the same shape.
fn mixed() -> Vec<(usize, Op)> {
    vec![
        (3, Op::Rms1),
        (3, Op::Gemm(Proj::Q, vec![3, 4095])),
        (3, Op::QkNorm(Qk::Q, vec![5])),
        (3, Op::Rope(Qk::Q, vec![3, 67])),
        (3, Op::Score(7, vec![0, 385])),
        (3, Op::State(7, vec![6, 5])),
        (3, Op::Soft(7, vec![384, 385, 320])),
        (3, Op::Value(7, vec![24, 20])),
        (3, Op::Norm(vec![7, 0])),
        (3, Op::Res1(vec![3, 700])),
        (3, Op::Rms),
        (3, Op::Gemm(Proj::Gate, vec![3, 700])),
        (3, Op::Silu(vec![3, 700])),
        (4, Op::Silu(vec![3, 700])),
        (4, Op::Mul(vec![5])),
        (4, Op::Gemm(Proj::Down, vec![6])),
        (4, Op::Res(vec![5])),
        (4, Op::Rms),
        (4, Op::GemmV(vec![5, 133])),
        (4, Op::Rope(Qk::K, vec![5])),
    ]
}

/// Per AIR the rows that break a constraint, and whether every bus balances.
fn check(b: &Bundle, traces: Vec<p3_matrix::dense::RowMajorMatrix<Val>>) -> (bool, bool) {
    let (airs, _) = b.airs().unwrap();
    let (rows, balanced) = stark::check_batch(&airs, traces, &vec![vec![]; airs.len()]);
    (rows.iter().all(Vec::is_empty), balanced)
}

/// Every operation in one proof: the AIRs hold on the prover's traces, and every bus
/// balances, with each part's names its own.
#[test]
fn constraints_hold() {
    let (b, opened) = bundle(mixed());
    let (traces, compressions) = b.witness(&opened).unwrap();
    let (airs, heights) = b.airs().unwrap();
    assert_eq!(airs.len(), b.parts.len() + 1);
    assert_eq!(b.compressions().unwrap(), compressions);
    // one commitment per key, not one per part: W, R2 and R1 here
    let alone: usize = b.parts.iter().zip(&opened).map(|(st, o)| poc_zk::poc::witness(st, o).unwrap().1).sum();
    let keys: usize = b.parts.iter().map(|st| 1 + usize::from(st.weights().is_some()) + usize::from(st.flats().0.is_some())).sum();
    assert_eq!(compressions, alone - keys + 3);
    println!("{} parts, {compressions} compressions ({alone} if proven alone), heights {heights:?}", b.parts.len());
    // with shared openings: fewer (these parts have roots of their own; in a run they have the token's)
    let shared = poc_zk::poc::shared_compressions(&b.parts).unwrap();
    println!("{shared} compressions if the parts shared their openings");
    assert!(shared < compressions);
    assert_eq!(check(&b, traces), (true, true));
}

/// A prover that gives one part the trace of another of the same shape: every row
/// constraint holds, but the values leave under names the openings of that part do not
/// receive.
#[test]
fn parts_do_not_mix() {
    let (b, opened) = bundle(mixed());
    let honest = b.traces(&opened).unwrap();
    let silu: Vec<usize> = (0..b.parts.len()).filter(|&k| matches!(b.parts[k].op, Op::Silu(_))).collect();
    let rms: Vec<usize> = (0..b.parts.len()).filter(|&k| b.parts[k].op == Op::Rms).collect();
    for pair in [silu, rms] {
        let mut traces = honest.clone();
        traces.swap(pair[0], pair[1]);
        assert_eq!(check(&b, traces), (true, false), "parts {pair:?} swapped");
    }
    // the same statement twice: its two parts have their own names too, and the same values
    let (st, _, o) = setup(3, Op::Silu(vec![3, 700]));
    let twice = Bundle { parts: vec![st.clone(), st] };
    let traces = twice.traces(&[o.clone(), o.clone()]).unwrap();
    assert_eq!(check(&twice, traces), (true, true));
    // a part's trace on other inputs than its openings hold
    let (_, other) = bundle(vec![(9, Op::Res(vec![1])), (3, Op::Silu(vec![3, 700]))]);
    let mut traces = twice.traces(&[o.clone(), o.clone()]).unwrap();
    traces[1] = twice.traces(&[o, other[1].clone()]).unwrap().remove(1);
    assert_eq!(check(&twice, traces), (true, false));
}

/// Two RMSNorms in one proof, each taking the other's sum of squares for its own: the rows
/// hold, and the committed outputs are the ones this gives (not RMSNorm's), but each tail
/// row receives a wire that only the other part sends. With one name space for the wires of
/// both, the proof would go through.
#[test]
fn rms_wires_do_not_cross() {
    let statements = [blank(3, Op::Rms, 500, 385, 0), blank(4, Op::Rms, 500, 385, 0)];
    let mut data = [data_with(&statements[0], 1), data_with(&statements[1], 2)];
    let own: Vec<u32> = data.iter().map(|d| rmsnorm::trace::<Val>(&d.r2[0], &d.rows[&0]).unwrap().sumsq).collect();
    assert_ne!(own[0], own[1]);
    // each row with the other's sum: its outputs, committed
    let crossed: Vec<_> = (0..2).map(|k| rmsnorm::trace_from::<Val>(&data[k].r2[0], &data[k].rows[&0], Some(own[1 - k])).unwrap()).collect();
    for k in 0..2 {
        assert_ne!(data[k].r2[1], crossed[k].y);
        data[k].r2[1] = crossed[k].y.clone();
    }
    let (parts, opened): (Vec<Statement>, Vec<Opened>) = statements
        .iter()
        .zip(&data)
        .map(|(st, d)| {
            let c = commit(st, d);
            let st = with_roots(st, &c);
            let o = poc_zk::job::opened(&st, &parse(&openings(&st, &c))).unwrap();
            (st, o)
        })
        .unzip();
    let b = Bundle { parts };
    // the honest prover's check sees the outputs are not RMSNorm's
    assert_eq!(b.witness(&opened).unwrap_err().kind(), "relation");
    let mut traces = b.traces(&opened).unwrap();
    for (k, c) in crossed.into_iter().enumerate() {
        traces[k] = c.trace;
    }
    assert_eq!(check(&b, traces), (true, false));
}

/// A proof of a bundle, and what it is not a proof of: the same parts in another order, one
/// part less or more, another element, layer or root in one part.
#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    let ops = vec![(3, Op::Silu(vec![3, 700])), (3, Op::Gemm(Proj::Gate, vec![3])), (4, Op::Soft(7, vec![384, 385])), (4, Op::Res1(vec![3, 700])), (4, Op::QkNorm(Qk::K, vec![7]))];
    let (b, opened) = bundle(ops);
    let t = Instant::now();
    let proof = bundle::prove(HIDDEN_FRI, &config, &b, &opened).unwrap();
    let proving = t.elapsed();
    let t = Instant::now();
    bundle::verify(HIDDEN_FRI, &config, &b, &proof).unwrap();
    let size = postcard::to_allocvec(&proof).unwrap().len();
    println!("{} parts, {} compressions: prove {proving:.2?}, verify {:.2?}, proof {:.1} MB", b.parts.len(), b.compressions().unwrap(), t.elapsed(), size as f64 / 1e6);

    let mut others: Vec<(&str, Bundle)> = vec![];
    let mut parts = b.parts.clone();
    parts.swap(0, 3);
    others.push(("another order", Bundle { parts }));
    others.push(("one part less", Bundle { parts: b.parts[..4].to_vec() }));
    others.push(("one part more", Bundle { parts: b.parts.iter().chain(&b.parts[..1]).cloned().collect() }));
    let change = |k: usize, f: &dyn Fn(&mut Statement)| {
        let mut parts = b.parts.clone();
        f(&mut parts[k]);
        Bundle { parts }
    };
    others.push(("another element", change(0, &|st| st.op = Op::Silu(vec![3, 701]))));
    others.push(("another layer", change(3, &|st| st.layer = 5)));
    others.push(("another root", change(2, &|st| st.r2_root[0] ^= 1)));
    others.push(("another key commitment", change(4, &|st| st.w_key[0] ^= 1)));
    for (what, other) in others {
        assert!(bundle::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "{what}");
    }
    // the proof of one part alone is not the bundle's, nor the other way round
    let alone = Bundle { parts: b.parts[..1].to_vec() };
    let single = bundle::prove(HIDDEN_FRI, &config, &alone, &opened[..1]).unwrap();
    bundle::verify(HIDDEN_FRI, &config, &alone, &single).unwrap();
    assert!(bundle::verify(HIDDEN_FRI, &config, &b, &single).is_err());
    assert!(bundle::verify(HIDDEN_FRI, &config, &alone, &proof).is_err());
}

/// A bundle with no part, and parts whose streams would leave their range.
#[test]
fn malformed() {
    assert_eq!(Bundle { parts: vec![] }.check().unwrap_err().kind(), "statement");
    let (b, opened) = bundle(vec![(3, Op::Silu(vec![3]))]);
    assert_eq!(b.witness(&[]).unwrap_err().kind(), "opening");
    assert_eq!(Bundle { parts: vec![Statement { layer: 99, ..b.parts[0].clone() }] }.witness(&opened).unwrap_err().kind(), "statement");
    assert!(PART_STREAMS > 2 + 2 * QWEN3_4B.heads && PART_STREAMS > 255);
}

/// The operations around the layers, with others of their layers: the embedding lookup and
/// RMSNorm of its row, the last layer's residual add into R1's hidden state, the final norm of
/// it, the LM head, and an RMSNorm of the same shape as the final norm.
fn around() -> Vec<(usize, Op)> {
    let last = QWEN3_4B.layers - 1;
    vec![
        (0, Op::Embed),
        (0, Op::Rms1),
        (0, Op::Silu(vec![3, 700])),
        (last, Op::Res(vec![3, 700])),
        (last, Op::FinalNorm),
        (last, Op::LmHead(vec![3, 151_935])),
        (last, Op::Rms),
    ]
}

/// The operations around the layers share a proof with others: the AIRs hold and every bus
/// balances. The embedding lookup's AIR starts from W's key under its index in the bundle's
/// openings, and from no other; the final norm's trace in place of the RMSNorm's sends under
/// that part's names; a bundle takes one embedding lookup at most. Proofs are of their bundle
/// only.
#[test]
fn around_the_layers() {
    let (b, opened) = bundle(around());
    let (traces, _) = b.witness(&opened).unwrap();
    assert_eq!(check(&b, traces.clone()), (true, true));
    // the final norm's trace and the last layer's RMSNorm's, swapped
    let mut swapped = traces.clone();
    swapped.swap(4, 6);
    assert_eq!(check(&b, swapped), (true, false));
    // the embedding lookup's AIR under another key's index: the rows that start from the key
    // receive one that no row sends
    let (mut airs, _) = b.airs().unwrap();
    let PocAir::Embed(embed) = &mut airs[0].air else { panic!("the first part is the lookup") };
    embed.key += 1;
    let (rows, balanced) = stark::check_batch(&airs, traces.clone(), &vec![vec![]; airs.len()]);
    assert!(rows.iter().all(Vec::is_empty) && !balanced);
    // two lookups
    let twice = Bundle { parts: vec![b.parts[0].clone(), b.parts[1].clone(), b.parts[0].clone()] };
    assert_eq!(twice.check().unwrap_err().kind(), "statement");

    let config = stark::hiding_config(HIDDEN_FRI);
    let t = Instant::now();
    let proof = bundle::prove(HIDDEN_FRI, &config, &b, &opened).unwrap();
    let proving = t.elapsed();
    bundle::verify(HIDDEN_FRI, &config, &b, &proof).unwrap();
    println!("{} parts, {} compressions: prove {proving:.2?}, proof {:.1} MB", b.parts.len(), b.compressions().unwrap(), postcard::to_allocvec(&proof).unwrap().len() as f64 / 1e6);
    let change = |k: usize, f: &dyn Fn(&mut Statement)| {
        let mut parts = b.parts.clone();
        f(&mut parts[k]);
        Bundle { parts }
    };
    let mut parts = b.parts.clone();
    parts.swap(0, 1);
    let others = [
        ("another order", Bundle { parts }),
        ("without the lookup", Bundle { parts: b.parts[1..].to_vec() }),
        ("another W root of the lookup", change(0, &|st| st.w_root[0] ^= 1)),
        ("another R1 root of the lookup", change(0, &|st| st.r1_root[0] ^= 1)),
        ("another token of the lookup", change(0, &|st| st.token += 1)),
        ("another root of the final norm", change(4, &|st| st.r1_root[0] ^= 1)),
        ("another element of the LM head", change(5, &|st| st.op = Op::LmHead(vec![3, 151_934]))),
        ("another element of the last residual add", change(3, &|st| st.op = Op::Res(vec![3, 701]))),
    ];
    for (what, other) in others {
        assert!(bundle::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "{what}");
    }
}

/// Proven security of large bundles: many parts, many columns, tall openings.
#[test]
fn security() {
    let d = QWEN3_4B;
    let spread = |n: usize, len: usize| (0..n).map(|i| i * (len / n)).collect::<Vec<usize>>();
    let blank_bundle = |ops: Vec<(usize, Op)>| Bundle { parts: ops.into_iter().map(|(l, op)| blank(l, op, 500, 499, 0)).collect() };
    let cases: Vec<(&str, Bundle)> = vec![
        ("every operation", blank_bundle(mixed())),
        ("64 value parts", blank_bundle((0..64).map(|k| (k % 36, Op::Value(k % 32, vec![k % 8]))).collect())),
        ("64 gate parts of 4", blank_bundle((0..64).map(|k| (k % 36, Op::Gemm(Proj::Gate, spread(4, d.ffn)))).collect())),
        ("128 soft parts", blank_bundle((0..128).map(|k| (k % 36, Op::Soft(k % 32, vec![k]))).collect())),
        ("16 full gate parts", blank_bundle((0..16).map(|k| (k, Op::Gemm(Proj::Gate, spread(32, d.ffn)))).collect())),
        ("around the layers", blank_bundle(around())),
        ("the lookup and 31 LM heads at their cap", blank_bundle([(0, Op::Embed)].into_iter().chain((0..31).map(|_| (d.layers - 1, Op::LmHead(spread(28, d.vocab))))).collect())),
    ];
    for (what, b) in cases {
        let (airs, heights) = b.airs().unwrap();
        let columns: usize = airs.iter().map(|a| p3_air::BaseAir::<Val>::width(a)).sum();
        let (proven, conjectured) = stark::security_hidden_batch(HIDDEN_FRI, &airs, &heights).unwrap();
        println!("{what}: {} parts, {columns} columns, openings of {} rows: proven {} bits, conjectured {}", b.parts.len(), heights.last().unwrap(), proven.security_bits(), conjectured.security_bits);
        assert!(proven.security_bits() >= 128, "{what}");
    }
}
