//! A column of a generated batch (`poc::Column`, `poc/decode_column.py`): the statements of a
//! decode step with FlashAttention's split-KV kernel and cuBLAS's split-K, and those of a column
//! whose R1 holds one more token id than positions, opened against real commitments
//! (`common`); R2's layout of a column; the statements bind the column's rows, token ids, split
//! schedule and split-K; real proofs, alone and in bundles; 128 bits proven security at the
//! caps of `poc/zk.py`. And a column's statements that only a decode column has: RMSNorm and
//! QK-norm over fewer than 16 rows, on PyTorch's tree for them (`rmsnorm_tree.rs`), and the next
//! token, the argmax of the column's logits as R1's next token id (`argmax.rs`).

mod common;

use common::*;
use p3_field::PrimeCharacteristicRing;
use p3_lookup::Kind;
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::argmax;
use poc_zk::bundle::{self, Bundle};
use poc_zk::poc::{self, Column, Dims, Error, KvSplit, Op, Opened, PocAir, Proj, QWEN3_4B, Qk, R2, Statement};
use poc_zk::rmsnorm_tree::{self, block_width};
use poc_zk::splitkv::{self, SPLIT_TILE};
use poc_zk::mask::{self, MASK, MASK_KEYS};
use poc_zk::stark::{self, Challenge, HIDDEN_FRI, HiddenProof, Val};
use poc_zk::table::WithTables;
use poc_zk::rmsnorm;
use serde::Deserialize;

const LAYER: usize = 20;
const HEAD: usize = 7;

/// Sequence 3 of the batch of 4 of the decode run (prompts of 520, 962, 1379 and 1851 tokens, 24
/// new each): its 1874 positions, 1875 token ids in R1. Position 1860 is computed by decode
/// step 10, 4 rows, FlashAttention with 8 splits of the longest row's 1861 keys: 15 tiles, 2
/// per split, the last split one tile of 69 keys.
const TOKENS: usize = 1874;
const POS: usize = 1860;
const SPLIT: KvSplit = KvSplit { ns: 8, max_keys: 1861, tile: SPLIT_TILE };

fn column(kv_split: Option<KvSplit>) -> Column {
    Column { rows: 4, ids: TOKENS + 1, head: true, kv_split }
}

/// The statement of `op` at position `pos` of the sequence in a decode step of `split`.
fn at(layer: usize, op: Op, pos: usize, split: KvSplit) -> Statement {
    let tokens = TOKENS.max(pos + 1);
    Statement { column: Some(Column { ids: tokens + 1, ..column(Some(split)) }), ..blank(layer, op, tokens, pos, 0) }
}

fn decode(op: Op) -> Statement {
    at(LAYER, op, POS, SPLIT)
}

/// A shorter row of the same step (as a shorter sequence's): 531 keys, 5 tiles, splits 0..3 with
/// keys (2, 2 and 1 tiles), 4..8 empty.
fn short(op: Op) -> Statement {
    at(LAYER, op, 530, SPLIT)
}

/// The split-KV statements of the tests: of both rows, every kind of tile, key, block, split
/// end and head row.
fn split_cases() -> Vec<Statement> {
    vec![
        // the row's last tile (69 keys, its split's first and only), a split's first processed
        // tile (13) and the one after it (12, reading 13's maximum), the first
        decode(Op::State(HEAD, vec![14, 13, 12, 0])),
        // the last key, the first of the last tile, the first of a split's first processed tile
        // (1664: no sum before it), the first keys of lanes 0 and 1 in the tile after it (1536,
        // 1538: fused with the rescale), a key of the first tile
        decode(Op::Soft(HEAD, vec![1860, 1792, 1664, 1536, 1538, 5])),
        // the last block (5 keys), the first of the last tile (nothing before it), the first of
        // a split's first processed tile (104), the first of the tile after it (96: rescaled, after
        // block 111), the first
        decode(Op::Value(HEAD, vec![116, 112, 104, 96, 0])),
        // a split of one tile of 69 keys, one of two tiles, the first
        decode(Op::End(HEAD, vec![7, 6, 0])),
        decode(Op::Weights(vec![HEAD, 0, 31])),
        decode(Op::Combine(vec![HEAD, 0, 31])),
        decode(Op::Score(HEAD, vec![0, 1791, 1860])),
        // the short row: its last split with keys (one tile of 19 keys), empty splits after it; and
        // the first tile, whose maximum before it no exported row writes (the uniqueness check takes
        // a message for a read if it reads such an entry on some row: without it, 2's read of 3's
        // maximum would count as a write)
        short(Op::State(HEAD, vec![4, 3, 2, 0])),
        short(Op::Soft(HEAD, vec![530, 512, 384, 256])),
        short(Op::Value(HEAD, vec![33, 32, 24, 16])),
        short(Op::End(HEAD, vec![2, 1, 0])),
        short(Op::Weights(vec![HEAD, 3])),
        short(Op::Combine(vec![HEAD, 3])),
    ]
}

/// The column's other statements: those that read R1 (one more token id than positions), the
/// split-K GEMMs, QK-norm over the step's 4 rows (128 and 32 head rows).
fn other_cases() -> Vec<Statement> {
    let last = QWEN3_4B.layers - 1;
    let gemm = |proj: Proj, e: Vec<usize>, s: usize| Statement { splits: s, ..decode(Op::Gemm(proj, e)) };
    vec![
        gemm(Proj::O, vec![3, 2559], 2),
        gemm(Proj::Down, vec![5, 6], 3),
        decode(Op::GemmV(vec![5, 1023])),
        decode(Op::Rope(Qk::K, vec![5, 69])),
        decode(Op::QkNorm(Qk::Q, vec![5])),
        decode(Op::QkNorm(Qk::K, vec![7])),
        at(0, Op::Embed, POS, SPLIT),
        at(last, Op::Res(vec![3, 2559]), POS, SPLIT),
        at(last, Op::LmHead(vec![3, 151_935]), POS, SPLIT),
        // the batch's prefill: 7404 rows, the standard kernel
        Statement { column: Some(Column { rows: 7404, ..column(None) }), ..blank(last, Op::FinalNorm, TOKENS, 519, 0) },
        Statement { column: Some(Column { rows: 7404, ..column(None) }), ..blank(LAYER, Op::Rms, TOKENS, 519, 0) },
        Statement { column: Some(Column { rows: 7404, head: false, ..column(None) }), ..blank(LAYER, Op::Value(HEAD, vec![8, 7]), TOKENS, 519, 0) },
    ]
}

/// The statement with the column's forward of `rows` rows.
fn with_rows(st: Statement, rows: usize) -> Statement {
    Statement { column: Some(Column { rows, ..st.column.unwrap() }), ..st }
}

/// What only a decode column has: RMSNorm over fewer than 16 rows on PyTorch's tree for them,
/// the step's 4 (128 threads a row), a batch of 1 (512), 2 (256) and 8 (64), and QK-norm of
/// k_norm's 8 head rows at batch 1 (64 threads: `rmsnorm.rs`'s schedule); the next token, of
/// the decode step and of the batch's prefill forward (its last prompt position).
fn small_cases() -> Vec<Statement> {
    let last = QWEN3_4B.layers - 1;
    vec![
        decode(Op::Rms),
        at(last, Op::FinalNorm, POS, SPLIT),
        with_rows(decode(Op::Rms1), 1),
        with_rows(at(0, Op::Rms1, POS, SPLIT), 2),
        with_rows(decode(Op::Rms), 8),
        with_rows(decode(Op::QkNorm(Qk::K, vec![7])), 1),
        at(last, Op::Argmax, POS, SPLIT),
        Statement { column: Some(Column { rows: 7404, ..column(None) }), ..blank(last, Op::Argmax, TOKENS, 519, 0) },
    ]
}

fn cases() -> Vec<Statement> {
    split_cases().into_iter().chain(other_cases()).chain(small_cases()).collect()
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

/// The openings of `data`, committed with its own roots.
fn open(st: &Statement, data: &Data) -> (Statement, Opened) {
    let c = commit(st, data);
    (with_roots(st, &c), poc_zk::job::opened(st, &parse(&openings(st, &c))).unwrap())
}

/// R2's tensors of a column in the order of `decode_column.r2_groups`: `slices.r2_groups`, the
/// logits only if the LM head runs, then per layer and head the split-KV kernel's o, lse, weight.
fn r2_names(d: &Dims, head: bool, split: bool) -> Vec<String> {
    let mut r2 = vec!["embed".to_string()];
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
    r2.push("final_norm".into());
    if head {
        r2.push("logits".into());
    }
    for l in 0..if split { d.layers } else { 0 } {
        for h in 0..d.heads {
            r2.extend(["o", "lse", "weight"].map(|g| format!("L{l}/fa2/{h}/{g}")));
        }
    }
    r2
}

#[test]
fn r2_layout() {
    let d = QWEN3_4B;
    for (head, split) in [(true, true), (false, true), (true, false), (false, false)] {
        let c = Column { head, ..column(split.then_some(SPLIT)) };
        let names = r2_names(&d, head, split);
        for l in [0, LAYER, d.layers - 1] {
            let st = Statement { column: Some(c), ..blank(l, Op::Rms, TOKENS, POS, 0) };
            assert_eq!(st.r2_groups(), names.len());
            let mut tensors = vec![R2::Prev, R2::Rms1, R2::QProj, R2::KProj, R2::Fa2Out, R2::Down, R2::FinalNorm];
            for h in [0, HEAD, d.heads - 1] {
                tensors.extend([R2::Score(h), R2::Soft(h), R2::State(h), R2::Acc(h)]);
                if split {
                    tensors.extend([R2::SplitO(h), R2::Lse(h), R2::Weight(h)]);
                }
            }
            if head {
                tensors.push(R2::Logits);
            }
            for g in tensors {
                assert_eq!(names[st.r2_index(g)], g.name(l), "{g:?}, head {head}, split {split}");
            }
        }
    }
    // a split-KV column's tensors of 128-key tiles and of NS splits
    let st = decode(Op::Rms);
    assert_eq!((st.bytes(R2::State(0)), st.bytes(R2::Score(0)), st.bytes(R2::Acc(0))), (8 * 15, 4 * 1861, 4 * 128 * 117));
    assert_eq!((st.bytes(R2::SplitO(0)), st.bytes(R2::Lse(0)), st.bytes(R2::Weight(0))), (4 * 8 * 128, 4 * 8, 4 * 8));
    // R1 with one more token id than positions: its message, and the hidden states after the
    // ids, padded to whole chunks (1875 ids in 8 chunks, as 1874; 513 in 3, 512 in 2)
    assert_eq!(st.flats().0, None);
    let res = at(d.layers - 1, Op::Res(vec![3]), POS, SPLIT);
    assert_eq!(res.flats().0, Some(d.flat_bytes(TOKENS, true)));
    let at512 = Statement { column: Some(Column { ids: 513, ..column(None) }), ..blank(d.layers - 1, Op::Res(vec![3]), 512, 500, 0) };
    let prefill = Statement { column: None, ..at512.clone() };
    assert_eq!(at512.hidden_value(0) - prefill.hidden_value(0), 1024 / 2);
    assert_eq!(at512.flats().0.unwrap() - prefill.flats().0.unwrap(), 1024);
    assert_eq!(at512.kv_row(true, 3, 7).1 - prefill.kv_row(true, 3, 7).1, 1024);
}

/// The statements have the same AIRs: the same constraints, preprocessed columns and openings'
/// schedule and public values, so a proof of one is a proof of the other.
fn same_airs(a: &Statement, b: &Statement) -> bool {
    match (a.airs(), b.airs()) {
        (Ok(x), Ok(y)) => format!("{x:?}") == format!("{y:?}"),
        _ => false,
    }
}

/// Every statement holds on its data, opened against real commitments; a value of any tensor it
/// reads or writes, a key, are rejected; an output committed as such is not the relation's.
#[test]
fn statements_hold_and_tampering() {
    for blank in cases() {
        let op = blank.op.clone();
        let (st, data, o) = setup_st(&blank);
        assert_eq!(check(&st, &o), (vec![vec![], vec![]], true), "{op:?}");
        assert!(poc::witness(&st, &o).is_ok(), "{op:?}");
        assert_eq!(st.exclusions(&o), Ok(vec![]), "{op:?}");
        // the tensors written: the last; the split ends' o and lse; the combine weights' weights
        let outputs: Vec<usize> = match &op {
            Op::End(..) => vec![3, 4],
            Op::Weights(e) => (0..e.len()).map(|k| 2 * k + 1).collect(),
            // R1's: below
            Op::GemmV(_) | Op::Rope(Qk::K, _) | Op::Argmax => vec![],
            Op::Res(_) if st.layer + 1 == st.dims.layers => vec![],
            _ => vec![data.r2.len() - 1],
        };
        for t in 0..data.r2.len() {
            // a value the statement reads or writes in tensor t: the first it opens there
            let tensor = st.tensors()[t];
            let j = first_value(&st, tensor);
            let mut bad = data.clone();
            bad.r2[t][j] ^= 1;
            let (own, o_bad) = open(&st, &bad);
            assert!(poc::witness(&st, &o_bad).is_err() && rejected(&st, &o_bad), "{op:?}: tensor {t}");
            if outputs.contains(&t) {
                assert!(matches!(poc::witness(&own, &o_bad), Err(Error::Relation(_))), "{op:?}: tensor {t} committed as such");
                assert!(rejected(&own, &o_bad), "{op:?}: tensor {t} committed as such");
            }
        }
        let mut bad = o.clone();
        bad.r2_key[0] ^= 1;
        assert!(matches!(poc::witness(&st, &bad), Err(Error::Opening(_))) && rejected(&st, &bad), "{op:?}: key");
        if let Some((cached, at)) = flat_spot(&st) {
            assert!(!cached);
            let mut bad = data.clone();
            bad.r1[at] ^= 1;
            let (own, o_bad) = open(&st, &bad);
            assert!(poc::witness(&st, &o_bad).is_err() && rejected(&st, &o_bad), "{op:?}: R1 value");
            assert!(matches!(poc::witness(&own, &o_bad), Err(Error::Relation(_))) && rejected(&own, &o_bad), "{op:?}: R1 value committed as such");
        }
        println!("{op:?}: holds; tampered tensors, key and R1 rejected");
    }
}

/// The index of a BF16 value of `tensor` that the statement opens: its first.
fn first_value(st: &Statement, tensor: R2) -> usize {
    let d = st.dims;
    let n = d.head_dim;
    match (&st.op, tensor) {
        (Op::End(_, e), R2::Acc(_)) => 2 * n * st.schedule().unwrap()[e[0]].split_end().block,
        (Op::End(_, e), R2::Soft(_)) => 3 * st.schedule().unwrap()[e[0]].split_end().lanes[0].unwrap() + 2,
        (Op::End(_, e), R2::State(_)) => 4 * st.schedule().unwrap()[e[0]].split_end().tile,
        (Op::End(_, e), R2::SplitO(_)) => 2 * n * e[0] + 1,
        (Op::End(_, e), R2::Lse(_)) => 2 * e[0] + 1,
        (Op::Weights(_) | Op::Combine(_), R2::Lse(_) | R2::Weight(_) | R2::SplitO(_)) => 1,
        (Op::Combine(e), R2::Fa2Out) => n * e[0],
        (Op::State(_, e), R2::Score(_)) => 2 * st.tile() * e[0],
        (Op::State(_, e), R2::State(_)) => 4 * e[0],
        (Op::Soft(_, e), R2::Score(_)) => 2 * e[0],
        (Op::Soft(_, e), R2::State(_)) => 4 * (e[0] / st.tile()),
        (Op::Soft(_, e), R2::Soft(_)) => 3 * e[0],
        (Op::Value(_, e), R2::Soft(_)) => 3 * 16 * e[0],
        (Op::Value(_, e), R2::Acc(_)) => 2 * n * e[0] + 34,
        (Op::Value(_, e), R2::State(_)) => 4 * (e.iter().find(|&&b| block_of(st, b).rescale).unwrap() / (st.tile() / 16)) + 2,
        (Op::Score(_, e), R2::Score(_)) => 2 * e[0],
        (Op::Score(h, _), R2::QRope) => n * h + 5,
        (Op::QkNorm(_, e), _) => n * e[0] + 17,
        (Op::Gemm(..) | Op::GemmV(_) | Op::LmHead(_), R2::Rms1 | R2::Fa2Out | R2::Mul | R2::FinalNorm) => 17,
        (Op::Rope(_, e), _) => e[0] - e[0] % n + 5,
        _ => st.op.elements().first().copied().unwrap_or(17),
    }
}

/// The statements bind the column: another split schedule, tile width, token ids, split-K,
/// split, head or column is rejected on the same openings, wherever it changes the AIRs (else
/// it is the same statement) and the committed values are not what it computes too (another
/// split-K may round to the same BF16 outputs: then it is a true statement on them); every kind
/// of change is rejected somewhere. So is another row count of RMSNorm's tree, where the
/// outputs differ.
#[test]
fn statements_bind_the_column() {
    use std::collections::BTreeMap;
    let mut kinds: BTreeMap<&str, (usize, usize, usize)> = BTreeMap::new();
    for blank in cases() {
        let op = blank.op.clone();
        let (st, _, o) = setup_st(&blank);
        let c = st.column.unwrap();
        let with = |c: Column| Statement { column: Some(c), ..st.clone() };
        let mut other = vec![("no column", Statement { column: None, ..st.clone() }), ("token ids", with(Column { ids: c.ids + 256, ..c }))];
        if let Some(s) = c.kv_split {
            other.extend([
                ("NS", with(Column { kv_split: Some(KvSplit { ns: 4, ..s }), ..c })),
                ("NS", with(Column { kv_split: Some(KvSplit { ns: 16, ..s }), ..c })),
                ("T_max", with(Column { kv_split: Some(KvSplit { max_keys: 2600, ..s }), ..c })),
                ("tile", with(Column { kv_split: Some(KvSplit { tile: 64, ..s }), ..c })),
                ("no split-KV", with(Column { kv_split: None, ..c })),
            ]);
        }
        other.push(("LM head", with(Column { head: !c.head, ..c })));
        if !st.op.whole() {
            let flip: Vec<usize> = st.op.elements().iter().map(|n| n ^ 1).collect();
            other.push(("elements", Statement { op: st.op.with_elements(flip), ..st.clone() }));
        }
        let head = match &op {
            Op::End(h, e) => Some(Op::End(h ^ 1, e.clone())),
            Op::State(h, e) => Some(Op::State(h ^ 1, e.clone())),
            Op::Soft(h, e) => Some(Op::Soft(h ^ 1, e.clone())),
            Op::Value(h, e) => Some(Op::Value(h ^ 1, e.clone())),
            _ => None,
        };
        other.extend(head.map(|op| ("head", Statement { op, ..st.clone() })));
        for (what, other) in &other {
            let same = same_airs(other, &st);
            let no = rejected(other, &o);
            assert!(same || no || poc::witness(other, &o).is_ok(), "{op:?}: another {what}: {:?}", other.column);
            let k = kinds.entry(what).or_default();
            (k.0, k.1, k.2) = (k.0 + 1, k.1 + usize::from(!same), k.2 + usize::from(!same && no));
        }
        // RMSNorm's tree follows the rows: another count of them, a 16-row tree for fewer and a
        // small one for more (random rows mostly round to the same outputs on every tree:
        // `small_trees_bind_the_rows` has rows that tell them apart)
        if st.small_tree().is_some() || matches!(op, Op::Rms | Op::Rms1 | Op::FinalNorm) {
            for rows in [1, 2, 4, 8, 16, 7404].into_iter().filter(|&r| r != c.rows) {
                let other = with(Column { rows, ..c });
                let (same, no) = (same_airs(&other, &st), rejected(&other, &o));
                assert!(same || no || poc::witness(&other, &o).is_ok(), "{op:?}: {rows} rows");
                let k = kinds.entry("rows").or_default();
                (k.0, k.1, k.2) = (k.0 + 1, k.1 + usize::from(!same), k.2 + usize::from(!same && no));
            }
        }
    }
    for (what, (tried, changed, no)) in &kinds {
        println!("another {what}: {changed} of {tried} statements change, {no} rejected, the others true on the data");
        assert!(*no > 0 || *what == "rows", "{what}");
    }
}

/// cuBLAS's split-K binds the outputs: on rows where the chunks' FP32 partials round otherwise
/// than one chain does, a statement of another s is rejected, its proof too. Row 3 has the
/// product 1 at k = 0 and 2^-8, 1.5 · 2^-24 at k = 2048, 2049, row 5 the latter two at k = 1500,
/// 1501: one chain truncates the last to 1 + 2^-8 (a BF16 tie, to 1), the partial after k = 2048
/// (s = 2, 3) or after k = 1408 (s = 3) holds it, and the FP32 add rounds up to 1 + 2^-7.
#[test]
fn split_k_binds() {
    let config = stark::hiding_config(HIDDEN_FRI);
    let k = QWEN3_4B.q_dim();
    let (one, b4, b12, b12h) = (0x3F80u16, 0x3D80u16, 0x3980u16, 0x39C0u16); // 1, 2^-4, 2^-12, 1.5 · 2^-12
    let mut x = vec![0u16; k];
    (x[0], x[2048], x[2049], x[1500], x[1501]) = (one, b4, b12h, b4, b12h);
    let row = |at: usize| {
        let mut w = vec![0u16; k];
        (w[0], w[at], w[at + 1]) = (one, b4, b12);
        w
    };
    let outputs = |s: usize| -> Vec<u16> {
        let rows = [row(2048), row(1500)];
        let air = poc_zk::splitk::SplitKAir::new(k, 2, s).unwrap();
        air.trace::<Val>(&x, &[&rows[0], &rows[1]]).unwrap().1.iter().map(|o| o.bf16).collect()
    };
    let single: Vec<u16> = {
        let rows = [row(2048), row(1500)];
        let (_, r): (_, Vec<u32>) = poc_zk::hidden::kwalk_trace::<Val>(&[&x, &x], &[&rows[0], &rows[1]], 1).unwrap();
        r.into_iter().map(poc_zk::epilogue::fp32_to_bf16_rne).collect()
    };
    let (s2, s3) = (outputs(2), outputs(3));
    println!("one chain {single:04x?}, s = 2 {s2:04x?}, s = 3 {s3:04x?}");
    assert!(single != s2 && s2 != s3);
    let st = Statement { splits: 2, ..decode(Op::Gemm(Proj::O, vec![3, 5])) };
    let mut data = data(&st);
    data.r2[0] = x.clone();
    data.rows = [(3, row(2048)), (5, row(1500))].into_iter().collect();
    (data.r2[1][3], data.r2[1][5]) = (s2[0], s2[1]);
    let (st, o) = open(&st, &data);
    assert_eq!(check(&st, &o), (vec![vec![], vec![]], true));
    let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
    poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
    for s in [1, 3] {
        let other = Statement { splits: s, ..st.clone() };
        assert!(rejected(&other, &o) && matches!(poc::witness(&other, &o), Err(Error::Relation(_))), "s = {s}");
        assert!(poc::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "s = {s}: the proof");
    }
}

/// Statements a column does not have.
#[test]
fn malformed_columns() {
    let d = QWEN3_4B;
    let cases = [
        ("fa2_norm in a split-KV column", decode(Op::Norm(vec![HEAD]))),
        ("a split end without split-KV", Statement { column: Some(column(None)), ..decode(Op::End(HEAD, vec![0])) }),
        ("combine weights in a prefill token", Statement { column: None, ..decode(Op::Weights(vec![HEAD])) }),
        ("an empty split's end", short(Op::End(HEAD, vec![4]))),
        ("a split past NS", decode(Op::End(HEAD, vec![8]))),
        ("head 32", decode(Op::End(32, vec![0]))),
        ("a head past the heads", decode(Op::Combine(vec![32]))),
        ("one split", at(LAYER, Op::State(HEAD, vec![0]), POS, KvSplit { ns: 1, ..SPLIT })),
        ("129 splits", at(LAYER, Op::State(HEAD, vec![0]), POS, KvSplit { ns: 129, ..SPLIT })),
        ("a longest row shorter than the column's", at(LAYER, Op::State(HEAD, vec![0]), POS, KvSplit { max_keys: POS, ..SPLIT })),
        ("tiles of 64 keys", at(LAYER, Op::State(HEAD, vec![0]), POS, KvSplit { tile: 64, ..SPLIT })),
        ("a tile past the row", decode(Op::State(HEAD, vec![15]))),
        ("the LM head where it does not run", Statement { column: Some(Column { head: false, ..column(Some(SPLIT)) }), ..at(d.layers - 1, Op::LmHead(vec![3]), POS, SPLIT) }),
        ("fewer token ids than positions", Statement { column: Some(Column { ids: TOKENS - 1, ..column(Some(SPLIT)) }), ..decode(Op::Rms) }),
        ("a cached context", Statement { ctx: 16, ..decode(Op::Soft(HEAD, vec![17])) }),
        ("the key and value rows in R2", Statement { dims: Dims { kv_rows: true, ..d }, ..decode(Op::Soft(HEAD, vec![17])) }),
    ];
    for (what, st) in cases {
        let r = st.check();
        println!("{what}: {r:?}");
        assert!(matches!(r, Err(Error::Statement(_))), "{what}: {r:?}");
    }
}

/// Real proofs: the column's statements in bundles, verified, and rejected under another
/// schedule, rows, token ids or split-K.
#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    let groups: Vec<Vec<Statement>> = vec![split_cases()[..7].to_vec(), split_cases()[7..].to_vec(), other_cases(), small_cases()];
    for parts in groups {
        let (parts, opened): (Vec<Statement>, Vec<Opened>) = parts
            .iter()
            .enumerate()
            .map(|(k, st)| {
                let c = commit(st, &data_with(st, k as u64));
                let st = with_roots(st, &c);
                let o = poc_zk::job::opened(&st, &parse(&openings(&st, &c))).unwrap();
                (st, o)
            })
            .unzip();
        let b = Bundle { parts };
        let t = std::time::Instant::now();
        let proof = bundle::prove(HIDDEN_FRI, &config, &b, &opened).unwrap();
        let proving = t.elapsed();
        bundle::verify(HIDDEN_FRI, &config, &b, &proof).unwrap();
        println!("{} parts: proven in {proving:.2?}, {:.1} MB", b.parts.len(), postcard::to_allocvec(&proof).unwrap().len() as f64 / 1e6);
        let change = |k: usize, f: &dyn Fn(&mut Statement)| {
            let mut other = b.clone();
            f(&mut other.parts[k]);
            other
        };
        for (k, st) in b.parts.iter().enumerate() {
            let c = st.column.unwrap();
            let mut wrong = vec![("token ids", change(k, &|s| s.column = Some(Column { ids: c.ids + 256, ..c })))];
            if let Some(s) = c.kv_split {
                wrong.push(("NS", change(k, &|x| x.column = Some(Column { kv_split: Some(KvSplit { ns: s.ns / 2, ..s }), ..c }))));
                wrong.push(("T_max", change(k, &|x| x.column = Some(Column { kv_split: Some(KvSplit { max_keys: 2600, ..s }), ..c }))));
            }
            // another tree: a small one for 16 rows or more, another small one, the 16 rows'
            if matches!(st.op, Op::Rms | Op::Rms1 | Op::FinalNorm) {
                for rows in [4, 8, 16].into_iter().filter(|&r| r != c.rows) {
                    wrong.push(("rows", change(k, &|x| x.column = Some(Column { rows, ..c }))));
                }
            }
            // the next token: another position's
            if st.op == Op::Argmax {
                wrong.push(("position", change(k, &|x| x.token += 1)));
            }
            if st.splits > 1 {
                wrong.push(("split-K", change(k, &|x| x.splits = 1)));
            }
            for (what, other) in wrong {
                if !same_airs(&other.parts[k], st) {
                    assert!(bundle::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "part {k} ({:?}): another {what}", st.op);
                }
            }
        }
    }
}

/// The caps of `poc/zk.py` for a split-KV column's operations (`CAPS`): "end" 8, "weights" 32,
/// "combine" 4, and "state" 32, "soft" 48, "value" 8 as in prefill.
pub const CAPS: [(&str, usize); 6] = [("state", 32), ("soft", 48), ("value", 8), ("end", 8), ("weights", 32), ("combine", 4)];

fn cap(name: &str) -> usize {
    CAPS.iter().find(|c| c.0 == name).unwrap().1
}

/// The split-KV statements at their caps, on the schedules of the largest NS FlashAttention
/// takes (128 splits of one tile, every one with keys) and of the decode run (8).
fn at_caps(split: KvSplit, pos: usize, layer: usize) -> Vec<Statement> {
    let st = at(layer, Op::Rms, pos, split);
    let (keys, filled) = (pos + 1, splitkv::filled(&st.schedule().unwrap()));
    let tiles = keys.div_ceil(SPLIT_TILE);
    let spread = |n: usize, len: usize| (0..n.min(len)).map(|i| i * (len / n.min(len))).collect::<Vec<usize>>();
    [
        Op::State(HEAD, spread(cap("state"), tiles)),
        Op::Soft(HEAD, spread(cap("soft"), keys)),
        Op::Value(HEAD, spread(cap("value"), keys.div_ceil(16))),
        Op::End(HEAD, spread(cap("end"), filled)),
        Op::Weights(spread(cap("weights"), QWEN3_4B.heads)),
        Op::Combine(spread(cap("combine"), QWEN3_4B.heads)),
    ]
    .into_iter()
    .map(|op| at(layer, op, pos, split))
    .collect()
}

/// 128 bits proven security for every split-KV operation at its cap, alone, and in bundles of
/// many parts.
#[test]
fn security() {
    let widest = KvSplit { ns: 128, max_keys: 128 * 128, tile: SPLIT_TILE };
    let mut alone = at_caps(SPLIT, POS, LAYER);
    alone.extend(at_caps(widest, 128 * 128 - 1, LAYER));
    for st in &alone {
        let (airs, heights) = st.airs().unwrap();
        let (proven, conjectured) = stark::security_hidden_batch(HIDDEN_FRI, &airs, &heights).unwrap();
        println!("{} ({} elements, NS {}), heights {heights:?}: proven {} bits, conjectured {}", st.op.name(), st.op.elements().len(), st.kv_split().unwrap().ns, proven.security_bits(), conjectured.security_bits);
        assert!(proven.security_bits() >= 128, "{:?}", st.op);
    }
    let bundles = [
        ("the split-KV operations of 8 splits at their caps, in 6 layers", (0..6).flat_map(|l| at_caps(SPLIT, POS, l)).collect::<Vec<_>>()),
        ("those of 128 splits, in 6 layers", (0..6).flat_map(|l| at_caps(widest, 128 * 128 - 1, l)).collect()),
        ("64 combine parts of 128 splits", (0..64).map(|k| at(k % 36, Op::Combine(vec![k % 32]), 128 * 128 - 1, widest)).collect()),
        ("128 split ends", (0..128).map(|k| at(k % 36, Op::End(k % 32, vec![k % 8]), POS, SPLIT)).collect()),
    ];
    for (what, parts) in bundles {
        let b = Bundle { parts };
        let (airs, heights) = b.airs().unwrap();
        let (proven, conjectured) = stark::security_hidden_batch(HIDDEN_FRI, &airs, &heights).unwrap();
        println!("{what}: {} parts, openings of {} rows, highest AIR {}: proven {} bits, conjectured {}", b.parts.len(), heights.last().unwrap(), heights.iter().max().unwrap(), proven.security_bits(), conjectured.security_bits);
        assert!(proven.security_bits() >= 128, "{what}");
    }
}

/// 128 bits proven security for the next token and RMSNorm on every small tree, each at its cap
/// (one statement: a row, the next token), alone and in bundles (`small_bundles`).
#[test]
fn security_small_rows_and_argmax() {
    for st in small_cases() {
        let (airs, heights) = st.airs().unwrap();
        let (proven, conjectured) = stark::security_hidden_batch(HIDDEN_FRI, &airs, &heights).unwrap();
        println!("{} on {} rows ({:?} tensor rows), heights {heights:?}: proven {} bits, conjectured {}", st.op.name(), st.rows(), st.small_tree(), proven.security_bits(), conjectured.security_bits);
        assert!(proven.security_bits() >= 128, "{:?}", st.op);
    }
    for (what, parts) in small_bundles() {
        let b = Bundle { parts };
        let (airs, heights) = b.airs().unwrap();
        let (proven, conjectured) = stark::security_hidden_batch(HIDDEN_FRI, &airs, &heights).unwrap();
        println!("{what}: {} parts, openings of {} rows, highest AIR {}: proven {} bits, conjectured {}", b.parts.len(), heights.last().unwrap(), heights.iter().max().unwrap(), proven.security_bits(), conjectured.security_bits);
        assert!(proven.security_bits() >= 128, "{what}");
    }
}

/// Bundles of the next token and of RMSNorm on the small trees, with many parts, tall AIRs
/// (the next token's 2^18 rows, one row's tree of 8,192) and tall openings.
fn small_bundles() -> Vec<(&'static str, Vec<Statement>)> {
    let (d, last) = (QWEN3_4B, QWEN3_4B.layers - 1);
    let spread = |n: usize, len: usize| (0..n).map(|i| i * (len / n)).collect::<Vec<usize>>();
    let argmax = || at(last, Op::Argmax, POS, SPLIT);
    vec![
        ("the next token and 31 LM heads at their cap", [argmax()].into_iter().chain((0..31).map(|_| at(last, Op::LmHead(spread(28, d.vocab)), POS, SPLIT))).collect()),
        ("the next token, the final norm and 30 RMSNorm rows of a batch of 1", [argmax(), with_rows(at(last, Op::FinalNorm, POS, SPLIT), 1)].into_iter().chain((0..30).map(|k| with_rows(at(k % 36, if k % 2 == 0 { Op::Rms } else { Op::Rms1 }, POS, SPLIT), 1))).collect()),
        ("128 RMSNorm and QK-norm rows on every small tree", (0..128).map(|k| with_rows(at(k % 36, [Op::Rms, Op::Rms1, Op::QkNorm(Qk::K, vec![k % 8])][k % 3].clone(), POS, SPLIT), [1, 2, 4, 8][k % 4])).collect()),
        ("8 next tokens", (0..8).map(|_| argmax()).collect()),
    ]
}

/// The operations' honest traces for the uniqueness check (`export.rs`), with the schedules
/// `poc.rs` builds for a split-KV column: on the bus of committed values, the streams (and their
/// values) each operation writes.
#[test]
fn export() {
    if std::env::var("POC_ZK_EXPORT").is_err() {
        return;
    }
    let n = QWEN3_4B.head_dim;
    for (i, st) in split_cases().into_iter().enumerate() {
        let (st, _, o) = setup_st(&st);
        let ([air, _], _) = st.airs().unwrap();
        let [trace, _] = poc::traces(&st, &o).unwrap();
        let all = |streams: Vec<usize>| (streams, None);
        let (streams, ranges): (Vec<usize>, Option<Vec<(usize, usize)>>) = match &st.op {
            Op::State(_, e) => (vec![1], Some(e.iter().map(|&t| (4 * t, 4 * t + 4)).collect())),
            Op::Soft(_, e) => (vec![2], Some(e.iter().map(|&k| (3 * k, 3 * k + 3)).collect())),
            Op::Value(_, e) => (vec![0], Some(e.iter().map(|&b| (2 * n * b, 2 * n * (b + 1))).collect())),
            Op::End(..) => all(vec![splitkv::STREAM_O, splitkv::STREAM_LSE]),
            Op::Weights(e) => all((0..e.len()).map(|k| 2 * k + 1).collect()),
            Op::Combine(_) => all(vec![0]),
            Op::Score(_, e) => all(vec![1 + e.len()]),
            _ => unreachable!(),
        };
        poc_zk::export::export_trace(&format!("decode_{i:02}_{}", st.op.name()), &air, &trace, "commitment data words", &streams, ranges.as_deref());
    }
    // a column's RMSNorm on the small trees (each statement's tree from its rows) and the next
    // token: they write y, and the next position's token id
    for (i, st) in small_cases().into_iter().enumerate() {
        let (st, _, o) = setup_st(&st);
        let ([air, _], _) = st.airs().unwrap();
        let [trace, _] = poc::traces(&st, &o).unwrap();
        let (stream, name) = match (&st.op, &air) {
            (Op::Argmax, _) => (argmax::ID_STREAM, format!("decode_small_{i}_argmax_{}_rows", st.rows())),
            (_, PocAir::RmsTree(tree)) => (rmsnorm::STREAM_Y, format!("decode_small_{i}_{}_{}_threads", st.op.name(), tree.threads)),
            _ => unreachable!(),
        };
        poc_zk::export::export_trace(&name, &air, &trace, "commitment data words", &[stream], None);
    }
}

// ---------------------------------------------------------------- the next token

/// R1's token id at byte `at` (a uint32 of the token ids) set to `id`.
fn set_id(data: &mut Data, at: usize, id: usize) {
    data.r1[at..at + 4].copy_from_slice(&(id as u32).to_le_bytes());
}

/// The checks of the statement's AIRs with the operation's trace `op` in place of the honest
/// one, and the openings' trace of `o`: whether every constraint holds, and the first bus that
/// does not balance.
fn with_trace(st: &Statement, o: &Opened, op: p3_matrix::dense::RowMajorMatrix<Val>) -> (bool, Result<(), String>) {
    let [_, open] = poc::traces(st, o).unwrap();
    let (failures, bus) = stark::check_batch_failures(&st.airs().unwrap().0, vec![op, open], &[vec![], vec![]]);
    (failures.iter().all(Vec::is_empty), bus)
}

/// The next token of a smaller vocabulary (3,000 logits: 6 chunks of R2's logits, an AIR of
/// 4,096 rows) at position 590 of 600: its openings and AIR are those of Qwen3-4B's (151,936
/// logits, 297 chunks, 2^18 rows; `statements_hold_and_tampering`) at another size, and fast to
/// check. Its data with a tie at the maximum, later.
fn small_vocab() -> (Statement, Data) {
    let d = Dims { vocab: 3000, ..QWEN3_4B };
    let st = Statement { dims: d, column: Some(Column { rows: 4, ids: 601, head: true, kv_split: None }), ..blank(d.layers - 1, Op::Argmax, 600, 590, 0) };
    let mut data = data(&st);
    let t = argmax::argmax(&data.r2[0]).unwrap();
    let tied = t + (d.vocab - t) / 2;
    data.r2[0][tied] = data.r2[0][t];
    assert_eq!(argmax::argmax(&data.r2[0]), Some(t));
    (st, data)
}

/// The next token binds R1's token id at the next position to the first index of the maximum
/// of the column's logits. Rejected, each committed under its own roots:
///   * another id at the next position: the runner-up (the first index of the largest value
///     below the maximum), a tied later index, the first index, the last; by the openings (the
///     honest trace sends the argmax), and by the AIR (a trace that claims the committed id,
///     which the openings then receive, breaks a range check and nothing else);
///   * the right id in a wrong place: at the column's own position, or two positions on, with
///     the runner-up at the next; and a statement of the position before or after on the
///     honest openings, which reads another position's id;
///   * logits changed so that the first index of the maximum moves (the maximum lowered, +inf
///     or a NaN elsewhere, the maximum's value at an earlier index), the id left; and against
///     the honest roots.
#[test]
fn argmax_binds_the_token() {
    let (st, data) = small_vocab();
    let (st, o) = open(&st, &data);
    assert_eq!(check(&st, &o), (vec![vec![], vec![]], true));
    let pos = st.token;
    let logits = data.r2[0].clone();
    let key = |i: usize| argmax::order_key(logits[i]);
    let t = argmax::argmax(&logits).unwrap();
    let tied = (t + 1..logits.len()).find(|&i| key(i) == key(t)).unwrap();
    let runner = (0..logits.len()).filter(|&i| key(i) < key(t)).max_by_key(|&i| (key(i), std::cmp::Reverse(i))).unwrap();
    println!("token {t} ({:#06x}), tied at {tied}, runner-up {runner} ({:#06x})", logits[t], logits[runner]);
    let next = 2 * st.next_id_value();
    let wrong = |what: &str, bad: &Data, forged: Option<usize>| {
        let (own, o_bad) = open(&st, bad);
        assert!(matches!(poc::witness(&own, &o_bad), Err(Error::Relation(_))), "{what}");
        assert!(rejected(&own, &o_bad), "{what}");
        if let Some(id) = forged {
            let (holds, bus) = with_trace(&own, &o_bad, argmax::trace_claiming(&logits, id));
            println!("{what}: a trace claiming {id}: constraints hold {holds}, {bus:?}");
            assert!(holds && bus == Err(poc_zk::table::RANGE.name().into()), "{what}: {bus:?}");
        }
        o_bad
    };
    for (what, id) in [("the runner-up", runner), ("a tied later index", tied), ("the first index", 0), ("the last index", logits.len() - 1)] {
        if id != t {
            let mut bad = data.clone();
            set_id(&mut bad, next, id);
            wrong(what, &bad, Some(id));
        }
    }
    for (what, at) in [("the id at the column's own position", pos), ("the id two positions on", pos + 2)] {
        let mut bad = data.clone();
        (set_id(&mut bad, 4 * at, t), set_id(&mut bad, next, runner));
        wrong(what, &bad, None);
    }
    for token in [pos - 1, pos + 1] {
        let other = Statement { token, ..st.clone() };
        assert!(poc::witness(&other, &o).is_err() && rejected(&other, &o), "position {token}");
    }
    let mut changes = vec![("the maximum lowered", t, 0xFF80u16), ("+inf elsewhere", runner, 0x7F80), ("a NaN elsewhere", (t + 5) % logits.len(), 0xFFC1)];
    if t > 0 {
        changes.push(("the maximum at an earlier index", t - 1, logits[t]));
    }
    for (what, i, v) in changes {
        let mut bad = data.clone();
        bad.r2[0][i] = v;
        assert_ne!(argmax::argmax(&bad.r2[0]), Some(t), "{what}");
        let o_bad = wrong(what, &bad, None);
        assert!(poc::witness(&st, &o_bad).is_err() && rejected(&st, &o_bad), "{what}: the honest roots");
    }
}

/// The next token's statements a column does not have: of a prefill token (its next token is
/// the request's), of a column the LM head does not run on, past R1's token ids, of another
/// layer than the last, with elements.
#[test]
fn malformed_argmax() {
    let last = QWEN3_4B.layers - 1;
    let st = at(last, Op::Argmax, POS, SPLIT);
    let c = st.column.unwrap();
    assert!(st.check().is_ok());
    let cases = [
        ("a prefill token", Statement { column: None, ..st.clone() }),
        ("the LM head does not run", Statement { column: Some(Column { head: false, ..c }), ..st.clone() }),
        ("no next token id in R1", Statement { column: Some(Column { ids: TOKENS, kv_split: None, ..c }), token: TOKENS - 1, ..st.clone() }),
        ("layer 0", Statement { layer: 0, ..st.clone() }),
    ];
    for (what, st) in cases {
        let r = st.check();
        println!("{what}: {r:?}");
        assert!(matches!(r, Err(Error::Statement(_))), "{what}: {r:?}");
    }
    assert!(Op::parse("argmax", None, vec![3]).is_err() && Op::parse("argmax", Some(0), vec![]).is_err());
    assert_eq!(Op::parse("argmax", None, vec![]), Ok(Op::Argmax));
}

// ---------------------------------------------------------------- RMSNorm under 16 rows

#[derive(Deserialize)]
struct TreeVectors {
    weights: Vec<String>,
    rows: Vec<TreeRow>,
}

#[derive(Deserialize)]
struct TreeRow {
    name: String,
    x: String,
    w: usize,
    trees: Vec<TreeOf>,
}

#[derive(Deserialize)]
struct TreeOf {
    rows: usize,
    differs_from_32: bool,
}

fn hex16(s: &str) -> Vec<u16> {
    (0..s.len()).step_by(4).map(|i| u16::from_str_radix(&s[i..i + 4], 16).unwrap()).collect()
}

/// RMSNorm of x and w on the tree of a tensor of `rows` rows: the output and the sum of squares.
fn tree_of(x: &[u16], w: &[u16], rows: usize) -> (Vec<u16>, u32) {
    let wit = if rows < 16 { rmsnorm_tree::trace::<Val>(x, w, rows).unwrap() } else { rmsnorm::trace::<Val>(x, w).unwrap() };
    (wit.y, wit.sumsq)
}

/// The tree is the column's rows': on the rows of `rmsnorm_tree_vectors.json` whose output on
/// their tree (512, 256, 128 or 64 threads) differs from the 16 rows' (32 threads), committed as
/// the decode step's RMSNorm of a column of that many rows, every other row count whose tree
/// gives another output is rejected: its statement on the same openings (the honest trace's
/// outputs are not the committed ones), and with a trace whose tail takes the committed tree's
/// sum, so that its outputs are (the wires of its own tree do not balance). That includes the
/// statements of 16 rows and of the batch's prefill forward (7,404): a small tree's output is
/// not theirs, and their AIR is `rmsnorm.rs`'s, which the small tree's trace does not satisfy. A
/// proof of each row verifies for its row count and for no other whose tree differs.
#[test]
fn small_trees_bind_the_rows() {
    let config = stark::hiding_config(HIDDEN_FRI);
    let v: TreeVectors = serde_json::from_str(include_str!("rmsnorm_tree_vectors.json")).unwrap();
    let counts = [1, 2, 4, 8, 16, 7404];
    let (mut rejected_rows, mut wide) = (0, 0);
    for r in v.rows.iter().filter(|r| r.trees.len() == 1 && r.trees[0].differs_from_32) {
        let (x, w, rows) = (hex16(&r.x), hex16(&v.weights[r.w]), r.trees[0].rows);
        let (y, sum) = tree_of(&x, &w, rows);
        let st = with_rows(decode(Op::Rms), rows);
        assert_eq!(st.small_tree(), Some(rows));
        let mut data = data(&st);
        (data.r2[0], data.r2[1]) = (x.clone(), y.clone());
        data.rows = [(0, w.clone())].into_iter().collect();
        let (st, o) = open(&st, &data);
        assert_eq!(check(&st, &o), (vec![vec![], vec![]], true), "{}", r.name);
        let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
        poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
        for other_rows in counts.into_iter().filter(|&n| n != rows) {
            let other = with_rows(st.clone(), other_rows);
            let (theirs, _) = tree_of(&x, &w, other_rows);
            let name = format!("{} on {rows} rows: {other_rows} rows", r.name);
            if theirs == y {
                assert!(poc::witness(&other, &o).is_ok(), "{name}");
                continue;
            }
            assert!(matches!(poc::witness(&other, &o), Err(Error::Relation(_))) && rejected(&other, &o), "{name}");
            // its own tree with the committed tree's sum at the tail
            let forged = match other.small_tree() {
                Some(n) => rmsnorm_tree::trace_with::<Val>(&x, &w, &rmsnorm_tree::roles(x.len(), block_width(x.len(), n)), Some(sum)).unwrap(),
                None => rmsnorm::trace_from::<Val>(&x, &w, Some(sum)).unwrap(),
            };
            assert!(forged.y == y, "{name}");
            let (holds, bus) = with_trace(&other, &o, forged.trace);
            assert!(holds && bus == Err("rmsnorm wires".into()), "{name}: {bus:?}");
            // 16 rows and more: rmsnorm.rs's AIR, which the small tree's trace does not satisfy
            if other_rows >= 16 {
                let (airs, heights) = other.airs().unwrap();
                assert!(matches!(airs[0], PocAir::Rms(_)) && other.small_tree().is_none(), "{name}");
                // (one row's tree has twice the rows: no trace of rmsnorm.rs's AIR)
                let tree = rmsnorm_tree::trace::<Val>(&x, &w, rows).unwrap().trace;
                if p3_matrix::Matrix::height(&tree) == heights[0] {
                    let (holds, bus) = with_trace(&other, &o, tree);
                    assert!(!holds || bus.is_err(), "{name}: the small tree's trace");
                }
                wide += 1;
            }
            assert!(poc::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "{name}: the proof");
            rejected_rows += 1;
            println!("{name}: rejected");
        }
    }
    println!("{rejected_rows} statements of another tree rejected, {wide} of 16 rows or more");
    assert!(rejected_rows >= 8 && wide == 8);
}


/// The masks of the lookup terminals (`mask.rs`; `tests/mask.rs` checks them on a SiLU) on the
/// statements only a decode column has: a split's end, the combine's weights and outputs (with
/// MUFU.LG2's table), a split's 128-key tile of probabilities, cuBLAS's split-K, the argmax and
/// RMSNorm under 16 rows; and on the binding of a sequence's token ids (`bind.rs`). For each, a proof without masks publishes every AIR's own terminal,
/// which anyone can recompute from a guess of its trace; the prover's proof and one with fresh
/// masks publish none of them, every AIR but the mask's table looking up the mask's keys out of
/// the height check, and the two publish other terminals.
#[test]
fn decode_terminals_are_masked() {
    let last = QWEN3_4B.layers - 1;
    let config = stark::hiding_config(HIDDEN_FRI);
    let published = |p: &HiddenProof| -> Vec<Challenge> { p.lookup_terminals.iter().map(|t| t.expect("every AIR has lookups").0).collect() };
    for blank in [
        decode(Op::End(HEAD, vec![7, 6, 0])),
        decode(Op::Weights(vec![HEAD, 0, 31])),
        decode(Op::Combine(vec![HEAD, 0, 31])),
        decode(Op::Soft(HEAD, vec![1860, 1792, 5])),
        Statement { splits: 3, ..decode(Op::Gemm(Proj::Down, vec![5, 6])) },
        at(last, Op::Argmax, POS, SPLIT),
        with_rows(decode(Op::Rms), 8),
        at(0, Op::Tokens, POS, SPLIT),
    ] {
        let op = blank.op.clone();
        let (st, _, o) = setup_st(&blank);
        let (airs, heights) = st.airs().unwrap();
        let (airs, heights) = (airs.to_vec(), heights.to_vec());
        let publics = vec![vec![]; airs.len()];
        let (traces, _) = poc::witness(&st, &o).unwrap();
        let bare = stark::batch_traces(&airs, traces.to_vec(), &publics, || mask::ZERO);
        let prove = |all: Vec<RowMajorMatrix<Val>>| stark::prove_batch_traces(HIDDEN_FRI, &config, &airs, all, publics.clone());
        let verify = |p: &HiddenProof| stark::verify_hidden_batch(HIDDEN_FRI, &config, &airs, &heights, publics.clone(), p);
        let terminals = |p: &HiddenProof| stark::terminals(HIDDEN_FRI, &config, &airs, &heights, publics.clone(), p).unwrap();

        let unmasked = prove(bare.clone());
        verify(&unmasked).unwrap();
        let t = terminals(&unmasked);
        for (i, (p, trace)) in published(&unmasked).into_iter().zip(&bare).enumerate() {
            assert_eq!(Some(p), t.of(i, trace), "{op:?}: AIR {i} without masks");
        }

        let mut seen = vec![];
        for proof in [poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap(), prove(stark::batch_traces(&airs, traces.to_vec(), &publics, mask::fresh))] {
            verify(&proof).unwrap();
            let t = terminals(&proof);
            let n = t.airs.len();
            assert!(matches!(t.airs[n - 1], WithTables::Mask(_)), "{op:?}");
            for (i, lookups) in t.lookups.iter().enumerate() {
                let on_mask: Vec<_> = lookups.iter().filter(|l| l.kind == Kind::Global(MASK.name().into())).collect();
                assert_eq!(on_mask.iter().map(|l| l.elements.len()).sum::<usize>(), if i + 1 < n { MASK_KEYS } else { 1 }, "{op:?}: AIR {i}");
                assert!(on_mask.iter().all(|l| l.count_weight == 0), "{op:?}: AIR {i}: the masks are out of the height check");
            }
            let ts = published(&proof);
            for (i, (p, trace)) in ts.iter().zip(&bare).enumerate().take(n - 1) {
                assert_ne!(Some(*p), t.of(i, trace), "{op:?}: AIR {i} with masks");
            }
            assert_eq!(ts.iter().copied().sum::<Challenge>(), Challenge::ZERO, "{op:?}");
            seen.push(ts);
        }
        for (i, (a, b)) in seen[0].iter().zip(&seen[1]).enumerate() {
            assert_ne!(a, b, "{op:?}: AIR {i}: the same terminal in two proofs");
        }
    }
}

/// A layer-0 spot check of a decode column (`poc/decode_protocol.py`, `layer0_checks`): the
/// check's elements with the kernels of the forward that computed the position (the step's 4
/// rows and a batch of 1, RMSNorm and QK-norm on PyTorch's tree for under 16 rows; the batch's
/// prefill of 7404 rows), R2 the check's commitment. Each holds and is proven; the column's own
/// statement (R2 of its tensors) takes neither the openings nor the proof; a key, value or
/// token id in R1 other than the one the check computes is rejected.
#[test]
fn layer0_check_of_a_column() {
    let config = stark::hiding_config(HIDDEN_FRI);
    let ops = [Op::Embed, Op::Rms1, Op::Gemm(Proj::K, vec![5, 1023]), Op::GemmV(vec![5, 1023]), Op::QkNorm(Qk::K, vec![7]), Op::Rope(Qk::K, vec![5, 1023])];
    for op in ops {
        for st in [
            at(0, op.clone(), POS, SPLIT),
            with_rows(at(0, op.clone(), POS, SPLIT), 1),
            Statement { column: Some(Column { rows: 7404, ..column(None) }), ..blank(0, op.clone(), TOKENS, 519, 0) },
        ] {
            let what = format!("{op:?} of {} rows", st.column.unwrap().rows);
            let (st, data, o) = setup_st(&Statement { layer0: true, ..st });
            assert_eq!(check(&st, &o), (vec![vec![], vec![]], true), "{what}");
            assert!(st.tensors().iter().all(|g| poc::L0_GROUPS.contains(g)), "{what}");
            let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
            poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
            let own = Statement { layer0: false, ..st.clone() };
            assert!(rejected(&own, &o) && poc::verify(HIDDEN_FRI, &config, &own, &proof).is_err(), "{what}: the column's R2");
            if let Some((cached, at)) = flat_spot(&st) {
                assert!(!cached);
                let mut bad = data.clone();
                bad.r1[at] ^= 1;
                let (committed, o_bad) = open(&st, &bad);
                assert!(rejected(&st, &o_bad) && rejected(&committed, &o_bad), "{what}: R1 value");
            }
        }
    }
}
