//! FlashAttention 2.8.3's split-KV decode path (`splitkv.rs`, `combine.rs`) against the decode
//! emulator (`poc/decode.py` of the decode branch, verified bit for bit on the H100), through
//! `splitkv_vectors.json` (`gen_splitkv_vectors.py`).
//!
//! * The functions: the main loop on 128-key tiles (the prefill gadgets' reference functions at
//!   W = 128), `split_end`, `combine_weights` and `combine_out` reproduce every split's (o, lse),
//!   the combine's max, sum, logsum and weights, and the BF16 outputs of 14 query rows and 9
//!   combines.
//! * The statements: each AIR's honest trace holds every constraint, and every value it reads
//!   or writes is the committed one under the position it names: a test AIR (`Tape`), the
//!   commitments' stand-in, receives the committed tensors' values at the positions the AIR
//!   sends, as the openings would.
//! * Edge cases, out of scope, and false statements: a wrong lse, a wrong rounding count, a
//!   wrong combine order, a wrong output are rejected.

use std::collections::{BTreeMap, HashMap};

use p3_air::{Air, AirLayout, BaseAir, DebugConstraintBuilder, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder, InteractionSymbolicBuilder};
use p3_matrix::Matrix;
use p3_matrix::dense::{RowMajorMatrix, RowMajorMatrixView};
use p3_matrix::stack::VerticalPair;
use poc_zk::combine::{self, CombineOutAir, CombineWeightsAir, HeadRow, OutRow, Weights};
use poc_zk::hidden::{BUS, MIN_HEIGHT};
use poc_zk::norm::{BLOCK, LANES};
use poc_zk::soft::Key;
use poc_zk::splitkv::{self, LN2, LOG2E, SPLIT_TILE, Split, SplitEnd, SplitEndAir, SplitSoftAir, SplitStateAir, SplitValueAir};
use poc_zk::stark::{self, Challenge, Failures, HIDDEN_FRI, Val};
use poc_zk::state::Tile;
use poc_zk::value::{self, Block, STREAM_R1};
use poc_zk::{ex2, fma, lg2, soft, state};
use serde::Deserialize;

// ---------------------------------------------------------------- the vectors

#[derive(Deserialize)]
struct Vectors {
    dim: usize,
    rows: Vec<RowCase>,
    combines: Vec<CombineCase>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct RowCase {
    name: String,
    batch: usize,
    keys: usize,
    max_keys: usize,
    splits: usize,
    wide: bool,
    seed: u64,
    scale: String,
    scale_log2: String,
    scores: String,
    split: Vec<SplitCase>,
    max: String,
    total: String,
    logsum: String,
    weights: String,
    out: String,
}

#[derive(Deserialize)]
struct SplitCase {
    tiles: [usize; 2],
    max: Option<String>,
    total: Option<String>,
    o: Option<String>,
    lse: Option<String>,
}

#[derive(Deserialize)]
struct CombineCase {
    name: String,
    splits: usize,
    seed: u64,
    lse: String,
    max: String,
    total: String,
    logsum: String,
    weights: String,
    out: String,
}

fn vectors() -> Vectors {
    serde_json::from_str(include_str!("splitkv_vectors.json")).unwrap()
}

fn word(s: &str) -> u32 {
    u32::from_str_radix(s, 16).unwrap()
}

fn words(s: &str) -> Vec<u32> {
    s.as_bytes().chunks(8).map(|c| word(std::str::from_utf8(c).unwrap())).collect()
}

fn halfwords(s: &str) -> Vec<u16> {
    s.as_bytes().chunks(4).map(|c| u16::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap()).collect()
}

/// SplitMix64's outputs 1..=n from `seed`, as `gen_splitkv_vectors.py` computes them.
fn splitmix(seed: u64, n: usize) -> Vec<u64> {
    (1..=n as u64)
        .map(|i| {
            let mut z = seed.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        })
        .collect()
}

/// The value rows of a query row (`values` of the generator).
fn value_rows(seed: u64, keys: usize, dim: usize, wide: bool) -> Vec<Vec<u16>> {
    let (span, low) = if wide { (22, 12) } else { (6, 4) };
    let r = splitmix(seed, keys * dim);
    r.chunks(dim).map(|c| c.iter().map(|&r| (((r & 1) << 15) | ((127 - low + (r >> 8) % span) << 7) | ((r >> 1) & 0x7F)) as u16).collect()).collect()
}

/// The split outputs of a combine (`outputs` of the generator).
fn split_outputs(seed: u64, splits: usize, dim: usize) -> Vec<Vec<u32>> {
    let r = splitmix(seed, splits * dim);
    r.chunks(dim).map(|c| c.iter().map(|&r| (((r & 1) << 31) | ((119 + (r >> 24) % 13) << 23) | ((r >> 1) & 0x7F_FFFF)) as u32).collect()).collect()
}

// ---------------------------------------------------------------- the reference

/// Every committed value of one query row, by the reference functions.
#[derive(Clone)]
struct Tensors {
    dim: usize,
    splits: Vec<Split>,
    filled: usize,
    /// The softmax scale and c = scale · log2 e.
    scale: u32,
    c: u32,
    score: Vec<u32>,
    state: Vec<(u32, u32)>,
    soft: Vec<(u16, u32)>,
    acc: Vec<Vec<u32>>,
    v: Vec<Vec<u16>>,
    o: Vec<Vec<u32>>,
    lse: Vec<u32>,
    w: Weights,
    out: Vec<u16>,
}

/// The keys of tile j of a split in the order its lanes add them (`split_tiles`).
fn lane_order(tile: &Tile) -> Vec<usize> {
    let mut keys = vec![];
    for t in 0..LANES {
        for i in 0..SPLIT_TILE / 4 {
            let col = 8 * (i / 2) + 2 * t + i % 2;
            if col < tile.keys {
                keys.push(SPLIT_TILE * tile.index + col);
            }
        }
    }
    keys
}

/// `split_row` of decode.py with the gadgets' reference functions.
fn reference(case: &RowCase, dim: usize) -> Tensors {
    let (keys, c, scale) = (case.keys, word(&case.scale_log2), word(&case.scale));
    let splits = splitkv::splits(keys, case.splits, case.max_keys);
    let filled = splitkv::filled(&splits);
    let score = words(&case.scores);
    let v = value_rows(case.seed, keys, dim, case.wide);
    let mut state = vec![(0, 0); keys.div_ceil(SPLIT_TILE)];
    let mut soft = vec![(0, 0); keys];
    let mut acc = vec![vec![]; keys.div_ceil(BLOCK)];
    let (mut o, mut lse) = (vec![], vec![]);
    for sp in &splits[..filled] {
        let mut prev = None;
        for j in sp.tiles.clone().rev() {
            let tile = sp.tile(j);
            assert_eq!(tile.prev, prev.is_some());
            let first = SPLIT_TILE * j;
            let (mx, r) = state::state(&score[first..first + tile.keys], prev, c).unwrap();
            state[j] = (mx, r);
            for n in lane_order(&tile) {
                let key = sp.key(n);
                assert!(!key.fused || (n % SPLIT_TILE < 8 && n % 2 == 0));
                soft[n] = soft::soft(score[n], mx, r, key.prev.map(|q| soft[q].1), key.fused, c).unwrap();
            }
            for b in first / BLOCK..(first + tile.keys).div_ceil(BLOCK) {
                let block = sp.block(b);
                assert_eq!(block.rescale, b == first / BLOCK && tile.prev);
                let x = value::Inputs {
                    acc: block.prev.map(|p| acc[p].clone()),
                    r: block.rescale.then_some(r),
                    p: (0..block.keys).map(|i| soft[BLOCK * b + i].0).collect(),
                    v: (0..block.keys).map(|i| v[BLOCK * b + i].clone()).collect(),
                };
                acc[b] = value::value(&x, dim).unwrap();
            }
            prev = Some(mx);
        }
        let end = sp.split_end();
        let (os, ls) = splitkv::split_end(&acc[end.block], end.lanes.map(|q| q.map(|q| soft[q].1)), state[end.tile].0, scale).unwrap();
        o.push(os);
        lse.push(ls);
    }
    let w = combine::combine_weights(&lse, case.splits).unwrap();
    let out = combine::combine_out(&w.w, &o).unwrap();
    Tensors { dim, splits, filled, scale, c, score, state, soft, acc, v, o, lse, w, out }
}

#[test]
fn rows_reproduced() {
    let vs = vectors();
    for case in &vs.rows {
        let t = reference(case, vs.dim);
        let name = &case.name;
        assert_eq!(t.splits.len(), case.split.len(), "{name}");
        for (s, (sp, want)) in t.splits.iter().zip(&case.split).enumerate() {
            assert_eq!([sp.tiles.start, sp.tiles.end], want.tiles, "{name}: split {s}'s tiles");
            let Some(o) = &want.o else {
                assert!(sp.is_empty(), "{name}: split {s}");
                continue;
            };
            let end = sp.split_end();
            assert_eq!(t.state[end.tile].0, word(want.max.as_ref().unwrap()), "{name}: split {s}'s max");
            let lanes = end.lanes.map(|q| q.map_or(0, |q| t.soft[q].1));
            let add = |a: u32, b: u32| (f32::from_bits(a) + f32::from_bits(b)).to_bits();
            assert_eq!(add(add(lanes[0], lanes[2]), add(lanes[1], lanes[3])), word(want.total.as_ref().unwrap()), "{name}: split {s}'s total");
            assert_eq!(t.o[s], words(o), "{name}: split {s}'s o");
            assert_eq!(t.lse[s], word(want.lse.as_ref().unwrap()), "{name}: split {s}'s lse");
        }
        assert_eq!((t.w.max, t.w.total, t.w.logsum), (word(&case.max), word(&case.total), word(&case.logsum)), "{name}");
        assert_eq!(t.w.w, words(&case.weights), "{name}: weights");
        assert_eq!(t.out, halfwords(&case.out), "{name}: output");
        println!("{name}: T = {}, NS = {}, {} splits with keys: every value reproduced", case.keys, case.splits, t.filled);
    }
}

#[test]
fn combines_reproduced() {
    let vs = vectors();
    for case in &vs.combines {
        let lse = words(&case.lse);
        let o = split_outputs(case.seed, lse.len(), vs.dim);
        let w = combine::combine_weights(&lse, case.splits).unwrap();
        assert_eq!((w.max, w.total, w.logsum), (word(&case.max), word(&case.total), word(&case.logsum)), "{}", case.name);
        assert_eq!(w.w, words(&case.weights), "{}: weights", case.name);
        assert_eq!(combine::combine_out(&w.w, &o).unwrap(), halfwords(&case.out), "{}: output", case.name);
    }
}

// ---------------------------------------------------------------- the statements

/// The commitments' stand-in: receives (stream, position, value) with a count, all fixed by
/// the verifier (preprocessed), as the openings receive what an operation sends.
#[derive(Clone, Debug)]
struct Tape {
    entries: Vec<[u64; 4]>,
    max: u64,
}

impl Tape {
    fn height(&self) -> usize {
        self.entries.len().max(MIN_HEIGHT).next_power_of_two()
    }

    fn trace(&self) -> RowMajorMatrix<Val> {
        RowMajorMatrix::new(Val::zero_vec(self.height()), 1)
    }
}

impl<F: Field> BaseAir<F> for Tape {
    fn width(&self) -> usize {
        1
    }

    fn preprocessed_width(&self) -> usize {
        4
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(4 * self.height());
        for (row, e) in values.chunks_mut(4).zip(&self.entries) {
            for (x, &v) in row.iter_mut().zip(e) {
                *x = F::from_u64(v);
            }
        }
        Some(RowMajorMatrix::new(values, 4))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

impl<AB: InteractionBuilder> Air<AB> for Tape
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let pre: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        BUS.receive(builder, [pre[0], pre[1], pre[2]], Count::bounded(pre[3].into(), self.max as u32));
    }
}

/// A statement's AIR, or the tape.
#[derive(Clone, Debug)]
enum Stmt {
    State(SplitStateAir),
    Soft(SplitSoftAir),
    Value(SplitValueAir),
    End(SplitEndAir),
    Weights(CombineWeightsAir),
    Out(CombineOutAir),
    Tape(Tape),
}

macro_rules! each {
    ($s:expr, $a:ident => $e:expr) => {
        match $s {
            Stmt::State($a) => $e,
            Stmt::Soft($a) => $e,
            Stmt::Value($a) => $e,
            Stmt::End($a) => $e,
            Stmt::Weights($a) => $e,
            Stmt::Out($a) => $e,
            Stmt::Tape($a) => $e,
        }
    };
}

impl<F: Field> BaseAir<F> for Stmt {
    fn width(&self) -> usize {
        each!(self, a => BaseAir::<F>::width(a))
    }

    fn preprocessed_width(&self) -> usize {
        each!(self, a => BaseAir::<F>::preprocessed_width(a))
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        each!(self, a => a.preprocessed_trace())
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        each!(self, a => BaseAir::<F>::main_next_row_columns(a))
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        each!(self, a => BaseAir::<F>::preprocessed_next_row_columns(a))
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        each!(self, a => BaseAir::<F>::max_constraint_degree(a))
    }
}

impl<AB: InteractionBuilder> Air<AB> for Stmt
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        each!(self, a => a.eval(builder))
    }
}

/// The messages a trace sends on `hidden::BUS`: (stream, position) -> (value, count). Two
/// values under one name are both kept (the value of the first, the name marked).
fn messages(air: &Stmt, trace: &RowMajorMatrix<Val>) -> BTreeMap<(u64, u64), Vec<(u64, u64)>> {
    let symbolic = InteractionSymbolicBuilder::<Val, Challenge>::from_air(air, AirLayout::from_air::<Val>(air));
    let sends: Vec<_> = symbolic.global_interactions().iter().filter(|m| m.bus_name == BUS.name()).collect();
    let pre = air.preprocessed_trace();
    let height = trace.height();
    let mut out: BTreeMap<(u64, u64), Vec<(u64, u64)>> = BTreeMap::new();
    for r in 0..height {
        let window = |m: &RowMajorMatrix<Val>| (m.row_slice(r).unwrap().to_vec(), m.row_slice((r + 1) % height).unwrap().to_vec());
        let (main_cur, main_next) = window(trace);
        let (pre_cur, pre_next) = pre.as_ref().map_or((vec![], vec![]), window);
        let main = VerticalPair::new(RowMajorMatrixView::new_row(&main_cur), RowMajorMatrixView::new_row(&main_next));
        let pre = VerticalPair::new(RowMajorMatrixView::new(&pre_cur, pre_cur.len()), RowMajorMatrixView::new(&pre_next, pre_next.len()));
        let builder = DebugConstraintBuilder::<Val>::new(r, main, pre, &[], Val::from_bool(r == 0), Val::from_bool(r + 1 == height), Val::from_bool(r + 1 < height), &[]);
        for m in &sends {
            let count = m.count.resolve(&builder).as_canonical_u64();
            if count == 0 {
                continue;
            }
            let f: Vec<u64> = m.fields.iter().map(|e| e.resolve(&builder).as_canonical_u64()).collect();
            let entry = out.entry((f[0], f[1])).or_default();
            match entry.iter_mut().find(|(v, _)| *v == f[2]) {
                Some(e) => e.1 += count,
                None => entry.push((f[2], count)),
            }
        }
    }
    out
}

/// The halves of an FP32 value: the low one at even positions.
fn half(x: u32, at: u64) -> u64 {
    u64::from(if at % 2 == 0 { x & 0xFFFF } else { x >> 16 })
}

/// The committed value at a position of one of the statement's streams.
fn committed(stmt: &Stmt, t: &Tensors, stream: u64, at: u64) -> u64 {
    let d = t.dim as u64;
    let score = |at: u64| half(t.score[(at / 2) as usize], at);
    let state = |at: u64| {
        let (mx, r) = t.state[(at / 4) as usize];
        half(if at % 4 < 2 { mx } else { r }, at)
    };
    let soft = |at: u64| {
        let (p16, l) = t.soft[(at / 3) as usize];
        if at % 3 == 0 { u64::from(p16) } else { half(l, at % 3 - 1) }
    };
    let acc = |at: u64| half(t.acc[(at / 2 / d) as usize][(at / 2 % d) as usize], at);
    let o = |at: u64| half(t.o[(at / 2 / d) as usize][(at / 2 % d) as usize], at);
    let lse = |at: u64| half(t.lse[(at / 2) as usize], at);
    let w = |at: u64| half(t.w.w[(at / 2) as usize], at);
    match (stmt, stream) {
        (Stmt::State(_) | Stmt::Soft(_), 0) => score(at),
        (Stmt::State(_) | Stmt::Soft(_), 1) => state(at),
        (Stmt::Soft(_), 2) => soft(at),
        (Stmt::Value(_), 0) | (Stmt::End(_), 0) => acc(at),
        (Stmt::Value(_), 1) | (Stmt::End(_), 1) => soft(at),
        (Stmt::Value(_) | Stmt::End(_), 2) => state(at),
        (Stmt::Value(_), s) if s == STREAM_R1 as u64 => u64::from(t.v[(at / d) as usize][(at % d) as usize]),
        (Stmt::End(_), 3) => o(at),
        (Stmt::End(_), 4) => lse(at),
        (Stmt::Weights(_), 0) => lse(at),
        (Stmt::Weights(_), 1) => w(at),
        (Stmt::Out(_), 0) => u64::from(t.out[(at % d) as usize]),
        (Stmt::Out(_), 1) => o(at),
        (Stmt::Out(_), 2) => w(at),
        _ => panic!("stream {stream} of {stmt:?}"),
    }
}

/// The tape of a statement: the committed value at every position its trace sends, as often
/// as it sends one there.
fn tape(stmt: &Stmt, trace: &RowMajorMatrix<Val>, t: &Tensors) -> Tape {
    let entries: Vec<[u64; 4]> = messages(stmt, trace)
        .into_iter()
        .map(|((stream, at), sent)| [stream, at, committed(stmt, t, stream, at), sent.iter().map(|x| x.1).sum()])
        .collect();
    let max = entries.iter().map(|e| e[3]).max().unwrap_or(1);
    Tape { entries, max }
}

/// Checks a statement on its trace against the committed values `t`: per AIR the failing
/// constraints, and the first bus that does not balance.
fn check(stmt: &Stmt, trace: RowMajorMatrix<Val>, t: &Tensors) -> (Failures, Result<(), String>) {
    let tape = tape(stmt, &trace, t);
    let tape_trace = tape.trace();
    stark::check_batch_failures(&[stmt.clone(), Stmt::Tape(tape)], vec![trace, tape_trace], &[vec![], vec![]])
}

fn holds(stmt: &Stmt, trace: RowMajorMatrix<Val>, t: &Tensors) -> bool {
    let (failures, buses) = check(stmt, trace, t);
    failures.iter().all(Vec::is_empty) && buses.is_ok()
}

/// What the statements of a query row cover: every split with keys, or (long rows) its first,
/// middle and last; of those, every tile, the keys of the first and last tile processed, and
/// their blocks.
fn chosen(t: &Tensors) -> Vec<&Split> {
    let all = t.score.len() <= 2000;
    let pick = [0, t.filled / 2, t.filled - 1];
    t.splits[..t.filled].iter().enumerate().filter(|(s, _)| all || pick.contains(s)).map(|x| x.1).collect()
}

fn processed_tiles(sp: &Split, all: bool) -> Vec<usize> {
    let (lo, hi) = (sp.tiles.start, sp.tiles.end);
    if all { sp.tiles.clone().rev().collect() } else if hi - lo == 1 { vec![lo] } else { vec![hi - 1, lo] }
}

fn state_stmt(t: &Tensors, tiles: &[Tile]) -> (Stmt, RowMajorMatrix<Val>) {
    let air = SplitStateAir { tiles: tiles.to_vec(), scale: t.c };
    let inputs: Vec<(Vec<u32>, Option<u32>)> =
        tiles.iter().map(|tile| (t.score[SPLIT_TILE * tile.index..SPLIT_TILE * tile.index + tile.keys].to_vec(), tile.prev.then(|| t.state[tile.index + 1].0))).collect();
    let (trace, states) = air.trace::<Val>(&inputs).unwrap();
    for (tile, st) in tiles.iter().zip(states) {
        assert_eq!(st, t.state[tile.index]);
    }
    (Stmt::State(air), trace)
}

fn soft_stmt(t: &Tensors, keys: &[Key]) -> (Stmt, RowMajorMatrix<Val>) {
    let air = SplitSoftAir { keys: keys.to_vec(), scale: t.c };
    let inputs: Vec<soft::Inputs> = keys
        .iter()
        .map(|k| {
            let (mx, r) = t.state[k.index / SPLIT_TILE];
            (t.score[k.index], mx, r, k.prev.map(|q| t.soft[q].1))
        })
        .collect();
    let (trace, entries) = air.trace::<Val>(&inputs).unwrap();
    for (k, e) in keys.iter().zip(entries) {
        assert_eq!(e, t.soft[k.index]);
    }
    (Stmt::Soft(air), trace)
}

fn value_stmt(t: &Tensors, blocks: Vec<Block>) -> (Stmt, RowMajorMatrix<Val>) {
    let d = t.dim;
    let blocks: Vec<Block> = blocks.into_iter().map(|b| Block { rows: (0..b.keys).map(|i| (STREAM_R1, d * (BLOCK * b.index + i))).collect(), ..b }).collect();
    let inputs: Vec<value::Inputs> = blocks
        .iter()
        .map(|b| value::Inputs {
            acc: b.prev.map(|p| t.acc[p].clone()),
            r: b.rescale.then(|| t.state[b.index / splitkv::TILE_BLOCKS].1),
            p: (0..b.keys).map(|i| t.soft[BLOCK * b.index + i].0).collect(),
            v: (0..b.keys).map(|i| t.v[BLOCK * b.index + i].clone()).collect(),
        })
        .collect();
    let air = SplitValueAir { blocks, dim: d };
    let (trace, after) = air.trace::<Val>(&inputs).unwrap();
    for (b, a) in air.blocks.iter().zip(after) {
        assert_eq!(a, t.acc[b.index]);
    }
    (Stmt::Value(air), trace)
}

fn end_stmt(t: &Tensors, ends: &[SplitEnd]) -> (Stmt, RowMajorMatrix<Val>) {
    let air = SplitEndAir { ends: ends.to_vec(), dim: t.dim, scale: t.scale };
    let inputs: Vec<splitkv::EndInputs> = ends.iter().map(|e| (t.acc[e.block].clone(), e.lanes.map(|q| q.map(|q| t.soft[q].1)), t.state[e.tile].0)).collect();
    let (trace, out) = air.trace::<Val>(&inputs).unwrap();
    for (e, (o, lse)) in ends.iter().zip(out) {
        assert_eq!((&o, lse), (&t.o[e.split], t.lse[e.split]));
    }
    (Stmt::End(air), trace)
}

fn weights_stmt(t: &Tensors) -> (Stmt, RowMajorMatrix<Val>) {
    let air = CombineWeightsAir { rows: vec![HeadRow { splits: t.splits.len(), filled: t.filled }] };
    let (trace, w) = air.trace::<Val>(&[t.lse.clone()]).unwrap();
    assert_eq!(w[0], t.w);
    (Stmt::Weights(air), trace)
}

fn out_stmt(t: &Tensors) -> (Stmt, RowMajorMatrix<Val>) {
    let air = CombineOutAir { rows: vec![OutRow { head: 0, filled: t.filled }], dim: t.dim };
    let (trace, y) = air.trace::<Val>(&[(t.w.w.clone(), t.o.clone())]).unwrap();
    assert_eq!(y[0], t.out);
    (Stmt::Out(air), trace)
}

/// The statements of a query row (`chosen`).
fn statements(t: &Tensors) -> Vec<(&'static str, Stmt, RowMajorMatrix<Val>)> {
    let all = t.score.len() <= 2000;
    let splits = chosen(t);
    let tiles: Vec<Tile> = splits.iter().flat_map(|sp| sp.tiles.clone().rev().map(|j| sp.tile(j))).collect();
    let mut keys = vec![];
    let mut blocks = vec![];
    for sp in &splits {
        for j in processed_tiles(sp, all) {
            let first = SPLIT_TILE * j;
            keys.extend(lane_order(&sp.tile(j)).into_iter().map(|n| sp.key(n)));
            blocks.extend((first / BLOCK..(first + sp.tile(j).keys).div_ceil(BLOCK)).map(|b| sp.block(b)));
        }
    }
    let ends: Vec<SplitEnd> = t.splits[..t.filled].iter().map(Split::split_end).collect();
    let (s, a) = state_stmt(t, &tiles);
    let mut out = vec![("state", s, a)];
    let (s, a) = soft_stmt(t, &keys);
    out.push(("soft", s, a));
    let (s, a) = value_stmt(t, blocks);
    out.push(("value", s, a));
    let (s, a) = end_stmt(t, &ends);
    out.push(("split end", s, a));
    let (s, a) = weights_stmt(t);
    out.push(("combine weights", s, a));
    let (s, a) = out_stmt(t);
    out.push(("combine outputs", s, a));
    out
}

/// Every statement of every query row holds on its honest trace, with the committed values.
#[test]
fn statements_hold() {
    let vs = vectors();
    for case in &vs.rows {
        let t = reference(case, vs.dim);
        for (name, stmt, trace) in statements(&t) {
            let rows = trace.height();
            let (failures, buses) = check(&stmt, trace, &t);
            assert!(failures.iter().all(Vec::is_empty) && buses.is_ok(), "{}: {name}: {:?} {buses:?}", case.name, failures.iter().map(|f| f.iter().take(4).collect::<Vec<_>>()).collect::<Vec<_>>());
            println!("{}: {name}, {rows} rows: holds", case.name);
        }
    }
}

// ---------------------------------------------------------------- edge cases

/// The tree of adds is the lanes and the butterfly of `combine` without the empty splits' +0:
/// for every NS up to 128 and every number of splits with keys, on random weights (with some
/// +0 among them), its sum is the butterfly's, bit for bit.
#[test]
fn tree_is_the_butterfly() {
    let mut r = splitmix(77, 1 << 20).into_iter();
    for ns in 1..=combine::MAX_SPLITS {
        for filled in 1..=ns {
            let kmax = combine::max_splits(ns);
            let e: Vec<u32> = (0..filled)
                .map(|_| {
                    let x = r.next().unwrap();
                    if x % 9 == 0 { 0 } else { ((100 + (x >> 8) % 28) << 23 | (x >> 40) & 0x7F_FFFF) as u32 }
                })
                .collect();
            let add = |a: u32, b: u32| (f32::from_bits(a) + f32::from_bits(b)).to_bits();
            // decode.combine: lane t sums e_t, e_(t+R), ...; then lane t + lane (t xor k)
            let leaf = |s: usize| e.get(s).copied().unwrap_or(0);
            let (rl, per) = (kmax.min(32), (4 * kmax).div_ceil(128));
            let mut lanes: Vec<u32> = (0..rl).map(|t| (1..per).fold(leaf(t), |acc, l| add(acc, leaf(l * rl + t)))).collect();
            let mut k = rl / 2;
            while k >= 1 {
                lanes = (0..rl).map(|t| add(lanes[t], lanes[t ^ k])).collect();
                k /= 2;
            }
            let tree = combine::tree(ns, filled);
            assert_eq!(tree.adds.len(), filled - 1);
            let mut wires: HashMap<usize, u32> = e.iter().copied().enumerate().collect();
            for &[a, b, o] in &tree.adds {
                assert!(wires.contains_key(&a) && wires.contains_key(&b) && !wires.contains_key(&o));
                wires.insert(o, add(wires[&a], wires[&b]));
            }
            assert_eq!(wires[&tree.root], lanes[0], "NS = {ns}, {filled} with keys");
        }
    }
}

/// The splits of a row: the prefix with keys, the cut split, the lanes of a one-key split.
#[test]
fn splits_of_a_row() {
    let s = splitkv::splits(1100, 6, 1500);
    assert_eq!(s.iter().map(|s| (s.tiles.start, s.tiles.end)).collect::<Vec<_>>(), vec![(0, 2), (2, 4), (4, 6), (6, 8), (8, 9), (10, 10)]);
    assert_eq!((splitkv::filled(&s), s[4].end(), s[4].tile(8).keys, s[4].tile(8).prev), (5, 1100, 76, false));
    assert_eq!((s[3].tile(7).prev, s[3].tile(6).prev, s[3].block(48).prev, s[3].block(56).prev, s[3].block(48).rescale), (false, true, Some(63), None, true));
    let one = &splitkv::splits(4097, 33, 4097)[32];
    assert_eq!(one.split_end(), SplitEnd { split: 32, block: 256, tile: 32, lanes: [Some(4096), None, None, None] });
    // a full tile's lanes end at columns 121, 123, 125, 127
    assert_eq!(splitkv::splits(4200, 33, 4200)[3].split_end().lanes, [Some(384 + 121), Some(384 + 123), Some(384 + 125), Some(384 + 127)]);
}

/// Values the circuits reject: an LSE that is not finite, a zero lane total.
#[test]
fn out_of_scope() {
    let f = f32::to_bits;
    assert!(combine::combine_weights(&[f(1.0), 0x7F80_0000], 2).is_err());
    assert!(combine::combine_weights(&[0x7FC0_0000], 2).is_err());
    assert!(splitkv::split_end(&[f(1.0)], [Some(0), None, None, None], f(1.0), f(0.25)).is_err());
    let air = CombineWeightsAir { rows: vec![HeadRow { splits: 2, filled: 2 }] };
    assert!(air.trace::<Val>(&[vec![f(1.0), 0xFF80_0000]]).is_err());
}

// ---------------------------------------------------------------- false statements

/// A query row with a long context and 33 splits (two per lane of the combine).
fn ns33() -> Tensors {
    let vs = vectors();
    reference(vs.rows.iter().find(|c| c.name == "ns33").unwrap(), vs.dim)
}

fn rejected(stmt: &Stmt, trace: RowMajorMatrix<Val>, t: &Tensors) -> bool {
    !holds(stmt, trace, t)
}

/// A wrong lse: one unit off in a committed lse. The split's end does not balance with it,
/// nor the combine's weights, which read it. (A trace that sends it breaks the constraint of
/// lse's halves: `splitkv.rs`, its tests.)
#[test]
fn wrong_lse_rejected() {
    let t = ns33();
    let ends: Vec<SplitEnd> = t.splits[..t.filled].iter().map(Split::split_end).collect();
    for s in [0, 17, 32] {
        let mut bad = t.clone();
        bad.lse[s] += 1;
        let (stmt, trace) = end_stmt(&t, &ends);
        assert!(rejected(&stmt, trace, &bad), "split end, lse of split {s}");
        let (stmt, trace) = weights_stmt(&t);
        assert!(rejected(&stmt, trace, &bad), "combine weights, lse of split {s}");
    }
}

/// A small query row (NS = 5).
fn splitkv_small() -> Tensors {
    let vs = vectors();
    reference(vs.rows.iter().find(|c| c.name == "ns5").unwrap(), vs.dim)
}

fn fadd(a: u32, b: u32) -> u32 {
    (f32::from_bits(a) + f32::from_bits(b)).to_bits()
}

fn fmul(a: u32, b: u32) -> u32 {
    (f32::from_bits(a) * f32::from_bits(b)).to_bits()
}

/// The committed values of a combine of the vectors: its LSEs, split outputs, weights and BF16
/// outputs (no main loop; its splits only tell which have keys).
fn combine_tensors(case: &CombineCase, dim: usize) -> Tensors {
    let lse = words(&case.lse);
    let filled = lse.len();
    let o = split_outputs(case.seed, filled, dim);
    let w = combine::combine_weights(&lse, case.splits).unwrap();
    let out = combine::combine_out(&w.w, &o).unwrap();
    let splits = (0..case.splits).map(|s| Split { index: s, tiles: s..s + usize::from(s < filled), keys: case.splits }).collect();
    Tensors { dim, splits, filled, scale: 0, c: 0, score: vec![], state: vec![], soft: vec![], acc: vec![], v: vec![], o, lse, w, out }
}

/// The query rows and the combines of the vectors.
fn all_tensors() -> Vec<(String, Tensors)> {
    let vs = vectors();
    let rows = vs.rows.iter().map(|c| (c.name.clone(), reference(c, vs.dim)));
    rows.chain(vs.combines.iter().map(|c| (c.name.clone(), combine_tensors(c, vs.dim)))).collect()
}

/// The weights for a logsum.
fn weights_for(lse: &[u32], logsum: u32) -> Vec<u32> {
    lse.iter().map(|&l| ex2::ex2(fmul(fma::fma(l, 0x3F80_0000, logsum ^ 1 << 31).unwrap(), LOG2E)).unwrap()).collect()
}

/// A wrong rounding count. The split's lse rounds twice, FFMA(max, scale, FMUL(lg, ln 2)); with
/// three roundings, FADD(FMUL(max, scale), FMUL(lg, ln 2)), it differs on some splits of the
/// vectors, and those are rejected. The combine's logsum rounds once, FFMA(lg, ln 2, max); with
/// two, FADD(FMUL(lg, ln 2), max), the weights differ on some rows, and are rejected.
#[test]
fn wrong_rounding_count_rejected() {
    let (mut lse_cases, mut logsums, mut logsum_cases) = (0, 0, 0);
    for (name, t) in all_tensors() {
        if !t.score.is_empty() {
            let ends: Vec<SplitEnd> = t.splits[..t.filled].iter().map(Split::split_end).collect();
            let mut bad = t.clone();
            for (s, e) in ends.iter().enumerate() {
                let lanes = e.lanes.map(|q| q.map_or(0, |q| t.soft[q].1));
                let total = fadd(fadd(lanes[0], lanes[2]), fadd(lanes[1], lanes[3]));
                bad.lse[s] = fadd(fmul(t.state[e.tile].0, t.scale), fmul(lg2::lg2(total).unwrap(), LN2));
            }
            if bad.lse != t.lse {
                lse_cases += bad.lse.iter().zip(&t.lse).filter(|(a, b)| a != b).count();
                let (stmt, trace) = end_stmt(&t, &ends);
                assert!(rejected(&stmt, trace, &bad), "{name}: split end with three roundings");
            }
        }
        // the combine with logsum in two roundings
        let two = fadd(fmul(lg2::lg2(t.w.total).unwrap(), LN2), t.w.max);
        if two != t.w.logsum {
            logsums += 1;
            let w = weights_for(&t.lse, two);
            if w != t.w.w {
                logsum_cases += 1;
                let mut bad = t.clone();
                bad.w.w = w;
                let (stmt, trace) = weights_stmt(&t);
                assert!(rejected(&stmt, trace, &bad), "{name}: logsum with two roundings");
            }
        }
    }
    println!("lse in three roundings: {lse_cases} splits differ, rejected; logsum in two: differs on {logsums} rows, the weights on {logsum_cases}, rejected");
    assert!(lse_cases > 0 && logsum_cases > 0);
}

/// A wrong combine order. The outputs as the FMA chain in reverse split order, and the sum of
/// the weights added in split order (not the lanes' butterfly), differ from the kernel's on
/// rows of the vectors; committed, they are rejected. A trace that runs the chain in reverse
/// is rejected too: its rows read other splits' values than the schedule names.
#[test]
fn wrong_combine_order_rejected() {
    let (mut chain_cases, mut sum_cases) = (0, 0);
    for (name, t) in all_tensors() {
        let rev_w: Vec<u32> = t.w.w.iter().rev().copied().collect();
        let rev_o: Vec<Vec<u32>> = t.o.iter().rev().cloned().collect();
        let reversed = combine::combine_out(&rev_w, &rev_o).unwrap();
        if reversed != t.out {
            chain_cases += 1;
            let mut bad = t.clone();
            bad.out = reversed;
            let (stmt, trace) = out_stmt(&t);
            assert!(rejected(&stmt, trace, &bad), "{name}: outputs in reverse order");
            // the reversed chain as the trace: its rows send other splits' values
            let air = CombineOutAir { rows: vec![OutRow { head: 0, filled: t.filled }], dim: t.dim };
            let (trace, _) = air.trace::<Val>(&[(rev_w, rev_o)]).unwrap();
            assert!(rejected(&Stmt::Out(air), trace, &bad), "{name}: the reversed chain");
        }
        let in_order = t.w.e.iter().skip(1).fold(t.w.e[0], |a, &b| fadd(a, b));
        if in_order != t.w.total {
            let w = weights_for(&t.lse, fma::fma(lg2::lg2(in_order).unwrap(), LN2, t.w.max).unwrap());
            if w != t.w.w {
                sum_cases += 1;
                let mut bad = t.clone();
                bad.w.w = w;
                let (stmt, trace) = weights_stmt(&t);
                assert!(rejected(&stmt, trace, &bad), "{name}: weights summed in order");
            }
        }
    }
    println!("chain reversed: {chain_cases} rows differ, rejected; weights summed in order: {sum_cases} rows differ, rejected");
    assert!(chain_cases > 0 && sum_cases > 0);
}

/// A wrong output: one unit off in a committed BF16 output, in a committed o, in a weight.
#[test]
fn wrong_output_rejected() {
    let t = ns33();
    for d in [0, 77, 127] {
        let mut bad = t.clone();
        bad.out[d] ^= 1;
        let (stmt, trace) = out_stmt(&t);
        assert!(rejected(&stmt, trace, &bad), "output {d}");
    }
    let mut bad = t.clone();
    bad.o[5][9] ^= 1;
    let (stmt, trace) = out_stmt(&t);
    assert!(rejected(&stmt, trace, &bad), "an o read by the combine");
    let ends: Vec<SplitEnd> = t.splits[..t.filled].iter().map(Split::split_end).collect();
    let (stmt, trace) = end_stmt(&t, &ends);
    assert!(rejected(&stmt, trace, &bad), "an o written by the split's end");
    let mut bad = t.clone();
    bad.w.w[3] ^= 1;
    let (stmt, trace) = weights_stmt(&t);
    assert!(rejected(&stmt, trace, &bad), "a weight written");
    let (stmt, trace) = out_stmt(&t);
    assert!(rejected(&stmt, trace, &bad), "a weight read");
}

/// Statements of the main loop at 128-key tiles read the right neighbours: a state, entry or
/// accumulator of another split is rejected (the schedule names the positions).
#[test]
fn main_loop_rejects_other_values() {
    let t = splitkv_small();
    for (name, stmt, trace) in statements(&t).into_iter().take(3) {
        let mut bad = t.clone();
        match name {
            "state" => bad.state[2].1 ^= 1,
            "soft" => bad.soft[300].1 ^= 1,
            _ => bad.acc[20][3] ^= 1,
        }
        assert!(rejected(&stmt, trace, &bad), "{name}");
    }
}

// ---------------------------------------------------------------- proofs and export

/// Each statement of a small query row, proven with its tape and verified.
#[test]
fn prove_and_verify() {
    let t = splitkv_small();
    let config = stark::hiding_config(HIDDEN_FRI);
    let sp = &t.splits[1];
    let small = |name: &str, stmt: Stmt, trace: RowMajorMatrix<Val>| (name.to_string(), stmt, trace);
    let ends: Vec<SplitEnd> = t.splits[..t.filled].iter().map(Split::split_end).collect();
    let (s1, a1) = state_stmt(&t, &[sp.tile(1)]);
    let (s2, a2) = soft_stmt(&t, &lane_order(&sp.tile(1)).into_iter().map(|n| sp.key(n)).collect::<Vec<_>>());
    let (s3, a3) = value_stmt(&t, vec![sp.block(8), sp.block(9)]);
    let (s4, a4) = end_stmt(&t, &ends);
    let (s5, a5) = weights_stmt(&t);
    let (s6, a6) = out_stmt(&t);
    for (name, stmt, trace) in [small("state", s1, a1), small("soft", s2, a2), small("value", s3, a3), small("split end", s4, a4), small("weights", s5, a5), small("outputs", s6, a6)] {
        let tape = tape(&stmt, &trace, &t);
        let tape_trace = tape.trace();
        let airs = vec![stmt, Stmt::Tape(tape)];
        let heights = vec![trace.height(), tape_trace.height()];
        let start = std::time::Instant::now();
        let proof = stark::prove_hidden_batch(HIDDEN_FRI, &config, &airs, vec![trace, tape_trace], vec![vec![], vec![]]);
        stark::verify_hidden_batch(HIDDEN_FRI, &config, &airs, &heights, vec![vec![], vec![]], &proof).unwrap();
        println!("{name}: {} rows, proven and verified in {:.1} s", heights[0], start.elapsed().as_secs_f64());
    }
}

/// The honest traces for the uniqueness check (`export.rs`), every kind of row: the split's
/// end (first, inner and last rows, a lane without keys, padding), the combine's weights (e-,
/// l- and s-rows, rows with and without an add, padding), its outputs (a chain's first, inner
/// and last rows, padding), and the main loop's AIRs at W = 128. The outputs are the entries the
/// exported rows write, each on its own; a message that reads entries (a key's lane sum before
/// it, a block's accumulator before it) also reads one no exported row writes, so the check takes
/// it for an input, as it is (it tells reads from writes by that).
#[test]
fn export() {
    if std::env::var("POC_ZK_EXPORT").is_err() {
        return;
    }
    use poc_zk::export::export_trace;
    let vs = vectors();
    let t = reference(vs.rows.iter().find(|c| c.name == "ns33_one_key_split").unwrap(), vs.dim);
    let bus = BUS.name();
    let acc4: Vec<Vec<u32>> = t.acc.iter().map(|a| a.iter().take(4).copied().collect()).collect();
    let ends = vec![t.splits[31].split_end(), t.splits[32].split_end()];
    let (stmt, trace) = {
        let air = SplitEndAir { ends: ends.clone(), dim: 4, scale: t.scale };
        let inputs: Vec<splitkv::EndInputs> = ends.iter().map(|e| (acc4[e.block].clone(), e.lanes.map(|q| q.map(|q| t.soft[q].1)), t.state[e.tile].0)).collect();
        (air.clone(), air.trace::<Val>(&inputs).unwrap().0)
    };
    export_trace("splitkv_end", &stmt, &trace, bus, &[splitkv::STREAM_O, splitkv::STREAM_LSE], None);
    let air = CombineWeightsAir { rows: vec![HeadRow { splits: 5, filled: 4 }, HeadRow { splits: 3, filled: 1 }] };
    let trace = air.trace::<Val>(&[t.lse[..4].to_vec(), t.lse[7..8].to_vec()]).unwrap().0;
    export_trace("combine_weights", &air, &trace, bus, &[1, 3], None);
    let air = CombineOutAir { rows: vec![OutRow { head: 0, filled: 3 }, OutRow { head: 2, filled: 1 }], dim: 4 };
    let o: Vec<Vec<u32>> = t.o.iter().map(|x| x[..4].to_vec()).collect();
    let trace = air.trace::<Val>(&[(t.w.w[..3].to_vec(), o[..3].to_vec()), (t.w.w[..1].to_vec(), o[..1].to_vec())]).unwrap().0;
    export_trace("combine_out", &air, &trace, bus, &[0], None);
    // the main loop at 128-key tiles: tiles 31 (full) and 32 (one key); keys of both; blocks
    let (sp31, sp32) = (&t.splits[31], &t.splits[32]);
    let (Stmt::State(air), trace) = state_stmt(&t, &[sp31.tile(31), sp32.tile(32)]) else { unreachable!() };
    export_trace("splitkv_state", &air, &trace, bus, &[1], Some(&[(4 * 31, 4 * 33)]));
    let keys: Vec<Key> = [3968, 3969, 3976, 4095, 4096].into_iter().map(|n| if n < 4096 { sp31.key(n) } else { sp32.key(n) }).collect();
    let (Stmt::Soft(air), trace) = soft_stmt(&t, &keys) else { unreachable!() };
    // 4095 continues 4094's lane sum, which no exported row writes
    let entries: Vec<(usize, usize)> = [3968, 3969, 3976, 4095, 4096].iter().map(|&n| (3 * n, 3 * n + 3)).collect();
    export_trace("splitkv_soft", &air, &trace, bus, &[2], Some(&entries));
    let sp3 = &t.splits[3];
    let mut small_v = t.clone();
    small_v.dim = 2;
    small_v.v = t.v.iter().map(|r| r[..2].to_vec()).collect();
    small_v.acc = t.acc.iter().map(|a| a.iter().take(2).copied().collect()).collect();
    // a tile's first block (24, no block before it in its split) and a later one (26, after 25)
    let blocks: Vec<Block> = [24, 26].into_iter().map(|b| sp3.block(b)).collect();
    let (Stmt::Value(air), trace) = value_stmt(&small_v, blocks) else { unreachable!() };
    export_trace("splitkv_value", &air, &trace, bus, &[0], Some(&[(2 * 2 * 24, 2 * 2 * 25), (2 * 2 * 26, 2 * 2 * 27)]));
}
