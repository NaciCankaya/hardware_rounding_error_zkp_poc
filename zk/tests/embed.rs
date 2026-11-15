//! The embedding lookup at a private row (`embed.rs`): for vocabularies of every shape of the
//! row digests' tree (one chunk, a partial last chunk, a last block of one digest, the
//! model's 151,936 rows in 4,748 chunks), rows in the perfect part of the tree, in its
//! irregular part (levels that carry a node up), the first and the last, proven and verified;
//! and forged witnesses, each rejected by the one constraint or bus that excludes it: another
//! row than the token id's (the token id on the bus), R1's token id in the halves of another
//! row's index (lo + 2^16·hi = i), a node on another side than its index bit (the side), a
//! block with another counter (the counter), another entry of the chunk (the picks; with picks
//! of the claimed entry, D's bus), a level of the tree's irregular part that carries its node
//! or not against the tree (`rise`), an entry past the vocabulary, in a block the last chunk
//! does not have (i < V; with a bit -1, that bit's booleanity), bits of c, j and h that are not
//! bits (their booleanity), e_l other than c gives (its constraint), the index changed after
//! row 0 (its constancy), a block of chunk c with counter_hi, a length, flags or a nonzero word
//! that are not the tree's (each its constraint), a block started from another chaining value
//! (the chaining), a level's node another than the path's (its transition), the last chunk
//! rising at a dummy block (the blocks' `rise`), and a list root other than W's entry (the
//! link to W's list). Disabling that check makes the test fail.

mod common;

use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::time::Instant;

use common::*;
use p3_air::BaseAir;
use p3_blake3_air::{Blake3Cols, NUM_BLAKE3_COLS};
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::b3tree::{CHUNK_END, Compression, Cv, ROOT, cv_bytes};
use poc_zk::blake3_rows;
use poc_zk::cols::{view, view_mut};
use poc_zk::embed::{EmbedAir, EmbedCols, EmbedScheduleCols, IndexCols, NUM_EMBED_COLS, NUM_SCHEDULE_COLS};
use poc_zk::job;
use poc_zk::layout::{Msg, Tree};
use poc_zk::plan::Opened;
use poc_zk::poc::{self, Dims, Error, Op, PocAir, QWEN3_4B, Statement};
use poc_zk::stark::{self, Failures, HIDDEN_FRI, Val};

const WIDTH: usize = NUM_BLAKE3_COLS + NUM_EMBED_COLS;
/// `embed.w`'s index in W's list of tensor digests.
const EMBED_W: usize = 397;

fn statement(vocab: usize) -> Statement {
    common::statement(Dims { vocab, ..QWEN3_4B }, Op::Embed, None, vec![vec![]])
}

/// Random data with R1's token id `id`, row `row` of `embed.w` opened, and R2's embed that row.
fn data(st: &Statement, id: usize, row: usize) -> Data {
    let u = st.uses().remove(0);
    let mut d = Data::random(st.layouts(), &u);
    d.set32(&u[0], &[id as u32]);
    d.set(&u[2], &d.get(&u[1]));
    let bytes = d.messages.remove(&Msg::Row("embed.w".into(), 0)).unwrap();
    d.messages.insert(Msg::Row("embed.w".into(), row), bytes);
    d
}

/// The openings of the element, row `row` of `embed.w`.
fn openings(st: &Statement, c: &Committed, row: usize) -> Opened {
    let r = st.token.t - st.token.ctx;
    let o = vec![(vec![], vec![c.open(Tree::R1, "tokens", r, 1), c.open(Tree::W, "embed.w", row, 1), c.open(Tree::R2, "embed", 0, 1)])];
    job::opened(st, &parse(&o)).unwrap()
}

/// The statement with its roots, and the openings, for token id `id` and row `row`.
fn setup(vocab: usize, id: usize, row: usize) -> (Statement, Committed, Opened) {
    let st = statement(vocab);
    let c = commit(&data(&st, id, row));
    let st = with_roots(&st, &c);
    let o = openings(&st, &c, row);
    (st, c, o)
}

fn air(st: &Statement) -> EmbedAir {
    match st.airs().unwrap().0 {
        [PocAir::Embed(air), _] => air,
        _ => unreachable!(),
    }
}

/// The rows of the AIR: block j of chunk c, level l of the path.
fn rows(air: &EmbedAir) -> (Vec<usize>, Vec<usize>) {
    let pre = BaseAir::<Val>::preprocessed_trace(air).unwrap();
    let (mut blocks, mut levels) = (vec![], vec![]);
    for (r, row) in pre.values.chunks(NUM_SCHEDULE_COLS).enumerate() {
        let s: &EmbedScheduleCols<Val> = view(row);
        blocks.extend(s.block.contains(&Val::ONE).then_some(r));
        levels.extend(s.level.contains(&Val::ONE).then_some(r));
    }
    (blocks, levels)
}

/// The row of the list's root: the last level, or the last block of a list of one chunk.
fn root_row(air: &EmbedAir) -> usize {
    let pre = BaseAir::<Val>::preprocessed_trace(air).unwrap();
    pre.values.chunks(NUM_SCHEDULE_COLS).position(|row| view::<Val, EmbedScheduleCols<Val>>(row).root == Val::ONE).unwrap()
}

// ---------------------------------------------------------------- the rows of a trace

fn word(bits: &[Val; 32]) -> u32 {
    bits.iter().enumerate().fold(0, |w, (i, b)| w | (b.as_canonical_u64() as u32) << i)
}

/// The compression of row r.
fn compression(op: &RowMajorMatrix<Val>, r: usize) -> Compression {
    let b: &Blake3Cols<Val> = op.values[r * WIDTH..r * WIDTH + NUM_BLAKE3_COLS].borrow();
    Compression {
        cv: core::array::from_fn(|w| word(&b.chaining_values[w / 4][w % 4])),
        block: core::array::from_fn(|w| word(&b.inputs[w])),
        counter: u64::from(word(&b.counter_low)) | u64::from(word(&b.counter_hi)) << 32,
        block_len: word(&b.block_len),
        flags: word(&b.flags),
    }
}

fn write(op: &mut RowMajorMatrix<Val>, r: usize, c: &Compression) {
    op.values[r * WIDTH..r * WIDTH + NUM_BLAKE3_COLS].copy_from_slice(&blake3_rows::generate::<Val>(&[*c]).values);
}

fn cols(op: &mut RowMajorMatrix<Val>, r: usize) -> &mut EmbedCols<Val> {
    view_mut(&mut op.values[r * WIDTH + NUM_BLAKE3_COLS..(r + 1) * WIDTH])
}

/// Every row from `from` on reads the chaining values of `changed` (old -> new) anew, and
/// its own output if that changes: the trace hashes again from there. Returns the outputs'
/// changes.
fn rehash(op: &mut RowMajorMatrix<Val>, from: usize, mut changed: BTreeMap<Cv, Cv>) -> BTreeMap<Cv, Cv> {
    let swap = |cv: &mut [u32], changed: &BTreeMap<Cv, Cv>| {
        if let Some(new) = changed.get(&<Cv>::try_from(&*cv).unwrap()) {
            cv.copy_from_slice(new);
        }
    };
    for r in from..op.values.len() / WIDTH {
        let mut c = compression(op, r);
        let old = c.cv_out();
        swap(&mut c.cv, &changed);
        swap(&mut c.block[..8], &changed);
        swap(&mut c.block[8..], &changed);
        write(op, r, &c);
        let e = cols(op, r);
        let mut node: Cv = e.node.map(|v| v.as_canonical_u64() as u32);
        swap(&mut node, &changed);
        e.node = node.map(Val::from_u32);
        if c.cv_out() != old {
            changed.insert(old, c.cv_out());
        }
    }
    changed
}

/// Row r's compression changed by `f`, and the trace hashed again from the row after it
/// (`rehash`). Returns the outputs' changes.
fn change(op: &mut RowMajorMatrix<Val>, r: usize, f: impl FnOnce(&mut Compression)) -> BTreeMap<Cv, Cv> {
    let mut c = compression(op, r);
    let old = c.cv_out();
    f(&mut c);
    write(op, r, &c);
    rehash(op, r + 1, BTreeMap::from([(old, c.cv_out())]))
}

/// What a chaining value became through successive changes.
fn follow(cv: Cv, changes: &[BTreeMap<Cv, Cv>]) -> Cv {
    changes.iter().fold(cv, |cv, changed| changed.get(&cv).copied().unwrap_or(cv))
}

/// The node held on row r.
fn node(op: &mut RowMajorMatrix<Val>, r: usize) -> Cv {
    cols(op, r).node.map(|v| v.as_canonical_u64() as u32)
}

/// `f` on the index columns of every row from `from` on.
fn set_index(op: &mut RowMajorMatrix<Val>, from: usize, f: impl Fn(&mut IndexCols<Val>)) {
    for r in from..op.values.len() / WIDTH {
        f(&mut cols(op, r).index);
    }
}

/// W committing `root` as `embed.w`'s tensor digest: the statement with its roots and the
/// openings' trace for it.
fn with_list_root(st: &Statement, c: &mut Committed, row: usize, root: Cv) -> (Statement, RowMajorMatrix<Val>) {
    let Commit::Hier(h) = c.trees.get_mut(&Tree::W).unwrap() else { unreachable!() };
    let mut top = h.top.bytes.clone();
    top[32 * EMBED_W..32 * EMBED_W + 32].copy_from_slice(&cv_bytes(&root));
    h.top = FullTree::new(&key(W_KEY), top);
    let st = with_roots(st, c);
    let (open, compressions) = st.openings(&openings(&st, c, row)).unwrap();
    (st, open.trace(compressions))
}

/// What rejects a forged witness: failing constraints of the AIR, (row, how many) each, and
/// the buses balancing; or no failing constraint and the bus `name` not balancing.
#[derive(Debug)]
enum Rejection {
    Rows(Vec<(usize, usize)>),
    Bus(&'static str),
}

fn rejected_as(st: &Statement, op: RowMajorMatrix<Val>, open: RowMajorMatrix<Val>, want: Rejection) -> Result<(), String> {
    let (failures, buses): (Failures, _) = stark::check_batch_failures(&st.airs().unwrap().0, vec![op, open], &[vec![], vec![]]);
    let mut by_row = BTreeMap::new();
    for &(row, _) in &failures[0] {
        *by_row.entry(row).or_insert(0) += 1;
    }
    let ok = match &want {
        Rejection::Rows(rows) => by_row.into_iter().collect::<Vec<_>>() == *rows && failures[1].is_empty() && buses.is_ok(),
        Rejection::Bus(name) => failures.iter().all(Vec::is_empty) && buses.as_ref().is_err_and(|e| e == name),
    };
    if ok { Ok(()) } else { Err(format!("{want:?}: failing constraints {failures:?}, buses {buses:?}")) }
}

/// The trace of row `id` of a vocabulary, forged by `forge` (which returns the changes of
/// chaining values it made), with W committing the list root the forged trace gives: rejected
/// as `forge` says.
fn forged(vocab: usize, id: usize, forge: impl FnOnce(&EmbedAir, &mut RowMajorMatrix<Val>) -> (Vec<BTreeMap<Cv, Cv>>, Rejection)) -> Result<(), String> {
    let (st, mut c, o) = setup(vocab, id, id);
    let air = air(&st);
    let [mut op, _] = poc::traces(&st, &o).unwrap();
    let root = compression(&op, root_row(&air)).cv_out();
    let (changes, want) = forge(&air, &mut op);
    let (st, open) = with_list_root(&st, &mut c, id, follow(root, &changes));
    rejected_as(&st, op, open, want)
}

// ---------------------------------------------------------------- tests

/// The vocabularies and rows of the tests: the model's (13 levels; the last chunk, 4,747,
/// carries its node up at 7 of them), a partial last chunk of 8 digests (4 blocks) and of 9
/// (its last block of 32 bytes), a last chunk of one digest, a list of one chunk, whole and
/// partial.
fn vocabularies() -> Vec<(usize, Vec<usize>)> {
    vec![
        (151_936, vec![0, 31, 32, 5807, 131_071, 131_072, 151_903, 151_904, 151_935]),
        (1000, vec![0, 967, 968, 999]),
        (1001, vec![999, 1000]),
        (33, vec![0, 31, 32]),
        (32, vec![0, 31]),
        (5, vec![0, 4]),
    ]
}

#[test]
fn every_shape() {
    for (vocab, ids) in vocabularies() {
        for id in ids {
            let (st, _, o) = setup(vocab, id, id);
            let traces = poc::witness(&st, &o).unwrap_or_else(|e| panic!("vocabulary {vocab}, row {id}: {e}")).0;
            let checked = stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]]);
            assert_eq!(checked, (vec![vec![], vec![]], true), "vocabulary {vocab}, row {id}");
        }
    }
}

/// Proofs verify for their roots only; the rows and preprocessed columns are the same for
/// every row of a vocabulary.
#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    for (vocab, id) in [(151_936, 5807), (151_936, 151_935), (1000, 999), (33, 32), (5, 4)] {
        let (st, _, o) = setup(vocab, id, id);
        let (_, compressions) = poc::witness(&st, &o).unwrap();
        let t = Instant::now();
        let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
        let proving = t.elapsed();
        poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
        println!("vocabulary {vocab}, row {id}: {compressions} compressions in the openings, prove {proving:.2?}, proof {:.1} MB", postcard::to_allocvec(&proof).unwrap().len() as f64 / 1e6);
        for &tree in st.roots.keys() {
            let mut bad = st.clone();
            bad.roots.get_mut(&tree).unwrap().root[0] ^= 1;
            assert!(poc::verify(HIDDEN_FRI, &config, &bad, &proof).is_err(), "{tree}");
        }
    }
    for (vocab, ids) in vocabularies() {
        let schedules: Vec<RowMajorMatrix<Val>> = ids.iter().map(|&id| BaseAir::<Val>::preprocessed_trace(&air(&setup(vocab, id, id).0)).unwrap()).collect();
        assert!(schedules.windows(2).all(|w| w[0] == w[1]), "vocabulary {vocab}");
    }
}

/// Another row than the token id's, opened as it is committed, with R2's embed that row: the
/// token id the AIR sends is not R1's.
#[test]
fn another_row() {
    for (id, row) in [(5807, 5808), (5807, 5807 + 32), (5807, 151_935), (0, 1)] {
        let (st, _, o) = setup(151_936, id, row);
        assert!(matches!(poc::witness(&st, &o), Err(Error::Relation(_))), "row {row} for {id}");
        let [op, open] = poc::traces(&st, &o).unwrap();
        rejected_as(&st, op, open, Rejection::Bus("commitment data words")).unwrap_or_else(|e| panic!("row {row} for {id}: {e}"));
    }
    // R2's embed another than the row (the hidden-prefix prover)
    let st = statement(151_936);
    let mut d = data(&st, 5807, 5807);
    d.flip(&st.uses()[0][2], 7);
    let c = commit(&d);
    let st = with_roots(&st, &c);
    let o = openings(&st, &c, 5807);
    assert!(matches!(poc::witness(&st, &o), Err(Error::Relation(_))));
    let [op, open] = poc::traces(&st, &o).unwrap();
    rejected_as(&st, op, open, Rejection::Bus("commitment data words")).unwrap();
}

/// Another row's trace, which W commits and R2's embed is, with R1's token id in the index's
/// halves (on every row): lo + 2^16·hi = i, on row 0. The halves differ in lo, and in hi.
#[test]
fn halves_not_the_index() {
    for (id, row) in [(5807, 5808), (5807, 5807 + 65_536)] {
        let (st, _, o) = setup(151_936, id, row);
        let [mut op, open] = poc::traces(&st, &o).unwrap();
        set_index(&mut op, 0, |x| (x.lo, x.hi) = (Val::from_usize(id & 0xFFFF), Val::from_usize(id >> 16)));
        rejected_as(&st, op, open, Rejection::Rows(vec![(0, 1)])).unwrap_or_else(|e| panic!("row {row} for {id}: {e}"));
    }
}

/// A node on the other side of its level than the index's bit, the path hashed from there
/// and W committing what it gives: the side constraint, on that level's row.
#[test]
fn direction_not_the_index() {
    // chunk 181 = 0b10110101: bit 1 is 0 (the node on the left), bit 2 is 1
    for l in [1, 2] {
        let (st, mut c, o) = setup(151_936, 5807, 5807);
        let air = air(&st);
        let level = rows(&air).1[l];
        let [mut op, _] = poc::traces(&st, &o).unwrap();
        let root = compression(&op, *rows(&air).1.last().unwrap()).cv_out();
        let mut swapped = compression(&op, level);
        let old = swapped.cv_out();
        swapped.block.rotate_left(8);
        write(&mut op, level, &swapped);
        let changed = rehash(&mut op, level + 1, BTreeMap::from([(old, swapped.cv_out())]));
        let (st, open) = with_list_root(&st, &mut c, 5807, changed[&root]);
        rejected_as(&st, op, open, Rejection::Rows(vec![(level, 8)])).unwrap_or_else(|e| panic!("level {l}: {e}"));
    }
}

/// A block of chunk c hashed with another counter, the path hashed from there and W
/// committing what it gives: the counter constraint, on that row.
#[test]
fn counter_not_the_index() {
    for j in [0, 5, 15] {
        let (st, mut c, o) = setup(151_936, 5807, 5807);
        let air = air(&st);
        let row = rows(&air).0[j];
        let [mut op, _] = poc::traces(&st, &o).unwrap();
        let root = compression(&op, *rows(&air).1.last().unwrap()).cv_out();
        let mut other = compression(&op, row);
        let old = other.cv_out();
        other.counter += 1;
        write(&mut op, row, &other);
        let changed = rehash(&mut op, row + 1, BTreeMap::from([(old, other.cv_out())]));
        let (st, open) = with_list_root(&st, &mut c, 5807, changed[&root]);
        rejected_as(&st, op, open, Rejection::Rows(vec![(row, 1)])).unwrap_or_else(|e| panic!("block {j}: {e}"));
    }
}

/// The index's halves, h, j and the bits of V - 1 - i of `id`, on every row.
fn claim(op: &mut RowMajorMatrix<Val>, id: usize, vocab: usize) {
    for r in 0..op.values.len() / WIDTH {
        let x = &mut cols(op, r).index;
        (x.lo, x.hi, x.half) = (Val::from_usize(id & 0xFFFF), Val::from_usize(id >> 16), Val::from_bool(id % 2 == 1));
        x.block = core::array::from_fn(|k| Val::from_bool(k == id % 32 / 2));
        x.below = core::array::from_fn(|k| Val::from_bool((vocab - 1).saturating_sub(id) >> k & 1 == 1));
    }
}

/// Entry i' of chunk c read for i, R1 committing i: in the other half of the block, the two
/// picks of the block's row; in another block, the pick of each of the two rows. With the
/// picks of i, D is not received where it is.
#[test]
fn offset_not_the_index() {
    for (id, entry, want) in [(5807, 5806, vec![2]), (5807, 5805, vec![1, 1])] {
        let (st, _, o) = setup(151_936, id, entry);
        let air = air(&st);
        let [mut op, open] = poc::traces(&st, &o).unwrap();
        claim(&mut op, id, 151_936);
        let blocks = rows(&air).0;
        let mut at: Vec<usize> = [id, entry].iter().map(|i| blocks[i % 32 / 2]).collect();
        at.sort();
        at.dedup();
        rejected_as(&st, op.clone(), open.clone(), Rejection::Rows(at.iter().copied().zip(want).collect())).unwrap_or_else(|e| panic!("entry {entry} for {id}: {e}"));
        for &r in &at {
            cols(&mut op, r).pick = [0, 1].map(|h| Val::from_bool(r == blocks[id % 32 / 2] && id % 2 == h));
        }
        rejected_as(&st, op, open, Rejection::Bus("embedding row chaining values")).unwrap_or_else(|e| panic!("entry {entry} for {id}, its picks: {e}"));
    }
}

/// A level of the irregular part of the tree that carries its node up computed as a parent of
/// it and a sibling, and a level that does not carry it carrying it, the path hashed from
/// there and W committing what it gives: the constraint of `rise`, on that row.
#[test]
fn carry_not_the_trees() {
    // the path of chunk 4747 of 4748: levels 2 and 4 carry, 0 and 3 do not
    for (l, carried) in [(2, true), (4, true), (0, false), (3, false)] {
        let (st, mut c, o) = setup(151_936, 151_935, 151_935);
        let air = air(&st);
        let levels = rows(&air).1;
        let [mut op, _] = poc::traces(&st, &o).unwrap();
        let root = compression(&op, *levels.last().unwrap()).cv_out();
        let r = levels[l];
        let node: Cv = cols(&mut op, r).node.map(|v| v.as_canonical_u64() as u32);
        let mut row = compression(&op, r);
        let changed = if carried {
            row.block[8..].copy_from_slice(&key(9)); // a sibling
            write(&mut op, r, &row);
            cols(&mut op, r).rise = Val::ONE;
            BTreeMap::from([(node, row.cv_out())])
        } else {
            cols(&mut op, r).rise = Val::ZERO;
            BTreeMap::from([(row.cv_out(), node)])
        };
        let changed = rehash(&mut op, r + 1, changed);
        let (st, open) = with_list_root(&st, &mut c, 151_935, changed[&root]);
        rejected_as(&st, op, open, Rejection::Rows(vec![(r, 1)])).unwrap_or_else(|e| panic!("level {l}: {e}"));
    }
}

/// Entry V of a vocabulary of 1000 (a last chunk of 8 digests, 4 blocks), for R1's token id V:
/// in block 4, which the last chunk does not have; the chunk's hash ignores the row, so the
/// prover can put any row's digest there. `below` then changes the bits of V - 1 - i, which
/// are those of max(V - 1 - i, 0).
fn past_the_end(below: impl Fn(&mut IndexCols<Val>)) -> Result<(), String> {
    let (vocab, id) = (1000, 999);
    let (st, _, o) = setup(vocab, id, id);
    let air = air(&st);
    let dummy = rows(&air).0[4];
    let [mut op, _] = poc::traces(&st, &o).unwrap();
    let digest = compression(&op, rows(&air).0[3]).block[8..].to_vec();
    let mut row = compression(&op, dummy);
    let old = row.cv_out();
    row.block[..8].copy_from_slice(&digest);
    write(&mut op, dummy, &row);
    rehash(&mut op, dummy + 1, BTreeMap::from([(old, row.cv_out())]));
    claim(&mut op, vocab, vocab);
    set_index(&mut op, 0, below);
    cols(&mut op, rows(&air).0[3]).pick = [Val::ZERO; 2];
    cols(&mut op, dummy).pick = [Val::ONE, Val::ZERO];
    // R1 committing the token id V; W and R2 as before
    let c = commit(&data(&st, vocab, id));
    let st = with_roots(&st, &c);
    let (open, compressions) = st.openings(&openings(&st, &c, id)).unwrap();
    rejected_as(&st, op, open.trace(compressions), Rejection::Rows(vec![(0, 1)]))
}

/// Only i < V excludes entry V: V - 1 - i = -1 is not the value of its bits.
#[test]
fn entry_past_the_end() {
    past_the_end(|_| {}).unwrap();
}

/// ... and with bit 0 -1, which makes their value -1, only that bit's booleanity.
#[test]
fn below_not_bits() {
    past_the_end(|x| x.below[0] = -Val::ONE).unwrap();
}

/// Bits of the index that are not bits, with c, i and the picks' sum those of the index, the
/// trace following them and W committing what it gives: their booleanity, on row 0. For
/// 5807, in block 7, half 1 of chunk 181 = 0b10110101: bits 1 and 2 of c as 2 and 0 (level
/// 1's node on both sides, level 2's on the left); j as blocks 6, 7, 8 at 1, -1, 1 (blocks 6
/// and 8 holding D in half h too); h = 3 with j = 6 (block 6 holding D in both halves).
#[test]
fn index_not_bits() {
    let (vocab, id) = (151_936, 5807);
    forged(vocab, id, |air, op| {
        let levels = rows(air).1;
        set_index(op, 0, |x| (x.chunk[1], x.chunk[2]) = (Val::TWO, Val::ZERO));
        let held = node(op, levels[1]);
        let both = change(op, levels[1], |c| c.block[8..].copy_from_slice(&held));
        let left = change(op, levels[2], |c| c.block.rotate_left(8));
        (vec![both, left], Rejection::Rows(vec![(0, 1)]))
    })
    .unwrap_or_else(|e| panic!("c: {e}"));
    let block_d = |op: &RowMajorMatrix<Val>, r: usize| -> Cv { compression(op, r).block[8..].try_into().unwrap() };
    forged(vocab, id, |air, op| {
        let blocks = rows(air).0;
        let d = block_d(op, blocks[7]);
        let j = [(6, 1), (7, -1), (8, 1)];
        set_index(op, 0, |x| x.block = core::array::from_fn(|k| j.iter().find(|b| b.0 == k).map_or(Val::ZERO, |b| Val::from_i32(b.1))));
        for (k, bit) in j {
            cols(op, blocks[k]).pick = [Val::ZERO, Val::from_i32(bit)];
        }
        let six = change(op, blocks[6], |c| c.block[8..].copy_from_slice(&d));
        let eight = change(op, blocks[8], |c| c.block[8..].copy_from_slice(&d));
        (vec![six, eight], Rejection::Rows(vec![(0, 1)]))
    })
    .unwrap_or_else(|e| panic!("j: {e}"));
    forged(vocab, id, |air, op| {
        let blocks = rows(air).0;
        let d = block_d(op, blocks[7]);
        set_index(op, 0, |x| (x.block, x.half) = (core::array::from_fn(|k| Val::from_bool(k == 6)), Val::from_u32(3)));
        cols(op, blocks[6]).pick = [-Val::TWO, Val::from_u32(3)];
        cols(op, blocks[7]).pick = [Val::ZERO; 2];
        let six = change(op, blocks[6], |c| c.block = core::array::from_fn(|w| d[w % 8]));
        (vec![six], Rejection::Rows(vec![(0, 1)]))
    })
    .unwrap_or_else(|e| panic!("h: {e}"));
}

/// e_l other than c gives, the path following it, W committing what it gives: on chunk 4747
/// of 4748 (the last, a full chunk), e_2 = 0, and so e_1 = e_0 = 0, makes level 2, which
/// carries its node, a parent of it and a sibling. The constraint of e_2, on row 0.
#[test]
fn last_not_the_tree() {
    forged(151_936, 151_935, |air, op| {
        let r = rows(air).1[2];
        set_index(op, 0, |x| x.last[..3].fill(Val::ZERO));
        let held = node(op, r);
        cols(op, r).rise = Val::ONE;
        let parent = change(op, r, |c| c.block[8..].copy_from_slice(&key(9))); // a sibling
        let out = compression(op, r).cv_out();
        let up = rehash(op, r + 1, BTreeMap::from([(held, out)]));
        (vec![parent, up], Rejection::Rows(vec![(0, 1)]))
    })
    .unwrap();
}

/// The index of R1's token id on row 0, from row 1 on another entry's, which the trace reads,
/// W commits and R2's embed is: the index's constancy, on row 0. For 5807 (in block 7, half 1
/// of chunk 181), h = 0 (entry 5806), and c = 182 (entry 5839: bits 0 and 1 differ).
#[test]
fn index_not_constant() {
    let (vocab, id) = (151_936, 5807);
    for (row, want) in [(5806, 1), (5839, 2)] {
        let (st, _, o) = setup(vocab, id, row);
        let [mut op, open] = poc::traces(&st, &o).unwrap();
        claim(&mut op, id, vocab);
        cols(&mut op, 0).index.chunk = core::array::from_fn(|l| Val::from_bool((id / 32) >> l & 1 == 1));
        set_index(&mut op, 1, |x| x.half = Val::from_bool(row % 2 == 1));
        rejected_as(&st, op, open, Rejection::Rows(vec![(0, want)])).unwrap_or_else(|e| panic!("entry {row} for {id}: {e}"));
    }
}

/// A block of chunk c hashed with another counter_hi, length or flags, or with a nonzero word
/// past its length, the path hashed from there and W committing what it gives: that
/// constraint, on that row. Block 0 of chunk 181 with counter_hi 1; the last block of the last
/// chunk of a vocabulary of 1001 (32 bytes) of 64 bytes, without CHUNK_END, and with word 15
/// nonzero; the last block of a list of one chunk without ROOT.
#[test]
fn schedule_not_the_tree() {
    // what, the vocabulary, the row, the block of chunk c, the change
    type Case = (&'static str, usize, usize, usize, fn(&mut Compression));
    let cases: [Case; 5] = [
        ("counter_hi", 151_936, 5807, 0, |c| c.counter += 1 << 32),
        ("block_len", 1001, 1000, 4, |c| c.block_len = 64),
        ("CHUNK_END", 1001, 1000, 4, |c| c.flags &= !CHUNK_END),
        ("a zero word", 1001, 1000, 4, |c| c.block[15] = 1),
        ("ROOT", 32, 31, 15, |c| c.flags &= !ROOT),
    ];
    for (what, vocab, id, j, f) in cases {
        forged(vocab, id, |air, op| {
            let r = rows(air).0[j];
            (vec![change(op, r, f)], Rejection::Rows(vec![(r, 1)]))
        })
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    }
}

/// Block 8 of chunk c started from another chaining value than block 7's output, the path
/// hashed from there and W committing what it gives: the chaining, on block 7's row.
#[test]
fn chain_not_the_blocks() {
    forged(151_936, 5807, |air, op| {
        let blocks = rows(air).0;
        (vec![change(op, blocks[8], |c| c.cv = key(9))], Rejection::Rows(vec![(blocks[7], 8)]))
    })
    .unwrap();
}

/// Level 3's node another chaining value than level 2's output, on its side (c_3 = 0 for chunk
/// 181: the left), the path hashed from there and W committing what it gives: the node's
/// transition, on level 2's row.
#[test]
fn node_not_the_path() {
    forged(151_936, 5807, |air, op| {
        let levels = rows(air).1;
        cols(op, levels[3]).node = key(9).map(Val::from_u32);
        (vec![change(op, levels[3], |c| c.block[..8].copy_from_slice(&key(9)))], Rejection::Rows(vec![(levels[2], 8)]))
    })
    .unwrap();
}

/// The last chunk of a vocabulary of 1000 (4 blocks) rising at block 15, a dummy, instead of
/// block 3, the path hashed from there and W committing what it gives: the blocks' part of
/// `rise` (end + e_0·last_end), on both rows.
#[test]
fn rise_not_the_chunk_end() {
    forged(1000, 999, |air, op| {
        let blocks = rows(air).0;
        let (end, dummy) = (blocks[3], blocks[15]);
        let (old, out, held) = (compression(op, end).cv_out(), compression(op, dummy).cv_out(), node(op, end));
        cols(op, end).rise = Val::ZERO;
        cols(op, dummy).rise = Val::ONE;
        for r in end + 1..=dummy {
            cols(op, r).node = held.map(Val::from_u32);
        }
        (vec![rehash(op, dummy + 1, BTreeMap::from([(old, out)]))], Rejection::Rows(vec![(end, 1), (dummy, 1)]))
    })
    .unwrap();
}

/// The list's root other than W's entry for `embed.w` (the last level's sibling changed, W as
/// committed): the openings receive W's entry as node `EXTERNAL`, which the AIR sends.
#[test]
fn root_not_ws_entry() {
    let (st, _, o) = setup(151_936, 5807, 5807);
    let [mut op, open] = poc::traces(&st, &o).unwrap();
    // chunk 181 is on the left at the last level
    change(&mut op, root_row(&air(&st)), |c| c.block[8..].copy_from_slice(&key(9)));
    rejected_as(&st, op, open, Rejection::Bus("opening chaining values")).unwrap();
}
