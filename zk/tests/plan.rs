//! The openings of `plan.rs` on uses of every kind, against an AIR that sends what the uses
//! say (`SendAir`), as an operation's AIR does: values of R0, R1, R2 and W in one
//! statement, FP32 values and both fields of soft records (across a block and a chunk),
//! values that several rows consume, values of several heads and positions sharing chunks
//! and paths.

mod common;

use common::*;
use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::blake3_open::OpenAir;
use poc_zk::hidden::{BUS, MIN_HEIGHT};
use poc_zk::layout::{Layouts, Msg, Tree};
use poc_zk::plan::{self, On, Opened, Part, Plan, Roots, Use, at};
use poc_zk::poc::{Dims, Token};
use poc_zk::stark::{self, Val};

/// Small shapes, so that R0 and R1 are hashed whole quickly: R0 is 481 chunks deep in 9
/// levels, R1 41 chunks.
const DIMS: Dims = Dims { layers: 2, hidden: 256, ffn: 512, heads: 4, kv_heads: 2, head_dim: 128, vocab: 1000, kv_rows: false };

/// Position 200, the 9th of a request of 16 after 192 cached positions.
fn token() -> Token {
    Token { tokens: 16, t: 200, ctx: 192, cos: vec![0; 128], sin: vec![0; 128], layer0: false }
}

/// One use of every kind, each in a stream of its own.
fn uses() -> Vec<Use> {
    let (r0, r2) = (|g: &str| at(Tree::R0, g), |g: &str| at(Tree::R2, g));
    vec![
        // a cached key row as a K-walk operand of two chains, the other KV head's in its chunk
        r0("k/1/0").words(128 * 50, 128, 0),
        r0("k/1/0").words(128 * 50, 128, 0),
        r0("k/1/1").words(128 * 50, 128, 1),
        // a value of a cached value row, far from them
        r0("v/0/1").values(128 * 191 + 5, 1, 2, 0),
        // the token's hidden state (leaf t - ctx of R1)
        at(Tree::R1, "hidden").values(256 * 8 + 10, 4, 3, 0),
        // FP32: scores of two heads, a tile's state that three rows read, accumulators
        r2("L1/fa2/0/score").values(199, 2, 4, 0),
        r2("L1/fa2/3/score").values(0, 1, 4, 2),
        r2("L1/fa2/2/state").values(2 * 2, 2, 5, 0),
        r2("L1/fa2/2/state").values(2 * 2, 2, 5, 0),
        r2("L1/fa2/2/state").values(2 * 2, 2, 5, 0),
        r2("L0/fa2/1/acc").values(128 * 5, 4, 6, 0),
        // soft records: record 10's l spans two blocks, record 170's two chunks
        r2("L0/fa2/2/soft").values(10, 1, 7, 0).part(Part::P),
        r2("L0/fa2/2/soft").values(170, 1, 7, 1).part(Part::P),
        r2("L0/fa2/2/soft").values(10, 1, 8, 0).part(Part::L),
        r2("L0/fa2/2/soft").values(170, 1, 8, 1).part(Part::L),
        // W: a matrix row as words, a vector's values
        at(Tree::W, "L0/q.w").words(256 * 7, 256, 9),
        at(Tree::W, "L1/k_norm.w").values(0, 128, 10, 0),
    ]
}

/// Sends one bus message per row, (stream, index, value), the value in the trace: what an
/// operation's AIR sends of the uses.
#[derive(Clone, Debug)]
struct SendAir {
    keys: Vec<(usize, usize)>,
}

impl SendAir {
    fn height(&self) -> usize {
        self.keys.len().max(MIN_HEIGHT).next_power_of_two()
    }
}

impl<F: Field> BaseAir<F> for SendAir {
    fn width(&self) -> usize {
        1
    }

    fn preprocessed_width(&self) -> usize {
        3
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(3 * self.height());
        for (row, &(stream, index)) in values.chunks_mut(3).zip(&self.keys) {
            row.copy_from_slice(&[F::ONE, F::from_usize(stream), F::from_usize(index)]);
        }
        Some(RowMajorMatrix::new(values, 3))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: InteractionBuilder> Air<AB> for SendAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let value = builder.main().current_slice()[0];
        let pre: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        BUS.send(builder, [pre[1].into(), pre[2].into(), value.into()], Count::bounded(pre[0].into(), 1));
    }
}

#[derive(Clone, Debug)]
enum TestAir {
    Open(OpenAir),
    Send(SendAir),
}

macro_rules! each_air {
    ($self:expr, $a:ident => $e:expr) => {
        match $self {
            TestAir::Open($a) => $e,
            TestAir::Send($a) => $e,
        }
    };
}

impl<F: Field> BaseAir<F> for TestAir {
    fn width(&self) -> usize {
        each_air!(self, a => BaseAir::<F>::width(a))
    }

    fn preprocessed_width(&self) -> usize {
        each_air!(self, a => BaseAir::<F>::preprocessed_width(a))
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        each_air!(self, a => a.preprocessed_trace())
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        each_air!(self, a => BaseAir::<F>::main_next_row_columns(a))
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        each_air!(self, a => BaseAir::<F>::preprocessed_next_row_columns(a))
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        each_air!(self, a => BaseAir::<F>::max_constraint_degree(a))
    }
}

impl<AB: InteractionBuilder> Air<AB> for TestAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        each_air!(self, a => a.eval(builder))
    }
}

/// The bus messages of the uses, from the committed bytes: per value its halves (`On::Values`)
/// or per pair of BF16 values its word (`On::Words`).
fn sends(data: &Data, uses: &[Use]) -> Vec<((usize, usize), u32)> {
    let mut out = vec![];
    for u in uses {
        let layout = data.layouts.get(u.tree).unwrap();
        let e = layout.entry(&u.group).unwrap();
        let half = |i: usize, h: usize| {
            let (m, b) = layout.locate(&u.group, e, u.first + i);
            let b = b + 2 * h + if u.part == Part::L { 2 } else { 0 };
            u32::from(u16::from_le_bytes([data.messages[&m][b], data.messages[&m][b + 1]]))
        };
        let halves = if u.part == Part::P { 1 } else { e.group.dtype.bytes() / 2 - usize::from(u.part == Part::L) };
        for i in 0..u.count {
            match u.on {
                On::Values { stream, index } => out.extend((0..halves).map(|h| ((stream, halves * (index + i) + h), half(i, h)))),
                On::Words { stream } if i % 2 == 0 => out.push(((stream, i / 2), half(i, 0) << 16 | half(i + 1, 0))),
                On::Words { .. } | On::Indexed => {}
            }
        }
    }
    out
}

struct Setup {
    layouts: Layouts,
    data: Data,
    roots: Roots,
    opened: Opened,
}

fn setup(uses: &[Use]) -> Setup {
    let layouts = Layouts::new(&DIMS, &token());
    let data = Data::random(layouts.clone(), uses);
    let c = commit(&data);
    Setup { layouts, roots: c.roots(), opened: c.opened(), data }
}

/// The failing rows of the openings and of the sender, and whether the bus balances; none
/// if the openings cannot be built.
fn check(s: &Setup, uses: &[Use], sent: &[((usize, usize), u32)]) -> Option<(Vec<Vec<usize>>, bool)> {
    let plan = Plan::new(&s.layouts, uses).unwrap();
    let (open, compressions) = plan.open(&s.layouts, &s.roots, &s.opened).ok()?;
    let send = SendAir { keys: sent.iter().map(|s| s.0).collect() };
    let mut values = Val::zero_vec(send.height());
    for (v, s) in values.iter_mut().zip(sent) {
        *v = Val::from_u32(s.1);
    }
    let traces = vec![open.trace(compressions), RowMajorMatrix::new(values, 1)];
    Some(stark::check_batch(&[TestAir::Open(open), TestAir::Send(send)], traces, &[vec![], vec![]]))
}

/// The openings fail, a constraint fails, or the bus does not balance.
fn rejected(check: Option<(Vec<Vec<usize>>, bool)>) -> bool {
    check.is_none_or(|(rows, balanced)| !balanced || rows.iter().any(|r| !r.is_empty()))
}

#[test]
fn every_kind_of_use() {
    let (uses, s) = (uses(), setup(&uses()));
    let sent = sends(&s.data, &uses);
    assert_eq!(check(&s, &uses, &sent), Some((vec![vec![], vec![]], true)));
    let plan = Plan::new(&s.layouts, &uses).unwrap();
    assert_eq!(plan.trees().collect::<Vec<_>>(), [Tree::W, Tree::R1, Tree::R0, Tree::R2]);

    // the values as an operation's trace reads them: FP32 score 200, and l of soft record
    // 170 across two chunks (bytes 1022..1026 of its group)
    let group = |g: &str| &s.data.messages[&Msg::Values(Tree::R2, g.into())];
    let le = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
    assert_eq!(plan::read(&s.layouts, &s.opened, &uses[5]).unwrap()[1], le(&group("L1/fa2/0/score")[800..804]));
    assert_eq!(plan::read(&s.layouts, &s.opened, &uses[14]).unwrap(), [le(&group("L0/fa2/2/soft")[1022..1026])]);

    // a sent value the commitment does not hold
    let mut bad = sent.clone();
    bad[100].1 ^= 1;
    assert!(rejected(check(&s, &uses, &bad)));
    // a value that three rows consume, sent twice
    let state = sent.iter().position(|x| x.0 == (5, 0)).unwrap();
    let mut bad = sent.clone();
    bad.remove(state);
    assert!(rejected(check(&s, &uses, &bad)));
    // or sent three times, the openings receiving it once
    assert!(rejected(check(&s, &[&uses[..8], &uses[10..]].concat(), &sent)));
}

#[test]
fn tampered_openings() {
    let (uses, s) = (uses(), setup(&uses()));
    let sent = sends(&s.data, &uses);
    // another byte in a chunk of each commitment, sent as the chunk has it: its root fails
    for (tree, group, v) in [(Tree::R0, "k/1/0", 128 * 50 + 3), (Tree::R1, "hidden", 256 * 8 + 11), (Tree::R2, "L1/fa2/2/state", 5), (Tree::W, "L0/q.w", 256 * 7 + 200)] {
        let mut data = s.data.clone();
        data.flip(&at(tree, group).values(v, 1, 0, 0), 0);
        let c = commit(&data);
        let bad = Setup { layouts: s.layouts.clone(), roots: s.roots.clone(), opened: c.opened(), data };
        let checked = check(&bad, &uses, &sends(&bad.data, &uses));
        assert!(matches!(&checked, Some((rows, true)) if !rows[0].is_empty()), "{tree}: {checked:?}");
    }
    // a key that is not the committed one
    for tree in Tree::ALL {
        let mut bad = Setup { layouts: s.layouts.clone(), data: s.data.clone(), roots: s.roots.clone(), opened: s.opened.clone() };
        bad.opened.keys.get_mut(&tree).unwrap()[0] ^= 1;
        assert!(rejected(check(&bad, &uses, &sent)), "{tree}");
    }
}

/// Uses in one chunk share it; chunks of one message share the nodes above them.
#[test]
fn shared_chunks_and_paths() {
    let s = setup(&uses());
    let compressions = |uses: &[Use]| Plan::new(&s.layouts, uses).unwrap().open(&s.layouts, &s.roots, &s.opened).unwrap().1.len();
    let k = |h: usize, n: usize| at(Tree::R0, format!("k/1/{h}")).words(128 * n, 128, 2 * n + h);
    // both KV heads of a position: one chunk
    assert_eq!(compressions(&[k(0, 50), k(1, 50)]), compressions(&[k(0, 50)]));
    // positions 50 and 191: one key, the root and the nodes above where their paths meet
    let (one, other, both) = (compressions(&[k(0, 50)]), compressions(&[k(0, 191)]), compressions(&[k(0, 50), k(0, 191)]));
    assert!(both < one + other - 2, "{one} + {other} vs {both}");
    // a value named as two
    let u = at(Tree::R2, "L1/fa2/0/score").values(3, 1, 0, 0);
    assert!(Plan::new(&s.layouts, &[u.clone(), Use { on: On::Values { stream: 1, index: 0 }, ..u }]).is_err());
}

/// A name is one value: two values under one stream and index (two rows sending it could
/// swap them), words of a block that are not its stream's consecutive words, and a half of
/// a word received whole are mistakes of the operation's table.
#[test]
fn one_value_per_name() {
    let layouts = Layouts::new(&DIMS, &token());
    let (score, q) = (at(Tree::R2, "L1/fa2/0/score"), at(Tree::W, "L0/q.w"));
    let row = q.words(256 * 7, 256, 9);
    assert!(Plan::new(&layouts, &[row.clone(), score.values(3, 2, 0, 0), score.values(3, 1, 0, 0)]).is_ok());
    for (what, uses) in [
        ("two values, one name", vec![score.values(3, 1, 0, 0), score.values(4, 1, 0, 0)]),
        ("an FP32 value's halves named as another's", vec![score.values(3, 2, 0, 0), score.values(4, 1, 0, 0)]),
        ("a word and a half, one name", vec![row.clone(), at(Tree::R2, "L0/fa2/1/acc").values(0, 1, 9, 0)]),
        ("a stream starting inside a block", vec![q.words(256 * 7 + 2, 30, 11)]),
        ("two streams in a block", vec![q.words(256 * 7, 4, 12), q.words(256 * 7 + 4, 2, 13)]),
        ("a half of a word received whole", vec![row, q.values(256 * 7 + 1, 1, 14, 0)]),
    ] {
        assert!(Plan::new(&layouts, &uses).is_err(), "{what}");
    }
}

/// The row of a matrix at a private index (`On::Indexed`): of one matrix of W, none of whose
/// other rows the openings open, the whole row (the AIR that opens it sends all of it), under
/// W's key.
#[test]
fn indexed_row() {
    let layouts = Layouts::new(&DIMS, &token());
    let (embed, q) = (at(Tree::W, "embed.w"), at(Tree::W, "L0/q.w"));
    let plan = Plan::new(&layouts, &[embed.indexed(256)]).unwrap();
    assert_eq!((plan.indexed.as_deref(), plan.groups[&Tree::W].len()), (Some("embed.w"), 1));
    assert_eq!(plan.indexed_air(&layouts).map(|a| (a.entries, a.key)), Some((1000, 0)));
    for (what, uses) in [
        ("a row and the private one", vec![embed.words(0, 256, 1), embed.indexed(256)]),
        ("the private row and a row", vec![embed.indexed(256), embed.words(0, 256, 1)]),
        ("two private rows", vec![embed.indexed(256), q.indexed(256)]),
        ("a vector", vec![at(Tree::W, "L1/k_norm.w").indexed(128)]),
        ("past the row", vec![embed.indexed(257)]),
        ("part of the row", vec![embed.indexed(255)]),
        ("the row from value 1", vec![Use { first: 1, ..embed.indexed(255) }]),
    ] {
        assert!(Plan::new(&layouts, &uses).is_err(), "{what}");
    }
}
