//! The binding of a sequence's token ids to the client's commitment T of them (`bind.rs`): the
//! statement holds and is proven for a prefill request and for a generated sequence (one more
//! token id than positions), against real commitments (`common`); it is rejected when a word
//! of T, padding included, differs from R1's, when T is opened under another key or against
//! another root, and when the proof is checked against another T.

mod common;

use common::*;
use poc_zk::poc::{self, Column, Error, Op, Opened, Statement};
use p3_field::PrimeCharacteristicRing;
use poc_zk::stark::{self, HIDDEN_FRI};

/// A prefill request of 500 tokens (2 chunks of ids), and sequence 3 of the decode tests'
/// batch: 1874 positions, 1875 token ids (8 chunks).
fn cases() -> Vec<Statement> {
    let column = Column { rows: 4, ids: 1875, head: true, kv_split: None };
    vec![blank(0, Op::Tokens, 500, 0, 0), Statement { column: Some(column), ..blank(0, Op::Tokens, 1874, 0, 0) }]
}

fn check(st: &Statement, o: &Opened) -> (Vec<Vec<usize>>, bool) {
    let traces = poc::traces(st, o).unwrap();
    stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]])
}

fn rejected(st: &Statement, o: &Opened) -> bool {
    let Ok(traces) = poc::traces(st, o) else { return true };
    let (rows, balanced) = stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]]);
    rows.iter().any(|r| !r.is_empty()) || !balanced
}

/// The statement and openings of `data` with T committing `t` instead of R1's token section.
fn with_t(st: &Statement, data: &Data, t: Vec<u8>) -> (Statement, Opened) {
    let mut c = commit(st, data);
    c.t = Some(FlatCommit { tree: "T", key: key(T_KEY), msg: Tree::new(&key(T_KEY), t) });
    let st = with_roots(st, &c);
    let o = poc_zk::job::opened(&st, &parse(&openings(&st, &c))).unwrap();
    (st, o)
}

#[test]
fn binding_holds_and_is_proven() {
    let config = stark::hiding_config(HIDDEN_FRI);
    for blank in cases() {
        let (st, _, o) = setup_st(&blank);
        assert_eq!(check(&st, &o), (vec![vec![], vec![]], true));
        assert_eq!(st.token_flat(), Some(st.dims.flat_hidden(st.ids())));
        assert!(st.tensors().is_empty() && st.weights().is_none());
        let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
        poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
        // the proof is not one of another T, nor of another R1
        assert!(poc::verify(HIDDEN_FRI, &config, &Statement { t_root: st.r1_root, ..st.clone() }, &proof).is_err());
        assert!(poc::verify(HIDDEN_FRI, &config, &Statement { r1_root: st.t_root, ..st.clone() }, &proof).is_err());
        println!("{} token ids: holds and is proven", st.ids());
    }
}

#[test]
fn other_token_ids_rejected() {
    for blank in cases() {
        let st = blank.clone();
        let data = data(&st);
        let n = st.token_flat().unwrap();
        // one bit of a token id, of the last id, and of the padding after the ids
        for at in [4 * 7, 4 * (st.ids() - 1) + 3, n - 1] {
            let mut t = data.r1[..n].to_vec();
            t[at] ^= 1;
            let (own, o) = with_t(&st, &data, t);
            assert!(matches!(poc::witness(&own, &o), Err(Error::Relation(_))), "byte {at}");
            assert!(rejected(&own, &o), "byte {at}");
        }
        // T under another key than the statement's commitment names
        let mut c = commit(&st, &data);
        c.t = Some(FlatCommit { tree: "T", key: key(T_KEY + 1), msg: Tree::new(&key(T_KEY + 1), data.r1[..n].to_vec()) });
        let own = with_roots(&st, &c);
        let o = poc_zk::job::opened(&own, &parse(&openings(&own, &c))).unwrap();
        assert!(matches!(poc::witness(&own, &o), Err(Error::Opening(_))) && rejected(&own, &o), "another key");
        // T's root from another sequence's ids
        let (_, o) = with_t(&st, &data, data.r1[..n].to_vec());
        let other = with_roots(&st, &commit(&st, &data_with(&st, 1)));
        assert!(matches!(poc::witness(&other, &o), Err(Error::Opening(_))), "another root");
        // the honest openings with a word of the binding's trace changed: neither R1's nor T's
        let (st, _, o) = setup_st(&blank);
        let mut traces = poc::traces(&st, &o).unwrap();
        traces[0].values[7] += poc_zk::stark::Val::ONE;
        assert!(!stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]]).1, "a trace word");
    }
}
