//! The masks of the lookup terminals (`mask.rs`). A proof publishes one LogUp terminal per AIR,
//! which anyone can recompute from a guess of the AIR's trace with the challenges of the proof's
//! transcript (`stark::terminals`). With the masks, no published terminal is the one of the
//! AIR's trace; without them (masks of zero, a test-only choice), a guess of a SiLU's private
//! input is confirmed by the SiLU table's terminal. A prover cannot leave the masks unbalanced,
//! nor the mask's table out.

mod common;

use common::*;
use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing};
use p3_lookup::Kind;
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::mask::{self, MASK, MASK_KEYS};
use poc_zk::poc::{self, Op, Opened, PocAir, Statement};
use poc_zk::silu::silu;
use poc_zk::stark::{self, Challenge, HIDDEN_FRI, HiddenProof, HidingConfig, Terminals, Val};
use poc_zk::table::{SILU, Table, TableAir, WithTables};

/// One SiLU of layer 3, element `J`: its statement, AIRs, heights and traces, and its input.
const J: usize = 700;

struct Silu {
    st: Statement,
    o: Opened,
    airs: Vec<PocAir>,
    heights: Vec<usize>,
    traces: Vec<RowMajorMatrix<Val>>,
    x: u16,
}

fn one_silu() -> Silu {
    let (st, data, o) = setup(3, Op::Silu(vec![J]));
    let (airs, heights) = st.airs().unwrap();
    let (traces, _) = poc::witness(&st, &o).unwrap();
    Silu { st, o, airs: airs.to_vec(), heights: heights.to_vec(), traces: traces.to_vec(), x: data.r2[0][J] }
}

fn publics(s: &Silu) -> Vec<Vec<Val>> {
    vec![vec![]; s.airs.len()]
}

/// A proof of the SiLU from the traces of every AIR of its batch.
fn prove(config: &HidingConfig, s: &Silu, all: Vec<RowMajorMatrix<Val>>) -> HiddenProof {
    stark::prove_batch_traces(HIDDEN_FRI, config, &s.airs, all, publics(s))
}

fn verify(config: &HidingConfig, s: &Silu, proof: &HiddenProof) -> Result<(), String> {
    stark::verify_hidden_batch(HIDDEN_FRI, config, &s.airs, &s.heights, publics(s), proof)
}

fn terminals(config: &HidingConfig, s: &Silu, proof: &HiddenProof) -> Terminals<PocAir> {
    stark::terminals(HIDDEN_FRI, config, &s.airs, &s.heights, publics(s), proof).unwrap()
}

fn published(proof: &HiddenProof) -> Vec<Challenge> {
    proof.lookup_terminals.iter().map(|t| t.expect("every AIR has lookups").0).collect()
}

/// The batch the verifier builds: the SiLU's AIR and the openings, the tables, the mask's
/// table last. Every AIR but the mask's table looks up the `MASK_KEYS` keys, which the mask's
/// table provides.
#[test]
fn every_air_is_masked() {
    let s = one_silu();
    let config = stark::hiding_config(HIDDEN_FRI);
    let proof = poc::prove(HIDDEN_FRI, &config, &s.st, &s.o).unwrap();
    let t = terminals(&config, &s, &proof);
    let n = t.airs.len();
    assert!(matches!(t.airs[n - 1], WithTables::Mask(_)));
    assert!(t.airs[..n - 1].iter().all(|a| !matches!(a, WithTables::Mask(_))));
    assert!(t.airs.iter().any(|a| matches!(a, WithTables::Table(TableAir(Table::Silu)))));
    for (i, lookups) in t.lookups.iter().enumerate() {
        let on_mask: Vec<_> = lookups.iter().filter(|l| l.kind == Kind::Global(MASK.name().into())).collect();
        let tuples: usize = on_mask.iter().map(|l| l.elements.len()).sum();
        assert_eq!(tuples, if i + 1 < n { MASK_KEYS } else { 1 }, "AIR {i}");
        assert!(on_mask.iter().all(|l| l.count_weight == 0), "AIR {i}: the masks are out of the height check");
    }
    // a proof without the mask's table: not the verifier's batch
    let mut cut: HiddenProof = postcard::from_bytes(&postcard::to_allocvec(&proof).unwrap()).unwrap();
    cut.lookup_terminals.pop();
    cut.degree_bits.pop();
    cut.opened_values.instances.pop();
    assert!(verify(&config, &s, &cut).is_err());
    verify(&config, &s, &proof).unwrap();
}

/// With fresh masks no AIR publishes the terminal of its trace, and two proofs of the same
/// witness publish other terminals. With masks of zero, every AIR publishes it: the
/// recomputation is the verifier's.
#[test]
fn terminals_are_masked() {
    let s = one_silu();
    let config = stark::hiding_config(HIDDEN_FRI);
    // the traces of the batch without masks: the AIRs' terminals as they would be published
    let bare = stark::batch_traces(&s.airs, s.traces.clone(), &publics(&s), || mask::ZERO);

    let unmasked = prove(&config, &s, bare.clone());
    verify(&config, &s, &unmasked).unwrap();
    let t = terminals(&config, &s, &unmasked);
    for (i, (p, trace)) in published(&unmasked).into_iter().zip(&bare).enumerate() {
        assert_eq!(Some(p), t.of(i, trace), "AIR {i} without masks");
    }

    let mut proofs = vec![];
    for _ in 0..2 {
        let proof = prove(&config, &s, stark::batch_traces(&s.airs, s.traces.clone(), &publics(&s), mask::fresh));
        verify(&config, &s, &proof).unwrap();
        let t = terminals(&config, &s, &proof);
        let terminals = published(&proof);
        let n = terminals.len();
        for (i, (p, trace)) in terminals.iter().zip(&bare).enumerate().take(n - 1) {
            assert_ne!(Some(*p), t.of(i, trace), "AIR {i} with masks");
        }
        assert_eq!(terminals.iter().copied().sum::<Challenge>(), Challenge::ZERO);
        proofs.push(terminals);
    }
    for (i, (a, b)) in proofs[0].iter().zip(&proofs[1]).enumerate() {
        assert_ne!(a, b, "AIR {i}: the same terminal in two proofs");
    }
    // the prover's own proofs are masked
    let proof = poc::prove(HIDDEN_FRI, &config, &s.st, &s.o).unwrap();
    let t = terminals(&config, &s, &proof);
    let terminals = published(&proof);
    for (i, (p, trace)) in terminals.iter().zip(&bare).enumerate().take(terminals.len() - 1) {
        assert_ne!(Some(*p), t.of(i, trace), "AIR {i} of poc::prove");
    }
}

/// The mask's table's counts are not the sums of the masks: the terminals do not sum to zero.
#[test]
fn unbalanced_masks_rejected() {
    let s = one_silu();
    let config = stark::hiding_config(HIDDEN_FRI);
    let honest = stark::batch_traces(&s.airs, s.traces.clone(), &publics(&s), mask::fresh);
    /// The counts of the mask's table, the last trace: key i on row i, key 0 on the padding rows.
    fn counts(all: &mut [RowMajorMatrix<Val>]) -> &mut Vec<Val> {
        &mut all.last_mut().unwrap().values
    }
    /// Key `from`'s count moved to the first padding row.
    fn moved(all: &mut [RowMajorMatrix<Val>], from: usize) {
        let c = std::mem::take(&mut counts(all)[from]);
        counts(all)[MASK_KEYS] += c;
    }
    type Cheat = fn(&mut [RowMajorMatrix<Val>]);
    let cheats: [(&str, Cheat); 4] = [
        ("one more count of the last key", |all| counts(all)[MASK_KEYS - 1] += Val::ONE),
        ("no counts", |all| counts(all).iter_mut().for_each(|c| *c = Val::ZERO)),
        // a mask that the mask's table does not count: the SiLU AIR's last mask column
        ("an AIR's mask changed", |all| {
            let w = all[0].width;
            all[0].values[w - 1] += Val::ONE;
        }),
        ("the last key's count on a padding row", |all| moved(all, MASK_KEYS - 1)),
    ];
    for (what, cheat) in cheats {
        let mut all = honest.clone();
        cheat(&mut all);
        let err = verify(&config, &s, &prove(&config, &s, all)).unwrap_err();
        assert!(err.contains("TerminalSumNonZero"), "{what}: {err}");
    }
    // key 0's count on a padding row, whose key is 0 too: balanced
    let mut all = honest;
    moved(&mut all, 0);
    verify(&config, &s, &prove(&config, &s, all)).unwrap();
}

/// An element of the challenge field as its coordinates over Goldilocks.
fn coordinates(e: Challenge) -> [Val; MASK_KEYS] {
    e.as_basis_coefficients_slice().try_into().unwrap()
}

/// A basis of the vectors w with w · v = 0 for every v of `vs`: v + span(vs) holds d iff
/// w · (d - v) = 0 for every w of it.
fn annihilator(vs: &[[Val; MASK_KEYS]]) -> Vec<[Val; MASK_KEYS]> {
    let mut m = vs.to_vec();
    let mut pivots = vec![];
    for col in 0..MASK_KEYS {
        let r = pivots.len();
        let Some(p) = (r..m.len()).find(|&i| m[i][col] != Val::ZERO) else { continue };
        m.swap(r, p);
        let inv = m[r][col].inverse();
        m[r].iter_mut().for_each(|x| *x *= inv);
        let pivot = m[r];
        for row in m.iter_mut().enumerate().filter(|(i, _)| *i != r).map(|(_, row)| row) {
            let f = row[col];
            row.iter_mut().zip(pivot).for_each(|(x, p)| *x -= f * p);
        }
        pivots.push(col);
    }
    (0..MASK_KEYS)
        .filter(|c| !pivots.contains(c))
        .map(|free| {
            let mut w = [Val::ZERO; MASK_KEYS];
            w[free] = Val::ONE;
            for (i, &c) in pivots.iter().enumerate() {
                w[c] = -m[i][free];
            }
            w
        })
        .collect()
}

/// The verifier's brute force of the SiLU's private input x from the SiLU table's terminal.
/// The table counts 255 lookups of (0, silu(0)) from the padding rows of the SiLU's AIR, which
/// are public, and one of (x, silu(x)); a candidate is consistent with the proof if the
/// published terminal is the candidate's plus a mask of the first `keys` keys, any
/// multiplicities: if their difference is in the span of 1/(c - i) over Goldilocks, i < `keys`,
/// c the prefix of `MASK`.
///   * Without masks, the brute force finds x and nothing else.
///   * With masks of `MASK_KEYS - 1` keys, as well: the mask is in a proper subspace.
///   * With masks of all `MASK_KEYS` keys, the fractions span the challenge field, and every
///     candidate is consistent. One key fewer leaves none (the masks have the last key too).
#[test]
fn guesses_confirmed_without_masks() {
    let s = one_silu();
    let config = stark::hiding_config(HIDDEN_FRI);
    let candidates = |proof: &HiddenProof, keys: usize| -> Vec<u16> {
        let t = terminals(&config, &s, proof);
        let i = t.airs.iter().position(|a| matches!(a, WithTables::Table(TableAir(Table::Silu)))).unwrap();
        // the table's trace: its counts, and mask columns of zero
        let height = 1 << Table::Silu.log_height();
        let counts = |extra: Option<u16>| {
            let mut values = Val::zero_vec(height * (1 + MASK_KEYS));
            values[0] = Val::from_usize(s.heights[0] - 1);
            if let Some(x) = extra {
                values[(1 + MASK_KEYS) * usize::from(x)] += Val::ONE;
            }
            RowMajorMatrix::new(values, 1 + MASK_KEYS)
        };
        let base = t.of(i, &counts(None)).unwrap();
        // one more lookup of (x, silu(x)) adds -1 / (c - (x β + silu(x))), (c, β) the challenges of
        // the table's lookup on SILU
        let challenges = |bus: &str| {
            let l = t.lookups[i].iter().find(|l| l.kind == Kind::Global(bus.into())).unwrap();
            (t.challenges[i][2 * l.column], t.challenges[i][2 * l.column + 1])
        };
        let (c, beta) = challenges(SILU.name());
        let one_more = |x: u16| -(c - (beta * Val::from_u16(x) + Val::from_u16(silu(x)))).inverse();
        assert_eq!(t.of(i, &counts(Some(1))).unwrap(), base + one_more(1));
        // a mask of key k adds a multiple of 1 / (c - k), c the prefix of MASK
        let (c, _) = challenges(MASK.name());
        let fractions: Vec<_> = (0..keys).map(|k| coordinates((c - Val::from_usize(k)).inverse())).collect();
        let tests = annihilator(&fractions);
        let terminal = proof.lookup_terminals[i].unwrap().0;
        (0..=u16::MAX)
            .filter(|&x| {
                let d = coordinates(terminal - base - one_more(x));
                tests.iter().all(|w| w.iter().zip(&d).map(|(a, b)| *a * *b).sum::<Val>() == Val::ZERO)
            })
            .collect()
    };
    let none = Vec::<u16>::new();
    let bare = stark::batch_traces(&s.airs, s.traces.clone(), &publics(&s), || mask::ZERO);
    assert_eq!(candidates(&prove(&config, &s, bare), 0), vec![s.x]);
    let fewer = stark::batch_traces(&s.airs, s.traces.clone(), &publics(&s), || {
        let mut m = mask::fresh();
        m[MASK_KEYS - 1] = Val::ZERO;
        m
    });
    let fewer = prove(&config, &s, fewer);
    verify(&config, &s, &fewer).unwrap();
    assert_eq!(candidates(&fewer, 0), none);
    assert_eq!(candidates(&fewer, MASK_KEYS - 1), vec![s.x]);
    let masked = poc::prove(HIDDEN_FRI, &config, &s.st, &s.o).unwrap();
    assert_eq!(candidates(&masked, 0), none);
    assert_eq!(candidates(&masked, MASK_KEYS - 1), none);
    assert_eq!(candidates(&masked, MASK_KEYS), (0..=u16::MAX).collect::<Vec<_>>());
}
