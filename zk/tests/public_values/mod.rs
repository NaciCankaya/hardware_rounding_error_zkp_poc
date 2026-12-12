//! Standalone statements for the tests of an operation's AIR before it is wired into the PoC's
//! statements: the values the AIR sends on `hidden::BUS` (stream, index, value) are received
//! by `PublicValues`, whose preprocessed columns hold them. The verifier commits preprocessed
//! columns itself, so a proof is of these values, and is rejected for any others; in the PoC
//! the openings receive them from the commitments instead.

#![allow(dead_code)]

use std::time::{Duration, Instant};

use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::hidden::{BUS, MIN_HEIGHT};
use poc_zk::stark::{self, HIDDEN_FRI, Val};

/// (stream, index, value) of each value, received once.
#[derive(Clone, Debug)]
pub struct PublicValues {
    pub values: Vec<[u64; 3]>,
}

impl PublicValues {
    pub fn height(&self) -> usize {
        self.values.len().max(MIN_HEIGHT).next_power_of_two()
    }

    /// Its main trace: one column of zeros, nothing private.
    pub fn trace(&self) -> RowMajorMatrix<Val> {
        RowMajorMatrix::new(vec![Val::ZERO; self.height()], 1)
    }
}

impl<F: Field> BaseAir<F> for PublicValues {
    fn width(&self) -> usize {
        1
    }

    fn preprocessed_width(&self) -> usize {
        4
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values: Vec<F> = self.values.iter().flat_map(|&[s, i, v]| [s, i, v, 1].map(F::from_u64)).collect();
        values.resize(4 * self.height(), F::ZERO);
        Some(RowMajorMatrix::new(values, 4))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: InteractionBuilder> Air<AB> for PublicValues
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let pre: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        BUS.receive(builder, [pre[0].into(), pre[1].into(), pre[2].into()], Count::bounded(pre[3].into(), 1));
    }
}

/// An operation's AIR, or the values it sends, as one type for a batch.
#[derive(Clone, Debug)]
pub enum WithValues<A> {
    Op(A),
    Values(PublicValues),
}

impl<F: Field, A: BaseAir<F>> BaseAir<F> for WithValues<A> {
    fn width(&self) -> usize {
        match self {
            Self::Op(a) => a.width(),
            Self::Values(v) => BaseAir::<F>::width(v),
        }
    }

    fn preprocessed_width(&self) -> usize {
        match self {
            Self::Op(a) => a.preprocessed_width(),
            Self::Values(v) => BaseAir::<F>::preprocessed_width(v),
        }
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        match self {
            Self::Op(a) => a.preprocessed_trace(),
            Self::Values(v) => v.preprocessed_trace(),
        }
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        match self {
            Self::Op(a) => a.main_next_row_columns(),
            Self::Values(v) => BaseAir::<F>::main_next_row_columns(v),
        }
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        match self {
            Self::Op(a) => a.preprocessed_next_row_columns(),
            Self::Values(v) => BaseAir::<F>::preprocessed_next_row_columns(v),
        }
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        match self {
            Self::Op(a) => a.max_constraint_degree(),
            Self::Values(v) => BaseAir::<F>::max_constraint_degree(v),
        }
    }
}

impl<AB: InteractionBuilder, A: Air<AB>> Air<AB> for WithValues<A>
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        match self {
            Self::Op(a) => a.eval(builder),
            Self::Values(v) => v.eval(builder),
        }
    }
}

/// The statement: `op` and the public values it must send.
pub fn statement<A>(op: A, values: Vec<[u64; 3]>) -> [WithValues<A>; 2] {
    [WithValues::Op(op), WithValues::Values(PublicValues { values })]
}

fn values_of<A>(airs: &[WithValues<A>; 2]) -> &PublicValues {
    match &airs[1] {
        WithValues::Values(v) => v,
        WithValues::Op(_) => unreachable!(),
    }
}

/// Whether the statement accepts the operation's trace: per AIR the rows that break a
/// constraint, and whether every bus balances (`stark::check_batch`).
pub fn check<A: stark::CheckAir>(airs: &[WithValues<A>; 2], trace: RowMajorMatrix<Val>) -> (Vec<Vec<usize>>, bool)
where
    WithValues<A>: stark::CheckAir,
{
    let values = values_of(airs).trace();
    stark::check_batch(airs, vec![trace, values], &[vec![], vec![]])
}

pub fn accepted<A: stark::CheckAir>(airs: &[WithValues<A>; 2], trace: RowMajorMatrix<Val>) -> bool
where
    WithValues<A>: stark::CheckAir,
{
    check(airs, trace) == (vec![vec![], vec![]], true)
}

/// A proof of the statement with the operation's trace: the proof, its size in bytes and the
/// time to prove.
pub fn prove<A>(airs: &[WithValues<A>; 2], trace: RowMajorMatrix<Val>) -> (stark::HiddenProof, usize, Duration)
where
    WithValues<A>: stark::BatchAir<stark::HidingConfig>,
{
    let config = stark::hiding_config(HIDDEN_FRI);
    let values = values_of(airs).trace();
    let t = Instant::now();
    let proof = stark::prove_hidden_batch(HIDDEN_FRI, &config, airs, vec![trace, values], vec![vec![], vec![]]);
    let took = t.elapsed();
    let bytes = postcard::to_allocvec(&proof).unwrap().len();
    (proof, bytes, took)
}

/// Verifies a proof against the statement; the operation's trace has `height` rows.
pub fn verify<A>(airs: &[WithValues<A>; 2], height: usize, proof: &stark::HiddenProof) -> Result<(), String>
where
    WithValues<A>: stark::BatchAir<stark::HidingConfig>,
{
    let config = stark::hiding_config(HIDDEN_FRI);
    let heights = [height, values_of(airs).height()];
    stark::verify_hidden_batch(HIDDEN_FRI, &config, airs, &heights, vec![vec![], vec![]], proof)
}

/// Proven security (bits) of the statement at its heights.
pub fn security<A>(airs: &[WithValues<A>; 2], height: usize) -> usize
where
    WithValues<A>: stark::BatchAir<stark::HidingConfig>,
{
    let heights = [height, values_of(airs).height()];
    stark::security_hidden_batch(HIDDEN_FRI, airs, &heights).unwrap().0.security_bits()
}
