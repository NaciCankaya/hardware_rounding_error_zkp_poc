//! Masks of the lookup terminals.
//!
//! A batch proof publishes one LogUp terminal per AIR with lookups (p3-batch-stark's
//! `BatchProof::lookup_terminals`; the verifier checks that they sum to zero): Σ m / (α' − fp(t))
//! over the AIR's messages t with multiplicities m, where α' (the bus's prefix) and the
//! fingerprint's β are public challenges. A table's terminal is a function of how often each
//! entry is looked up, and an operation's of the values it sends: in a small statement a few
//! private values (one SiLU: its input), so anyone could test guesses of them against it.
//!
//! So every AIR of a batch, the statement's and the tables, also looks up the K = `MASK_KEYS`
//! keys 0 .. K−1 of a bus of their own, `MASK` (K = 5, the degree of the challenge field over
//! Goldilocks), key i with a multiplicity r_i that the prover draws uniformly at random per AIR
//! and proof (`fresh`). The r_i are K columns after the AIR's own (`eval`), in the first row,
//! zeros below (`with_columns`); the keys are constants, so any rows would do. The AIR's
//! terminal gains Σ_i r_i / (c − i), c the bus's prefix, and the K values 1/(c − i) are
//! linearly independent over the base field unless c is in it: a relation would make c a root
//! of Σ_i λ_i Π_{j≠i} (c − j), a polynomial of degree below K that is not zero (at c = i it is
//! λ_i Π_{j≠i} (i − j)), and c, if not in the base field, has degree K over it (K is prime). c
//! is in the base field with probability 2^-256. So the r_i make the terminal a uniform element
//! of the challenge field, whatever else it sums; with fewer keys it would stay in a proper
//! subspace, where a guess is still confirmed (`tests/mask.rs`). `MaskAir` provides the keys,
//! key i's count the sum of every AIR's r_i, so the bus balances; its terminal is then minus
//! the sum of the others, and tells nothing they do not.
//!
//! Soundness is unchanged: `MASK` carries only the K keys, constants in every AIR that looks
//! them up and preprocessed in `MaskAir`, so no other value can be balanced by a mask; buses
//! are separated in the fingerprint, and the masks are in the main trace, committed before the
//! challenges are drawn. Nothing constrains the multiplicities, and nothing needs to: whatever
//! they are, the bus says nothing but that the keys are `MaskAir`'s. They are any field
//! elements, so no bound holds for them, and they stay out of the height check
//! Σ weight · height < p of LogUp's counts (weight 0, as the counts a table provides): that
//! check keeps the counts of the other buses from wrapping, and this bus's balance proves
//! nothing that a wrap could break.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder, LookupBus};
use p3_matrix::Matrix;
use p3_matrix::dense::RowMajorMatrix;
use rand::RngExt;
use rand::rngs::StdRng;

use crate::stark::{Challenge, Val};

pub const MASK: LookupBus<'static> = LookupBus::new("terminal mask");

/// The keys of `MASK`, and an AIR's mask columns: the degree of the challenge field.
pub const MASK_KEYS: usize = <Challenge as BasedVectorSpace<Val>>::DIMENSION;

/// The multiplicities of one AIR's lookups on `MASK`.
pub type Mask = [Val; MASK_KEYS];

/// Rows of `MaskAir`: the fewest of a table (`table.rs`).
const MASK_LOG_HEIGHT: usize = 8;

/// One AIR's mask: uniformly random, from the OS (as the hiding PCS's randomness).
pub fn fresh() -> Mask {
    let mut rng: StdRng = rand::make_rng();
    core::array::from_fn(|_| rng.random())
}

/// The mask of a trace that has none: its terminal as without the mask (tests).
pub const ZERO: Mask = [Val::ZERO; MASK_KEYS];

/// Looks up the keys of `MASK`, key i with multiplicity column `at + i`: any field element, so
/// of weight 0 in the height check, as a table's counts (`Count::provided`; above).
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, at: usize) {
    let row: Vec<AB::Var> = builder.main().current_slice()[at..at + MASK_KEYS].to_vec();
    for (i, m) in row.into_iter().enumerate() {
        MASK.lookup_key(builder, [AB::Expr::from_usize(i)], Count::provided(m.into()));
    }
}

/// `trace` with the mask columns after its own: `mask` in the first row, zeros below.
pub fn with_columns(trace: RowMajorMatrix<Val>, mask: &Mask) -> RowMajorMatrix<Val> {
    let w = trace.width();
    let mut values = Vec::with_capacity(trace.height() * (w + MASK_KEYS));
    for (r, row) in trace.values.chunks_exact(w).enumerate() {
        values.extend_from_slice(row);
        values.extend_from_slice(if r == 0 { mask } else { &ZERO });
    }
    RowMajorMatrix::new(values, w + MASK_KEYS)
}

/// The keys of `MASK`, one per row, padded with copies of the first; a column of counts.
#[derive(Clone, Copy, Debug)]
pub struct MaskAir;

impl MaskAir {
    pub fn log_height(&self) -> usize {
        MASK_LOG_HEIGHT
    }

    /// The trace for the masks of every other AIR of a batch: key i is looked up Σ r_i times.
    pub fn trace(&self, masks: &[Mask]) -> RowMajorMatrix<Val> {
        let mut counts = Val::zero_vec(1 << MASK_LOG_HEIGHT);
        for m in masks {
            for (c, r) in counts.iter_mut().zip(m) {
                *c += *r;
            }
        }
        RowMajorMatrix::new(counts, 1)
    }
}

impl<F: Field> BaseAir<F> for MaskAir {
    fn width(&self) -> usize {
        1
    }

    fn preprocessed_width(&self) -> usize {
        1
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let keys = (0..1 << MASK_LOG_HEIGHT).map(|r| if r < MASK_KEYS { F::from_usize(r) } else { F::ZERO }).collect();
        Some(RowMajorMatrix::new(keys, 1))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: InteractionBuilder> Air<AB> for MaskAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let key = builder.preprocessed().current_slice()[0];
        let count = builder.main().current_slice()[0];
        MASK.table_entry(builder, [key], count);
    }
}

// ---------------------------------------------------------------- an AIR without its masks

/// The builder of a masked AIR (`table::WithTables`), seen with the AIR's own main columns:
/// the first `width`, without the mask columns after them.
pub struct Own<'a, AB: AirBuilder> {
    inner: &'a mut AB,
    width: usize,
}

impl<'a, AB: AirBuilder> Own<'a, AB> {
    pub fn new(inner: &'a mut AB, width: usize) -> Self {
        Self { inner, width }
    }
}

/// The first columns of a window.
#[derive(Clone)]
pub struct OwnWindow<W> {
    window: W,
    width: usize,
}

impl<T, W: WindowAccess<T>> WindowAccess<T> for OwnWindow<W> {
    fn current_slice(&self) -> &[T] {
        &self.window.current_slice()[..self.width]
    }

    fn next_slice(&self) -> &[T] {
        &self.window.next_slice()[..self.width]
    }
}

impl<AB: AirBuilder> AirBuilder for Own<'_, AB> {
    type F = AB::F;
    type Expr = AB::Expr;
    type Var = AB::Var;
    type PreprocessedWindow = AB::PreprocessedWindow;
    type MainWindow = OwnWindow<AB::MainWindow>;
    type PublicVar = AB::PublicVar;
    type PeriodicVar = AB::PeriodicVar;

    const WINDOW: usize = AB::WINDOW;

    fn main(&self) -> Self::MainWindow {
        OwnWindow { window: self.inner.main(), width: self.width }
    }

    fn preprocessed(&self) -> &Self::PreprocessedWindow {
        self.inner.preprocessed()
    }

    fn is_first_row(&self) -> Self::Expr {
        self.inner.is_first_row()
    }

    fn is_last_row(&self) -> Self::Expr {
        self.inner.is_last_row()
    }

    fn is_transition(&self) -> Self::Expr {
        self.inner.is_transition()
    }

    fn is_transition_window(&self, size: usize) -> Self::Expr {
        self.inner.is_transition_window(size)
    }

    fn assert_zero<I: Into<Self::Expr>>(&mut self, x: I) {
        self.inner.assert_zero(x);
    }

    fn assert_zeros<const N: usize, I: Into<Self::Expr>>(&mut self, array: [I; N]) {
        self.inner.assert_zeros(array);
    }

    fn public_values(&self) -> &[Self::PublicVar] {
        self.inner.public_values()
    }

    fn periodic_values(&self) -> &[Self::PeriodicVar] {
        self.inner.periodic_values()
    }
}

impl<AB: InteractionBuilder> InteractionBuilder for Own<'_, AB> {
    fn push_interaction<E: Into<Self::Expr>>(&mut self, bus_name: &str, fields: impl IntoIterator<Item = E>, count: impl Into<Count<Self::Expr>>) {
        self.inner.push_interaction(bus_name, fields, count);
    }

    fn push_local_interaction(&mut self, tuples: impl IntoIterator<Item = (Vec<Self::Expr>, Count<Self::Expr>)>) {
        self.inner.push_local_interaction(tuples);
    }

    fn push_exclusive_interaction(&mut self, bus_name: &str, branches: impl IntoIterator<Item = (Self::Expr, Count<Self::Expr>, Vec<Self::Expr>)>) {
        self.inner.push_exclusive_interaction(bus_name, branches);
    }

    fn num_global_interactions(&self) -> usize {
        self.inner.num_global_interactions()
    }

    fn num_local_interactions(&self) -> usize {
        self.inner.num_local_interactions()
    }

    fn num_exclusive_interactions(&self) -> usize {
        self.inner.num_exclusive_interactions()
    }
}
