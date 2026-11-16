//! Several statements of one challenged token in one proof.
//!
//! A proof costs about 11 MB and the tables' rows whatever it proves, so the statements of a
//! token share proofs: a *bundle* is a list of statements (`poc::Statement`, any operations of
//! any layers), proven by one AIR per statement and one `OpenAir` for all their openings.
//!
//! Statement: every part's statement holds.
//!
//! Each operation's AIR is the one of its own proof, unchanged. What changes is its names on
//! the two buses whose messages start with a name the AIR chooses:
//!   * `hidden::BUS` (stream, index, value): the values an operation reads and writes, which
//!     the openings receive;
//!   * `rmsnorm::BUS` (wire, value): the wires of an RMSNorm's reduction tree.
//!
//! Part k's AIR is evaluated through `Offset`, which adds k · `PART_STREAMS` to the first field
//! of every message on these buses; the openings of part k receive under the same names
//! (`Statement::open_into`). A statement's streams and wires are below `PART_STREAMS`
//! (asserted on its plan; an RMSNorm has 255 wires), so the names of two parts are disjoint
//! and each bus equation splits into the parts' own: part k's messages can only be matched by
//! the openings of part k, exactly as in a proof of that statement alone. Without this, two
//! parts would share names, and the prover could feed one operation with the other's values.
//!
//! The other buses need no names. The lookup tables are public, the same for every part, and
//! each is one AIR of the proof (`table.rs`); the ROM of MUFU.RSQ is in every RMSNorm's own
//! preprocessed columns, with the same entries. The keys and chaining values of the openings
//! stay inside `OpenAir`, where rows are named by their index. A key is committed once per
//! proof (`poc::Public`), and every part that opens under it starts from that row.
//!
//! The embedding lookup (`embed.rs`) is the one operation whose AIR uses these too: its rows
//! start from W's key, received on `KEY_BUS` under the key's index in this proof's openings
//! (`Statement::open_into` returns it, and its row counts them), its row's tree is linked on a
//! bus of its own (`embed::LINKS`), and it sends the tensor digest it computes on `CV_BUS` as
//! node `EXTERNAL`, which its part's openings receive at `embed.w`'s entry of W's list. Neither
//! name is a part's, so a bundle holds at most one embedding lookup (`check`): the one
//! `EmbedAir` of the proof is the only one to send on `LINKS` and on node `EXTERNAL`, and its
//! part's openings the only ones to receive `EXTERNAL`. A token has one lookup, and its batches
//! are one bundle's at most.
//!
//! The parts do not share openings yet: a tensor that two parts read is opened twice. Sharing
//! them needs one name per tensor value, whichever operation reads it.

use p3_air::{Air, AirBuilder, BaseAir};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::b3tree::Compression;
use crate::blake3_open::{Builder, OpenAir};
use crate::poc::{self, Error, Op, Opened, PART_STREAMS, PocAir, Public, Statement};
use crate::stark::{self, FriChoice, HiddenProof, HidingConfig, Val};
use crate::{hidden, rmsnorm};

/// The buses whose messages start with a name of the AIR's own: a stream, a wire.
fn named(bus: &str) -> bool {
    bus == hidden::BUS.name() || bus == rmsnorm::BUS.name()
}

/// A builder that adds `base` to the first field of every message on the named buses, and is
/// `inner` in everything else.
pub struct Offset<'a, AB: AirBuilder> {
    inner: &'a mut AB,
    base: u64,
}

impl<AB: AirBuilder> AirBuilder for Offset<'_, AB> {
    type F = AB::F;
    type Expr = AB::Expr;
    type Var = AB::Var;
    type PreprocessedWindow = AB::PreprocessedWindow;
    type MainWindow = AB::MainWindow;
    type PublicVar = AB::PublicVar;
    type PeriodicVar = AB::PeriodicVar;

    fn main(&self) -> Self::MainWindow {
        self.inner.main()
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

impl<AB: InteractionBuilder> InteractionBuilder for Offset<'_, AB> {
    fn push_interaction<E: Into<Self::Expr>>(&mut self, bus_name: &str, fields: impl IntoIterator<Item = E>, count: impl Into<Count<Self::Expr>>) {
        let mut fields: Vec<AB::Expr> = fields.into_iter().map(Into::into).collect();
        if named(bus_name) {
            fields[0] = fields[0].clone() + AB::Expr::from_u64(self.base);
        }
        self.inner.push_interaction(bus_name, fields, count);
    }

    fn push_local_interaction(&mut self, tuples: impl IntoIterator<Item = (Vec<Self::Expr>, Count<Self::Expr>)>) {
        self.inner.push_local_interaction(tuples);
    }

    fn push_exclusive_interaction(&mut self, bus_name: &str, branches: impl IntoIterator<Item = (Self::Expr, Count<Self::Expr>, Vec<Self::Expr>)>) {
        assert!(!named(bus_name), "no exclusive messages on a named bus");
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

/// An AIR of a bundle: a part's operation with the start of its names, or the openings (no
/// start: they receive under the names of every part).
#[derive(Clone, Debug)]
pub struct Member {
    pub air: PocAir,
    pub base: Option<u64>,
}

impl<F: Field> BaseAir<F> for Member {
    fn width(&self) -> usize {
        BaseAir::<F>::width(&self.air)
    }

    fn preprocessed_width(&self) -> usize {
        BaseAir::<F>::preprocessed_width(&self.air)
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        self.air.preprocessed_trace()
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        BaseAir::<F>::main_next_row_columns(&self.air)
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        BaseAir::<F>::preprocessed_next_row_columns(&self.air)
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        BaseAir::<F>::max_constraint_degree(&self.air)
    }
}

impl<AB: InteractionBuilder> Air<AB> for Member
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        match self.base {
            None => self.air.eval(builder),
            Some(base) => self.air.eval(&mut Offset { inner: builder, base }),
        }
    }
}

/// Statements proven together, in this order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bundle {
    pub parts: Vec<Statement>,
}

impl Bundle {
    /// The start of part k's names.
    pub fn base(k: usize) -> usize {
        k * PART_STREAMS
    }

    /// "part k (layer, operation): ", for a bundle of more than one part.
    fn label(&self, k: usize) -> String {
        if self.parts.len() == 1 { String::new() } else { format!("part {k} (L{} {}): ", self.parts[k].layer, self.parts[k].op.name()) }
    }

    pub fn check(&self) -> Result<(), Error> {
        if self.parts.is_empty() {
            return Err(Error::Statement("a bundle of no statements".into()));
        }
        if self.parts.iter().filter(|st| st.op == Op::Embed).count() > 1 {
            return Err(Error::Statement("a bundle of two embedding lookups".into()));
        }
        self.parts.iter().enumerate().try_for_each(|(k, st)| st.check().map_err(|e| e.within(&self.label(k))))
    }

    /// The verifier's openings: dummies of the same lengths.
    pub fn dummies(&self) -> Vec<Opened> {
        self.parts.iter().map(Statement::dummy).collect()
    }

    /// The openings of every part, their compressions for `opened`, the public rows, and per
    /// part the index of W's key if its operation's AIR starts from it.
    fn openings(&self, opened: &[Opened]) -> Result<(OpenAir, Vec<Compression>, Public, Vec<Option<usize>>), Error> {
        if opened.len() != self.parts.len() {
            return Err(Error::Opening(format!("openings of {} statements for a bundle of {}", opened.len(), self.parts.len())));
        }
        let (mut b, mut public) = (Builder::default(), Public::default());
        let mut keys = Vec::with_capacity(self.parts.len());
        for (k, (st, o)) in self.parts.iter().zip(opened).enumerate() {
            keys.push(st.open_into(&mut b, &mut public, o, Self::base(k), &self.label(k))?);
        }
        let (open, compressions) = b.finish();
        Ok((open, compressions, public, keys))
    }

    /// The compressions of the bundle's openings: the rows of its `OpenAir` before padding.
    pub fn compressions(&self) -> Result<usize, Error> {
        self.check()?;
        Ok(self.openings(&self.dummies())?.0.steps.len())
    }

    /// [every part's operation, the openings] and their heights.
    pub fn airs(&self) -> Result<(Vec<Member>, Vec<usize>), Error> {
        self.check()?;
        let (open, _, _, keys) = self.openings(&self.dummies())?;
        let mut airs: Vec<Member> = self.parts.iter().zip(keys).enumerate().map(|(k, (st, key))| Member { air: st.op_air(key), base: Some(Self::base(k) as u64) }).collect();
        airs.push(Member { air: PocAir::Open(open), base: None });
        let heights = airs.iter().map(|a| a.air.height()).collect();
        Ok((airs, heights))
    }

    /// The traces of the bundle's AIRs, without the prover's checks of `witness`: what a
    /// prover that ignores them could prove from. The AIRs reject them unless those hold.
    pub fn traces(&self, opened: &[Opened]) -> Result<Vec<RowMajorMatrix<Val>>, Error> {
        self.check()?;
        let (open, compressions, ..) = self.openings(opened)?;
        let mut traces = self.parts.iter().zip(opened).map(|(st, o)| Ok(st.op_trace(o)?.0)).collect::<Result<Vec<_>, Error>>()?;
        traces.push(open.trace(compressions));
        Ok(traces)
    }

    /// The traces of the bundle's AIRs and the number of compressions. Fails unless every
    /// part's committed outputs are what its operation computes, and the openings hash to the
    /// public roots under keys that match the key commitments.
    pub fn witness(&self, opened: &[Opened]) -> Result<(Vec<RowMajorMatrix<Val>>, usize), Error> {
        let (mut traces, open, compressions) = self.checked(opened)?;
        let n = compressions.len();
        traces.push(open.trace(compressions));
        Ok((traces, n))
    }

    /// The checks of `witness` without the trace of the openings: the number of compressions.
    pub fn precheck(&self, opened: &[Opened]) -> Result<usize, Error> {
        Ok(self.checked(opened)?.2.len())
    }

    /// The parts' traces and the openings, with the prover's checks.
    fn checked(&self, opened: &[Opened]) -> Result<(Vec<RowMajorMatrix<Val>>, OpenAir, Vec<Compression>), Error> {
        self.check()?;
        let (open, compressions, public, _) = self.openings(opened)?;
        let mut traces = Vec::with_capacity(self.parts.len() + 1);
        for (k, (st, o)) in self.parts.iter().zip(opened).enumerate() {
            let (trace, relation) = st.op_trace(o).map_err(|e| e.within(&self.label(k)))?;
            relation.map_err(|e| e.within(&self.label(k)))?;
            traces.push(trace);
        }
        poc::check_public(&open, &compressions, &public)?;
        Ok((traces, open, compressions))
    }
}

pub fn prove(f: FriChoice, config: &HidingConfig, bundle: &Bundle, opened: &[Opened]) -> Result<HiddenProof, Error> {
    let (traces, _) = bundle.witness(opened)?;
    let (airs, _) = bundle.airs()?;
    let publics = vec![vec![]; airs.len()];
    Ok(stark::prove_hidden_batch(f, config, &airs, traces, publics))
}

pub fn verify(f: FriChoice, config: &HidingConfig, bundle: &Bundle, proof: &HiddenProof) -> Result<(), Error> {
    let (airs, heights) = bundle.airs()?;
    stark::verify_hidden_batch(f, config, &airs, &heights, vec![vec![]; airs.len()], proof).map_err(Error::Proof)
}
