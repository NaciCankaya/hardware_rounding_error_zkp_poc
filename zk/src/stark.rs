//! STARK configuration: Goldilocks with its degree-5 extension as the challenge field,
//! Keccak-256 Merkle commitments and Fiat-Shamir, FRI, zero-knowledge. Every statement is a
//! p3-batch-stark proof of its AIRs together with the lookup tables of `table.rs` they look
//! up in, every AIR's LogUp terminal masked with randomness that cancels in the batch
//! (`mask.rs`). Security is computed by p3-uni-stark's proven (no-conjecture) analysis,
//! Johnson-bound list decoding.

use p3_air::{Air, BaseAir, DebugConstraintBuilder};
use p3_batch_stark::folder::{ProverConstraintFolderWithLookups, VerifierConstraintFolderWithLookups};
use p3_batch_stark::{BatchProof, ProverData, StarkInstance, prove_batch, verify_batch};
use p3_challenger::{HashChallenger, SerializingChallenger64};
use p3_commit::ExtensionMmcs;
use p3_dft::Radix2DitParallel;
use p3_field::BasedVectorSpace;
use p3_field::extension::BinomialExtensionField;
use p3_fri::{FriParameters, HidingFriPcs};
use p3_goldilocks::Goldilocks;
use p3_keccak::Keccak256Hash;
use p3_lookup::{InteractionSymbolicBuilder, Lookups};
use p3_matrix::Matrix;
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeHidingMmcs;
use p3_symmetric::{CompressionFunctionFromHasher, SerializingHasher};
use p3_uni_stark::{AirLayout, ConjecturedSecurity, OpeningShape, ProvenSecurity, StarkConfig, StarkGenericConfig, StarkSecurityParams};
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::mask::{self, Mask, MaskAir, Own};
use crate::table::{self, Table, WithTables};

pub type Val = Goldilocks;
pub type Challenge = BinomialExtensionField<Val, 5>;

type ByteHash = Keccak256Hash;
type FieldHash = SerializingHasher<ByteHash>;
type Compress = CompressionFunctionFromHasher<ByteHash, 2, 32>;
type Challenger = SerializingChallenger64<Val, HashChallenger<u8, ByteHash, 32>>;
type Dft = Radix2DitParallel<Val>;

// Zero knowledge: Merkle leaves salted with random field elements, and the trace and
// FRI batch masked with random codewords (p3-fri's HidingFriPcs). Both draw from the OS, as
// the masks of the lookup terminals do, which the PCS does not cover (`mask.rs`).
type HidingValMmcs = MerkleTreeHidingMmcs<Val, u8, FieldHash, Compress, StdRng, 2, 32, SALT_ELEMS>;
type HidingChallengeMmcs = ExtensionMmcs<Val, Challenge, HidingValMmcs>;
type HidingPcs = HidingFriPcs<Val, Dft, HidingValMmcs, HidingChallengeMmcs, StdRng>;
pub type HidingConfig = StarkConfig<HidingPcs, Challenge, Challenger>;

/// Random field elements per Merkle leaf: 4 * 63 bits of salt.
pub const SALT_ELEMS: usize = 4;
/// Random codewords of the hiding PCS: at least the extension degree.
pub const NUM_RANDOM_CODEWORDS: usize = 5;

/// Keccak-256 collision resistance.
pub const COLLISION_BITS: usize = 128;

/// FRI parameters that are not fixed below.
#[derive(Clone, Copy, Debug)]
pub struct FriChoice {
    pub log_blowup: usize,
    pub num_queries: usize,
    pub query_pow_bits: usize,
    pub batch_pow_bits: usize,
}

/// Blowup 4 (half the prover's memory of blowup 8), 114 queries and 16 bits of query
/// grinding: 128 bits proven security for every statement at the batch sizes of
/// `poc/zk.py` (`security_hidden_batch`, tests/poc.rs).
pub const HIDDEN_FRI: FriChoice = FriChoice { log_blowup: 2, num_queries: 114, query_pow_bits: 16, batch_pow_bits: 0 };

fn fri_parameters<M>(f: FriChoice, mmcs: M) -> FriParameters<M> {
    FriParameters {
        log_blowup: f.log_blowup,
        log_final_poly_len: 0,
        max_log_arity: 1,
        num_queries: f.num_queries,
        batch_proof_of_work_bits: f.batch_pow_bits,
        commit_proof_of_work_bits: 0,
        query_proof_of_work_bits: f.query_pow_bits,
        mmcs,
    }
}

/// The configuration for proving, with fresh randomness from the OS.
pub fn hiding_config(f: FriChoice) -> HidingConfig {
    hiding_config_from(f, rand::make_rng(), rand::make_rng())
}

/// The configuration that commits the preprocessed (public) columns of a statement. The
/// hiding Merkle tree salts these leaves too, so the salts come from a fixed public seed:
/// prover and verifier then compute the same commitment, which the verifier rebuilds.
fn setup_config(f: FriChoice) -> HidingConfig {
    hiding_config_from(f, StdRng::seed_from_u64(0), StdRng::seed_from_u64(1))
}

fn hiding_config_from(f: FriChoice, mmcs_rng: StdRng, pcs_rng: StdRng) -> HidingConfig {
    let byte_hash = ByteHash {};
    let val_mmcs = HidingValMmcs::new(FieldHash::new(byte_hash), Compress::new(byte_hash), 0, mmcs_rng);
    let fri = fri_parameters(f, HidingChallengeMmcs::new(val_mmcs.clone()));
    let pcs = HidingPcs::new(Dft::default(), val_mmcs, fri, NUM_RANDOM_CODEWORDS, pcs_rng);
    HidingConfig::new(pcs, Challenger::from_hasher(vec![], byte_hash))
}

// ---------------------------------------------------------------- batches with the tables

/// Everything p3-batch-stark needs of an AIR under the configuration `SC`: alone, to count its
/// lookups in the tables, and masked (`WithTables`, which shows it its own columns), to prove.
pub trait BatchAir<SC: StarkGenericConfig>:
    CheckAir
    + for<'a, 'b> Air<Own<'b, DebugConstraintBuilder<'a, Val, Challenge>>>
    + for<'a, 'b> Air<Own<'b, ProverConstraintFolderWithLookups<'a, SC>>>
    + for<'a, 'b> Air<Own<'b, VerifierConstraintFolderWithLookups<'a, SC>>>
{
}

impl<SC: StarkGenericConfig, A> BatchAir<SC> for A where
    A: CheckAir
        + for<'a, 'b> Air<Own<'b, DebugConstraintBuilder<'a, Val, Challenge>>>
        + for<'a, 'b> Air<Own<'b, ProverConstraintFolderWithLookups<'a, SC>>>
        + for<'a, 'b> Air<Own<'b, VerifierConstraintFolderWithLookups<'a, SC>>>
{
}

/// Everything the debug checks of a statement need of an AIR (`check_batch`).
pub trait CheckAir:
    BaseAir<Val>
    + Air<InteractionSymbolicBuilder<Val, Challenge>>
    + for<'a> Air<Own<'a, InteractionSymbolicBuilder<Val, Challenge>>>
    + for<'a> Air<DebugConstraintBuilder<'a, Val>>
    + Clone
    + Sync
{
}

impl<A> CheckAir for A where
    A: BaseAir<Val>
        + Air<InteractionSymbolicBuilder<Val, Challenge>>
        + for<'a> Air<Own<'a, InteractionSymbolicBuilder<Val, Challenge>>>
        + for<'a> Air<DebugConstraintBuilder<'a, Val>>
        + Clone
        + Sync
{
}

/// Lookup budget of the statements: the free one. With zero knowledge at blowup 4, a
/// budget of 5 needs more quotient chunks than the rate allows, and 3 or 4 measured no
/// better than the free budget (hidden K-walk).
const LOOKUP_BUDGET: usize = 0;

/// The lookup budget of every AIR of a batch.
fn budgets<A>(airs: &[WithTables<A>]) -> Vec<usize> {
    airs.iter().map(|a| if matches!(a, WithTables::Air(_)) { LOOKUP_BUDGET } else { 0 }).collect()
}

/// The tables of a batch of `airs`: those they look up in (`table::tables_of`).
fn tables_of<A: Air<InteractionSymbolicBuilder<Val, Challenge>>>(airs: &[A]) -> Vec<Table> {
    table::tables_of::<Val, Challenge, A>(airs)
}

/// The public values of a batch: those of the AIRs, then none for each table and the mask's.
fn with_table_publics(publics: Vec<Vec<Val>>, tables: &[Table]) -> Vec<Vec<Val>> {
    publics.into_iter().chain(tables.iter().map(|_| vec![])).chain([vec![]]).collect()
}

/// The traces of a batch: the AIRs' traces and the tables counting their lookups, each with
/// its mask columns (`mask()` for each, in this order), then the mask's table.
fn with_tables<A>(
    airs: &[A],
    traces: Vec<RowMajorMatrix<Val>>,
    publics: &[Vec<Val>],
    tables: &[Table],
    mut mask: impl FnMut() -> Mask,
) -> Vec<RowMajorMatrix<Val>>
where
    A: Air<InteractionSymbolicBuilder<Val, Challenge>> + for<'a> Air<DebugConstraintBuilder<'a, Val>> + Sync,
{
    let instances: Vec<_> = airs.iter().zip(&traces).zip(publics).map(|((a, t), p)| (a, t, p.as_slice())).collect();
    let counts = table::table_traces::<Val, Challenge, A>(&instances, tables);
    let masks: Vec<Mask> = (0..traces.len() + counts.len()).map(|_| mask()).collect();
    let mut all: Vec<_> = traces.into_iter().chain(counts).zip(&masks).map(|(t, m)| mask::with_columns(t, m)).collect();
    all.push(MaskAir.trace(&masks));
    all
}

/// Log2 of the extended trace heights of a batch (zk doubles them): the AIRs at
/// `heights`, then the tables and the mask's.
fn degree_bits(heights: &[usize], tables: &[Table]) -> Vec<usize> {
    heights
        .iter()
        .map(|h| h.trailing_zeros() as usize)
        .chain(tables.iter().map(|t| t.log_height()))
        .chain([MaskAir.log_height()])
        .map(|h| h + 1)
        .collect()
}

/// The preprocessed commitment and lookup layout of a batch.
fn setup<A: BatchAir<HidingConfig>>(f: FriChoice, airs: &[WithTables<A>], degree_bits: &[usize]) -> Result<ProverData<HidingConfig>, String> {
    ProverData::from_airs_and_degrees_with_lookup_budgets(&setup_config(f), airs, degree_bits, &budgets(airs), f.log_blowup)
        .map_err(|e| format!("{e:?}"))
}

pub type HiddenProof = BatchProof<HidingConfig>;

/// Proves a statement: `airs` on `traces` with their public values, together with the
/// tables they use, zero-knowledge, every terminal masked with fresh randomness (`mask.rs`).
pub fn prove_hidden_batch<A: BatchAir<HidingConfig>>(
    f: FriChoice,
    config: &HidingConfig,
    airs: &[A],
    traces: Vec<RowMajorMatrix<Val>>,
    publics: Vec<Vec<Val>>,
) -> HiddenProof {
    let traces = batch_traces(airs, traces, &publics, mask::fresh);
    prove_batch_traces(f, config, airs, traces, publics)
}

/// The traces a proof of `airs` on `traces` commits: the AIRs' and their tables', each
/// followed by its mask columns with `mask()` (`mask::fresh` for a proof; tests give others),
/// then the mask's table.
pub fn batch_traces<A: CheckAir>(airs: &[A], traces: Vec<RowMajorMatrix<Val>>, publics: &[Vec<Val>], mask: impl FnMut() -> Mask) -> Vec<RowMajorMatrix<Val>> {
    let tables = tables_of(airs);
    with_tables(airs, traces, &with_table_publics(publics.to_vec(), &tables), &tables, mask)
}

/// Proves a statement from the traces of `batch_traces` (no check that the masks balance).
pub fn prove_batch_traces<A: BatchAir<HidingConfig>>(
    f: FriChoice,
    config: &HidingConfig,
    airs: &[A],
    traces: Vec<RowMajorMatrix<Val>>,
    publics: Vec<Vec<Val>>,
) -> HiddenProof {
    let tables = tables_of(airs);
    let publics = with_table_publics(publics, &tables);
    let heights: Vec<usize> = traces[..airs.len()].iter().map(|t| t.height()).collect();
    let all = WithTables::new(airs.iter().cloned(), &tables);
    assert_eq!(traces.len(), all.len(), "the traces of `batch_traces`");
    let prover_data = setup(f, &all, &degree_bits(&heights, &tables)).unwrap();
    let trace_refs: Vec<_> = traces.iter().collect();
    prove_batch(config, &StarkInstance::new_multiple(&all, &trace_refs, &publics), &prover_data).unwrap()
}

/// Verifies a statement: `airs` with traces of `heights` rows and their public values.
/// The caller builds the AIRs, and with them every preprocessed column, from the public
/// statement; the tables, the mask's table and every AIR's lookups of the mask's keys are the
/// verifier's own (`WithTables::new`), so a proof without them is not of this batch.
pub fn verify_hidden_batch<A: BatchAir<HidingConfig>>(
    f: FriChoice,
    config: &HidingConfig,
    airs: &[A],
    heights: &[usize],
    publics: Vec<Vec<Val>>,
    proof: &HiddenProof,
) -> Result<(), String> {
    let tables = tables_of(airs);
    let degree_bits = degree_bits(heights, &tables);
    if proof.degree_bits != degree_bits {
        return Err(format!("proof has degree bits {:?}, expected {degree_bits:?}", proof.degree_bits));
    }
    let all = WithTables::new(airs.iter().cloned(), &tables);
    let common = setup(f, &all, &degree_bits)?.common;
    verify_batch(config, &all, proof, &with_table_publics(publics, &tables), &common).map_err(|e| format!("{e:?}"))
}

/// The lookups of a proof as its verifier sees them: per AIR of the batch (`WithTables::new`:
/// the AIRs, their tables, the mask's table), its lookups as the setup packs them and their
/// challenges, which the verifier draws from the proof's transcript.
pub struct Terminals<A> {
    pub airs: Vec<WithTables<A>>,
    pub publics: Vec<Vec<Val>>,
    pub lookups: Vec<Lookups<Val>>,
    pub challenges: Vec<Vec<Challenge>>,
}

impl<A: BaseAir<Val>> Terminals<A> {
    /// The terminal that AIR `i` of the batch publishes for `trace` (as `batch_traces` gives
    /// it), if it has lookups. Anyone can compute it for a guessed trace: the masks hide it.
    pub fn of(&self, i: usize, trace: &RowMajorMatrix<Val>) -> Option<Challenge> {
        use p3_lookup::{LogUpGadget, LookupProtocol};
        let pre = self.airs[i].preprocessed_trace();
        LogUpGadget::new().generate_permutation::<Val, Challenge>(trace, &pre, &self.publics[i], &self.lookups[i], &self.challenges[i]).1.map(|t| t.0)
    }
}

/// `Terminals` of a proof of `airs` with traces of `heights` rows and their public values,
/// from public data only, as `verify_hidden_batch` replays the transcript up to the lookups'
/// challenges.
pub fn terminals<A: BatchAir<HidingConfig>>(
    f: FriChoice,
    config: &HidingConfig,
    airs: &[A],
    heights: &[usize],
    publics: Vec<Vec<Val>>,
    proof: &HiddenProof,
) -> Result<Terminals<A>, String> {
    use p3_batch_stark::{BatchShape, BatchVerifierTranscript, Commitment};
    use p3_lookup::LogUpGadget;

    let tables = tables_of(airs);
    let degree_bits = degree_bits(heights, &tables);
    if proof.degree_bits != degree_bits {
        return Err(format!("proof has degree bits {:?}, expected {degree_bits:?}", proof.degree_bits));
    }
    let all = WithTables::new(airs.iter().cloned(), &tables);
    let common = setup(f, &all, &degree_bits)?.common;
    let shape = BatchShape {
        trace_widths: all.iter().map(BaseAir::<Val>::width).collect(),
        public_value_counts: all.iter().map(BaseAir::<Val>::num_public_values).collect(),
        preprocessed_widths: (0..all.len()).map(|i| common.preprocessed.as_ref().and_then(|g| g.instances[i].as_ref()).map_or(0, |m| m.width)).collect(),
        has_preprocessed_commitment: common.preprocessed.is_some(),
        num_lookup_instances: common.lookups.iter().filter(|l| !l.is_empty()).count(),
        lookup_pow_bits: config.lookup_proof_of_work_bits(),
        has_randomization_commitment: config.is_zk() == 1,
        ood_pow_bits: config.ood_proof_of_work_bits(),
    };
    let mut challenger = config.initialise_challenger();
    let mut transcript = BatchVerifierTranscript::<Challenger, Val, Challenge, Commitment<HidingConfig>>::new(&mut challenger, shape);
    transcript.instance_bindings(&proof.degree_bits);
    let publics = with_table_publics(publics, &tables);
    transcript.main_phase(proof.commitments.main.clone(), &publics);
    transcript.preprocessed_phase(common.preprocessed.as_ref().map(|g| g.commitment.clone()));
    let challenges = transcript.lookup_phase(&common.lookups, &LogUpGadget::new(), proof.lookup_pow_witness).map_err(|e| format!("{e:?}"))?;
    transcript.abort();
    Ok(Terminals { airs: all, publics, lookups: common.lookups, challenges })
}

/// Proven and conjectured security (bits) of a statement: `airs` at `heights`, with their
/// tables and their lookups as packed by the setup.
///
/// The AIRs share one FRI batch. Their DEEP-ALI terms are combined conservatively: all
/// constraints of all AIRs (with the LogUp constraints of the buses), the highest degree,
/// the most quotient chunks, every batched column of all, at the largest height (doubled
/// by zero knowledge), opened at two points. The LogUp term itself, N·(W+2)/|EF| with N
/// bus messages of width W <= 9 (a BLAKE3 key or chaining value: an index and 8 words),
/// allows more than 280 bits and does not bind.
pub fn security_hidden_batch<A: BatchAir<HidingConfig>>(
    f: FriChoice,
    airs: &[A],
    heights: &[usize],
) -> Result<(ProvenSecurity, ConjecturedSecurity), String> {
    use p3_batch_stark::symbolic::{get_constraint_layout, get_log_num_quotient_chunks, get_max_constraint_degree};
    use p3_lookup::LogUpGadget;

    let tables = tables_of(airs);
    let degree_bits = degree_bits(heights, &tables);
    let all = WithTables::new(airs.iter().cloned(), &tables);
    let lookups = setup(f, &all, &degree_bits)?.common.lookups;

    let gadget = LogUpGadget::new();
    let challenge_dimension = <Challenge as BasedVectorSpace<Val>>::DIMENSION;
    let openings = OpeningShape::hiding(NUM_RANDOM_CODEWORDS);
    let (mut constraints, mut degree, mut chunks, mut batched) = (0, 0, 0, 0);
    for ((air, lookups), &log_h) in all.iter().zip(&lookups).zip(&degree_bits) {
        let layout = AirLayout::from_air::<Val>(air);
        let h = 1 << (log_h - 1);
        constraints += get_constraint_layout::<Val, Challenge, _, _>(air, layout, lookups, &gadget).total_constraints();
        degree = degree.max(get_max_constraint_degree::<Val, Challenge, _, _>(air, layout, h, lookups, &gadget));
        let air_chunks = 1 << (get_log_num_quotient_chunks::<Val, Challenge, _, _>(air, layout, h, lookups, 1, &gadget) + 1);
        chunks = usize::max(chunks, air_chunks);
        batched += p3_batch_stark::num_batched_openings(
            layout.main_width,
            !air.main_next_row_columns().is_empty(),
            layout.preprocessed_width,
            !air.preprocessed_next_row_columns().is_empty(),
            air_chunks,
            lookups.len(),
            challenge_dimension,
            openings,
        );
    }
    let max_log_height = *degree_bits.iter().max().unwrap();
    let fri = fri_parameters(f, ());
    let params = StarkSecurityParams::new(
        fri.security_regime(),
        63 * challenge_dimension, // floor(log2 |EF|), p < 2^64
        COLLISION_BITS,
        constraints,
        degree,
        2,
        batched,
        chunks,
    )
    .with_grinding(fri.grinding_sites());
    Ok((
        ProvenSecurity::compute_from_proof(max_log_height, &params),
        ConjecturedSecurity::compute_from_params(&params, max_log_height),
    ))
}

/// Debug check of a statement's AIRs on their traces, with the tables: per AIR, the
/// rows that break a constraint, and whether every bus balances.
pub fn check_batch<A: CheckAir>(airs: &[A], traces: Vec<RowMajorMatrix<Val>>, publics: &[Vec<Val>]) -> (Vec<Vec<usize>>, bool) {
    let (failures, buses) = check(airs, traces, publics, false);
    let rows = failures
        .into_iter()
        .map(|f| {
            let mut r: Vec<usize> = f.into_iter().map(|(row, _)| row).collect();
            r.dedup();
            r
        })
        .collect();
    (rows, buses.is_ok())
}

/// Per AIR, the constraints that fail: (row, index).
pub type Failures = Vec<Vec<(usize, usize)>>;

/// `check_batch` in detail: per AIR, the constraints that fail, and the first bus that does
/// not balance, by name (`local` for the lookups within an AIR).
pub fn check_batch_failures<A: CheckAir>(airs: &[A], traces: Vec<RowMajorMatrix<Val>>, publics: &[Vec<Val>]) -> (Failures, Result<(), String>) {
    check(airs, traces, publics, true)
}

fn check<A: CheckAir>(airs: &[A], traces: Vec<RowMajorMatrix<Val>>, publics: &[Vec<Val>], name_bus: bool) -> (Failures, Result<(), String>) {
    use p3_lookup::debug_util::{LookupDebugInstance, check_lookups};
    use p3_lookup::{Kind, Lookup};

    let tables = tables_of(airs);
    let publics = with_table_publics(publics.to_vec(), &tables);
    let failures = airs
        .iter()
        .zip(&traces)
        .zip(&publics)
        .map(|((air, trace), pv)| p3_air::check_all_constraints(air, trace, pv, None).failures.iter().map(|f| (f.row, f.constraint)).collect())
        .collect();
    let traces = with_tables(airs, traces, &publics, &tables, mask::fresh);
    let all = WithTables::new(airs.iter().cloned(), &tables);
    let lookups: Vec<Lookups<Val>> = all.iter().map(Lookups::from_air::<Challenge, _>).collect();
    let pre: Vec<_> = all.iter().map(BaseAir::<Val>::preprocessed_trace).collect();
    // whether the lookups `keep` takes balance (the debug check panics where they do not)
    let balanced = |keep: &dyn Fn(&Kind) -> bool| {
        let kept: Vec<Vec<Lookup<Val>>> = lookups.iter().map(|l| l.iter().filter(|x| keep(&x.kind)).cloned().collect()).collect();
        let instances: Vec<LookupDebugInstance<Val>> = (0..all.len())
            .map(|k| LookupDebugInstance {
                main_trace: &traces[k],
                preprocessed_trace: &pre[k],
                public_values: &publics[k],
                lookups: &kept[k],
                permutation_challenges: &[],
            })
            .collect();
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_lookups(&instances))).is_ok()
    };
    if balanced(&|_| true) {
        return (failures, Ok(()));
    }
    let mut buses = vec!["local".to_string()];
    for l in lookups.iter().flat_map(|l| l.iter()) {
        if let Kind::Global(name) = &l.kind
            && !buses.contains(name)
        {
            buses.push(name.clone());
        }
    }
    let first = if name_bus { buses.into_iter().find(|b| !balanced(&|k| matches!(k, Kind::Global(n) if n == b) || (b == "local" && *k == Kind::Local))) } else { None };
    (failures, Err(first.unwrap_or_default()))
}
