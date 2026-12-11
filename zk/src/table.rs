//! The lookup tables of the statements. Each table is an AIR of its own in
//! the batch proof: preprocessed columns with its entries, fixed by the verifier, and one
//! main column counting how often each entry is looked up on the table's bus. A batch has
//! the tables its AIRs look up in (`tables_of`).
//!
//! | Table | Bus | Entries | Rows |
//! |---|---|---|---|
//! | `Range` | `RANGE` | x for x in 0..2^16 | 2^16 |
//! | `Pow2` | `POW2` | (d, 2^d, 0) for d in 0..32, (d, 0, 1) for d in 32..512 | 2^9 |
//! | `Bf16` | `BF16` | (pattern, sign, exp + 127, sig) of `extract_parts` for every BF16 pattern | 2^16 |
//! | `Silu` | `SILU` | (pattern, silu(pattern)) for every BF16 pattern | 2^16 |
//! | `Ex2Rom` | `EX2_ROM` | (segment, C0, C1, C2) of MUFU.EX2's interpolator | 2^6, padded to 2^8 |
//! | `RcpRom` | `RCP_ROM` | (segment, C0, C1, C2) of MUFU.RCP's interpolator | 2^7, padded to 2^8 |
//! | `Lg2Rom` | `LG2_ROM` | (segment, C0, C1, C2) of MUFU.LG2's interpolator | 2^6, padded to 2^8 |
//!
//! `WithTables` puts the tables next to the AIRs of a statement; `table_traces` counts how
//! often each entry is looked up, from the lookups the AIRs declare. `WithTables` also masks
//! every AIR and table, and adds the mask's table, `mask::MaskAir`, whose counts are no
//! entries' counts but sums of random masks (`mask.rs`): no table here, and nothing here
//! counts them.

use p3_air::{Air, BaseAir, DebugConstraintBuilder, WindowAccess};
use p3_field::{ExtensionField, Field, PrimeField64};
use p3_field::PrimeCharacteristicRing;
use p3_lookup::{Count, InteractionBuilder, InteractionSymbolicBuilder, Kind, LookupBus, Lookups};
use p3_matrix::Matrix;
use p3_matrix::dense::{RowMajorMatrix, RowMajorMatrixView};
use p3_matrix::stack::VerticalPair;
use p3_maybe_rayon::prelude::*;
use std::sync::OnceLock;

use crate::decode::parts_entry;
use crate::mask::{self, MASK_KEYS, MaskAir, Own};
use crate::range::LIMB_BITS;
use crate::silu::silu;

pub const RANGE: LookupBus<'static> = LookupBus::new("range 0..2^16");
pub const POW2: LookupBus<'static> = LookupBus::new("2^d for d in 0..512");
pub const BF16: LookupBus<'static> = LookupBus::new("extract_parts");
pub const SILU: LookupBus<'static> = LookupBus::new("silu");
pub const EX2_ROM: LookupBus<'static> = LookupBus::new("MUFU.EX2 ROM");
pub const RCP_ROM: LookupBus<'static> = LookupBus::new("MUFU.RCP ROM");
pub const LG2_ROM: LookupBus<'static> = LookupBus::new("MUFU.LG2 ROM");

/// The fewest rows of a table: the hiding PCS masks every trace with about 250 random rows
/// (`hidden::MIN_HEIGHT`).
const MIN_LOG_HEIGHT: usize = 8;

/// The distances d of the `Pow2` table: 0..2^9 (`max_exponent.rs`: d <= 508).
pub const POW2_BITS: usize = 9;
/// From this distance on, a term falls below the window (`align.rs`).
pub const DROPPED_FROM: u64 = 32;

/// The first element of every entry is its key: unique within the table, and below this.
const KEY_LIMIT: usize = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    /// 0..2^16, for range checks (`range.rs`).
    Range,
    /// d -> (2^d, 0) below 32, (0, 1) from 32 on, for alignment (`align.rs`) and the
    /// leading bit (`normalise.rs`).
    Pow2,
    /// The emulator's `extract_parts` on every pattern, for the GEMM, the residual add,
    /// RMSNorm's inputs and the FP32 operands of the product and RMSNorm (`decode.rs`).
    Bf16,
    /// `silu` on every pattern (`silu.rs`).
    Silu,
    /// (segment, C0, C1, C2) of MUFU.EX2's interpolator (`ex2.rs`).
    Ex2Rom,
    /// (segment, C0, C1, C2) of MUFU.RCP's interpolator (`rcp.rs`).
    RcpRom,
    /// (segment, C0, C1, C2) of MUFU.LG2's interpolator (`lg2.rs`).
    Lg2Rom,
}

/// Every table, in the order of a batch.
pub const TABLES: [Table; 7] = [Table::Range, Table::Pow2, Table::Bf16, Table::Silu, Table::Ex2Rom, Table::RcpRom, Table::Lg2Rom];

impl Table {
    pub fn bus(self) -> LookupBus<'static> {
        match self {
            Self::Range => RANGE,
            Self::Pow2 => POW2,
            Self::Bf16 => BF16,
            Self::Silu => SILU,
            Self::Ex2Rom => EX2_ROM,
            Self::RcpRom => RCP_ROM,
            Self::Lg2Rom => LG2_ROM,
        }
    }

    /// The number of elements per entry.
    pub fn width(self) -> usize {
        match self {
            Self::Range => 1,
            Self::Pow2 => 3,
            Self::Bf16 => 4,
            Self::Silu => 2,
            Self::Ex2Rom | Self::RcpRom | Self::Lg2Rom => 4,
        }
    }

    /// The entries, `width` elements each, flat. Computed once.
    pub fn entries(self) -> &'static [u64] {
        static CACHE: [OnceLock<Vec<u64>>; TABLES.len()] = [const { OnceLock::new() }; TABLES.len()];
        CACHE[self as usize].get_or_init(|| match self {
            Self::Range => (0..1 << LIMB_BITS).collect(),
            Self::Pow2 => (0..1 << POW2_BITS)
                .flat_map(|d| if d < DROPPED_FROM { [d, 1 << d, 0] } else { [d, 0, 1] })
                .collect(),
            Self::Bf16 => (0..=u16::MAX).flat_map(parts_entry).collect(),
            Self::Silu => (0..=u16::MAX).flat_map(|p| [u64::from(p), u64::from(silu(p))]).collect(),
            Self::Ex2Rom => crate::ex2::ROM.iter().enumerate().flat_map(|(s, &(c0, c1, c2))| [s as u64, c0, c1, c2]).collect(),
            Self::RcpRom => crate::rcp::ROM.iter().enumerate().flat_map(|(s, &(c0, c1, c2))| [s as u64, c0, c1, c2]).collect(),
            Self::Lg2Rom => crate::lg2::ROM.iter().enumerate().flat_map(|(s, &(c0, c1, c2))| [s as u64, c0, c1, c2]).collect(),
        })
    }

    pub fn log_height(self) -> usize {
        ((self.entries().len() / self.width()).next_power_of_two().trailing_zeros() as usize).max(MIN_LOG_HEIGHT)
    }
}

/// (d, pow, dropped) is an entry of `Pow2`: 0 <= d < 2^9, and pow = 2^d, dropped = 0 if
/// d < 32, else pow = 0, dropped = 1. With dropped = 0, d < 32.
pub fn lookup_pow2<AB: InteractionBuilder>(builder: &mut AB, d: AB::Expr, pow: AB::Expr, dropped: AB::Expr) {
    POW2.lookup_key(builder, [d, pow, dropped], Count::bounded(AB::Expr::ONE, 1));
}

/// A table as an AIR: its entries, padded to a power of two with copies of the first one,
/// and their counts.
#[derive(Clone, Debug)]
pub struct TableAir(pub Table);

impl<F: Field> BaseAir<F> for TableAir {
    fn width(&self) -> usize {
        1
    }

    fn preprocessed_width(&self) -> usize {
        self.0.width()
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let (w, mut entries) = (self.0.width(), self.0.entries().to_vec());
        let first = entries[..w].to_vec();
        while entries.len() < (w << self.0.log_height()) {
            entries.extend_from_slice(&first);
        }
        Some(RowMajorMatrix::new(entries.into_iter().map(F::from_u64).collect(), w))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: InteractionBuilder> Air<AB> for TableAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let entry = builder.preprocessed().current_slice().to_vec();
        let count = builder.main().current_slice()[0];
        self.0.bus().table_entry(builder, entry, count);
    }
}

/// The tables that `airs` look up in, in the order of `TABLES`. The verifier derives them
/// from the AIRs, as the prover does.
pub fn tables_of<F, EF, A>(airs: &[A]) -> Vec<Table>
where
    F: Field,
    EF: ExtensionField<F>,
    A: Air<InteractionSymbolicBuilder<F, EF>>,
{
    let mut buses = vec![];
    for air in airs {
        for l in Lookups::<F>::from_air::<EF, _>(air).iter() {
            if let Kind::Global(name) = &l.kind {
                buses.push(name.clone());
            }
        }
    }
    TABLES.into_iter().filter(|t| buses.iter().any(|b| b == t.bus().name())).collect()
}

/// The AIRs of a statement, the tables they look up in, and the mask's table: the AIRs of its
/// proof. Every AIR and table is masked (`mask.rs`): its own columns, then `MASK_KEYS` columns
/// of the multiplicities of its lookups on `MASK`, which `MaskAir` provides.
#[derive(Clone, Debug)]
pub enum WithTables<A> {
    Air(A),
    Table(TableAir),
    Mask(MaskAir),
}

impl<A> WithTables<A> {
    /// `airs`, then `tables`, then the mask's table.
    pub fn new(airs: impl IntoIterator<Item = A>, tables: &[Table]) -> Vec<Self> {
        airs.into_iter().map(Self::Air).chain(tables.iter().map(|&t| Self::Table(TableAir(t)))).chain([Self::Mask(MaskAir)]).collect()
    }
}

impl<F: Field, A: BaseAir<F>> BaseAir<F> for WithTables<A> {
    fn width(&self) -> usize {
        match self {
            Self::Air(a) => a.width() + MASK_KEYS,
            Self::Table(t) => BaseAir::<F>::width(t) + MASK_KEYS,
            Self::Mask(m) => BaseAir::<F>::width(m),
        }
    }

    fn num_public_values(&self) -> usize {
        match self {
            Self::Air(a) => a.num_public_values(),
            Self::Table(t) => BaseAir::<F>::num_public_values(t),
            Self::Mask(m) => BaseAir::<F>::num_public_values(m),
        }
    }

    fn preprocessed_width(&self) -> usize {
        match self {
            Self::Air(a) => a.preprocessed_width(),
            Self::Table(t) => BaseAir::<F>::preprocessed_width(t),
            Self::Mask(m) => BaseAir::<F>::preprocessed_width(m),
        }
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        match self {
            Self::Air(a) => a.preprocessed_trace(),
            Self::Table(t) => t.preprocessed_trace(),
            Self::Mask(m) => m.preprocessed_trace(),
        }
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        match self {
            Self::Air(a) => a.main_next_row_columns(),
            Self::Table(t) => BaseAir::<F>::main_next_row_columns(t),
            Self::Mask(m) => BaseAir::<F>::main_next_row_columns(m),
        }
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        match self {
            Self::Air(a) => a.preprocessed_next_row_columns(),
            Self::Table(t) => BaseAir::<F>::preprocessed_next_row_columns(t),
            Self::Mask(m) => BaseAir::<F>::preprocessed_next_row_columns(m),
        }
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        match self {
            Self::Air(a) => a.max_constraint_degree(),
            Self::Table(t) => BaseAir::<F>::max_constraint_degree(t),
            Self::Mask(m) => BaseAir::<F>::max_constraint_degree(m),
        }
    }
}

/// An AIR or table sees its own columns (`mask::Own`) and is masked after them.
impl<AB: InteractionBuilder, A> Air<AB> for WithTables<A>
where
    AB::F: Field,
    A: for<'a> Air<Own<'a, AB>>,
{
    fn eval(&self, builder: &mut AB) {
        let own = match self {
            Self::Air(a) => {
                let width = BaseAir::<AB::F>::width(a);
                a.eval(&mut Own::new(builder, width));
                width
            }
            Self::Table(t) => {
                let width = BaseAir::<AB::F>::width(t);
                t.eval(&mut Own::new(builder, width));
                width
            }
            Self::Mask(m) => return m.eval(builder),
        };
        mask::eval(builder, own);
    }
}

/// A table's entries, indexed by key.
struct Index {
    width: usize,
    entries: &'static [u64],
    /// The row of each key, or `u32::MAX`.
    row: Vec<u32>,
}

impl Index {
    fn new(t: Table) -> Self {
        let (width, entries) = (t.width(), t.entries());
        let mut row = vec![u32::MAX; KEY_LIMIT];
        for (r, e) in entries.chunks(width).enumerate() {
            assert_eq!(row[e[0] as usize], u32::MAX, "{t:?}: key {} twice", e[0]);
            row[e[0] as usize] = r as u32;
        }
        Self { width, entries, row }
    }

    /// The row of the entry `key`, if it is one.
    fn find(&self, key: &[u64]) -> Option<usize> {
        let r = *self.row.get(usize::try_from(key[0]).ok()?)? as usize;
        (r != u32::MAX as usize && self.entries[r * self.width..(r + 1) * self.width] == *key).then_some(r)
    }
}

/// Per table, how often each entry is looked up.
type Counts = Vec<Vec<u64>>;

fn zero_counts(tables: &[Table]) -> Counts {
    tables.iter().map(|t| vec![0u64; 1 << t.log_height()]).collect()
}

fn add(mut a: Counts, b: Counts) -> Counts {
    for (x, y) in a.iter_mut().zip(b) {
        for (s, t) in x.iter_mut().zip(y) {
            *s += t;
        }
    }
    a
}

/// The lookups of `air` on `trace` that are entries, counted per table of `tables` (with
/// their `indices`).
fn count<F, EF, A>(tables: &[Table], indices: &[Index], air: &A, trace: &RowMajorMatrix<F>, public: &[F]) -> Counts
where
    F: PrimeField64,
    EF: ExtensionField<F>,
    A: Air<InteractionSymbolicBuilder<F, EF>> + for<'a> Air<DebugConstraintBuilder<'a, F>> + Sync,
{
    let lookups = Lookups::<F>::from_air::<EF, _>(air);
    // every lookup on a table's bus, with the table's position
    let ours: Vec<_> = lookups
        .iter()
        .filter_map(|l| match &l.kind {
            Kind::Global(n) => tables.iter().position(|t| t.bus().name() == n).map(|k| (k, l)),
            _ => None,
        })
        .collect();
    if ours.is_empty() {
        return zero_counts(tables);
    }
    let preprocessed = air.preprocessed_trace();
    let height = trace.height();
    (0..height)
        .into_par_iter()
        .fold(
            || zero_counts(tables),
            |mut acc, r| {
                let window = |m: &RowMajorMatrix<F>| (m.row_slice(r).unwrap().to_vec(), m.row_slice((r + 1) % height).unwrap().to_vec());
                let (main_cur, main_next) = window(trace);
                let (pre_cur, pre_next) = preprocessed.as_ref().map_or((vec![], vec![]), window);
                let main = VerticalPair::new(RowMajorMatrixView::new_row(&main_cur), RowMajorMatrixView::new_row(&main_next));
                let pre = VerticalPair::new(
                    RowMajorMatrixView::new(&pre_cur, pre_cur.len()),
                    RowMajorMatrixView::new(&pre_next, pre_next.len()),
                );
                let builder = DebugConstraintBuilder::<F>::new(
                    r,
                    main,
                    pre,
                    public,
                    F::from_bool(r == 0),
                    F::from_bool(r + 1 == height),
                    F::from_bool(r + 1 < height),
                    &[],
                );
                for &(k, l) in &ours {
                    for (key, m) in l.elements.iter().zip(&l.multiplicities) {
                        let key: Vec<u64> = key.iter().map(|e| e.resolve(&builder).as_canonical_u64()).collect();
                        let m = m.resolve(&builder).as_canonical_u64();
                        // a key that is no entry is not counted: the bus then does not balance
                        if let Some(row) = indices[k].find(&key) {
                            acc[k][row] += m;
                        }
                    }
                }
                acc
            },
        )
        .reduce(|| zero_counts(tables), add)
}

/// The lookups of `air` on `trace` that are no entry of their table: the table and the row,
/// once per such lookup. With `stark::check_batch`, which only tells whether every bus
/// balances, the tests of the gadgets see which range check or ROM lookup a witness breaks.
pub fn misses<F, EF, A>(air: &A, trace: &RowMajorMatrix<F>, public: &[F]) -> Vec<(Table, usize)>
where
    F: PrimeField64,
    EF: ExtensionField<F>,
    A: Air<InteractionSymbolicBuilder<F, EF>> + for<'a> Air<DebugConstraintBuilder<'a, F>> + Sync,
{
    let tables = tables_of::<F, EF, A>(core::slice::from_ref(air));
    let indices: Vec<Index> = tables.iter().map(|&t| Index::new(t)).collect();
    let lookups = Lookups::<F>::from_air::<EF, _>(air);
    let preprocessed = air.preprocessed_trace();
    let height = trace.height();
    let mut out = vec![];
    for r in 0..height {
        let window = |m: &RowMajorMatrix<F>| (m.row_slice(r).unwrap().to_vec(), m.row_slice((r + 1) % height).unwrap().to_vec());
        let (main_cur, main_next) = window(trace);
        let (pre_cur, pre_next) = preprocessed.as_ref().map_or((vec![], vec![]), window);
        let main = VerticalPair::new(RowMajorMatrixView::new_row(&main_cur), RowMajorMatrixView::new_row(&main_next));
        let pre = VerticalPair::new(RowMajorMatrixView::new(&pre_cur, pre_cur.len()), RowMajorMatrixView::new(&pre_next, pre_next.len()));
        let builder = DebugConstraintBuilder::<F>::new(r, main, pre, public, F::from_bool(r == 0), F::from_bool(r + 1 == height), F::from_bool(r + 1 < height), &[]);
        for l in lookups.iter() {
            let Kind::Global(name) = &l.kind else { continue };
            let Some(k) = tables.iter().position(|t| t.bus().name() == name) else { continue };
            for (key, m) in l.elements.iter().zip(&l.multiplicities) {
                let key: Vec<u64> = key.iter().map(|e| e.resolve(&builder).as_canonical_u64()).collect();
                if m.resolve(&builder).as_canonical_u64() != 0 && indices[k].find(&key).is_none() {
                    out.push((tables[k], r));
                }
            }
        }
    }
    out
}

/// The main traces of `tables` for AIRs with their traces and public values: an entry's
/// count is the number of lookups of it on the table's bus, over all their rows.
pub fn table_traces<F, EF, A>(instances: &[(&A, &RowMajorMatrix<F>, &[F])], tables: &[Table]) -> Vec<RowMajorMatrix<F>>
where
    F: PrimeField64,
    EF: ExtensionField<F>,
    A: Air<InteractionSymbolicBuilder<F, EF>> + for<'a> Air<DebugConstraintBuilder<'a, F>> + Sync,
{
    let indices: Vec<Index> = tables.iter().map(|&t| Index::new(t)).collect();
    let counts = instances
        .iter()
        .fold(zero_counts(tables), |acc, &(air, trace, public)| add(acc, count::<F, EF, A>(tables, &indices, air, trace, public)));
    counts.into_iter().map(|c| RowMajorMatrix::new(c.into_iter().map(F::from_u64).collect(), 1)).collect()
}
