//! Support for the unit tests of the AIRs: what a witness breaks.
//!
//! A test of a constraint builds a witness that a cheating prover could give, with every other
//! column fitted to the false one, and checks that it breaks this constraint and nothing else:
//! without the constraint the witness would pass. Removing a constraint from an AIR must
//! therefore make its test fail.

use p3_air::{Air, BaseAir, DebugConstraintBuilder};
use p3_lookup::InteractionSymbolicBuilder;
use p3_matrix::dense::RowMajorMatrix;

use crate::stark::{Challenge, Val};
use crate::table::{self, Table};

/// What a trace breaks.
#[derive(Debug, PartialEq, Eq)]
pub struct Broken {
    /// (row, the constraint's place in `eval`)
    pub constraints: Vec<(usize, usize)>,
    /// The lookups that are no entry of their table: (table, row), once per lookup.
    pub lookups: Vec<(Table, usize)>,
}

pub fn breaks<A>(air: &A, trace: &RowMajorMatrix<Val>) -> Broken
where
    A: BaseAir<Val> + Air<InteractionSymbolicBuilder<Val, Challenge>> + for<'a> Air<DebugConstraintBuilder<'a, Val>> + Sync,
{
    let mut constraints: Vec<(usize, usize)> = p3_air::check_all_constraints(air, trace, &[], None).failures.iter().map(|f| (f.row, f.constraint)).collect();
    constraints.sort_unstable();
    constraints.dedup();
    Broken { constraints, lookups: table::misses::<Val, Challenge, A>(air, trace, &[]) }
}

impl Broken {
    pub fn nothing(&self) -> bool {
        self.constraints.is_empty() && self.lookups.is_empty()
    }

    /// Exactly one constraint, on row `row`, and no lookup: its place in `eval`.
    #[track_caller]
    pub fn one_constraint(&self, row: usize) -> usize {
        assert!(self.lookups.is_empty() && self.constraints.len() == 1 && self.constraints[0].0 == row, "not one constraint on row {row}: {self:?}");
        self.constraints[0].1
    }

    /// No constraint, and exactly `n` lookups in `Range` on row `row`: the lookups of one range check.
    #[track_caller]
    pub fn one_range_check(&self, row: usize, n: usize) {
        assert!(self.constraints.is_empty() && self.lookups == vec![(Table::Range, row); n], "not {n} range lookups on row {row}: {self:?}");
    }
}
