//! Support for the unit tests of the AIRs: what a witness breaks.
//!
//! A test of a constraint builds a witness that a cheating prover could give, with every other
//! column fitted to the false one, and checks that it breaks this constraint and nothing else:
//! without the constraint the witness would pass. Removing a constraint from an AIR must
//! therefore make its test fail.

use std::collections::BTreeSet;

use p3_air::{Air, BaseAir, DebugConstraintBuilder};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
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

/// What a cheat must break, on its row: one constraint, the lookups of one range check (so
/// many in `Range`), or one lookup in another table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Only {
    Constraint,
    Range(usize),
    Lookup(Table),
}

/// Checks that every cheat (its name, what it must break, what it breaks) breaks exactly that
/// on row `row`. Returns the constraints broken alone, by their place in `eval`.
#[track_caller]
pub fn verdicts(found: &[(&str, Only, Broken)], row: usize) -> BTreeSet<usize> {
    let mut hit = BTreeSet::new();
    let mut wrong = vec![];
    for (name, only, broken) in found {
        let ok = match only {
            Only::Constraint => broken.lookups.is_empty() && broken.constraints.len() == 1 && broken.constraints[0].0 == row,
            Only::Range(n) => broken.constraints.is_empty() && broken.lookups == vec![(Table::Range, row); *n],
            Only::Lookup(t) => broken.constraints.is_empty() && broken.lookups == vec![(*t, row)],
        };
        if !ok {
            wrong.push(format!("{name}: expected {only:?}, breaks {broken:?}"));
        } else if *only == Only::Constraint {
            hit.insert(broken.constraints[0].1);
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    hit
}

// ---------------------------------------------------------------- field values of a claim

pub fn f(v: u64) -> Val {
    Val::from_u64(v)
}

pub fn fi(v: i128) -> Val {
    if v >= 0 { f(v as u64) } else { -f((-v) as u64) }
}

/// A field element as the integer of least absolute value.
pub fn int(v: Val) -> i128 {
    let c = v.as_canonical_u64();
    if c > Val::ORDER_U64 / 2 { i128::from(c) - i128::from(Val::ORDER_U64) } else { i128::from(c) }
}

/// The limbs of a value below 2^(16 N); any other value goes whole into the first limb, which
/// is then no entry of `Range`.
pub fn limbs<const N: usize>(x: Val) -> [Val; N] {
    let v = x.as_canonical_u64();
    core::array::from_fn(|k| if v >> (16 * N).min(63) == 0 { f((v >> (16 * k)) & 0xFFFF) } else if k == 0 { x } else { Val::ZERO })
}

/// (nz, inv) of `gadgets::is_nonzero` for x, or for a claimed nz.
pub fn flag(x: Val, claim: Option<Val>) -> (Val, Val) {
    (claim.unwrap_or(Val::from_bool(x != Val::ZERO)), if x == Val::ZERO { Val::ZERO } else { x.inverse() })
}

/// 2^v for an integer v in [0, 64), else 0.
pub fn pow2(v: Val) -> Val {
    match int(v) {
        e @ 0..64 => f(1 << e),
        _ => Val::ZERO,
    }
}

pub fn bit(b: bool) -> Val {
    Val::from_bool(b)
}

/// The value of two limbs.
pub fn wide(l: [Val; 2]) -> Val {
    l[0] + l[1] * f(1 << 16)
}

// ---------------------------------------------------------------- probes of a gadget

/// An AIR of one gadget per row: `$eval::<AB>(builder, &row)` with the row as `$cols`.
macro_rules! probe {
    ($name:ident, $cols:ident, $eval:ident) => {
        #[derive(Clone, Copy, Debug)]
        struct $name;

        impl<F: p3_field::Field> p3_air::BaseAir<F> for $name {
            fn width(&self) -> usize {
                size_of::<$cols<u8>>()
            }

            fn main_next_row_columns(&self) -> Vec<usize> {
                vec![]
            }

            fn max_constraint_degree(&self) -> Option<usize> {
                Some(3)
            }
        }

        impl<AB: p3_lookup::InteractionBuilder> p3_air::Air<AB> for $name
        where
            AB::F: p3_field::Field,
        {
            fn eval(&self, builder: &mut AB) {
                use p3_air::WindowAccess as _;
                let row: Vec<AB::Var> = builder.main().current_slice().to_vec();
                $eval::<AB>(builder, $crate::cols::view(&row));
            }
        }
    };
}
pub(crate) use probe;

/// A probe's trace of `ROWS` rows: `fill(row, true)` for row 0, the cheat's, and
/// `fill(row, false)` below.
pub fn trace<C>(fill: impl Fn(&mut C, bool)) -> RowMajorMatrix<Val> {
    let width = size_of::<C>() / size_of::<Val>();
    let mut values = Val::zero_vec(width * ROWS);
    for (i, row) in values.chunks_mut(width).enumerate() {
        fill(crate::cols::view_mut(row), i == 0);
    }
    RowMajorMatrix::new(values, width)
}

pub const ROWS: usize = 4;

/// The cells of a gadget's columns after `fill`.
pub fn cells<C>(fill: impl FnOnce(&mut C)) -> Vec<Val> {
    let mut row = Val::zero_vec(size_of::<C>() / size_of::<Val>());
    fill(crate::cols::view_mut(&mut row));
    row
}
