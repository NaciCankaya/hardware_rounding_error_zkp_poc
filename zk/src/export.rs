//! Export of an AIR for the uniqueness check (`research/constraint_uniqueness.py`): its
//! constraints and bus messages as expressions over the columns, the tables they look up, and
//! honest rows. The check asks a solver, for each row's inputs, whether the constraints admit
//! any other value of the outputs; a circuit with a constraint missing admits one.
//!
//! Written to `$POC_ZK_EXPORT/<name>.json` by the tests named `export`; without the variable
//! they do nothing.

use std::collections::HashMap;
use std::sync::Arc;

use p3_air::{Air, AirLayout, BaseAir, BaseEntry, BaseLeaf, SymbolicExpr, SymbolicExpression};
use p3_field::PrimeField64;
use p3_lookup::InteractionSymbolicBuilder;
use p3_matrix::dense::RowMajorMatrix;

use crate::stark::{Challenge, Val};
use crate::table::{TABLES, Table};

/// The expressions as a list of nodes, each naming its operands by their place in the list.
#[derive(Default)]
struct Dag {
    nodes: Vec<String>,
    seen: HashMap<*const SymbolicExpression<Val>, usize>,
}

impl Dag {
    fn add(&mut self, e: &SymbolicExpression<Val>) -> usize {
        let text = match e {
            SymbolicExpr::Leaf(BaseLeaf::Variable(v)) => match v.entry {
                BaseEntry::Main { offset } => format!("[\"{}\",{}]", if offset == 0 { "v" } else { "n" }, v.index),
                BaseEntry::Preprocessed { offset } => format!("[\"{}\",{}]", if offset == 0 { "p" } else { "pn" }, v.index),
                BaseEntry::Public => format!("[\"pub\",{}]", v.index),
                entry => panic!("no export of {entry:?}"),
            },
            SymbolicExpr::Leaf(BaseLeaf::IsFirstRow) => "[\"first\"]".into(),
            SymbolicExpr::Leaf(BaseLeaf::IsLastRow) => "[\"last\"]".into(),
            SymbolicExpr::Leaf(BaseLeaf::IsTransition) => "[\"trans\"]".into(),
            SymbolicExpr::Leaf(BaseLeaf::Constant(c)) => format!("[\"c\",{}]", c.as_canonical_u64()),
            SymbolicExpr::Add { x, y, .. } => format!("[\"+\",{},{}]", self.shared(x), self.shared(y)),
            SymbolicExpr::Sub { x, y, .. } => format!("[\"-\",{},{}]", self.shared(x), self.shared(y)),
            SymbolicExpr::Mul { x, y, .. } => format!("[\"*\",{},{}]", self.shared(x), self.shared(y)),
            SymbolicExpr::Neg { x, .. } => format!("[\"neg\",{}]", self.shared(x)),
        };
        self.nodes.push(text);
        self.nodes.len() - 1
    }

    fn shared(&mut self, e: &Arc<SymbolicExpression<Val>>) -> usize {
        if let Some(&i) = self.seen.get(&Arc::as_ptr(e)) {
            return i;
        }
        let i = self.add(e);
        self.seen.insert(Arc::as_ptr(e), i);
        i
    }
}

/// The indices of a row's columns, to be viewed as the row's struct (`cols::view`): each
/// field then holds its own place.
pub fn columns<C>() -> Vec<usize> {
    (0..size_of::<C>() / size_of::<usize>()).collect()
}

/// Exports a gadget's AIR with honest rows, each on its own. `inputs` are the columns the
/// check holds fixed and `outputs` those it asks to be unique.
pub fn export<A>(name: &str, air: &A, public: &[Val], inputs: &[usize], outputs: &[usize], rows: &[Vec<Val>])
where
    A: BaseAir<Val> + Air<InteractionSymbolicBuilder<Val, Challenge>>,
{
    write(name, air, public, inputs, outputs, rows, "null");
}

/// Exports an operation's AIR with its honest trace. Its inputs and outputs are its messages:
/// on the bus of committed values `bus`, the outputs are those of the streams `streams`, with
/// an index in one of `ranges` if given.
pub fn export_trace<A>(name: &str, air: &A, trace: &RowMajorMatrix<Val>, bus: &str, streams: &[usize], ranges: Option<&[(usize, usize)]>)
where
    A: BaseAir<Val> + Air<InteractionSymbolicBuilder<Val, Challenge>>,
{
    let rows: Vec<Vec<Val>> = trace.row_slices().map(|r| r.to_vec()).collect();
    let ranges = ranges.map_or("null".into(), |r| format!("{:?}", r.iter().map(|&(lo, hi)| [lo, hi]).collect::<Vec<_>>()));
    write(name, air, &[], &[], &[], &rows, &format!("{{\"bus\":{bus:?},\"streams\":{streams:?},\"ranges\":{ranges}}}"));
}

fn write<A>(name: &str, air: &A, public: &[Val], inputs: &[usize], outputs: &[usize], rows: &[Vec<Val>], committed: &str)
where
    A: BaseAir<Val> + Air<InteractionSymbolicBuilder<Val, Challenge>>,
{
    let Ok(dir) = std::env::var("POC_ZK_EXPORT") else { return };
    let builder = InteractionSymbolicBuilder::<Val, Challenge>::from_air(air, AirLayout::from_air(air));
    assert!(builder.local_interactions().is_empty() && builder.exclusive_interactions().is_empty() && builder.indexed_reads().is_empty() && builder.indexed_tables().is_empty());
    let mut dag = Dag::default();
    let constraints: Vec<usize> = builder.base_constraints().iter().map(|e| dag.add(e)).collect();
    let mut tables: Vec<Table> = vec![];
    let messages: Vec<String> = builder
        .global_interactions()
        .iter()
        .map(|m| {
            if let Some(&t) = TABLES.iter().find(|t| t.bus().name() == m.bus_name)
                && !tables.contains(&t)
            {
                tables.push(t);
            }
            let fields: Vec<usize> = m.fields.iter().map(|e| dag.add(e)).collect();
            format!("{{\"bus\":{:?},\"fields\":{:?},\"count\":{}}}", m.bus_name, fields, dag.add(&m.count))
        })
        .collect();
    let tables: Vec<String> = tables.iter().map(|t| format!("{:?}:{{\"width\":{},\"entries\":{:?}}}", t.bus().name(), t.width(), if *t == Table::Range { &[][..] } else { t.entries() })).collect();
    let numbers = |v: &[Val]| format!("[{}]", v.iter().map(|x| x.as_canonical_u64().to_string()).collect::<Vec<_>>().join(","));
    let rows: Vec<String> = rows.iter().map(|r| numbers(r)).collect();
    let pre: Vec<String> = air.preprocessed_trace().map_or(vec![], |t| t.row_slices().map(numbers).collect());
    let text = format!(
        "{{\"name\":{name:?},\"width\":{},\"public\":{},\"inputs\":{inputs:?},\"outputs\":{outputs:?},\"nodes\":[{}],\"constraints\":{constraints:?},\"messages\":[{}],\"tables\":{{{}}},\"committed\":{committed},\"pre\":[{}],\"rows\":[{}]}}\n",
        BaseAir::<Val>::width(air),
        numbers(public),
        dag.nodes.join(","),
        messages.join(","),
        tables.join(","),
        pre.join(","),
        rows.join(",")
    );
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(format!("{dir}/{name}.json"), text).unwrap();
}

/// A stream of 64-bit numbers for the rows' operands (xorshift64).
pub fn numbers(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// FP32 patterns of every class, the exponents and fractions at their edges more often than
/// their share.
pub fn fp32_patterns(n: usize, seed: u64) -> Vec<u32> {
    let mut next = numbers(seed);
    (0..n)
        .map(|_| {
            let r = next();
            let biased = match r % 12 {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 254,
                4 => 255,
                5 => 253,
                6 | 7 => 100 + (r >> 8) % 56,
                8 => (r >> 8) % 30,
                9 => 225 + (r >> 8) % 30,
                _ => (r >> 8) % 256,
            } as u32;
            let frac = match (r >> 20) % 8 {
                0 => 0,
                1 => 0x7F_FFFF,
                2 => 1,
                3 => 0x40_0000,
                4 => (r >> 40) as u32 & 0x7F_0000,
                5 => (r >> 40) as u32 & 0xFFFF,
                _ => (r >> 40) as u32 & 0x7F_FFFF,
            };
            (((r >> 30) & 1) as u32) << 31 | biased << 23 | frac
        })
        .collect()
}
