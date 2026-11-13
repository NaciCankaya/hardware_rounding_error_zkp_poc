//! The FP32 fused multiply-add (`fma.rs`) against the machine's (`f32::mul_add`, one rounding),
//! and its constraints.

use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::InteractionBuilder;
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use poc_zk::cols::{view, view_mut};
use poc_zk::decode;
use poc_zk::fma::{self, FmaCols};
use poc_zk::{fp32, range};
use poc_zk::stark::{self, Challenge, HIDDEN_FRI, Val};
use poc_zk::table::{self, Table};

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A normal FP32 pattern of biased exponent `biased`, with a mantissa that is random, or
    /// has few bits set, or many.
    fn normal(&mut self, biased: u32) -> u32 {
        let r = self.next();
        let mant = match r >> 60 {
            0 => 0,
            1 => 1 << (r % 23),
            2 => 0x7F_FFFF,
            3 => 0x7F_FFFF ^ (1 << (r % 23)),
            4 => (r >> 8) as u32 & 0x7F_F000,
            _ => (r >> 8) as u32 & 0x7F_FFFF,
        };
        ((r >> 59) as u32 & 1) << 31 | biased << 23 | mant
    }

    /// `normal` with a biased exponent drawn from lo .. lo + n.
    fn pick(&mut self, lo: u32, n: u64) -> u32 {
        let biased = lo + (self.next() % n) as u32;
        self.normal(biased)
    }
}

fn native(a: u32, b: u32, c: u32) -> u32 {
    f32::from_bits(a).mul_add(f32::from_bits(b), f32::from_bits(c)).to_bits()
}

/// The product and the sum in float64, rounded to float32: two roundings.
fn through_f64(a: u32, b: u32, c: u32) -> u32 {
    ((f32::from_bits(a) as f64 * f32::from_bits(b) as f64 + f32::from_bits(c) as f64) as f32).to_bits()
}

/// Operand triples over every alignment: Δ = Bc + 150 - Ba - Bb from -70 to 90, with addends
/// chosen at random, as the negated rounded product (a cancellation down to the product's
/// rounding error), and one place off it.
fn triples(seed: u64, per_delta: usize) -> Vec<(u32, u32, u32)> {
    let mut rng = Rng(seed);
    let mut out = vec![];
    for delta in -70i64..=90 {
        for _ in 0..per_delta {
            let (ba, bb) = (100 + (rng.next() % 50) as i64, 100 + (rng.next() % 50) as i64);
            let bc = delta - 150 + ba + bb;
            if !(1..=254).contains(&bc) {
                continue;
            }
            let (a, b) = (rng.normal(ba as u32), rng.normal(bb as u32));
            out.push((a, b, rng.normal(bc as u32)));
            let product = (f32::from_bits(a) * f32::from_bits(b)).to_bits();
            out.extend([(a, b, product ^ 1 << 31), (a, b, (product ^ 1 << 31).wrapping_add(1)), (a, b, (product ^ 1 << 31).wrapping_sub(1)), (a, b, product)]);
        }
    }
    // zeros of every sign, and a zero product with a non-zero addend
    for z in 0..8u32 {
        let zero = |bit: u32| (z >> bit & 1) << 31;
        let (u, v, w) = (rng.normal(127), rng.normal(120), rng.normal(130));
        out.extend([(zero(0), zero(1), zero(2)), (zero(0), u, zero(2)), (v, w, zero(2)), (zero(0), u, v)]);
    }
    out
}

/// The gadget's function is the machine's fused multiply-add wherever it is in scope: on
/// structured triples over every alignment, and on random ones.
#[test]
fn matches_native() {
    let structured = triples(1, 400);
    let mut rng = Rng(99);
    let random: Vec<(u32, u32, u32)> = (0..4_000_000).map(|_| (rng.pick(64, 127), rng.pick(64, 127), rng.pick(1, 254))).collect();
    let mut total = 0;
    for (name, set) in [("structured", structured), ("random", random)] {
        let (checked, bad): (usize, Vec<(u32, u32, u32)>) = set
            .par_iter()
            .map(|&(a, b, c)| match fma::fma(a, b, c) {
                Ok(r) if r == native(a, b, c) => (1, vec![]),
                Ok(_) => (1, vec![(a, b, c)]),
                Err(_) => (0, vec![]),
            })
            .reduce(|| (0, vec![]), |x, y| (x.0 + y.0, [x.1, y.1].concat()));
        assert!(bad.is_empty(), "{name}: {} differ, e.g. {:#x?}: gadget {:#x?}, native {:#x}", bad.len(), bad[0], fma::fma(bad[0].0, bad[0].1, bad[0].2), native(bad[0].0, bad[0].1, bad[0].2));
        println!("{name}: {checked} of {} triples in scope, all equal", set.len());
        assert!(checked * 2 > set.len());
        total += checked;
    }
    assert!(total > 2_000_000);
    // out of scope: subnormal, infinite and NaN operands, overflow, a result below 2^-126
    let one = 0x3F80_0000;
    for (a, b, c) in [(1, one, one), (one, 0x7F80_0000, one), (one, one, 0x7FC0_0000), (0x7F00_0000, 0x7F00_0000, one), (0x0080_0000, 0x3F00_0000, 0), (0x0080_0000, one, 0x8080_0001)] {
        assert!(fma::fma(a, b, c).is_err(), "{a:#x} {b:#x} {c:#x}");
    }
}

/// The gadget's function is the H100's fused multiply-add on operand triples that tell one
/// rounding from two: `tests/fma32_h100_vectors.json` of the PoC, measured with one kernel that
/// the compiler contracts to the instruction. Half of the vectors lie on a tie that a tiny
/// addend decides; there a sum through float64 gives another result on about half of them.
#[test]
fn h100_vectors() {
    #[derive(serde::Deserialize)]
    struct Vectors {
        ties: usize,
        a: Vec<u32>,
        b: Vec<u32>,
        c: Vec<u32>,
        fused: Vec<u32>,
    }
    let v: Vectors = serde_json::from_str(include_str!("../../tests/fma32_h100_vectors.json")).unwrap();
    assert!(v.a.len() >= 4000 && v.b.len() == v.a.len() && v.c.len() == v.a.len() && v.fused.len() == v.a.len());
    let subnormal = |x: u32| x & 0x7F80_0000 == 0 && x & 0x7F_FFFF != 0;
    let (mut twice, mut set) = (0, vec![]);
    for i in 0..v.a.len() {
        let (a, b, c, hw) = (v.a[i], v.b[i], v.c[i], v.fused[i]);
        assert_eq!(native(a, b, c), hw);
        assert!(i < v.ties || through_f64(a, b, c) == hw);
        // out of the gadget's scope: a subnormal addend (some of the ties' tiny addends are)
        match fma::fma(a, b, c) {
            Ok(r) => {
                assert_eq!(r, hw, "fma({a:#010x}, {b:#010x}, {c:#010x})");
                twice += usize::from(through_f64(a, b, c) != hw);
                set.push((a, b, c));
            }
            Err(_) => assert!(subnormal(c), "fma({a:#010x}, {b:#010x}, {c:#010x})"),
        }
    }
    println!("{} of {} vectors in scope; {twice} of them differ through float64", set.len(), v.a.len());
    assert!(set.len() > 3500 && twice > 500);
    // the constraints hold on them
    let set: Vec<(u32, u32, u32)> = set.into_iter().step_by(4).collect();
    assert_eq!(stark::check_batch(&[FmaAir], vec![trace(&set)], &[vec![]]), (vec![vec![]], true));
}

/// A sum through float64 rounds twice where it is not exact: here the product (1 + 2^-12)^2
/// lies exactly between two FP32 values, and an addend of 2^-60 decides the rounding of the
/// fused operation but vanishes in float64. The gadget is the fused one.
#[test]
fn double_rounding() {
    let a = (1.0f32 + 2f32.powi(-12)).to_bits();
    let c = 2f32.powi(-60).to_bits();
    let (fused, twice) = (native(a, a, c), through_f64(a, a, c));
    assert_eq!(fused, twice + 1);
    assert_eq!(fma::fma(a, a, c), Ok(fused));
    assert_eq!(fma::fma(a, a, c ^ 1 << 31), Ok(twice)); // from below: both round down
    // where the float64 sum is exact (the softmax's exponent: the addend is the rounded product
    // of a value near the multiplicand), the two agree
    let mut rng = Rng(5);
    for _ in 0..200_000 {
        let (s, m, k) = (rng.pick(127, 8), rng.pick(127, 8), 0x3E02_93EE);
        let addend = (f32::from_bits(m) * f32::from_bits(k)).to_bits() ^ 1 << 31;
        assert_eq!(native(s, k, addend), through_f64(s, k, addend));
    }
}

// ---------------------------------------------------------------- the gadget in an AIR

#[repr(C)]
struct FmaRow<T> {
    a: T,
    b: T,
    c: T,
    y: T,
    f: FmaCols<T>,
}

const WIDTH: usize = size_of::<FmaRow<u8>>();

#[derive(Clone, Copy, Debug)]
struct FmaAir;

/// The trace of the in-scope triples, padded with fma(0, 0, 0).
fn trace(triples: &[(u32, u32, u32)]) -> RowMajorMatrix<Val> {
    let height = triples.len().max(256).next_power_of_two();
    let mut values = Val::zero_vec(WIDTH * height);
    for (i, row) in values.chunks_mut(WIDTH).enumerate() {
        let (a, b, c) = triples.get(i).copied().unwrap_or((0, 0, 0));
        let r: &mut FmaRow<Val> = view_mut(row);
        (r.a, r.b, r.c) = (Val::from_u32(a), Val::from_u32(b), Val::from_u32(c));
        r.y = Val::from_u32(fma::fill(&mut r.f, a, b, c).unwrap());
    }
    RowMajorMatrix::new(values, WIDTH)
}

impl<F: Field> BaseAir<F> for FmaAir {
    fn width(&self) -> usize {
        WIDTH
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

impl<AB: InteractionBuilder> Air<AB> for FmaAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let row: Vec<AB::Var> = builder.main().current_slice().to_vec();
        let r: &FmaRow<AB::Var> = view(&row);
        let ([a, b, c], y) = fma::eval::<AB>(builder, &r.f);
        builder.assert_eq(a, r.a);
        builder.assert_eq(b, r.b);
        builder.assert_eq(c, r.c);
        builder.assert_eq(y, r.y);
    }
}

fn rejected(trace: RowMajorMatrix<Val>) -> bool {
    let (rows, balanced) = stark::check_batch(&[FmaAir], vec![trace], &[vec![]]);
    !rows[0].is_empty() || !balanced
}

/// What the first row of a trace breaks: how many constraints, and the tables that lack one of
/// its lookups, once per lookup. No other row breaks anything.
fn breaks(trace: &RowMajorMatrix<Val>) -> (usize, Vec<Table>) {
    let failures = p3_air::check_all_constraints(&FmaAir, trace, &[], None).failures;
    assert!(failures.iter().all(|f| f.row == 0), "{failures:?}");
    let mut constraints: Vec<usize> = failures.iter().map(|f| f.constraint).collect();
    constraints.dedup();
    let misses = table::misses::<Val, Challenge, _>(&FmaAir, trace, &[]);
    assert!(misses.iter().all(|m| m.1 == 0), "{misses:?}");
    (constraints.len(), misses.into_iter().map(|m| m.0).collect())
}

/// A prover that fits the other columns to a false one. Each row below holds every constraint
/// and lookup of the circuit but the one named: without that one the row would pass, with a
/// false result.
///   * an infinite multiplicand taken for a zero (its significand is 0, as a zero's): the
///     result is the addend, not ±inf: an operand is finite;
///   * `neg` = 1/2: X = (1 - 2·neg)·M is then 0 whatever the sum, an exact cancellation, and
///     the result +0: `assert_bool(neg)`;
///   * `small` = 2 on an exact cancellation (X = 0, no shift): harmless by itself, since any
///     value but 1 forces z = 0: `assert_bool(small)`.
#[test]
fn cheats_rejected() {
    let constraint = (1, vec![]);
    // the honest row of the triple, changed by `f`: what it breaks
    let cheat = |triple: (u32, u32, u32), f: &dyn Fn(&mut FmaRow<Val>)| {
        let mut t = trace(&[triple]);
        assert_eq!(breaks(&t), (0, vec![]));
        f(view_mut(&mut t.values[..WIDTH]));
        assert!(rejected(t.clone()));
        breaks(&t)
    };
    let (b, c) = (1.5f32.to_bits(), 2.25f32.to_bits());
    for sign in [0, 1 << 31] {
        let inf = sign | 0x7F80_0000;
        assert_eq!(
            cheat((sign, b, c), &|r| {
                decode::fill_operand(&mut r.f.a, inf);
                r.a = Val::from_u32(inf);
                assert_eq!(r.y, Val::from_u32(c));
            }),
            constraint
        );
        assert_eq!(
            cheat((b, c, sign), &|r| {
                decode::fill_operand(&mut r.f.c, inf);
                r.c = Val::from_u32(inf);
            }),
            constraint
        );
    }
    // 1.5 · 2 + 2.25 = 5.25, claimed to cancel
    assert_eq!(
        cheat((b, 2f32.to_bits(), c), &|r| {
            assert_eq!(r.y, Val::from_u32(5.25f32.to_bits()));
            r.f.neg = Val::TWO.inverse();
            (r.f.x, r.f.nz, r.f.nz_inv, r.f.xn) = (Val::ZERO, Val::ZERO, Val::ZERO, Val::ZERO);
            (r.f.sh, r.f.pow_sh) = (Val::ZERO, Val::ONE);
            fp32::fill_round(&mut r.f.round, 0, 0);
            range::fill(&mut r.f.biased_min, 0);
            range::fill(&mut r.f.biased_max, 0);
            (r.f.main, r.f.out, r.y) = (Val::ZERO, Val::ZERO, Val::ZERO);
        }),
        constraint
    );
    // 1.5 · 2 - 3 = 0
    assert_eq!(cheat((b, 2f32.to_bits(), (-3f32).to_bits()), &|r| r.f.small = Val::TWO), constraint);
}

fn in_scope(set: Vec<(u32, u32, u32)>) -> Vec<(u32, u32, u32)> {
    set.into_iter().filter(|&(a, b, c)| fma::fma(a, b, c).is_ok()).collect()
}

#[test]
fn constraints_hold() {
    let set = in_scope(triples(2, 12));
    assert!(set.len() > 4000);
    assert_eq!(stark::check_batch(&[FmaAir], vec![trace(&set)], &[vec![]]), (vec![vec![]], true));
}

#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    let set = in_scope(triples(3, 1));
    let t = trace(&set);
    let height = t.values.len() / WIDTH;
    let proof = stark::prove_hidden_batch(HIDDEN_FRI, &config, &[FmaAir], vec![t], vec![vec![]]);
    stark::verify_hidden_batch(HIDDEN_FRI, &config, &[FmaAir], &[height], vec![vec![]], &proof).unwrap();
}

/// One triple per alignment and cap, cancellations (exact, to a small X, by one place), zeros.
fn cases() -> Vec<(u32, u32, u32)> {
    let one = 0x3F80_0000u32;
    let set: Vec<(u32, u32, u32)> = [-40, -25, -24, -8, -3, 0, 1, 12, 26, 27, 40, 53, 54, 80]
        .into_iter()
        .flat_map(|delta: i64| {
            let bc = (delta - 150 + 254) as u32;
            [(0x3FC9_0FDB, 0x402D_F854, bc << 23 | 0x12_3456), (0xBFC9_0FDB, 0x402D_F854, bc << 23 | 0x7F_FFFF)]
        })
        .chain([
            (one, one, one ^ 1 << 31),
            (0x3FC0_0000, 0x3FC0_0000, 0xC010_0000),
            (0x3F80_0001, 0x3F80_0001, 0xBF80_0002),
            (0x3FC9_0FDB, 0x402D_F854, 0xC088_9F5A),
            (0, one, one),
            (0x8000_0000, one, 0x8000_0000),
            (one, 0x4049_0FDB, 0),
            (0, 0, 0),
        ])
        .collect();
    let set = in_scope(set);
    assert_eq!(set.len(), 36);
    set
}

/// The columns that are free by design, each with the column that is zero then: the inverses
/// of values that are zero, and `neg` and `small` after an exact cancellation (X = 0).
fn free_if_zero() -> [(usize, usize); 8] {
    let idx: Vec<usize> = (0..WIDTH).collect();
    let cols: &FmaRow<usize> = view(&idx);
    let f = &cols.f;
    [
        (f.neg, f.x),
        (f.small, f.x),
        (f.nz_inv, f.x),
        (f.sticky_inv, f.sticky),
        (f.c_sticky_inv, f.c_sticky),
        (f.a.class.snz_inv, f.a.class.snz),
        (f.b.class.snz_inv, f.b.class.snz),
        (f.c.class.snz_inv, f.c.class.snz),
    ]
}

/// A row with its free cells set to zero.
fn without_free(row: &[Val]) -> Vec<Val> {
    let mut r = row.to_vec();
    for (free, zero) in free_if_zero() {
        if row[zero] == Val::ZERO {
            r[free] = Val::ZERO;
        }
    }
    r
}

/// A case's neighbours: the same alignment with one quantity changed. A splice of a case with a
/// neighbour differs in what follows from that quantity only, so the one constraint that links
/// it across the cut must reject it.
fn neighbours((a, b, c): (u32, u32, u32)) -> Vec<(u32, u32, u32)> {
    let sign = 1 << 31;
    let mut out = vec![
        (a ^ 0x101, b, c),               // another product
        (a ^ 0x40_0000, b, c),           // another product, its leading bits
        (a, b, c ^ 0x202),               // another addend
        (a, b, c ^ 0x40_0000),
        (a ^ sign, b, c ^ sign),         // both signs: the same magnitudes
        (a ^ sign, b, c),                // add for subtract
        (a, b, c.wrapping_add(1 << 23)), // the addend one binade up, down
        (a, b, c.wrapping_sub(1 << 23)),
        (a.wrapping_add(1 << 23), b, c), // the product one binade up, down
        (a.wrapping_sub(1 << 23), b, c),
        (a, b, 0),                       // no addend, no product
        (0, b, c),
    ];
    out.retain(|&t| t != (a, b, c));
    in_scope(out)
}

/// Rows spliced from two honest ones: the operands and the columns before a cut from one, the
/// result and the columns from the cut on from the other, for every case with each of its
/// neighbours, both ways, and every cut. The columns are in the order they are derived, so a
/// splice holds every constraint within either part: every splice that differs from the honest
/// row of its operands must break a constraint or a lookup across the cut. Removing a constraint
/// that links two columns makes this test fail.
#[test]
fn splices_rejected() {
    let pairs: Vec<((u32, u32, u32), (u32, u32, u32))> = cases().into_iter().flat_map(|t| neighbours(t).into_iter().flat_map(move |n| [(t, n), (n, t)])).collect();
    let mut spliced: Vec<Vec<Val>> = vec![];
    let mut origin: Vec<(usize, usize)> = vec![];
    for (base, chunk) in pairs.chunks(128).enumerate() {
        let honest = trace(&chunk.iter().flat_map(|&(x, y)| [x, y]).collect::<Vec<_>>());
        for i in 0..chunk.len() {
            let (ra, rb) = (&honest.values[2 * i * WIDTH..(2 * i + 1) * WIDTH], &honest.values[(2 * i + 1) * WIDTH..(2 * i + 2) * WIDTH]);
            for cut in 4..WIDTH {
                let mut r = ra.to_vec();
                r[3] = rb[3];
                r[cut..].copy_from_slice(&rb[cut..]);
                // the honest row but for its free cells is no false result
                if without_free(&r) != without_free(ra) && spliced.last() != Some(&r) {
                    spliced.push(r);
                    origin.push((128 * base + i, cut));
                }
            }
        }
    }
    let padding = trace(&[]).values[..WIDTH].to_vec();
    let height = spliced.len().next_power_of_two();
    let mut values: Vec<Val> = spliced.iter().flatten().copied().collect();
    values.extend((spliced.len()..height).flat_map(|_| padding.clone()));
    let (rows, _) = stark::check_batch(&[FmaAir], vec![RowMajorMatrix::new(values, WIDTH)], &[vec![]]);
    let broken: std::collections::HashSet<usize> = rows[0].iter().copied().collect();
    // the others alone, for their lookups
    let mut by_lookup = 0;
    for (i, r) in spliced.iter().enumerate().filter(|(i, _)| !broken.contains(i)) {
        let mut alone = trace(&[]);
        alone.values[..WIDTH].copy_from_slice(r);
        if !rejected(alone) {
            let (pair, cut) = origin[i];
            let (x, y) = pairs[pair];
            let honest = trace(&[x]);
            let differ: Vec<usize> = (0..WIDTH).filter(|&k| honest.values[k] != r[k]).collect();
            panic!("the splice of {x:#010x?} with {y:#010x?} at column {cut} is accepted: result {:#x} for {:#x}, columns that differ from the honest row: {differ:?}", r[3].as_canonical_u64(), honest.values[3].as_canonical_u64());
        }
        by_lookup += 1;
    }
    println!("{} pairs, {} splices rejected, {by_lookup} of them by a lookup only", pairs.len(), spliced.len());
}

/// Every column of a row is fixed by its operands: with any single cell changed by +1 or -1,
/// the row breaks a constraint or a lookup. The exceptions are free by design and feed nothing:
/// the inverses of values that are zero, and `neg` and `small` after an exact cancellation (X = 0).
/// Removing a constraint that fixes a column makes this test fail.
#[test]
fn every_column_is_fixed() {
    let set = cases();
    let honest = trace(&set);
    assert!(!rejected(honest.clone()));
    let idx: Vec<usize> = (0..WIDTH).collect();
    let cols: &FmaRow<usize> = view(&idx);
    let f = &cols.f;
    let free_if_zero = free_if_zero();
    let (mut checked, mut free) = (0, 0);
    for (r, t) in set.iter().enumerate() {
        for col in 0..WIDTH {
            let cell = honest.values[r * WIDTH + col];
            if free_if_zero.iter().any(|&(c, zero)| c == col && honest.values[r * WIDTH + zero] == Val::ZERO) {
                let mut other = honest.clone();
                other.values[r * WIDTH + col] = if col == f.neg || col == f.small { Val::ONE - cell } else { cell + Val::ONE };
                assert!(!rejected(other), "{t:#x?}: free column {col}");
                free += 1;
                continue;
            }
            for delta in [Val::ONE, -Val::ONE] {
                let mut bad = honest.clone();
                bad.values[r * WIDTH + col] = cell + delta;
                assert!(rejected(bad), "{t:#x?}, column {col}, value {} + {}", cell.as_canonical_u64(), delta.as_canonical_u64());
                checked += 1;
            }
        }
    }
    println!("{checked} single-cell changes rejected, {free} free cells");
}
