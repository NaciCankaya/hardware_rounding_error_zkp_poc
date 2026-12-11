//! MUFU.LG2 (`lg2.rs`): the closed form against the emulator's results (`lg2_vectors.json`,
//! written by `gen_lg2_vectors.py` from the measured table), and its constraints.

use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::InteractionBuilder;
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::cols::{view, view_mut};
use poc_zk::lg2::{self, Lg2Cols};
use poc_zk::range;
use poc_zk::stark::{self, Challenge, HIDDEN_FRI, Val};
use poc_zk::table::{self, Table};
use serde::Deserialize;

#[derive(Deserialize)]
struct Vectors {
    lg2: Vec<(String, String)>,
    lg2_sums: [u64; 2],
}

fn vectors() -> Vec<(u32, u32)> {
    let v: Vectors = serde_json::from_str(include_str!("lg2_vectors.json")).unwrap();
    v.lg2.iter().map(|(a, b)| (u32::from_str_radix(a, 16).unwrap(), u32::from_str_radix(b, 16).unwrap())).collect()
}

/// `gen_lg2_vectors.py`'s two weighted sums of a table, modulo 2^64.
fn sums(table: impl Iterator<Item = u64>) -> [u64; 2] {
    let mut s = [0u64; 2];
    for (i, t) in table.enumerate() {
        let i = i as u64;
        s[0] = s[0].wrapping_add(t.wrapping_mul(2 * i + 1));
        s[1] = s[1].wrapping_add(t.wrapping_mul(t).wrapping_mul(i + 7));
    }
    s
}

/// The function is the emulator's on the vectors, and its table F(m) is that of
/// `research/lg2_datapath.py`, which is checked against the measured table on every positive
/// normal input. Values outside the scope are rejected.
#[test]
fn vectors_reproduced() {
    let v = vectors();
    assert!(v.len() > 2000);
    for &(x, y) in &v {
        assert_eq!(lg2::lg2(x), Ok(y), "lg2({x:#010x})");
    }
    let s: Vectors = serde_json::from_str(include_str!("lg2_vectors.json")).unwrap();
    assert_eq!(sums((0..1u64 << 23).map(lg2::log_fixed)), s.lg2_sums);
    // a few values by hand: 1.0 gives +0, 2.0 gives 1.0, 0.5 gives -(1 - 2^-23) (not -1), 2^-126
    // gives -(126 - 2^-17), the largest value 128 - 2^-17
    for (x, y) in [(0x3F80_0000, 0), (0x4000_0000, 0x3F80_0000), (0x3F00_0000, 0xBF7F_FFFE), (0x0080_0000, 0xC2FB_FFFF), (0x7F7F_FFFF, 0x42FF_FFFF)] {
        assert_eq!(lg2::lg2(x), Ok(y), "lg2({x:#010x})");
    }
    // out of scope: ±0, a subnormal, negative values, ±inf, NaN
    for x in [0, 0x8000_0000, 0x0000_0001, 0x007F_FFFF, 0xBF80_0000, 0x8080_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0000] {
        assert!(lg2::lg2(x).is_err(), "lg2({x:#010x})");
    }
}

// ---------------------------------------------------------------- the gadget in an AIR

#[repr(C)]
struct Lg2Row<T> {
    x: T,
    y: T,
    f: Lg2Cols<T>,
}

const WIDTH: usize = size_of::<Lg2Row<u8>>();

/// One evaluation per row: y = lg2(x).
#[derive(Clone, Copy, Debug)]
struct Lg2Air;

/// The trace of lg2 on `xs`, padded with lg2(1.0).
fn trace(xs: &[u32]) -> RowMajorMatrix<Val> {
    let height = xs.len().max(256).next_power_of_two();
    let mut values = Val::zero_vec(WIDTH * height);
    for (i, row) in values.chunks_mut(WIDTH).enumerate() {
        let x = xs.get(i).copied().unwrap_or(lg2::ONE);
        let r: &mut Lg2Row<Val> = view_mut(row);
        (r.x, r.y) = (Val::from_u32(x), Val::from_u32(lg2::fill(&mut r.f, x).unwrap()));
    }
    RowMajorMatrix::new(values, WIDTH)
}

impl<F: Field> BaseAir<F> for Lg2Air {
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

impl<AB: InteractionBuilder> Air<AB> for Lg2Air
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let row: Vec<AB::Var> = builder.main().current_slice().to_vec();
        let c: &Lg2Row<AB::Var> = view(&row);
        let (x, y) = lg2::eval::<AB>(builder, &c.f);
        builder.assert_eq(x, c.x);
        builder.assert_eq(y, c.y);
    }
}

/// Inputs over the cases: x = 1.0 (+0, its magnitude 7377 shifted left by 11), the smallest
/// and largest exponents (shifted right by 19), a negative S just below 1.0 (the smallest
/// magnitude, 813, shifted left by 14), magnitudes shifted left by 9 and 1 and right by 0, 6,
/// 12, 13 and 17, the start of segment 33 and the last segment, the squarer's first partial
/// products (2^10 + 2^8), and the mantissa where a negative S is inverted rather than negated.
const XS: [u32; 14] = [
    0x3F80_0000, 0x0080_0000, 0x7F7F_FFFF, 0x3F7F_FFFF, 0x3F80_0001, 0x3F80_0200, 0x3F80_0400, 0x4040_0000, 0x4049_0FDB, 0x3F7E_0000,
    0x3FC2_0000, 0x3F80_0500, 0x3F7F_F73D, 0x4CBE_BC20,
];

/// The honest rows of the uniqueness check (`export.rs`): the pattern x given, y sought.
#[test]
fn export() {
    use poc_zk::export::{columns, export, fp32_patterns};

    let xs: Vec<u32> = XS.iter().copied().chain(fp32_patterns(4000, 7).into_iter().filter(|&x| lg2::lg2(x).is_ok()).take(400)).collect();
    let t = trace(&xs);
    let rows: Vec<Vec<Val>> = t.values.chunks(WIDTH).take(xs.len()).map(|r| r.to_vec()).collect();
    let idx = columns::<Lg2Row<usize>>();
    let r: &Lg2Row<usize> = view(&idx);
    export("lg2", &Lg2Air, &[], &[r.x], &[r.y], &rows);
}

/// Whether the AIR rejects the trace: a row breaks a constraint, or a lookup is no table entry.
fn rejected(t: RowMajorMatrix<Val>) -> bool {
    let (rows, balanced) = stark::check_batch(&[Lg2Air], vec![t], &[vec![]]);
    !rows[0].is_empty() || !balanced
}

#[test]
fn constraints_hold() {
    let xs: Vec<u32> = vectors().into_iter().map(|p| p.0).chain(XS).collect();
    // the y column is the vectors' result (`vectors_reproduced`)
    assert_eq!(stark::check_batch(&[Lg2Air], vec![trace(&xs)], &[vec![]]), (vec![vec![]], true));
}

/// Every vector with a false result, y with its lowest bit flipped (one unit in the last place),
/// its sign flipped, or y = lg2 of the next input: each row is rejected.
#[test]
fn wrong_results_rejected() {
    let v = vectors();
    let xs: Vec<u32> = v.iter().map(|p| p.0).collect();
    for (name, wrong) in [
        ("last bit", Box::new(|_: u32, y: u32| y ^ 1) as Box<dyn Fn(u32, u32) -> u32>),
        ("sign", Box::new(|_, y| y ^ 0x8000_0000)),
        ("next input's", Box::new(|x: u32, _| lg2::lg2(x + 1).unwrap_or(0))),
    ] {
        let mut t = trace(&xs);
        let mut changed = vec![];
        for (i, &(x, y)) in v.iter().enumerate() {
            let w = wrong(x, y);
            if w != y {
                let r: &mut Lg2Row<Val> = view_mut(&mut t.values[i * WIDTH..(i + 1) * WIDTH]);
                r.y = Val::from_u32(w);
                changed.push(i);
            }
        }
        let (rows, _) = stark::check_batch(&[Lg2Air], vec![t], &[vec![]]);
        assert_eq!(rows[0], changed, "{name}: not exactly the changed rows are rejected");
        println!("{name}: {} false results rejected", changed.len());
    }
}

#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    let t = trace(&XS);
    let height = t.values.len() / WIDTH;
    let proof = stark::prove_hidden_batch(HIDDEN_FRI, &config, &[Lg2Air], vec![t], vec![vec![]]);
    stark::verify_hidden_batch(HIDDEN_FRI, &config, &[Lg2Air], &[height], vec![vec![]], &proof).unwrap();
}

/// Rows spliced from two honest ones: the input and the columns before a cut from one, the
/// result and the columns from the cut on from the other, for every pair and every cut (as
/// `tests/mufu.rs`): every splice that differs from the honest row of its input must break a
/// constraint or a lookup across the cut.
#[test]
fn splices_rejected() {
    let honest = trace(&XS);
    let row = |i: usize| &honest.values[i * WIDTH..(i + 1) * WIDTH];
    let mut spliced: Vec<Vec<Val>> = vec![];
    for a in 0..XS.len() {
        for b in (0..XS.len()).filter(|&b| b != a) {
            for cut in 2..WIDTH {
                let mut r = row(a).to_vec();
                r[1] = row(b)[1];
                r[cut..].copy_from_slice(&row(b)[cut..]);
                if r != row(a) && spliced.last() != Some(&r) {
                    spliced.push(r);
                }
            }
        }
    }
    let height = spliced.len().max(256).next_power_of_two();
    let mut values: Vec<Val> = spliced.iter().flatten().copied().collect();
    values.extend((spliced.len()..height).flat_map(|_| row(0).to_vec()));
    let (rows, _) = stark::check_batch(&[Lg2Air], vec![RowMajorMatrix::new(values, WIDTH)], &[vec![]]);
    let broken: std::collections::HashSet<usize> = rows[0].iter().copied().collect();
    let mut by_lookup = 0;
    for (i, r) in spliced.iter().enumerate().filter(|(i, _)| !broken.contains(i)) {
        let mut alone = honest.clone();
        alone.values[..WIDTH].copy_from_slice(r);
        assert!(rejected(alone), "splice {i} is accepted");
        by_lookup += 1;
    }
    println!("{} splices rejected, {by_lookup} of them by a lookup only", spliced.len());
}

/// Every column of a row is fixed by its x: with any single cell changed by +1 or -1, the row
/// breaks a constraint or a lookup. The one exception is free by design and feeds nothing
/// else: the inverse of x - 1.0 for x = 1.0.
#[test]
fn every_column_is_fixed() {
    let honest = trace(&XS);
    assert!(!rejected(honest.clone()));
    let idx: Vec<usize> = (0..WIDTH).collect();
    let cols: &Lg2Row<usize> = view(&idx);
    let mut checked = 0;
    for (r, x) in XS.iter().enumerate() {
        for col in 0..WIDTH {
            let cell = honest.values[r * WIDTH + col];
            if col == cols.f.nz_inv && *x == lg2::ONE {
                let mut other = honest.clone();
                other.values[r * WIDTH + col] = cell + Val::ONE;
                assert!(!rejected(other), "x = {x:#010x}, free column {col}");
                continue;
            }
            for delta in [Val::ONE, -Val::ONE] {
                let mut bad = honest.clone();
                bad.values[r * WIDTH + col] = cell + delta;
                assert!(rejected(bad), "x = {x:#010x}, column {col}, value {} + {}", cell.as_canonical_u64(), delta.as_canonical_u64());
                checked += 1;
            }
        }
    }
    println!("{checked} single-cell changes");
}

/// What the first row of a trace breaks: how many constraints, and which lookups are no entry
/// of their table. No other row breaks anything.
fn breaks(t: &RowMajorMatrix<Val>) -> (usize, Vec<Table>) {
    let failures = p3_air::check_all_constraints(&Lg2Air, t, &[], None).failures;
    assert!(failures.iter().all(|f| f.row == 0), "{failures:?}");
    let mut constraints: Vec<usize> = failures.iter().map(|f| f.constraint).collect();
    constraints.dedup();
    let misses = table::misses::<Val, Challenge, _>(&Lg2Air, t, &[]);
    assert!(misses.iter().all(|m| m.1 == 0), "{misses:?}");
    (constraints.len(), misses.into_iter().map(|m| m.0).collect())
}

/// The columns after the interpolation, refitted to a claimed F (a field element) and its
/// remainder: the magnitude and the columns after it (`shift_to`). Returns the result.
fn refit(r: &mut Lg2Row<Val>, f: Val, f_rem: u64) -> Val {
    let v = Val::from_u64;
    (r.f.f[0], r.f.f[1], r.f.f[2]) = (f, Val::ZERO, Val::ZERO);
    if f.as_canonical_u64() < 1 << 36 {
        range::fill(&mut r.f.f, f.as_canonical_u64() as i64);
    }
    r.f.f_rem[0] = v(f_rem);
    let s = (r.f.biased - v(127)) * v(1 << lg2::FRAC) + f;
    let mag = s - r.f.neg * (s * Val::TWO + Val::ONE);
    shift_to(r, mag)
}

/// The columns from the magnitude on, refitted to a claimed magnitude: an integer one gets the
/// shift and direction of its leading bit, a field element keeps the row's; then its top 24
/// bits, the bits below them, and the result. Returns the result.
fn shift_to(r: &mut Lg2Row<Val>, mag: Val) -> Val {
    let v = Val::from_u64;
    r.f.mag = mag;
    let m = mag.as_canonical_u64();
    if m < 1 << 50 {
        let msb = 63 - i64::from(m.leading_zeros());
        let (left, shift) = (msb < 23, (msb - 23).abs());
        r.f.left = Val::from_bool(left);
        (r.f.shift, r.f.pow) = (v(shift as u64), v(1 << shift));
        range::fill(&mut r.f.shift_slack, if left { shift - 1 } else { 0 });
    }
    let sig = if r.f.left == Val::ONE {
        range::fill(&mut r.f.rem, 0);
        range::fill(&mut r.f.rem_slack, 0);
        mag * r.f.pow
    } else {
        let p = r.f.pow.as_canonical_u64();
        range::fill(&mut r.f.rem, (m % p) as i64);
        range::fill(&mut r.f.rem_slack, (p - 1 - m % p) as i64);
        v(m / p)
    };
    set_sig(r, sig)
}

/// The fraction bits and the result for a significand. Returns the result.
fn set_sig(r: &mut Lg2Row<Val>, sig: Val) -> Val {
    let v = Val::from_u64;
    let frac = sig - v(1 << 23);
    (r.f.frac[0], r.f.frac[1]) = (frac, Val::ZERO);
    if frac.as_canonical_u64() < 1 << 32 {
        range::fill(&mut r.f.frac, frac.as_canonical_u64() as i64);
    }
    let shift = r.f.shift;
    let biased_out = v(114) + shift - r.f.left * shift * Val::TWO;
    let out = r.f.nz * (r.f.neg * v(1 << 31) + biased_out * v(1 << 23) + frac);
    (r.f.out, r.y) = (out, out);
    out
}

/// MUFU.LG2 against a prover that fits the other columns to a false one. Each row below holds
/// every constraint and lookup of the circuit but the one named: without that one the row
/// would pass, with a false result or for a value that is no positive normal pattern. Removing
/// any constraint of `lg2::eval` but the one named last makes this test or
/// `every_column_is_fixed` fail (checked by hand, one at a time).
///
/// One constraint each:
///   * bits of xl that are not bits (2, 0 in places 15, 16 for 0, 1): the squarer keeps other
///     partial products, and F, the magnitude and the result follow: `assert_bool`;
///   * `neg` = 2 for x = 0.75: the bound on the exponent still holds (379 - 3·126 = 1), the
///     magnitude is 3·|S| - 2, and the "pattern" 2^32 more than a result: `assert_bool`;
///   * `left` = -1 at a shift of 0 (`shift_slack` 1): both shifts are then none, and the result
///     the same: `assert_bool`, which only pins the column;
///   * x = 1.0 declared not to be 1.0 (the datapath's F(0) · 2^-36, not +0), and 2.0 declared
///     to be 1.0 (+0): the two halves of `is_nonzero`;
///   * the magnitude 2^13 more, for 3.0 (shifted right by 13): the result one unit in the last
///     place more: the magnitude's equation;
///   * for 3.0, the significand one more with the remainder unchanged: the right shift's
///     equation.
///
/// One lookup each:
///   * F one less with a remainder of 4 more, for x = 1 + 2^-23 (the result 2^9 units in the
///     last place less): the 2 bits of `f_rem`;
///   * a remainder one off, F the field element that fits (F - 1/4), for x = 1 + 2^-23, whose
///     magnitude is shifted left by 9: the magnitude times 2^9 is then an integer, 2^7 less
///     than the true one's, and the result 2^7 units in the last place less: the 36 bits of F;
///   * a significand of 25 bits under the exponent one less (3.0 shifted right by 12, not 13):
///     the 23 bits of `frac`;
///   * the significand one more with the remainder 2^13 less, which is negative, for 3.0: the
///     32 bits of `rem` (`rem_slack`, 2^shift - 1 - rem, is then below 2^14);
///   * a right-shifted significand one less with a remainder of 2^shift more: `rem_slack`;
///   * a magnitude in [2^23, 2^24) shifted left by 0 (the same result): `shift_slack`;
///   * a negative x as the exponent 256 more (the same pattern): `hi_slack`;
///   * 2^shift + 1 as the power of two, for 1.984375 (shifted right by 12): `Pow2`.
///
/// `side` ties `neg` to the exponent; with the other sign the magnitude is a field element
/// near p, which no shift by at most 31 to the right or 16 to the left brings to 24 bits, so
/// only `every_column_is_fixed` notices its absence. One check no row can break alone: the 6
/// bits of the segment, which the ROM's keys (0..64) already give.
#[test]
fn lg2_cheats_rejected() {
    let v = Val::from_u64;
    let constraint = (1, vec![]);
    let range_check = |lookups: usize| (0, vec![Table::Range; lookups]);
    let cheat = |x: u32, f: &dyn Fn(&mut Lg2Row<Val>)| {
        let mut t = trace(&[x]);
        assert_eq!(breaks(&t), (0, vec![]));
        f(view_mut(&mut t.values[..WIDTH]));
        assert!(rejected(t.clone()));
        breaks(&t)
    };

    // xl = 0x10004 (x = 1.0 + 0x10004 · 2^-23): bits 2, 0 in places 15, 16
    let x = 0x3F81_0004u32;
    let xl = u64::from(x & 0x1_FFFF);
    assert_eq!(xl, 0x1_0004);
    let (c0, c1, c2) = lg2::ROM[0];
    assert_eq!(
        cheat(x, &|r| {
            let mut bits: Vec<u64> = (0..lg2::XL_BITS).map(|i| (xl >> i) & 1).collect();
            (bits[15], bits[16]) = (2, 0);
            let mut q = 0;
            for i in 0..lg2::XL_BITS {
                if 2 * i >= lg2::SQUARER_CUT {
                    q += bits[i] << (2 * i - lg2::SQUARER_CUT);
                }
                for j in (i + 1).max(lg2::SQUARER_CUT.saturating_sub(i + 1))..lg2::XL_BITS {
                    q += (bits[i] * bits[j]) << (i + j + 1 - lg2::SQUARER_CUT);
                }
            }
            assert_ne!(q, lg2::square(xl));
            let sum = (c0 << lg2::C0_SHIFT) + c1 * xl + lg2::BIAS - c2 * q;
            (r.f.xl[15], r.f.xl[16]) = (Val::TWO, Val::ZERO);
            let out = refit(r, v(sum >> 2), sum & 3);
            assert_ne!(out, v(u64::from(lg2::lg2(x).unwrap())));
        }),
        constraint
    );
    // 1.0 as not 1.0: nz = 1 needs an inverse of 0; 2.0 as 1.0: nz = 0 needs x = 1.0
    assert_eq!(
        cheat(lg2::ONE, &|r| {
            (r.f.nz, r.f.nz_inv) = (Val::ONE, Val::ONE);
            let out = refit(r, v(lg2::log_fixed(0)), lg2::sum(0) & 3);
            assert_eq!(out, v(0x33E6_8800)); // 7377 · 2^-36
        }),
        constraint
    );
    assert_eq!(
        cheat(0x4000_0000, &|r| {
            (r.f.nz, r.f.nz_inv) = (Val::ZERO, Val::ZERO);
            assert_eq!(refit(r, v(lg2::log_fixed(0)), lg2::sum(0) & 3), Val::ZERO);
        }),
        constraint
    );

    // x = 1 + 2^-23: F(1) = 19195, a magnitude below 2^15 shifted left by 9. F one less with
    // f_rem 4 more: the result 2^9 units in the last place less
    let x = 0x3F80_0001u32;
    let rem = lg2::sum(1) & 3;
    assert_eq!(
        cheat(x, &|r| {
            let out = refit(r, v(lg2::log_fixed(1) - 1), rem + 4);
            assert_eq!(out, v(u64::from(lg2::lg2(x).unwrap()) - (1 << 9)));
        }),
        range_check(1)
    );
    // the remainder one more, F = (sum - rem - 1) / 4 in the field
    assert!(rem < 3);
    assert_eq!(
        cheat(x, &|r| {
            assert_eq!((r.f.left, r.f.shift), (Val::ONE, v(9)));
            let f = (v(lg2::sum(1)) - v(rem + 1)) * v(4).inverse();
            let out = refit(r, f, rem + 1);
            assert_eq!(out, v(u64::from(lg2::lg2(x).unwrap()) - (1 << 7)));
        }),
        range_check(1)
    );
    // 3.0 (a right shift by 13): the significand one less, the remainder 2^13 more
    assert_eq!(
        cheat(0x4040_0000, &|r| {
            assert_eq!((r.f.left, r.f.shift), (Val::ZERO, v(13)));
            let rem = r.f.rem[0] + v(1 << 13);
            (r.f.rem[0], r.f.rem[1]) = (rem, Val::ZERO);
            r.f.rem_slack[0] = v((1 << 13) - 1) - rem;
            r.f.rem_slack[1] = Val::ZERO;
            let frac = r.f.frac[0].as_canonical_u64() + (r.f.frac[1].as_canonical_u64() << 16);
            range::fill(&mut r.f.frac, frac as i64 - 1);
            (r.f.out, r.y) = (r.f.out - Val::ONE, r.y - Val::ONE);
        }),
        range_check(1)
    );
    // 1 + 1024 · 2^-23: F = 12,108,282, in [2^23, 2^24), shifted left by 0 instead of right by 0
    assert_eq!(
        cheat(0x3F80_0400, &|r| {
            assert_eq!((r.f.left, r.f.shift), (Val::ZERO, Val::ZERO));
            r.f.left = Val::ONE;
            r.f.shift_slack[0] = -Val::ONE;
        }),
        range_check(2)
    );
    // 0.75 (biased 126, S < 0) with neg = 2: |S| = 0.415 · 2^36, the magnitude 3·|S| - 2
    let x = 0x3F40_0000u32;
    let m = u64::from(x & 0x7F_FFFF);
    assert_eq!(
        cheat(x, &|r| {
            r.f.neg = Val::TWO;
            range::fill(&mut r.f.side, 1);
            let out = refit(r, v(lg2::log_fixed(m)), lg2::sum(m) & 3);
            assert!(out.as_canonical_u64() >= 1 << 32);
        }),
        constraint
    );
    // 1 + 1024 · 2^-23 (a magnitude in [2^23, 2^24), no shift): left = -1
    assert_eq!(
        cheat(0x3F80_0400, &|r| {
            assert_eq!((r.f.left, r.f.shift), (Val::ZERO, Val::ZERO));
            r.f.left = -Val::ONE;
            range::fill(&mut r.f.shift_slack, 1);
        }),
        constraint
    );
    // 3.0 (a right shift by 13): the magnitude 2^13 more; the significand one more
    let x = 0x4040_0000u32;
    let honest = v(u64::from(lg2::lg2(x).unwrap()));
    assert_eq!(
        cheat(x, &|r| {
            assert_eq!((r.f.left, r.f.shift), (Val::ZERO, v(13)));
            assert_eq!(shift_to(r, r.f.mag + v(1 << 13)), honest + Val::ONE);
        }),
        constraint
    );
    assert_eq!(
        cheat(x, &|r| {
            let sig = r.f.frac[0] + r.f.frac[1] * v(1 << 16) + v(1 << 23);
            assert_eq!(set_sig(r, sig + Val::ONE), honest + Val::ONE);
        }),
        constraint
    );
    // 3.0 shifted right by 12: a significand of 25 bits, the result off
    assert_eq!(
        cheat(x, &|r| {
            let m = r.f.mag.as_canonical_u64();
            (r.f.shift, r.f.pow) = (v(12), v(1 << 12));
            range::fill(&mut r.f.rem, (m & 0xFFF) as i64);
            range::fill(&mut r.f.rem_slack, 0xFFF - (m & 0xFFF) as i64);
            assert!(m >> 12 >= 1 << 24);
            assert_ne!(set_sig(r, v(m >> 12)), honest);
        }),
        range_check(1)
    );
    // 3.0: the significand one more, the remainder 2^13 less (negative)
    assert_eq!(
        cheat(x, &|r| {
            let rem = r.f.rem[0] + r.f.rem[1] * v(1 << 16) - v(1 << 13);
            (r.f.rem[0], r.f.rem[1]) = (rem, Val::ZERO);
            range::fill(&mut r.f.rem_slack, ((v((1 << 13) - 1) - rem).as_canonical_u64()) as i64);
            let sig = r.f.frac[0] + r.f.frac[1] * v(1 << 16) + v(1 << 23);
            assert_eq!(set_sig(r, sig + Val::ONE), honest + Val::ONE);
        }),
        range_check(1)
    );
    // 1.984375 (biased 127, a right shift by 12): 4097 as 2^12
    let x = 0x3FFE_0000u32;
    assert_eq!(
        cheat(x, &|r| {
            assert_eq!((r.f.left, r.f.shift), (Val::ZERO, v(12)));
            let m = r.f.mag.as_canonical_u64();
            r.f.pow = v(4097);
            range::fill(&mut r.f.rem, (m % 4097) as i64);
            range::fill(&mut r.f.rem_slack, 4096 - (m % 4097) as i64);
            assert!(m / 4097 >= 1 << 23);
            assert_ne!(set_sig(r, v(m / 4097)), v(u64::from(lg2::lg2(x).unwrap())));
        }),
        (0, vec![Table::Pow2])
    );
    // -2.5 as the exponent 128 + 256 (the same pattern): the result of 2.5 · 2^256
    let x = 0xC020_0000u32;
    assert_eq!(
        {
            let mut t = trace(&[0x4020_0000]);
            let r: &mut Lg2Row<Val> = view_mut(&mut t.values[..WIDTH]);
            let out = lg2::fill_fields(&mut r.f, 128 + 256, 0x20_0000);
            (r.x, r.y) = (v(u64::from(x)), v(out));
            assert_eq!(out, 0x4380_A934); // 257 + log2(1.25), truncated
            assert!(rejected(t.clone()));
            breaks(&t)
        },
        range_check(1)
    );
}

/// `lg2` is the emulator's MUFU.LG2 (`poc/lg2.py` on the measured table) on every positive
/// normal input, with the H100's table (POC_TABLES, as `poc/config.py`; about a minute):
///     POC_TABLES=TABLES_DIR \
///         cargo test --release --test lg2 exhaustive_lg2 -- --ignored --nocapture
#[test]
#[ignore]
fn exhaustive_lg2() {
    use p3_maybe_rayon::prelude::*;
    let path = format!("{}/H100/mufu_lg2.npy", std::env::var("POC_TABLES").expect("POC_TABLES: the hardware tables"));
    let b = std::fs::read(&path).unwrap();
    let len = u16::from_le_bytes([b[8], b[9]]) as usize;
    let header = String::from_utf8_lossy(&b[10..10 + len]);
    assert!(header.contains("'<i8'") && header.contains("(8388608,)"), "{path}: {header}");
    let table: Vec<i64> = b[10 + len..].chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(table.len(), 1 << 23);
    // the emulator: S = n·2^36 + F(m), its magnitude (S or -S - 1) truncated to 24 bits, through
    // the f64 of the magnitude (exact below 2^53) rather than lg2::convert
    let emulate = |biased: u32, m: u32| -> u32 {
        let s = ((i64::from(biased) - 127) << 36) + table[m as usize];
        let mag = if s < 0 { -s - 1 } else { s };
        let d = (mag as f64 * 2f64.powi(-36)).to_bits();
        let e = ((d >> 52) as u32) - 1023 + 127;
        (u32::from(s < 0) << 31) | (e << 23) | ((d >> 29) as u32 & 0x7F_FFFF)
    };
    let bad: usize = (0..1u32 << 23)
        .into_par_iter()
        .map(|m| (1..=254u32).filter(|&e| (e << 23 | m) != lg2::ONE && lg2::lg2(e << 23 | m) != Ok(emulate(e, m))).count())
        .sum();
    assert_eq!(bad, 0);
    println!("{} values of x agree", 254u64 << 23);
}
