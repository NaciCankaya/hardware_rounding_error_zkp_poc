//! MUFU.EX2 and MUFU.RCP (`ex2.rs`, `rcp.rs`): the closed forms against the emulator's results
//! (`mufu_vectors.json`, written by `gen_mufu_vectors.py`), and their constraints.

use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::InteractionBuilder;
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::cols::{view, view_mut};
use poc_zk::ex2::{self, Ex2Cols};
use poc_zk::rcp::{self, RcpCols};
use poc_zk::stark::{self, HIDDEN_FRI, Val};
use serde::Deserialize;

#[derive(Deserialize)]
struct Vectors {
    ex2: Vec<(String, String)>,
    rcp: Vec<(String, String)>,
    ex2_sums: [u64; 2],
    rcp_sums: [u64; 2],
}

fn vectors() -> Vectors {
    serde_json::from_str(include_str!("mufu_vectors.json")).unwrap()
}

fn pairs(v: &[(String, String)]) -> Vec<(u32, u32)> {
    v.iter().map(|(a, b)| (u32::from_str_radix(a, 16).unwrap(), u32::from_str_radix(b, 16).unwrap())).collect()
}

/// `gen_mufu_vectors.py`'s two weighted sums of a table, modulo 2^64.
fn sums(table: impl Iterator<Item = u64>) -> [u64; 2] {
    let mut s = [0u64; 2];
    for (i, t) in table.enumerate() {
        let i = i as u64;
        s[0] = s[0].wrapping_add(t.wrapping_mul(2 * i + 1));
        s[1] = s[1].wrapping_add(t.wrapping_mul(t).wrapping_mul(i + 7));
    }
    s
}

/// The functions are the emulator's on the vectors, and their significand tables are those of
/// `research/ex2_datapath.py` and `research/rcp_datapath.py`, which are checked against the
/// measured tables on every input.
#[test]
fn vectors_reproduced() {
    let v = vectors();
    for (x, y) in pairs(&v.ex2) {
        assert_eq!(ex2::ex2(x), Ok(y), "ex2({x:#010x})");
    }
    for (x, y) in pairs(&v.rcp) {
        assert_eq!(rcp::rcp(x), Ok(y), "rcp({x:#010x})");
    }
    assert_eq!(sums((0..1u64 << 23).map(|f| ex2::significand(f) - (1 << 23))), v.ex2_sums);
    assert_eq!(sums((0..1u64 << 23).map(|m| rcp::significand(m) - (1 << 23))), v.rcp_sums);
    // out of scope
    for x in [0x7FC0_0000, 0xFFC0_0001, 0x7F80_0001] {
        assert!(ex2::ex2(x).is_err());
    }
    for x in [0, 0x8000_0000, 0x007F_FFFF, 0xBF80_0000, 0x7E80_0000, 0x7F80_0000, 0x7FC0_0000] {
        assert!(rcp::rcp(x).is_err(), "rcp({x:#010x})");
    }
}

// ---------------------------------------------------------------- the gadgets in an AIR

#[repr(C)]
struct Ex2Row<T> {
    x: T,
    y: T,
    f: Ex2Cols<T>,
}

#[repr(C)]
struct RcpRow<T> {
    x: T,
    y: T,
    f: RcpCols<T>,
}

/// One evaluation per row: y = f(x).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FnAir {
    Ex2,
    Rcp,
}

impl FnAir {
    fn width(self) -> usize {
        match self {
            Self::Ex2 => size_of::<Ex2Row<u8>>(),
            Self::Rcp => size_of::<RcpRow<u8>>(),
        }
    }

    /// The trace of f on `xs`, padded with f(0) (EX2) or f(1.0) (RCP).
    fn trace(self, xs: &[u32]) -> RowMajorMatrix<Val> {
        let (w, height) = (self.width(), xs.len().max(256).next_power_of_two());
        let mut values = Val::zero_vec(w * height);
        for (i, row) in values.chunks_mut(w).enumerate() {
            match self {
                Self::Ex2 => {
                    let x = xs.get(i).copied().unwrap_or(0);
                    let r: &mut Ex2Row<Val> = view_mut(row);
                    (r.x, r.y) = (Val::from_u32(x), Val::from_u32(ex2::fill(&mut r.f, x).unwrap()));
                }
                Self::Rcp => {
                    let x = xs.get(i).copied().unwrap_or(0x3F80_0000);
                    let r: &mut RcpRow<Val> = view_mut(row);
                    (r.x, r.y) = (Val::from_u32(x), Val::from_u32(rcp::fill(&mut r.f, x).unwrap()));
                }
            }
        }
        RowMajorMatrix::new(values, w)
    }
}

impl<F: Field> BaseAir<F> for FnAir {
    fn width(&self) -> usize {
        FnAir::width(*self)
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

impl<AB: InteractionBuilder> Air<AB> for FnAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let row: Vec<AB::Var> = builder.main().current_slice().to_vec();
        match self {
            Self::Ex2 => {
                let c: &Ex2Row<AB::Var> = view(&row);
                let (x, y) = ex2::eval::<AB>(builder, &c.f);
                builder.assert_eq(x, c.x);
                builder.assert_eq(y, c.y);
            }
            Self::Rcp => {
                let c: &RcpRow<AB::Var> = view(&row);
                let (x, y) = rcp::eval::<AB>(builder, &c.f);
                builder.assert_eq(x, c.x);
                builder.assert_eq(y, c.y);
            }
        }
    }
}

/// Whether the AIR rejects the trace: a row breaks a constraint, or a lookup is no table entry.
fn rejected(air: FnAir, trace: RowMajorMatrix<Val>) -> bool {
    let (rows, balanced) = stark::check_batch(&[air], vec![trace], &[vec![]]);
    !rows[0].is_empty() || !balanced
}

#[test]
fn constraints_hold() {
    let v = vectors();
    for (air, xs) in [(FnAir::Ex2, pairs(&v.ex2)), (FnAir::Rcp, pairs(&v.rcp))] {
        let xs: Vec<u32> = xs.into_iter().map(|p| p.0).collect();
        let trace = air.trace(&xs);
        // the y column is the vectors' result
        assert_eq!(stark::check_batch(&[air], vec![trace], &[vec![]]), (vec![vec![]], true), "{air:?}");
    }
}

#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    for (air, xs) in [(FnAir::Ex2, vec![0xBF00_0000u32, 0x3F00_0000, 0xC2FC_0001, 0, 0x4300_0000]), (FnAir::Rcp, vec![0x3F80_0000, 0x4049_0FDB, 0x4680_0001])] {
        let trace = air.trace(&xs);
        let height = trace.values.len() / air.width();
        let proof = stark::prove_hidden_batch(HIDDEN_FRI, &config, &[air], vec![trace], vec![vec![]]);
        stark::verify_hidden_batch(HIDDEN_FRI, &config, &[air], &[height], vec![vec![]], &proof).unwrap();
    }
}

/// Inputs over the cases: for EX2 tiny, mid (shifted left and right, each sign, a whole negative,
/// a flushed one), big, ±inf and ±0.
const EX2_XS: [u32; 19] = [
    0x3380_0001, 0xB380_0001, 0x4049_0FDB, 0xC049_0FDB, 0x3E99_999A, 0xBE99_999A, 0x3400_0000, 0xB400_0000, 0xC080_0000, 0xC2FE_0001, 0xC2FC_0000,
    0x3F80_0000, 0xBF80_0000, 0x4300_0000, 0xC300_0000, 0x7F80_0000, 0xFF80_0000, 0, 0x8000_0000,
];
const RCP_XS: [u32; 6] = [0x3F80_0000, 0x4049_0FDB, 0x0080_0000, 0x7E7F_FFFF, 0x3F80_0001, 0x40FF_FFFF];

/// Rows spliced from two honest ones: the input and the columns before a cut from one, the
/// result and the columns from the cut on from the other, for every pair and every cut. The
/// columns are in the order they are derived, so a splice holds every constraint within either
/// part, and is a false result for its input unless the parts happen to fit: every splice that
/// differs from the honest row of its input must break a constraint or a lookup across the cut.
/// Removing a constraint that links two columns makes this test fail.
#[test]
fn splices_rejected() {
    for (air, xs) in [(FnAir::Ex2, &EX2_XS[..]), (FnAir::Rcp, &RCP_XS[..])] {
        let w = air.width();
        let honest = air.trace(xs);
        let row = |i: usize| &honest.values[i * w..(i + 1) * w];
        let mut spliced: Vec<Vec<Val>> = vec![];
        for a in 0..xs.len() {
            for b in (0..xs.len()).filter(|&b| b != a) {
                for cut in 2..w {
                    let mut r = row(a).to_vec();
                    r[1] = row(b)[1];
                    r[cut..].copy_from_slice(&row(b)[cut..]);
                    if r != row(a) && spliced.last() != Some(&r) {
                        spliced.push(r);
                    }
                }
            }
        }
        // all at once: the rows that break a constraint; then each of the others alone, for its lookups
        let height = spliced.len().max(256).next_power_of_two();
        let mut values: Vec<Val> = spliced.iter().flatten().copied().collect();
        values.extend((spliced.len()..height).flat_map(|_| row(xs.len()).to_vec()));
        let (rows, _) = stark::check_batch(&[air], vec![RowMajorMatrix::new(values, w)], &[vec![]]);
        let broken: std::collections::HashSet<usize> = rows[0].iter().copied().collect();
        let mut by_lookup = 0;
        for (i, r) in spliced.iter().enumerate().filter(|(i, _)| !broken.contains(i)) {
            let mut alone = honest.clone();
            alone.values[..w].copy_from_slice(r);
            assert!(rejected(air, alone), "{air:?}: splice {i} is accepted");
            by_lookup += 1;
        }
        println!("{air:?}: {} splices rejected, {by_lookup} of them by a lookup only", spliced.len());
    }
}

/// Every column of a row is fixed by its x: with any single cell changed by +1 or -1, the row
/// breaks a constraint or a lookup. The exceptions are the two that are free by design and feed
/// nothing else: the inverse of a zero fr, and `left` at shift 0, where both alignments are
/// t = sig. Removing a constraint that fixes a column makes this test fail.
#[test]
fn every_column_is_fixed() {
    let (ex2_xs, rcp_xs) = (EX2_XS, RCP_XS);
    let idx = |air: FnAir| (0..air.width()).collect::<Vec<usize>>();
    let ex2_idx = idx(FnAir::Ex2);
    let cols: &Ex2Row<usize> = view(&ex2_idx);
    let (left, fr_inv, shift, fr_nz) = (cols.f.left, cols.f.fr_inv, cols.f.shift, cols.f.fr_nz);
    let mut checked = 0;
    for (air, xs) in [(FnAir::Ex2, &ex2_xs[..]), (FnAir::Rcp, &rcp_xs[..])] {
        let honest = air.trace(xs);
        assert!(!rejected(air, honest.clone()));
        let w = air.width();
        for (r, x) in xs.iter().enumerate() {
            for col in 0..w {
                let cell = honest.values[r * w + col];
                let free = air == FnAir::Ex2
                    && ((col == fr_inv && honest.values[r * w + fr_nz] == Val::ZERO) || (col == left && honest.values[r * w + shift] == Val::ZERO));
                if free {
                    // the other value is as good: the other bit for `left`, anything for the inverse
                    let mut other = honest.clone();
                    other.values[r * w + col] = if col == left { Val::ONE - cell } else { cell + Val::ONE };
                    assert!(!rejected(air, other), "{air:?} x = {x:#010x}, free column {col}");
                    continue;
                }
                for delta in [Val::ONE, -Val::ONE] {
                    let mut bad = honest.clone();
                    bad.values[r * w + col] = cell + delta;
                    assert!(rejected(air, bad), "{air:?} x = {x:#010x}, column {col}, value {} + {}", cell.as_canonical_u64(), delta.as_canonical_u64());
                    checked += 1;
                }
            }
        }
    }
    println!("{checked} single-cell changes");
}

/// MUFU.RCP against a prover that fits the other columns to a false one: each is caught by one
/// check, without which this test fails.
///   * bits of xl that are not bits, with the value of xl unchanged (2, 0 in places 14, 15 for
///     0, 1): the squarer then keeps other partial products (that of places 15 and 1 is dropped
///     as one of places 14 and 1), and the division gives another result, all consistent:
///     `assert_bool`;
///   * a remainder of 2^15 more, the quotient one less, the result one less: the range of `y_rem`;
///   * a remainder one off, the quotient the field element that fits: the range of `y`.
#[test]
fn rcp_cheats_rejected() {
    use poc_zk::range;
    let x = 0x4045_8002u32; // xl = 0x8002: bits 15 and 1 set, bit 14 clear
    let honest = FnAir::Rcp.trace(&[x]);
    assert!(!rejected(FnAir::Rcp, honest.clone()));
    let (m, biased) = (u64::from(x & 0x7F_FFFF), u64::from(x >> 23));
    let (c0, c1, c2) = rcp::ROM[(m >> rcp::XL_BITS) as usize];
    let xl = m & 0xFFFF;
    let sum = (c0 << 13) + c2 * rcp::square(xl) + rcp::BIAS - c1 * xl;
    let out = |y: Val| Val::from_u64((253 - biased) << 23) + y;
    let cheat = |f: &dyn Fn(&mut RcpRow<Val>)| {
        let mut t = honest.clone();
        f(view_mut(&mut t.values[..FnAir::Rcp.width()]));
        rejected(FnAir::Rcp, t)
    };
    // the "bits" 2, 0 in places 14, 15: the kept partial products with them
    assert!(xl == 0x8002);
    assert!(cheat(&|r| {
        let mut bits: Vec<u64> = (0..rcp::XL_BITS).map(|i| (xl >> i) & 1).collect();
        (bits[14], bits[15]) = (2, 0);
        let mut q = 0;
        for i in 0..rcp::XL_BITS {
            if 2 * i >= rcp::SQUARER_CUT {
                q += bits[i] << (2 * i - rcp::SQUARER_CUT);
            }
            for j in (i + 1).max(rcp::SQUARER_CUT.saturating_sub(i + 1))..rcp::XL_BITS {
                q += (bits[i] * bits[j]) << (i + j + 1 - rcp::SQUARER_CUT);
            }
        }
        assert_ne!(q, rcp::square(xl));
        let sum = (c0 << 13) + c2 * q + rcp::BIAS - c1 * xl;
        (r.f.xl[14], r.f.xl[15]) = (Val::TWO, Val::ZERO);
        range::fill(&mut r.f.y, ((sum >> 15) - (1 << 23)) as i64);
        range::fill(&mut r.f.y_rem, (sum & 0x7FFF) as i64);
        r.y = out(Val::from_u64((sum >> 15) - (1 << 23)));
    }));
    assert!(cheat(&|r| {
        let y = (sum >> 15) - (1 << 23) - 1;
        range::fill(&mut r.f.y, y as i64);
        r.f.y_rem[0] = Val::from_u64((sum & 0x7FFF) + (1 << 15));
        r.y = out(Val::from_u64(y));
    }));
    assert!(cheat(&|r| {
        let rem = (sum & 0x7FFF) ^ 1;
        let y = (Val::from_u64(sum) - Val::from_u64(rem)) * Val::from_u64(1 << 15).inverse() - Val::from_u64(1 << 23);
        (r.f.y[0], r.f.y[1]) = (y, Val::ZERO);
        r.f.y_rem[0] = Val::from_u64(rem);
        r.y = out(y);
    }));
}

/// `rcp` is the emulator's MUFU.RCP on every positive normal input below 2^126, with the H100's
/// table (POC_TABLES, as `poc/config.py`; half a minute):
///     POC_TABLES=../build/vectors/zk_poc_vectors_Qwen3-4B_H100/tables \
///         cargo test --release --test mufu exhaustive_rcp -- --ignored --nocapture
#[test]
#[ignore]
fn exhaustive_rcp() {
    use p3_maybe_rayon::prelude::*;
    let path = format!("{}/H100/mufu_rcp.npy", std::env::var("POC_TABLES").expect("POC_TABLES: the hardware tables"));
    let b = std::fs::read(&path).unwrap();
    let len = u16::from_le_bytes([b[8], b[9]]) as usize;
    let header = String::from_utf8_lossy(&b[10..10 + len]);
    assert!(header.contains("'|i1'") && header.contains("(8388608,)"), "{path}: {header}");
    let corr: Vec<i8> = b[10 + len..].iter().map(|&x| x as i8).collect();
    let bad: usize = (0..1u32 << 23)
        .into_par_iter()
        .map(|m| {
            (1..=252u32)
                .filter(|biased| {
                    let v = biased << 23 | m;
                    // MUFUEmulator.rcp: the correctly rounded reciprocal plus the mantissa's correction
                    let exact = (1.0 / f64::from(f32::from_bits(v))) as f32;
                    rcp::rcp(v) != Ok(exact.to_bits().wrapping_add_signed(i32::from(corr[m as usize])))
                })
                .count()
        })
        .sum();
    assert_eq!(bad, 0);
    println!("{} values of v agree", 252u64 << 23);
}
