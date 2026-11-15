//! MUFU.RCP and MUFU.EX2 over their whole ranges: the vectors of `mufu_vectors.json`, written by
//! `gen_mufu_vectors.py` with the emulator on the H100's tables (every biased exponent with
//! edge-case mantissas, both signs, ±0 and ±inf; for RCP the segment boundaries and 2^126, whose
//! reciprocal is the smallest normal number; for EX2 the flush to zero and the overflow, |x|
//! around 2^-23, negative x with an exact and a complemented fraction, the segment boundaries
//! of f), and every mantissa (RCP) or every pattern (EX2) against the tables
//! (`exhaustive_rcp`, `exhaustive_ex2`, ignored by default). The constraints accept the
//! vectors; inputs outside the models are rejected, and so is a wrong case.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::OnceLock;
use std::time::Instant;

use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::InteractionBuilder;
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use poc_zk::cols::{view, view_mut};
use poc_zk::decode::OutOfScope;
use poc_zk::gadgets::fill::fe;
use poc_zk::mufu::RomCols;
use poc_zk::mufu_ex2::{self, Ex2Cols};
use poc_zk::mufu_rcp::{self, RcpCols};
use poc_zk::range;
use poc_zk::stark::{self, Val};
use serde::Deserialize;

// ---------------------------------------------------------------- the vectors

#[derive(Deserialize)]
struct Vectors {
    rcp: Unit,
    ex2: Unit,
}

/// Inputs, the emulator's results and its correctly rounded part alone, and inputs outside the
/// model; hex.
#[derive(Deserialize)]
struct Unit {
    #[serde(alias = "v")]
    x: String,
    r: String,
    exact: String,
    out_of_scope: String,
}

fn vectors() -> &'static Vectors {
    static V: OnceLock<Vectors> = OnceLock::new();
    V.get_or_init(|| serde_json::from_str(include_str!("mufu_vectors.json")).unwrap())
}

fn hex32(s: &str) -> Vec<u32> {
    (0..s.len()).step_by(8).map(|i| u32::from_str_radix(&s[i..i + 8], 16).unwrap()).collect()
}

fn u(x: Val) -> u64 {
    x.as_canonical_u64()
}

// ---------------------------------------------------------------- the AIR

/// MUFU.RCP or MUFU.EX2 alone, one input per row, (x, r) given as columns; the ROM in
/// preprocessed columns of the first rows, as RMSNorm holds MUFU.RSQ's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mufu {
    Rcp,
    Ex2,
}

#[repr(C)]
struct RcpRow<T> {
    x: T,
    r: T,
    rcp: RcpCols<T>,
    rom_count: T,
}

#[repr(C)]
struct Ex2Row<T> {
    x: T,
    r: T,
    ex2: Ex2Cols<T>,
    rom_count: T,
}

impl Mufu {
    fn width(self) -> usize {
        match self {
            Self::Rcp => size_of::<RcpRow<u8>>(),
            Self::Ex2 => size_of::<Ex2Row<u8>>(),
        }
    }

    fn segments(self) -> usize {
        match self {
            Self::Rcp => mufu_rcp::SEGMENTS,
            Self::Ex2 => mufu_ex2::SEGMENTS,
        }
    }

    fn rom_entry(self) -> fn(usize) -> [u64; 4] {
        match self {
            Self::Rcp => mufu_rcp::rom_entry,
            Self::Ex2 => mufu_ex2::rom_entry,
        }
    }

    fn reference(self, x: u32) -> Result<u32, OutOfScope> {
        match self {
            Self::Rcp => mufu_rcp::rcp(x),
            Self::Ex2 => mufu_ex2::ex2(x),
        }
    }

    fn vectors(self) -> &'static Unit {
        match self {
            Self::Rcp => &vectors().rcp,
            Self::Ex2 => &vectors().ex2,
        }
    }

    /// Fills a row (x, r and the unit's columns) and returns the segment.
    fn fill(self, row: &mut [Val], x: u32) -> Result<usize, OutOfScope> {
        let (r, s) = match self {
            Self::Rcp => mufu_rcp::fill(&mut view_mut::<Val, RcpRow<Val>>(row).rcp, x)?,
            Self::Ex2 => mufu_ex2::fill(&mut view_mut::<Val, Ex2Row<Val>>(row).ex2, x)?,
        };
        (row[0], row[1]) = (Val::from_u32(x), Val::from_u32(r));
        Ok(s)
    }

    /// The trace for these inputs (padded with 1.0), with the ROM's counts.
    fn trace(self, xs: &[u32]) -> RowMajorMatrix<Val> {
        let w = self.width();
        let height = xs.len().max(self.segments()).next_power_of_two();
        let mut values = vec![Val::ZERO; height * w];
        for (i, row) in values.chunks_mut(w).enumerate() {
            self.fill(row, xs.get(i).copied().unwrap_or(0x3F80_0000)).unwrap();
        }
        self.count_rom(&mut values);
        RowMajorMatrix::new(values, w)
    }

    /// Sets the ROM's counts: row s counts the rows whose segment is s.
    fn count_rom(self, values: &mut [Val]) {
        let w = self.width();
        let segment = |row: &[Val]| match self {
            Self::Rcp => u(view::<Val, RcpRow<Val>>(row).rcp.hi[0]),
            Self::Ex2 => u(view::<Val, Ex2Row<Val>>(row).ex2.s[0]),
        };
        let mut counts = vec![0u64; values.len() / w];
        for row in values.chunks(w) {
            counts[segment(row) as usize] += 1;
        }
        for (row, n) in values.chunks_mut(w).zip(counts) {
            row[w - 1] = Val::from_u64(n);
        }
    }
}

#[derive(Clone, Debug)]
struct MufuAir {
    unit: Mufu,
    height: usize,
}

impl<F: Field> BaseAir<F> for MufuAir {
    fn width(&self) -> usize {
        self.unit.width()
    }

    fn preprocessed_width(&self) -> usize {
        5
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let rom = |t: usize| {
            let rom = RomCols::<F>::of(t, self.unit.segments(), self.unit.rom_entry());
            [rom.rom, rom.entry[0], rom.entry[1], rom.entry[2], rom.entry[3]]
        };
        Some(RowMajorMatrix::new((0..self.height).flat_map(rom).collect(), 5))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: InteractionBuilder> Air<AB> for MufuAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let pre: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let row: Vec<AB::Var> = builder.main().current_slice().to_vec();
        let rom: &RomCols<AB::Var> = view(&pre);
        match self.unit {
            Mufu::Rcp => {
                let c: &RcpRow<AB::Var> = view(&row);
                let (x, r) = mufu_rcp::eval::<AB>(builder, &c.rcp, AB::Expr::ONE);
                builder.assert_eq(x, c.x);
                builder.assert_eq(r, c.r);
                mufu_rcp::eval_rom::<AB>(builder, rom, c.rom_count);
            }
            Mufu::Ex2 => {
                let c: &Ex2Row<AB::Var> = view(&row);
                let (x, r) = mufu_ex2::eval::<AB>(builder, &c.ex2, AB::Expr::ONE);
                builder.assert_eq(x, c.x);
                builder.assert_eq(r, c.r);
                mufu_ex2::eval_rom::<AB>(builder, rom, c.rom_count);
            }
        }
    }
}

/// The rows of the trace that break a constraint, and whether the lookups balance.
fn check(unit: Mufu, trace: RowMajorMatrix<Val>) -> (Vec<usize>, bool) {
    let air = MufuAir { unit, height: trace.values.len() / unit.width() };
    let (rows, balanced) = stark::check_batch(&[air], vec![trace], &[vec![]]);
    (rows.into_iter().next().unwrap(), balanced)
}

// ---------------------------------------------------------------- the vectors

/// `rcp` and `ex2` are the emulator's on every vector, and reject the inputs outside their
/// models. The vectors take every case of the gadgets.
#[test]
fn vectors_reproduced() {
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    let mut count = |what: &'static str, yes: bool| *seen.entry(what).or_default() += yes as usize;
    for unit in [Mufu::Rcp, Mufu::Ex2] {
        let v = unit.vectors();
        let mut row = vec![Val::ZERO; unit.width()];
        for (x, r) in hex32(&v.x).into_iter().zip(hex32(&v.r)) {
            assert_eq!(unit.reference(x), Ok(r), "{unit:?}({x:#010x})");
            unit.fill(&mut row, x).unwrap();
            if unit == Mufu::Rcp {
                let c = &view::<Val, RcpRow<Val>>(&row).rcp;
                count("rcp: ±0", u(c.zero) == 1);
                count("rcp: ±inf", u(c.inf) == 1);
                count("rcp: negative", u(c.sign) == 1 && u(c.zero) + u(c.inf) == 0);
                count("rcp: x0 = 1, Y = 2^24", u(c.y[0]) + (u(c.y[1]) << 16) == 1 << 23);
                count("rcp: 2^126, the smallest normal result", u(c.biased) == 253);
                count("rcp: biased 1, the largest result", u(c.biased) == 1);
            } else {
                let c = &view::<Val, Ex2Row<Val>>(&row).ex2;
                count("ex2: +inf (e >= 255)", u(c.of) == 1);
                count("ex2: +0 (e <= 0)", u(c.uf) == 1);
                count("ex2: e = 1", r >> 23 == 1);
                count("ex2: e = 254", r >> 23 == 254);
                count("ex2: |x| < 2^-23 (U = 0)", u(c.dropped) == 1);
                count("ex2: U = 1", u(c.n[0]) == 0 && u(c.g) == 1);
                count("ex2: |x| >= 2^9 (big)", u(c.big) == 1);
                count("ex2: biased 135, d = 0", u(c.big) == 0 && u(c.d) == 0);
                count("ex2: x < 0, g = 0 (exact)", u(c.sign) == 1 && u(c.nz) == 0 && u(c.uf) == 0);
                count("ex2: x < 0, g != 0", u(c.sign) == 1 && u(c.nz) == 1 && u(c.uf) == 0);
                count("ex2: ±inf", x & 0x7FFF_FFFF == 0x7F80_0000);
                count("ex2: subnormal x", x & 0x7F80_0000 == 0 && x & 0x7F_FFFF != 0);
            }
        }
        for x in hex32(&v.out_of_scope) {
            assert!(unit.reference(x).is_err() && unit.fill(&mut row, x).is_err(), "{unit:?}({x:#010x}) is outside the model");
        }
    }
    println!("{seen:#?}");
    for (what, n) in &seen {
        assert!(*n > 0, "no vector with {what}");
    }
}

/// The constraints accept every vector, and the lookups balance.
#[test]
fn constraints_hold() {
    for unit in [Mufu::Rcp, Mufu::Ex2] {
        let xs = hex32(&unit.vectors().x);
        let t = Instant::now();
        assert_eq!(check(unit, unit.trace(&xs)), (vec![], true), "{unit:?}");
        println!("{unit:?}: {} rows ({:.1?})", xs.len(), t.elapsed());
    }
}

/// What a tampered row breaks: one of its constraints (the lookups balance), or a range check
/// or table (a lookup is no entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Breaks {
    Row,
    Lookup,
}

fn rcp_cols(row: &mut [Val]) -> &mut RcpRow<Val> {
    view_mut(row)
}

fn ex2_cols(row: &mut [Val]) -> &mut Ex2Row<Val> {
    view_mut(row)
}

/// A prover that claims another case than the reference's, or a result for an input outside
/// the model, with the other columns made to fit, breaks the one constraint or range check
/// that excludes it. Disabling that check makes this test fail.
#[test]
fn wrong_cases_rejected() {
    type Tamper = fn(&mut [Val]);
    // (unit, the honest input whose row is changed, the claim, what it breaks, the change)
    let cases: [(Mufu, u32, &str, Breaks, Tamper); 16] = [
        (Mufu::Rcp, 0x7E00_0001, "a normal result for 0x7E800001 (biased 253, below 2^-126)", Breaks::Lookup, |row| {
            let c = rcp_cols(row);
            c.x = Val::from_u32(0x7E80_0001);
            c.rcp.biased = Val::from_u32(253);
            range::fill(&mut c.rcp.biased_min, 252);
            let y = u(c.rcp.y[0]) + (u(c.rcp.y[1]) << 16) + (1 << 23);
            c.r = Val::from_u64(y - (1 << 23));
            c.rcp.out_min = [fe(y as i64 - (1 << 24)), Val::ZERO]; // < 0: no limb
        }),
        (Mufu::Rcp, 0x0080_0001, "a normal v for the subnormal 0x00000001", Breaks::Lookup, |row| {
            let c = rcp_cols(row);
            c.x = Val::from_u32(0x0000_0001);
            c.rcp.biased = Val::ZERO;
            c.rcp.biased_min = [Val::NEG_ONE]; // biased - 1 < 0
            let y = u(c.rcp.y[0]) + (u(c.rcp.y[1]) << 16) + (1 << 23);
            range::fill(&mut c.rcp.out_min, (251 << 23) + y as i64);
            c.r = Val::from_u64((252 << 23) + y);
        }),
        (Mufu::Rcp, 0x0000_0000, "+inf for the subnormal 0x00000001", Breaks::Row, |row| {
            let c = rcp_cols(row);
            c.x = Val::from_u32(0x0000_0001);
            c.rcp.xl[0] = Val::ONE;
            let (c0, c1, c2) = mufu_rcp::ROM[0];
            let sum = (c0 << 14) + mufu_rcp::ROUNDING - 2 * c1 + c2 * poc_zk::mufu::square(2, mufu_rcp::SQUARER_SHIFT);
            poc_zk::mufu::fill_floor(&mut c.rcp.y, &mut c.rcp.rem, sum);
        }),
        (Mufu::Rcp, 0x7F80_0000, "a normal v for +inf (biased 255)", Breaks::Lookup, |row| {
            let c = rcp_cols(row);
            c.rcp.inf = Val::ZERO;
            range::fill(&mut c.rcp.biased_min, 254);
            c.rcp.out_min = [fe(((251 - 255) << 23) + (1 << 24)), Val::ZERO]; // < 0: no limb
            c.r = fe(((252 - 255) << 23) + (1 << 24));
        }),
        (Mufu::Rcp, 0x7F80_0000, "+0 for the NaN 0x7FC00000, claimed +inf", Breaks::Row, |row| {
            let c = rcp_cols(row);
            c.x = Val::from_u32(0x7FC0_0000);
            c.rcp.hi = [Val::from_u32(0x40)]; // the mantissa 2^22, segment 64
            let (c0, c1, c2) = mufu_rcp::ROM[0x40];
            (c.rcp.c0, c.rcp.c1, c.rcp.c2) = (Val::from_u64(c0), Val::from_u64(c1), Val::from_u64(c2));
            poc_zk::mufu::fill_floor(&mut c.rcp.y, &mut c.rcp.rem, (c0 << 14) + mufu_rcp::ROUNDING);
        }),
        (Mufu::Rcp, 0x7E80_0000, "a normal result (+0) for 2^127 (biased 254, below 2^-126)", Breaks::Lookup, |row| {
            let c = rcp_cols(row);
            c.x = Val::from_u32(0x7F00_0000);
            c.rcp.biased = Val::from_u32(254);
            range::fill(&mut c.rcp.biased_min, 253);
            c.rcp.out_min = [fe(-(1 << 23)), Val::ZERO]; // (252 - 254)·2^23 + 2^24 - 2^23 < 0: no limb
            c.r = Val::ZERO;
        }),
        (Mufu::Rcp, 0x3F80_0000, "+0 for 1.0, claimed +inf", Breaks::Row, |row| {
            let c = rcp_cols(row);
            c.rcp.inf = Val::ONE;
            c.rcp.biased_min = [Val::ZERO];
            c.rcp.out_min = [Val::ZERO; 2];
            c.r = Val::ZERO;
        }),
        (Mufu::Ex2, 0x4400_0000, "not big for 512.0 (biased 136): d = -1", Breaks::Lookup, |row| {
            let c = ex2_cols(row);
            c.ex2.big = Val::ZERO;
            c.ex2.big_slack = [Val::ZERO];
            c.ex2.d = Val::NEG_ONE; // no key of Pow2
        }),
        (Mufu::Ex2, 0x4300_0000, "big for 128.0 (biased 134): d = 0", Breaks::Lookup, |row| {
            let c = ex2_cols(row);
            c.ex2.big = Val::ONE;
            c.ex2.big_slack = [fe(-2)]; // 134 - 136 < 0
            (c.ex2.d, c.ex2.pow) = (Val::ZERO, Val::ONE);
            range::fill(&mut c.ex2.n, 256);
            c.ex2.p = Val::from_u32(256);
            c.ex2.r = [Val::ZERO; 2];
            c.ex2.r_slack = [Val::ZERO; 2];
            range::fill(&mut c.ex2.e_min, 383 - 255);
        }),
        (Mufu::Ex2, 0x4040_0000, "U - 1 for 3.0 (d = 7), with the remainder 2^7: 2^(3 - 2^-23)", Breaks::Lookup, |row| {
            let c = ex2_cols(row);
            let g = (1u64 << 23) - 1;
            range::fill(&mut c.ex2.n, 2);
            c.ex2.p = Val::from_u32(2);
            c.ex2.g = Val::from_u64(g);
            (c.ex2.nz, c.ex2.nz_inv) = (Val::ONE, Val::from_u64(g).inverse());
            c.ex2.r = [Val::from_u64(1 << 7), Val::ZERO];
            c.ex2.r_slack = [Val::NEG_ONE, Val::ZERO]; // 2^7 - 1 - r < 0
            range::fill(&mut c.ex2.s, 63);
            c.ex2.xl = [Val::ONE; 17];
            let (c0, c1, c2) = mufu_ex2::ROM[63];
            let xl = (1 << 17) - 1;
            let sum = (c0 << 14) + mufu_ex2::ROUNDING + 2 * c1 * xl + c2 * poc_zk::mufu::square(xl, mufu_ex2::SQUARER_SHIFT);
            (c.ex2.c0, c.ex2.c1, c.ex2.c2) = (Val::from_u64(c0), Val::from_u64(c1), Val::from_u64(c2));
            poc_zk::mufu::fill_floor(&mut c.ex2.y, &mut c.ex2.rem, sum);
            range::fill(&mut c.ex2.e_min, 128); // e = 129
            range::fill(&mut c.ex2.e_max, 125);
            c.r = Val::from_u64((128 << 23) + (sum >> 16));
        }),
        (Mufu::Ex2, 0x3480_0000, "U = 0 for 2^-22 (U = 2, d = 30): dropped", Breaks::Lookup, |row| {
            let c = ex2_cols(row);
            (c.ex2.pow, c.ex2.dropped) = (Val::ZERO, Val::ONE); // (30, 0, 1) is no entry
            (c.ex2.g, c.ex2.nz, c.ex2.nz_inv) = (Val::ZERO, Val::ZERO, Val::ZERO);
            c.ex2.r = [Val::ZERO; 2];
            c.ex2.r_slack = [Val::ZERO; 2];
            c.ex2.xl[1] = Val::ZERO;
            let sum = (mufu_ex2::ROM[0].0 << 14) + mufu_ex2::ROUNDING;
            poc_zk::mufu::fill_floor(&mut c.ex2.y, &mut c.ex2.rem, sum);
            c.r = Val::from_u64((126 << 23) + (sum >> 16));
        }),
        (Mufu::Ex2, 0xBF80_0000, "the complement for -1.0 (g = 0): 2^-2 · 2^(1 - 2^-23)", Breaks::Row, |row| {
            let c = ex2_cols(row);
            (c.ex2.nz, c.ex2.nz_inv) = (Val::ONE, Val::ZERO); // g = 0 with nz = 1
            c.ex2.p = fe(-2); // -n - 1
            let f = (1u64 << 23) - 1;
            range::fill(&mut c.ex2.s, (f >> 17) as i64);
            c.ex2.xl = [Val::ONE; 17];
            let (c0, c1, c2) = mufu_ex2::ROM[63];
            let xl = (1 << 17) - 1;
            let sum = (c0 << 14) + mufu_ex2::ROUNDING + 2 * c1 * xl + c2 * poc_zk::mufu::square(xl, mufu_ex2::SQUARER_SHIFT);
            (c.ex2.c0, c.ex2.c1, c.ex2.c2) = (Val::from_u64(c0), Val::from_u64(c1), Val::from_u64(c2));
            poc_zk::mufu::fill_floor(&mut c.ex2.y, &mut c.ex2.rem, sum);
            range::fill(&mut c.ex2.e_min, 124); // e = 127 - 1 - 1
            range::fill(&mut c.ex2.e_max, 129);
            c.r = Val::from_u64((124 << 23) + (sum >> 16));
        }),
        (Mufu::Ex2, 0xBFC0_0000, "the exact case for -1.5 (g = 2^22): 2^-1", Breaks::Row, |row| {
            let c = ex2_cols(row);
            (c.ex2.nz, c.ex2.nz_inv) = (Val::ZERO, Val::ZERO);
            c.ex2.p = Val::NEG_ONE; // -n
            c.ex2.s = [Val::ZERO];
            c.ex2.xl = [Val::ZERO; 17];
            let (c0, c1, c2) = mufu_ex2::ROM[0];
            (c.ex2.c0, c.ex2.c1, c.ex2.c2) = (Val::from_u64(c0), Val::from_u64(c1), Val::from_u64(c2));
            let sum = (c0 << 14) + mufu_ex2::ROUNDING;
            poc_zk::mufu::fill_floor(&mut c.ex2.y, &mut c.ex2.rem, sum);
            range::fill(&mut c.ex2.e_min, 125); // e = 127 - 1
            range::fill(&mut c.ex2.e_max, 128);
            c.r = Val::from_u64((125 << 23) + (sum >> 16));
        }),
        (Mufu::Ex2, 0xC2FF_0000, "a normal result for -127.5 (e = -1): flushed to +0", Breaks::Lookup, |row| {
            let c = ex2_cols(row);
            c.ex2.uf = Val::ZERO;
            c.ex2.e_min = [fe(-2)]; // e - 1 < 0
            c.ex2.e_max = [Val::from_u64(255)];
            let y = u(c.ex2.y[0]) + (u(c.ex2.y[1]) << 16) + (1 << 23);
            c.r = fe(y as i64 - (2 << 23));
        }),
        (Mufu::Ex2, 0x4300_0000, "a normal result for 128.0 (e = 255)", Breaks::Lookup, |row| {
            let c = ex2_cols(row);
            c.ex2.of = Val::ZERO;
            range::fill(&mut c.ex2.e_min, 254);
            c.ex2.e_max = [Val::NEG_ONE]; // 254 - e < 0
            let y = u(c.ex2.y[0]) + (u(c.ex2.y[1]) << 16) + (1 << 23);
            c.r = Val::from_u64((254 << 23) + y);
        }),
        (Mufu::Ex2, 0x7F80_0000, "+inf for the NaN 0x7F800001", Breaks::Row, |row| {
            let c = ex2_cols(row);
            c.x = Val::from_u32(0x7F80_0001);
            c.ex2.mant[0] = Val::ONE;
            // U = (2^23 + 1)·2^8 at d = 0: g = 2^8, f = 2^8
            c.ex2.g = Val::from_u64(1 << 8);
            (c.ex2.nz, c.ex2.nz_inv) = (Val::ONE, Val::from_u64(1 << 8).inverse());
            c.ex2.xl[8] = Val::ONE;
            let (c0, c1, c2) = mufu_ex2::ROM[0];
            let sum = (c0 << 14) + mufu_ex2::ROUNDING + 2 * c1 * (1 << 8) + c2 * poc_zk::mufu::square(1 << 8, mufu_ex2::SQUARER_SHIFT);
            poc_zk::mufu::fill_floor(&mut c.ex2.y, &mut c.ex2.rem, sum);
        }),
    ];
    let mut wrong = vec![];
    for (unit, x, claim, breaks, tamper) in cases {
        let mut trace = unit.trace(&[x]);
        tamper(&mut trace.values[..unit.width()]);
        unit.count_rom(&mut trace.values);
        // the failing constraints, (row, index)
        let air = MufuAir { unit, height: trace.values.len() / unit.width() };
        let failures: Vec<(usize, usize)> = p3_air::check_all_constraints(&air, &trace, &[], None).failures.iter().map(|f| (f.row, f.constraint)).collect();
        let (_, balanced) = check(unit, trace);
        println!("{unit:?}({x:#010x}) (reference {:x?}): claims {claim}: failing constraints {failures:?}, lookups balance: {balanced}", unit.reference(x));
        let ok = match breaks {
            Breaks::Row => failures.len() == 1 && failures[0].0 == 0 && balanced,
            Breaks::Lookup => failures.is_empty() && !balanced,
        };
        if !ok {
            wrong.push(format!("{unit:?}: {claim}"));
        }
    }
    assert!(wrong.is_empty(), "not rejected as expected: {wrong:?}");
}

/// Every constraint has degree at most 3.
#[test]
fn constraint_degrees() {
    use p3_batch_stark::symbolic::get_max_constraint_degree;
    use p3_lookup::LogUpGadget;
    use p3_uni_stark::AirLayout;
    use poc_zk::stark::Challenge;

    for unit in [Mufu::Rcp, Mufu::Ex2] {
        let air = MufuAir { unit, height: 128 };
        let d = get_max_constraint_degree::<Val, Challenge, _, _>(&air, AirLayout::from_air::<Val>(&air), 128, &[], &LogUpGadget::new());
        println!("{unit:?}: degree {d}, {} columns", unit.width() - 3);
        assert!(d <= 3, "{unit:?}: degree {d}");
    }
}

// ---------------------------------------------------------------- the H100's tables

/// The directory of the H100's tables (POC_TABLES, as `poc/config.py`).
fn tables() -> String {
    format!("{}/H100", std::env::var("POC_TABLES").expect("POC_TABLES: the hardware tables"))
}

/// An int8 `.npy` file of `len` entries: the offset of its data.
fn npy_i8(file: &mut File, len: u64) -> u64 {
    let mut head = [0u8; 12];
    file.read_exact(&mut head).unwrap();
    let (n, at) = if head[6] == 1 { (u16::from_le_bytes([head[8], head[9]]) as u64, 10) } else { (u64::from(u32::from_le_bytes(head[8..12].try_into().unwrap())), 12) };
    let mut header = vec![0u8; n as usize];
    file.seek(SeekFrom::Start(at)).unwrap();
    file.read_exact(&mut header).unwrap();
    let header = String::from_utf8_lossy(&header);
    assert!(header.contains("'|i1'") && header.contains(&format!("({len},)")), "{header}");
    at + n
}

/// `entries` of an int8 table from entry `start` on.
fn read_i8(file: &mut File, data: u64, start: u64, entries: usize) -> Vec<i8> {
    let mut b = vec![0u8; entries];
    file.seek(SeekFrom::Start(data + start)).unwrap();
    file.read_exact(&mut b).unwrap();
    b.into_iter().map(|x| x as i8).collect()
}

/// The emulator's MUFU.RCP (`MUFUEmulator.rcp`): the correctly rounded 1/v, float64 then
/// float32, plus the correction of v's mantissa; the correctly rounded value alone for ±0, ±inf
/// and NaN.
fn emulator_rcp(corr: &[i8], v: u32) -> u32 {
    let x = f32::from_bits(v);
    let exact = (1.0 / f64::from(x)) as f32;
    if !x.is_finite() || x == 0.0 {
        return exact.to_bits();
    }
    exact.to_bits().wrapping_add_signed(i32::from(corr[(v & 0x7F_FFFF) as usize]))
}

/// The correctly rounded 2^x of the emulator's MUFU.EX2: float64, then float32 (numpy's
/// `np.exp2` on float64 and `astype`; glibc's `exp2` is correctly rounded).
fn exact_ex2(x: u32) -> u32 {
    (f64::from(f32::from_bits(x)).exp2() as f32).to_bits()
}

/// The emulator's MUFU.EX2 (`MUFUEmulator.ex2`): the correctly rounded 2^x plus the correction
/// of x's pattern, and +0 for a subnormal result.
fn emulator_ex2(corr: i8, x: u32) -> u32 {
    let bits = exact_ex2(x).wrapping_add_signed(i32::from(corr));
    if bits & 0x7F80_0000 == 0 && bits & 0x7FFF_FFFF != 0 { 0 } else { bits }
}

/// The correctly rounded parts of the emulator, float64 then float32, are numpy's on every
/// vector: `1/v` and `exp2(x)`.
#[test]
fn exact_parts_match_numpy() {
    let v = &vectors().rcp;
    for (x, exact) in hex32(&v.x).into_iter().zip(hex32(&v.exact)) {
        assert_eq!(((1.0 / f64::from(f32::from_bits(x))) as f32).to_bits(), exact, "1/{x:#010x}");
    }
    let v = &vectors().ex2;
    for (x, exact) in hex32(&v.x).into_iter().zip(hex32(&v.exact)) {
        assert_eq!(exact_ex2(x), exact, "exp2({x:#010x})");
    }
}

/// `mufu_rcp::rcp` is the emulator's MUFU.RCP on every mantissa at the extreme exponents
/// (biased 1, 2, 251, 252), in [1, 4), at 2^±64 and at a random exponent per mantissa, both
/// signs, and on 2^126, ±0 and ±inf; and it rejects exactly the patterns outside the model:
/// every subnormal, every NaN, and biased 253 (but a zero mantissa) and 254. The
/// interpolator's Y lies in [2^23, 2^24) for every mantissa but 0 (Y = 2^24), so the check of a
/// normal result passes biased 253 for a zero mantissa only. With the H100's table
/// (POC_TABLES, as `poc/config.py`; seconds):
///     POC_TABLES=../build/vectors/zk_poc_vectors_Qwen3-4B_H100/tables \
///         cargo test --release --test mufu exhaustive_rcp -- --ignored --nocapture
#[test]
#[ignore]
fn exhaustive_rcp() {
    let path = format!("{}/mufu_rcp.npy", tables());
    let mut file = File::open(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let data = npy_i8(&mut file, 1 << 23);
    let corr = read_i8(&mut file, data, 0, 1 << 23);
    // the copy of the emulator against numpy's, on the vectors
    let v = &vectors().rcp;
    for (x, r) in hex32(&v.x).into_iter().zip(hex32(&v.r)) {
        assert_eq!(emulator_rcp(&corr, x), r, "rcp({x:#010x})");
    }
    let t = Instant::now();
    let bad: Vec<(u32, Result<u32, OutOfScope>, u32)> = (0..1u32 << 23)
        .into_par_iter()
        .flat_map_iter(|m| {
            let random = (m.wrapping_mul(0x9E37_79B9) >> 25) % 252 + 1; // 1..=252
            let corr = &corr;
            [1, 2, 63, 127, 128, 191, 251, 252, random].into_iter().flat_map(move |biased| {
                [0, 1u32 << 31].into_iter().filter_map(move |sign| {
                    let v = sign | biased << 23 | m;
                    let want = emulator_rcp(corr, v);
                    (mufu_rcp::rcp(v) != Ok(want)).then(|| (v, mufu_rcp::rcp(v), want))
                })
            })
        })
        .collect();
    assert!(bad.is_empty(), "{} values differ, e.g. {:#x?}", bad.len(), &bad[..bad.len().min(8)]);
    for v in [0, 1 << 31, 0x7F80_0000, 0xFF80_0000, 0x7E80_0000, 0xFE80_0000] {
        assert_eq!(mufu_rcp::rcp(v), Ok(emulator_rcp(&corr, v)), "rcp({v:#010x})");
    }
    let outside = (0..1u32 << 23)
        .into_par_iter()
        .flat_map_iter(|m| [0u32, 253, 254, 255].into_iter().map(move |b| b << 23 | m))
        .filter(|&v| mufu_rcp::rcp(v).is_err() != (v & 0x7F_FFFF != 0 || v >> 23 == 254))
        .count();
    assert_eq!(outside, 0, "the patterns outside the model");
    let y = |m: u32| {
        let (hi, xl) = ((m >> mufu_rcp::LOW_BITS) as usize, u64::from(m) & ((1 << mufu_rcp::LOW_BITS) - 1));
        let (c0, c1, c2) = mufu_rcp::ROM[hi];
        ((c0 << 14) + mufu_rcp::ROUNDING + c2 * poc_zk::mufu::square(2 * xl, mufu_rcp::SQUARER_SHIFT) - c1 * 2 * xl) >> 16
    };
    assert_eq!(y(0), 1 << 24);
    let wide = (1..1u32 << 23).into_par_iter().filter(|&m| !(1 << 23..1 << 24).contains(&y(m))).count();
    assert_eq!(wide, 0, "mantissas with Y outside [2^23, 2^24)");
    println!("2^23 mantissas at 9 exponents, both signs, agree; the rest is rejected ({:.1?})", t.elapsed());
}

/// `mufu_ex2::ex2` is the emulator's MUFU.EX2 on every pattern but NaN, which it rejects. The
/// 4.3 GB table is read 2^24 entries at a time. With the H100's table (POC_TABLES; about two
/// minutes on two threads):
///     POC_TABLES=../build/vectors/zk_poc_vectors_Qwen3-4B_H100/tables RAYON_NUM_THREADS=2 \
///         cargo test --release --test mufu exhaustive_ex2 -- --ignored --nocapture
#[test]
#[ignore]
fn exhaustive_ex2() {
    const CHUNK: usize = 1 << 24;
    let path = format!("{}/mufu_ex2_full.npy", tables());
    let mut file = File::open(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let data = npy_i8(&mut file, 1 << 32);
    // the copy of the emulator against numpy's, on the vectors
    let v = &vectors().ex2;
    for (x, r) in hex32(&v.x).into_iter().zip(hex32(&v.r)) {
        assert_eq!(emulator_ex2(read_i8(&mut file, data, u64::from(x), 1)[0], x), r, "ex2({x:#010x})");
    }
    let t = Instant::now();
    let (mut agree, mut nan) = (0u64, 0u64);
    let mut bad = vec![];
    for start in (0..1u64 << 32).step_by(CHUNK) {
        let corr = read_i8(&mut file, data, start, CHUNK);
        let (ok, n, b) = (0..CHUNK)
            .into_par_iter()
            .fold(
                || (0u64, 0u64, vec![]),
                |(ok, n, mut b), i| {
                    let x = (start + i as u64) as u32;
                    match mufu_ex2::ex2(x) {
                        Err(_) if x & 0x7F80_0000 == 0x7F80_0000 && x & 0x7F_FFFF != 0 => (ok, n + 1, b),
                        got => {
                            let want = emulator_ex2(corr[i], x);
                            let same = got == Ok(want);
                            if !same && b.len() < 8 {
                                b.push((x, got, want));
                            }
                            (ok + u64::from(same), n, b)
                        }
                    }
                },
            )
            .reduce(|| (0, 0, vec![]), |(a, b, mut c), (d, e, f)| (a + d, b + e, { c.extend(f); c }));
        agree += ok;
        nan += n;
        bad.extend(b);
    }
    println!("{agree} patterns agree, {nan} NaN rejected ({:.1?})", t.elapsed());
    assert!(bad.is_empty(), "patterns differ, e.g. {bad:#x?}");
    assert_eq!((agree, nan), ((1 << 32) - (1 << 24) + 2, (1 << 24) - 2));
}
