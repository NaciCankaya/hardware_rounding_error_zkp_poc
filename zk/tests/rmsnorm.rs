//! RMSNorm on every input but NaN, and MUFU.RSQ over its whole range: the vectors of
//! `rmsnorm_vectors.json`, written by `gen_rmsnorm_vectors.py` with the PoC's own `rmsnorm`
//! (PyTorch's reduction tree, MUFU.RSQ from the H100's tables): subnormal x, squares that are
//! subnormal, round at 2^-149 or underflow, sums that overflow from finite squares, v = eps
//! and v = +inf (r = +0), an infinite x (the default NaN there, zeros elsewhere), weights that
//! are ±0, subnormal, huge or ±inf, and outputs that are subnormal, overflow or tie; and
//! QK-norm's head rows of 128 values, q's and k's, several in one statement. The witness
//! reproduces every intermediate, the AIR accepts the vectors and proofs of them verify; a
//! wrong output, a wrong case of MUFU.RSQ, a NaN input, and rows of one statement that share
//! their r or their sums of squares are rejected.

mod common;

use std::sync::OnceLock;
use std::time::Instant;

use common::*;
use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::InteractionBuilder;
use p3_matrix::dense::RowMajorMatrix;
use poc_zk::cols::{view, view_mut};
use poc_zk::decode;
use poc_zk::epilogue::{self, EpilogueCols};
use poc_zk::fp32;
use poc_zk::layout::Tree;
use poc_zk::mufu::{self, RomCols, RsqCols};
use poc_zk::plan::{Commitment, Opened};
use poc_zk::poc::{self, Error, Op, QWEN3_4B, Statement, Token};
use poc_zk::range;
use poc_zk::rmsnorm::{self, NUM_COLS, RmsNormCols};
use poc_zk::stark::{self, HIDDEN_FRI, Val};
use serde::Deserialize;

// ---------------------------------------------------------------- the vectors

#[derive(Deserialize)]
struct Vectors {
    h: usize,
    tokens: usize,
    eps: u32,
    mean_factor: u32,
    /// The weight vectors, hex.
    weights: Vec<String>,
    rows: Vec<Row>,
    rsq: Rsq,
    qk: Qk,
}

/// QK-norm's head rows: q's (which 0) and k's (1), each normalised with its weight vector.
#[derive(Deserialize)]
struct Qk {
    h: usize,
    /// q's and k's heads: n_outputs is the tokens times these.
    heads: [usize; 2],
    mean_factor: u32,
    weights: Vec<String>,
    rows: Vec<QkRow>,
}

#[derive(Deserialize)]
struct QkRow {
    name: String,
    which: usize,
    x: String,
    squares: String,
    total: u32,
    var: u32,
    v: u32,
    r: u32,
    normed: String,
    y: String,
}

/// One row: its inputs (x, and w by index), the intermediates and the outputs, hex.
#[derive(Deserialize)]
struct Row {
    name: String,
    x: String,
    w: usize,
    squares: String,
    total: u32,
    var: u32,
    v: u32,
    r: u32,
    normed: String,
    y: String,
}

/// v and `MUFUEmulator.rsq(v)`, hex.
#[derive(Deserialize)]
struct Rsq {
    v: String,
    r: String,
}

fn vectors() -> &'static Vectors {
    static V: OnceLock<Vectors> = OnceLock::new();
    V.get_or_init(|| serde_json::from_str(include_str!("rmsnorm_vectors.json")).unwrap())
}

impl Row {
    fn x(&self) -> Vec<u16> {
        hex16(&self.x)
    }

    fn w(&self) -> Vec<u16> {
        hex16(&vectors().weights[self.w])
    }

    fn y(&self) -> Vec<u16> {
        hex16(&self.y)
    }
}

fn row(name: &str) -> &'static Row {
    vectors().rows.iter().find(|r| r.name == name).unwrap_or_else(|| panic!("no row {name}"))
}

fn u(x: Val) -> u64 {
    x.as_canonical_u64()
}

/// The epilogue's result: hi + carry.
fn cast_value(c: &EpilogueCols<Val>) -> u16 {
    (2 * u(c.h[0]) + u(c.lsb) + u(c.carry)) as u16
}

/// The rows of an RMSNorm trace.
fn rows_of(trace: &RowMajorMatrix<Val>) -> Vec<&RmsNormCols<Val>> {
    trace.values.chunks(NUM_COLS).map(view).collect()
}

/// The intermediates of block c of a trace: the squares, total, var, v, r and normed.
fn intermediates(trace: &RowMajorMatrix<Val>, h: usize, c: usize) -> (Vec<u32>, [u32; 4], Vec<u16>) {
    let roles = rmsnorm::roles(h);
    let rows = &rows_of(trace)[roles.len() * c..];
    let (mut squares, mut normed) = (vec![0; h], vec![0; h]);
    for (t, role) in roles.iter().enumerate() {
        if let Some(j) = role.element {
            squares[j] = u(rows[t].square.out) as u32;
            normed[j] = cast_value(&rows[t].cast);
        }
    }
    let tail = rows[roles.len() - 1];
    let total = (u(tail.scale.a.hi.pattern) << 16 | u(tail.scale.a.lo[0])) as u32;
    (squares, [total, u(tail.scale.out) as u32, u(tail.add.out) as u32, u(tail.r) as u32], normed)
}

// ---------------------------------------------------------------- statements

/// The RMSNorm statement of x and w with the committed output y, and its openings.
fn statement(x: &[u16], w: &[u16], y: &[u16]) -> (Statement, Opened) {
    let st = Statement { token: token(&QWEN3_4B, vectors().tokens), ..common::statement(QWEN3_4B, Op::Rms(2), Some(0), vec![vec![]]) };
    let uses = st.uses().concat();
    let mut data = Data::random(st.layouts(), &uses);
    for (u, values) in uses.iter().zip([x, w, y]) {
        data.set(u, values);
    }
    opened(&st, &data)
}

/// The failing rows of the statement's AIRs with this RMSNorm trace (the openings' own),
/// and whether the lookups balance.
fn check_with(st: &Statement, o: &Opened, rms: RowMajorMatrix<Val>) -> (Vec<Vec<usize>>, bool) {
    let (open, compressions) = st.openings(o).unwrap();
    stark::check_batch(&st.airs().unwrap().0, vec![rms, open.trace(compressions)], &[vec![], vec![]])
}

fn check_statement(st: &Statement, o: &Opened) -> (Vec<Vec<usize>>, bool) {
    let traces = poc::traces(st, o).unwrap();
    stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]])
}

// ---------------------------------------------------------------- the witness

/// The witness reproduces every row of the vectors, with every intermediate: the squares,
/// their sum, var, v, r, the normalised values and the outputs. The vectors take every case
/// of the gadgets that RMSNorm reaches.
#[test]
fn vectors_reproduced() {
    let v = vectors();
    assert_eq!((v.h, v.eps, v.mean_factor), (QWEN3_4B.hidden, rmsnorm::EPS, rmsnorm::mean_factor(v.h)));
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    let mut count = |what: &'static str, yes: bool| *seen.entry(what).or_default() += yes as usize;
    for r in &v.rows {
        let (x, w) = (r.x(), r.w());
        let wit = rmsnorm::trace::<Val>(&[(&x, &w)]).unwrap_or_else(|e| panic!("{}: {}", r.name, e.0));
        let (squares, [total, var, vv, rr], normed) = intermediates(&wit.trace, v.h, 0);
        let want_sq = hex32(&r.squares);
        if let Some(j) = (0..v.h).find(|&j| squares[j] != want_sq[j]) {
            panic!("{}: x[{j}] = {:#06x}: square {:#010x}, numpy {:#010x}", r.name, x[j], squares[j], want_sq[j]);
        }
        assert_eq!([total, var, vv, rr], [r.total, r.var, r.v, r.r], "{}: total, var, v, r", r.name);
        let want_nb = hex16(&r.normed);
        if let Some(j) = (0..v.h).find(|&j| normed[j] != want_nb[j]) {
            panic!("{}: x[{j}] = {:#06x}: normed {:#06x}, reference {:#06x}", r.name, x[j], normed[j], want_nb[j]);
        }
        let want_y = r.y();
        if let Some(j) = (0..v.h).find(|&j| wit.y[j] != want_y[j]) {
            panic!("{}: x[{j}] = {:#06x}, w[{j}] = {:#06x}: y {:#06x}, reference {:#06x}", r.name, x[j], w[j], wit.y[j], want_y[j]);
        }

        // the cases the row takes
        let roles = rmsnorm::roles(v.h);
        let rows = rows_of(&wit.trace);
        for (t, role) in roles.iter().enumerate() {
            let c = rows[t];
            if role.element.is_none() {
                if role.combine {
                    count("sum: subnormal (combine)", u(c.add.low) == 1);
                }
                continue;
            }
            let (sq, sc, wt) = (&c.square, &c.scale, &c.weight);
            count("square: subnormal", u(sq.round.sub) == 1 && u(sq.out) != 0);
            count("square: underflow to 0", u(sq.nz) == 1 && u(sq.out) == 0);
            count("square: overflow", u(sq.round.of) == 1);
            count("square: inf", u(sq.fin) == 0);
            count("sum: subnormal", u(c.add.low) == 1);
            count("sum: overflow", u(c.add.of) == 1 && u(c.add.a.class.fin) * u(c.add.b.class.fin) == 1);
            count("sum: +inf operand", u(c.add.of) == 1 && u(c.add.a.class.fin) * u(c.add.b.class.fin) == 0);
            count("x·r: subnormal", u(sc.round.sub) == 1 && u(sc.out) & 0x7FFF_FFFF != 0);
            count("x·r: underflow to ±0", u(sc.round.sub) == 1 && u(sc.out) & 0x7FFF_FFFF == 0);
            count("x·r: r = +0", u(c.r) == 0 && u(sc.fin) == 1);
            count("x·r: inf · 0", u(sc.invalid) == 1);
            count("normed: NaN", cast_value(&c.cast) == 0xFFC0);
            count("normed: tie", u(c.cast.lo[0]) == 0x8000 && u(sc.fin) == 1);
            count("y: NaN operand", u(wt.nan_a) == 1);
            count("y: inf · 0", u(wt.invalid) == 1);
            count("y: inf", u(wt.fin) + u(wt.invalid) + u(wt.nan_a) + u(wt.nan_b) == 0);
            count("y: overflow", u(wt.round.of) == 1);
            count("y: subnormal", u(wt.round.sub) == 1 && u(wt.out) & 0x7FFF_FFFF != 0);
            count("y: underflow to ±0", u(wt.round.sub) == 1 && u(wt.out) & 0x7FFF_FFFF == 0);
            count("y: BF16 rounds to inf", u(wt.round.of) == 0 && u(wt.fin) == 1 && cast_value(&c.cast_out) & 0x7FFF == 0x7F80);
            count("y: tie", u(c.cast_out.lo[0]) == 0x8000 && u(wt.fin) == 1 && u(wt.round.of) == 0);
        }
        let tail = rows[roles.len() - 1];
        count("var: subnormal", u(tail.scale.round.sub) == 1 && u(tail.scale.out) != 0);
        count("var: underflow to +0", u(tail.scale.nz) == 1 && u(tail.scale.out) == 0);
        count("var: +inf", u(tail.scale.fin) == 0);
        count("v = eps", vv == rmsnorm::EPS);
        count("v = +inf", u(tail.rsq.inf) == 1);
        count("v > 2^100", (0x7180_0000..0x7F80_0000).contains(&vv));
    }
    println!("{} rows; {seen:#?}", v.rows.len());
    for (what, n) in &seen {
        assert!(*n > 0, "no vector with {what}");
    }
}

/// NaN in x or w is out of scope: no witness.
#[test]
fn nan_out_of_scope() {
    let r = row("normal");
    for (in_x, nan) in [(true, 0x7FC0u16), (true, 0xFF81), (false, 0x7FC0), (false, 0xFFFF)] {
        let (mut x, mut w) = (r.x(), r.w());
        if in_x { x[100] = nan } else { w[100] = nan }
        assert!(rmsnorm::trace::<Val>(&[(&x, &w)]).is_err(), "{nan:#06x} in {}", if in_x { "x" } else { "w" });
        let (st, o) = statement(&x, &w, &r.y());
        assert!(matches!(poc::witness(&st, &o), Err(Error::OutOfScope(_))));
    }
}

// ---------------------------------------------------------------- MUFU.RSQ

/// MUFU.RSQ alone, one v per row, (v, r) given as columns; the ROM in preprocessed columns
/// of the first 128 rows, as in RMSNorm.
#[repr(C)]
struct RsqRow<T> {
    v: T,
    r: T,
    rsq: RsqCols<T>,
    rom_count: T,
}

#[derive(Clone, Debug)]
struct RsqAir {
    height: usize,
}

impl<F: Field> BaseAir<F> for RsqAir {
    fn width(&self) -> usize {
        size_of::<RsqRow<u8>>()
    }

    fn preprocessed_width(&self) -> usize {
        5
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let rom = |t: usize| {
            let rom = RomCols::<F>::of(t, mufu::SEGMENTS, mufu::rom_entry);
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

impl<AB: InteractionBuilder> Air<AB> for RsqAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let pre: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let row: Vec<AB::Var> = builder.main().current_slice().to_vec();
        let c: &RsqRow<AB::Var> = view(&row);
        let (v, r) = mufu::eval::<AB>(builder, &c.rsq, AB::Expr::ONE);
        builder.assert_eq(v, c.v);
        builder.assert_eq(r, c.r);
        mufu::eval_rom::<AB>(builder, view(&pre), c.rom_count);
    }
}

/// The trace of `RsqAir` for these v (padded with 1.0).
fn rsq_trace(vs: &[u32]) -> RowMajorMatrix<Val> {
    let w = size_of::<RsqRow<u8>>();
    let height = vs.len().max(mufu::SEGMENTS).next_power_of_two();
    let mut values = vec![Val::ZERO; height * w];
    let mut counts = vec![0u64; mufu::SEGMENTS];
    for (i, row) in values.chunks_mut(w).enumerate() {
        let c: &mut RsqRow<Val> = view_mut(row);
        let v = vs.get(i).copied().unwrap_or(0x3F80_0000);
        let (r, segment) = mufu::fill(&mut c.rsq, v).unwrap();
        (c.v, c.r) = (Val::from_u32(v), Val::from_u32(r));
        counts[segment] += 1;
    }
    for (s, n) in counts.into_iter().enumerate() {
        view_mut::<Val, RsqRow<Val>>(&mut values[s * w..(s + 1) * w]).rom_count = Val::from_u64(n);
    }
    RowMajorMatrix::new(values, w)
}

/// `mufu::rsq` is the emulator's MUFU.RSQ on every v of the vectors (every biased exponent
/// with edge-case mantissas, and +inf, which gives +0), and the constraints accept it.
#[test]
fn rsq_vectors() {
    let (vs, rs) = (hex32(&vectors().rsq.v), hex32(&vectors().rsq.r));
    for (&v, &r) in vs.iter().zip(&rs) {
        assert_eq!(mufu::rsq(v), Ok(r), "rsq({v:#010x})");
    }
    assert!(vs.contains(&0x7F80_0000) && (1..255).all(|b| vs.iter().any(|v| v >> 23 == b)));
    for bad in [0, 0x0000_0001, 0x007F_FFFF, 0x8000_0000, 0xBF80_0000, 0xFF80_0000, 0x7F80_0001, 0x7FC0_0000] {
        assert!(mufu::rsq(bad).is_err(), "rsq({bad:#010x})");
    }
    let air = RsqAir { height: vs.len().next_power_of_two() };
    assert_eq!(stark::check_batch(&[air], vec![rsq_trace(&vs)], &[vec![]]), (vec![vec![]], true));
    println!("{} values of v", vs.len());
}

/// The emulator's MUFU.RSQ (`MUFUEmulator.rsq`): the correctly rounded 1/sqrt(v), float64
/// then float32, plus the correction of v's mantissa, from `corr_even` for an odd biased
/// exponent and `corr_odd` for an even one.
fn emulator_rsq(even: &[i8], odd: &[i8], v: u32) -> u32 {
    let exact = (1.0 / f64::from(f32::from_bits(v)).sqrt()) as f32;
    let corr = if (v >> 23) & 1 == 1 { even } else { odd }[(v & 0x7F_FFFF) as usize];
    exact.to_bits().wrapping_add_signed(i32::from(corr))
}

/// An int8 table of 2^23 entries from a `.npy` file.
fn npy_i8(path: &str) -> Vec<i8> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (len, at) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12) };
    let header = String::from_utf8_lossy(&b[at..at + len]);
    assert!(header.contains("'|i1'") && header.contains("(8388608,)"), "{path}: {header}");
    b[at + len..].iter().map(|&x| x as i8).collect()
}

/// `mufu::rsq` is the emulator's MUFU.RSQ on every mantissa of both parities, at the
/// smallest and largest exponents, in [1, 4) and at a random exponent per mantissa, and on
/// +inf (+0), with the H100's tables (POC_TABLES, as `poc/config.py`; a second):
///     POC_TABLES=../build/vectors/zk_poc_vectors_Qwen3-4B_H100/tables \
///         cargo test --release --test rmsnorm exhaustive_rsq -- --ignored --nocapture
#[test]
#[ignore]
fn exhaustive_rsq() {
    use p3_maybe_rayon::prelude::*;
    let dir = format!("{}/H100", std::env::var("POC_TABLES").expect("POC_TABLES: the hardware tables"));
    let (even, odd) = (npy_i8(&format!("{dir}/mufu_rsq_even.npy")), npy_i8(&format!("{dir}/mufu_rsq_odd.npy")));
    assert_eq!((even[0], odd[0]), (0, -1));
    assert_eq!((mufu::rsq(0x7F80_0000), emulator_rsq(&even, &odd, 0x7F80_0000)), (Ok(0), 0));
    let t = Instant::now();
    let bad: Vec<(u32, u32, u32)> = (0..1u32 << 23)
        .into_par_iter()
        .flat_map_iter(|m| {
            let random = (m.wrapping_mul(0x9E37_79B9) >> 25) % 127 * 2 + 1; // odd, 1..=253
            let (even, odd) = (&even, &odd);
            [1, 2, 127, 128, 253, 254, random, random + 1].into_iter().filter_map(move |biased| {
                let v = biased << 23 | m;
                let want = emulator_rsq(even, odd, v);
                (mufu::rsq(v) != Ok(want)).then(|| (v, mufu::rsq(v).unwrap_or(u32::MAX), want))
            })
        })
        .collect();
    assert!(bad.is_empty(), "{} values differ, e.g. {:#x?}", bad.len(), &bad[..bad.len().min(8)]);
    println!("2^26 values of v agree ({:.1?})", t.elapsed());
}

/// What a tampered trace breaks: one of its constraints (the lookups balance), or a range
/// check (a lookup is no table entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Breaks {
    Row,
    Lookup,
}

/// A prover that claims the other case of `inf` than the reference's for v, with the other
/// columns made to fit, breaks the one constraint that excludes it. Disabling that
/// constraint makes this test fail.
#[test]
fn rsq_wrong_cases_rejected() {
    type Tamper = fn(&mut RsqRow<Val>);
    // (the honest v, the claim)
    let cases: [(u32, &str, Breaks, Tamper); 3] = [
        (0x7F80_0000, "not +inf for +inf: rsq(4^64) = 2^-64 instead of +0", Breaks::Lookup, |c| {
            c.rsq.inf = Val::ZERO;
            c.rsq.kk_max = [Val::NEG_ONE]; // 127 - kk = -1
            c.r = Val::from_u32(63 << 23);
        }),
        (0x4280_0000, "+inf for 64.0 (kk = 67, a zero mantissa): +0 instead of 1/8", Breaks::Row, |c| {
            c.rsq.inf = Val::ONE;
            range::fill(&mut c.rsq.kk_max, 127 + 1 - 67);
            c.r = Val::ZERO;
        }),
        (0x7F80_0000, "+inf for the NaN pattern 0x7F800001 (kk = 128, xl = 1)", Breaks::Row, |c| {
            c.v = Val::from_u32(0x7F80_0001);
            c.rsq.xl[0] = Val::ONE;
            (c.rsq.nz, c.rsq.nz_inv) = (Val::ONE, Val::ONE);
            let (c0, c1, _) = mufu::ROM[0];
            let sum = (c0 << 14) - c1 - 1; // xl = 1: no kept partial product
            range::fill(&mut c.rsq.y, ((sum >> 16) - (1 << 23)) as i64);
            range::fill(&mut c.rsq.rem, (sum & 0xFFFF) as i64);
        }),
    ];
    let mut wrong = vec![];
    for (v, claim, breaks, tamper) in cases {
        let mut trace = rsq_trace(&[v]);
        let w = size_of::<RsqRow<u8>>();
        tamper(view_mut(&mut trace.values[..w]));
        let air = RsqAir { height: trace.values.len() / w };
        let (rows, balanced) = stark::check_batch(&[air], vec![trace], &[vec![]]);
        println!("rsq({v:#010x}) (reference {:x?}): claims {claim}: rows {:?}, lookups balance: {balanced}", mufu::rsq(v), rows[0]);
        let expect = match breaks {
            Breaks::Row => (vec![vec![0]], true),
            Breaks::Lookup => (vec![vec![]], false),
        };
        if (rows, balanced) != expect {
            wrong.push(claim);
        }
    }
    assert!(wrong.is_empty(), "not rejected as expected: {wrong:?}");
}

// ---------------------------------------------------------------- the AIR

/// Every row of the vectors as the PoC's statement: the prover's checks pass and the AIRs
/// accept the traces.
#[test]
fn constraints_hold() {
    let t = Instant::now();
    for r in &vectors().rows {
        let (st, o) = statement(&r.x(), &r.w(), &r.y());
        let (traces, _) = poc::witness(&st, &o).unwrap_or_else(|e| panic!("{}: {e}", r.name));
        assert_eq!(stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]]), (vec![vec![], vec![]], true), "{}", r.name);
    }
    println!("{} statements ({:.1?})", vectors().rows.len(), t.elapsed());
}

/// Proofs of rows with an infinite x, with v = eps and of the chosen outputs verify, and not
/// for another committed output.
#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    for name in ["one +inf x", "squares around 2^-149", "normed ties, chosen outputs"] {
        let r = row(name);
        let (x, w, y) = (r.x(), r.w(), r.y());
        let (st, o) = statement(&x, &w, &y);
        let t = Instant::now();
        let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
        let proving = t.elapsed();
        poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
        println!("{name}: prove {proving:.2?}, proof {:.1} MB", postcard::to_allocvec(&proof).unwrap().len() as f64 / 1e6);
        let mut out = y.clone();
        out[777] ^= 1;
        let (other, _) = statement(&x, &w, &out);
        assert!(poc::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "{name}");
    }
}

/// A committed output with a flipped bit has no witness and no accepting traces: the NaN of
/// an infinite x, zeros of r = +0, NaN of 0 · inf, an infinite output, a subnormal one, a
/// tie and a value rounded to inf.
#[test]
fn wrong_outputs_rejected() {
    let pick = |name: &'static str, want: fn(u16, u16) -> bool| {
        let r = row(name);
        let (w, y) = (r.w(), r.y());
        let j = (0..y.len()).find(|&j| want(y[j], w[j])).unwrap_or_else(|| panic!("{name}: no such output"));
        (r, j)
    };
    let cases = [
        pick("one +inf x", |y, _| y == 0xFFC0),
        pick("one +inf x", |y, _| y & 0x7FFF == 0),
        pick("zeros: v = eps", |y, _| y == 0xFFC0),
        pick("normal x, special weights", |y, _| y & 0x7FFF == 0x7F80),
        pick("normed ties, chosen outputs", |y, _| y & 0x7F80 == 0 && y & 0x7F != 0),
        pick("normed ties, chosen outputs", |y, w| y & 0x7FFF == 0x7F80 && w & 0x7FFF != 0x7F80),
    ];
    for (r, j) in cases {
        let (x, w) = (r.x(), r.w());
        for bit in [0, 15] {
            let mut y = r.y();
            y[j] ^= 1 << bit;
            let (st, o) = statement(&x, &w, &y);
            assert!(matches!(poc::witness(&st, &o), Err(Error::Relation(_))), "{}: y[{j}]: bit {bit}", r.name);
            let (rows, balanced) = check_statement(&st, &o);
            assert!(!balanced || rows.iter().any(|r| !r.is_empty()), "{}: y[{j}]: bit {bit}", r.name);
        }
    }
}

/// The trace of x and w with r replaced on every row and everything after it recomputed
/// (x_j · r, the casts, the weights), the tail's MUFU.RSQ changed by `tamper`; and its y.
fn with_r(x: &[u16], w: &[u16], r: u32, tamper: impl FnOnce(&mut RsqCols<Val>)) -> (RowMajorMatrix<Val>, Vec<u16>) {
    let h = x.len();
    let roles = rmsnorm::roles(h);
    let tail = roles.len() - 1;
    let mut trace = rmsnorm::trace::<Val>(&[(x, w)]).unwrap().trace;
    let mut y = vec![0; h];
    let mut tamper = Some(tamper);
    for (t, row) in trace.values.chunks_mut(NUM_COLS).enumerate() {
        let c: &mut RmsNormCols<Val> = view_mut(row);
        c.r = Val::from_u32(r);
        if t == tail {
            tamper.take().unwrap()(&mut c.rsq);
            continue;
        }
        let element = roles.get(t).and_then(|role| role.element);
        let (xj, wj) = element.map_or((0, 0), |j| (x[j], w[j]));
        let scaled = fp32::fill_mul(&mut c.scale, u32::from(xj) << 16, r).unwrap();
        let cast = epilogue::fill(&mut c.cast, scaled);
        let weighted = fp32::fill_mul(&mut c.weight, u32::from(cast) << 16, u32::from(wj) << 16).unwrap();
        let out = epilogue::fill(&mut c.cast_out, weighted);
        if let Some(j) = element {
            y[j] = out;
        }
    }
    (trace, y)
}

/// In the RMSNorm AIR: a prover that claims the other case of MUFU.RSQ's `inf` than the
/// reference's, with r and every value after it made to fit and committed, breaks the one
/// check that excludes that case. Disabling that check makes this test fail.
#[test]
fn wrong_cases_rejected() {
    let mut wrong = vec![];
    // v = +inf: claims rsq(4^64) = 2^-64 (kk = 128 > 127) instead of +0
    let r = row("finite squares whose sum overflows");
    let (x, w) = (r.x(), r.w());
    let (trace, y) = with_r(&x, &w, 63 << 23, |c| {
        c.inf = Val::ZERO;
        c.kk_max = [Val::NEG_ONE];
    });
    let (st, o) = statement(&x, &w, &y);
    let got = check_with(&st, &o, trace);
    println!("v = +inf claimed finite: {got:?}");
    if got != (vec![vec![], vec![]], false) {
        wrong.push("v = +inf claimed finite");
    }

    // v = 64 = 4^3 (x = 8 everywhere, kk = 67, a zero mantissa): claims +inf, r = +0
    let x = vec![0x4100; vectors().h];
    let w = row("normal").w();
    let honest = rmsnorm::trace::<Val>(&[(&x, &w)]).unwrap();
    let (_, [_, _, v, r], _) = intermediates(&honest.trace, x.len(), 0);
    assert_eq!((v, r), (0x4280_0000, 0x3E00_0000));
    let (st, o) = statement(&x, &w, &honest.y);
    assert_eq!(check_statement(&st, &o), (vec![vec![], vec![]], true));
    let (trace, y) = with_r(&x, &w, 0, |c| {
        c.inf = Val::ONE;
        range::fill(&mut c.kk_max, 127 + 1 - 67);
    });
    let (st, o) = statement(&x, &w, &y);
    let got = check_with(&st, &o, trace);
    println!("v = 64 claimed +inf: {got:?}");
    if got != (vec![vec![rmsnorm::roles(x.len()).len() - 1], vec![]], true) {
        wrong.push("v = 64 claimed +inf");
    }
    assert!(wrong.is_empty(), "not rejected as expected: {wrong:?}");
}

/// NaN in x or w is rejected by the constraints, on traces built by hand: a NaN weight with
/// the product numpy would give (the NaN, quieted) breaks only the check that w is not NaN;
/// a NaN x in place of an infinite one breaks the square's.
#[test]
fn nan_rejected() {
    let roles = rmsnorm::roles(vectors().h);
    let at = |j: usize| roles.iter().position(|r| r.element == Some(j)).unwrap();

    // w[100] NaN: y[100] = the NaN, quieted
    let r = row("normal");
    let (x, mut w) = (r.x(), r.w());
    w[100] = 0x3F80;
    let mut wit = rmsnorm::trace::<Val>(&[(&x, &w)]).unwrap();
    w[100] = 0xFF81;
    let c: &mut RmsNormCols<Val> = view_mut(&mut wit.trace.values[at(100) * NUM_COLS..(at(100) + 1) * NUM_COLS]);
    decode::fill_parts(&mut c.w, w[100]);
    let nb = cast_value(&c.cast);
    let weighted = fp32::fill_mul(&mut c.weight, u32::from(nb) << 16, u32::from(w[100]) << 16).unwrap();
    wit.y[100] = epilogue::fill(&mut c.cast_out, weighted);
    assert_eq!(wit.y[100], 0xFFC1);
    let (st, o) = statement(&x, &w, &wit.y);
    let got = check_with(&st, &o, wit.trace);
    println!("w NaN: {got:?}");
    assert_eq!(got, (vec![vec![at(100)], vec![]], true), "w NaN");

    // x[777] NaN in place of +inf: its square claimed as the NaN, quieted, the rest as numpy
    // would give it; the sum as for +inf
    let r = row("one +inf x");
    let (mut x, w) = (r.x(), r.w());
    let mut wit = rmsnorm::trace::<Val>(&[(&x, &w)]).unwrap();
    x[777] = 0x7FC1;
    let wide = u32::from(x[777]) << 16;
    let c: &mut RmsNormCols<Val> = view_mut(&mut wit.trace.values[at(777) * NUM_COLS..(at(777) + 1) * NUM_COLS]);
    decode::fill_parts(&mut c.x, x[777]);
    decode::fill_operand(&mut c.square.a, wide);
    decode::fill_operand(&mut c.square.b, wide);
    (c.square.nan_a, c.square.nan_b, c.square.fin) = (Val::ONE, Val::ONE, Val::ZERO);
    c.square.out = Val::from_u32(wide);
    let scaled = fp32::fill_mul(&mut c.scale, wide, 0).unwrap();
    let nb = epilogue::fill(&mut c.cast, scaled);
    let weighted = fp32::fill_mul(&mut c.weight, u32::from(nb) << 16, u32::from(w[777]) << 16).unwrap();
    wit.y[777] = epilogue::fill(&mut c.cast_out, weighted);
    assert_eq!(wit.y[777], 0x7FC1);
    let (st, o) = statement(&x, &w, &wit.y);
    let (rows, balanced) = check_with(&st, &o, wit.trace);
    println!("x NaN: rows {rows:?}, lookups balance: {balanced}");
    assert_eq!((rows, balanced), (vec![vec![at(777)], vec![]], true), "x NaN");
}

// ---------------------------------------------------------------- QK-norm

/// QK-norm's statement of head rows of the vectors, q's and k's on their heads in order, with
/// the committed outputs, and its openings.
fn qk_statement(rows: &[&QkRow], y: &[Vec<u16>]) -> (Statement, Opened) {
    let qk = &vectors().qk;
    let mut heads = [0, 0];
    let elements = rows
        .iter()
        .map(|r| {
            heads[r.which] += 1;
            vec![r.which, heads[r.which] - 1]
        })
        .collect();
    let st = Statement { token: token(&QWEN3_4B, vectors().tokens), ..common::statement(QWEN3_4B, Op::QkNorm, Some(3), elements) };
    let uses = st.uses();
    let mut data = Data::random(st.layouts(), &uses.concat());
    for ((u, r), y) in uses.iter().zip(rows).zip(y) {
        data.set(&u[0], &hex16(&r.x));
        data.set(&u[1], &hex16(&qk.weights[r.which]));
        data.set(&u[2], y);
    }
    opened(&st, &data)
}

/// QK-norm's rows, all in one trace: the witness reproduces every intermediate of each, the
/// AIRs accept them as one statement, a proof of it verifies, and another output is rejected.
#[test]
fn qk_norm() {
    let qk = &vectors().qk;
    assert_eq!((qk.h, qk.mean_factor, qk.heads), (QWEN3_4B.head_dim, rmsnorm::mean_factor(qk.h), [QWEN3_4B.heads, QWEN3_4B.kv_heads]));
    let rows: Vec<&QkRow> = qk.rows.iter().collect();
    let x: Vec<Vec<u16>> = rows.iter().map(|r| hex16(&r.x)).collect();
    let w: Vec<Vec<u16>> = qk.weights.iter().map(|w| hex16(w)).collect();
    let pairs: Vec<(&[u16], &[u16])> = rows.iter().zip(&x).map(|(r, x)| (x.as_slice(), w[r.which].as_slice())).collect();
    let wit = rmsnorm::trace::<Val>(&pairs).unwrap();
    for (c, r) in rows.iter().enumerate() {
        let got = intermediates(&wit.trace, qk.h, c);
        assert_eq!(got, (hex32(&r.squares), [r.total, r.var, r.v, r.r], hex16(&r.normed)), "{}", r.name);
        assert_eq!(wit.y[qk.h * c..qk.h * (c + 1)], hex16(&r.y), "{}", r.name);
    }

    let y: Vec<Vec<u16>> = rows.iter().map(|r| hex16(&r.y)).collect();
    let (st, o) = qk_statement(&rows, &y);
    assert_eq!(check_statement(&st, &o), (vec![vec![], vec![]], true));
    let config = stark::hiding_config(HIDDEN_FRI);
    let t = Instant::now();
    let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
    println!("{} rows: prove {:.2?}, proof {:.1} MB", rows.len(), t.elapsed(), postcard::to_allocvec(&proof).unwrap().len() as f64 / 1e6);
    poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
    // another output of the infinite x's row: no witness, no accepting traces, no proof
    let c = rows.iter().position(|r| r.name == "k: one +inf x").unwrap();
    let mut other = y.clone();
    other[c][17] ^= 1;
    let (bad, o_bad) = qk_statement(&rows, &other);
    assert!(poc::verify(HIDDEN_FRI, &config, &bad, &proof).is_err());
    assert!(matches!(poc::witness(&bad, &o_bad), Err(Error::Relation(_))));
    let (failing, balanced) = check_statement(&bad, &o_bad);
    assert!(!balanced || failing.iter().any(|r| !r.is_empty()));
}

/// With fewer than 16 rows to normalise QK-norm's sum takes another tree: k's 8 heads of a
/// single token are out of scope, q's 32 are not.
#[test]
fn qk_norm_scope() {
    let zero = Commitment { root: [0; 8], key: [0; 8] };
    let single = |which| Statement {
        token: Token { tokens: 1, t: 0, ..token(&QWEN3_4B, 3) },
        roots: [Tree::W, Tree::R2].map(|t| (t, zero)).into(),
        ..common::statement(QWEN3_4B, Op::QkNorm, Some(3), vec![vec![which, 0]])
    };
    assert!(single(0).check().is_ok());
    assert!(matches!(single(1).check(), Err(Error::OutOfScope(_))));
}

/// Rows `t` of an RMSNorm trace of the blocks (x, w) recomputed for r from x_j · r on (on the
/// tail row from its var on): x_j · r, the casts and the outputs, which go into y (y_j of block
/// c at cH + j).
fn refill_r(trace: &mut RowMajorMatrix<Val>, blocks: &[(Vec<u16>, Vec<u16>)], t: std::ops::Range<usize>, r: u32, y: &mut [u16]) {
    let h = blocks[0].0.len();
    let roles = rmsnorm::roles(h);
    for t in t {
        let (c, role) = (t / roles.len(), roles[t % roles.len()]);
        let row: &mut RmsNormCols<Val> = view_mut(&mut trace.values[t * NUM_COLS..(t + 1) * NUM_COLS]);
        row.r = Val::from_u32(r);
        let (xj, wj) = role.element.map_or((0, 0), |j| (blocks[c].0[j], blocks[c].1[j]));
        let scaled = if role.tail { u(row.scale.out) as u32 } else { fp32::fill_mul(&mut row.scale, u32::from(xj) << 16, r).unwrap() };
        let cast = epilogue::fill(&mut row.cast, scaled);
        let weighted = fp32::fill_mul(&mut row.weight, u32::from(cast) << 16, u32::from(wj) << 16).unwrap();
        let out = epilogue::fill(&mut row.cast_out, weighted);
        if let Some(j) = role.element {
            y[h * c + j] = out;
        }
    }
}

/// The ROM's counts of the n tail rows' MUFU.RSQ, counted again.
fn recount_rom(trace: &mut RowMajorMatrix<Val>, h: usize, n: usize) {
    let len = rmsnorm::roles(h).len();
    let segment = |t: usize| {
        let c: &RmsNormCols<Val> = view(&trace.values[t * NUM_COLS..(t + 1) * NUM_COLS]);
        (64 * u(c.rsq.odd) + u(c.rsq.hi[0])) as usize
    };
    let segments: Vec<usize> = (1..=n).map(|c| segment(len * c - 1)).collect();
    recount::<RmsNormCols<Val>>(trace, NUM_COLS, |c| &mut c.rom_count, segments);
}

/// Rows to normalise: (x, w) each.
type Blocks = Vec<(Vec<u16>, Vec<u16>)>;

/// QK-norm's first two head rows of the vectors: their blocks and the honest witness.
fn two_rows() -> (Vec<&'static QkRow>, Blocks, rmsnorm::RmsNormWitness<Val>) {
    let qk = &vectors().qk;
    let rows: Vec<&QkRow> = qk.rows.iter().take(2).collect();
    let blocks: Vec<(Vec<u16>, Vec<u16>)> = rows.iter().map(|r| (hex16(&r.x), hex16(&qk.weights[r.which]))).collect();
    let pairs: Vec<(&[u16], &[u16])> = blocks.iter().map(|(x, w)| (x.as_slice(), w.as_slice())).collect();
    let wit = rmsnorm::trace::<Val>(&pairs).unwrap();
    assert!(rows[0].r != rows[1].r && rows[0].total != rows[1].total, "two rows alike");
    (rows, blocks, wit)
}

/// In a trace of several rows to normalise, a prover that gives the first rows of block 1 block
/// 0's r (with x_j · r and the outputs after it made to fit and committed) breaks the one
/// constraint that keeps r on the rows of a block (`same`), on the last row it changes; one
/// that swaps the tails' sums of squares between the blocks, with var, v, r and every value
/// after them made to fit, breaks only the wire bus: each tail receives the sum under its own
/// block's wire.
#[test]
fn rows_kept_apart() {
    let h = vectors().qk.h;
    let len = rmsnorm::roles(h).len();
    let (rows, blocks, wit) = two_rows();
    let y = |w: &[u16]| vec![w[..h].to_vec(), w[h..2 * h].to_vec()];
    let check = |trace: RowMajorMatrix<Val>, out: &[u16]| {
        let (st, o) = qk_statement(&rows, &y(out));
        let (open, compressions) = st.openings(&o).unwrap();
        stark::check_batch_failures(&st.airs().unwrap().0, vec![trace, open.trace(compressions)], &[vec![], vec![]])
    };
    let (failures, buses) = check(wit.trace.clone(), &wit.y);
    assert!(failures.iter().all(Vec::is_empty) && buses.is_ok());

    // block 1's first 70 rows with block 0's r
    let (mut trace, mut out) = (wit.trace.clone(), wit.y.clone());
    refill_r(&mut trace, &blocks, len..len + 70, rows[0].r, &mut out);
    assert_ne!(out, wit.y);
    let (failures, buses) = check(trace, &out);
    println!("r of block 0 on block 1's first rows: failing constraints {failures:?}, buses {buses:?}");
    assert!(failures[0].len() == 1 && failures[0][0].0 == len + 69 && failures[1].is_empty() && buses.is_ok(), "the same r on a block's rows");

    // the tails' sums swapped
    let (mut trace, mut out) = (wit.trace.clone(), wit.y.clone());
    for (c, sumsq) in [(0, rows[1].total), (1, rows[0].total)] {
        let tail: &mut RmsNormCols<Val> = view_mut(&mut trace.values[(len * c + len - 1) * NUM_COLS..(len * c + len) * NUM_COLS]);
        let var = fp32::fill_mul(&mut tail.scale, sumsq, rmsnorm::mean_factor(h)).unwrap();
        let v = fp32::fill_add(&mut tail.add, var, rmsnorm::EPS).unwrap();
        let (r, _) = mufu::fill(&mut tail.rsq, v).unwrap();
        assert_eq!(r, rows[1 - c].r);
        refill_r(&mut trace, &blocks, len * c..len * (c + 1), r, &mut out);
    }
    recount_rom(&mut trace, h, 2);
    let (failures, buses) = check(trace, &out);
    println!("the tails' sums swapped: failing constraints {failures:?}, buses {buses:?}");
    assert!(failures.iter().all(Vec::is_empty) && buses.is_err_and(|e| e.contains("rmsnorm wires")), "the tails' sums swapped");
}
