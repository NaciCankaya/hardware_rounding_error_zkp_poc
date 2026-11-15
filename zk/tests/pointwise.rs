//! The product and the residual add on every BF16 input, and the FP32 multiply and add of
//! `fp32.rs` on every operand they take: the edge-case vectors of `pointwise_vectors.json`,
//! written by `gen_pointwise_vectors.py` with numpy (subnormal results and their ties at
//! 2^-149, rounding up into the smallest normal number, underflow to ±0, overflow by
//! magnitude and by the rounding carry, BF16 results that round to inf, exact cancellation,
//! exponent differences around the caps, signed zeros, inf and NaN), and millions of
//! random pairs against the machine's FP32. The witness reproduces them, the AIRs accept
//! them and proofs of them verify; a wrong output or a wrong case is rejected.

mod common;

use std::hint::black_box;
use std::sync::OnceLock;
use std::time::Instant;

use common::*;
use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::InteractionBuilder;
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use poc_zk::bf16_add::{self, Bf16AddCols, NUM_ADD_COLS};
use poc_zk::cols::{view, view_mut};
use poc_zk::decode::OutOfScope;
use poc_zk::epilogue::{self, EpilogueCols, fp32_to_bf16_rne};
use poc_zk::fp32::{self, AddCols, MulCols, ToFp32Cols};
use poc_zk::plan::Opened;
use poc_zk::poc::{self, Dims, Error, Op, Statement};
use poc_zk::range;
use poc_zk::stark::{self, HIDDEN_FRI, Val};
use serde::Deserialize;

/// A model whose up, silu, mul, res1, down and res2 tensors have 64 values.
const DIMS: Dims = Dims { layers: 2, hidden: 64, ffn: 64, heads: 1, kv_heads: 1, head_dim: 64, vocab: 64, kv_rows: false };

// ---------------------------------------------------------------- the operations

/// An operation of the tests: the pointwise BF16 ones, and the FP32 gadgets on their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gadget {
    /// `bf16_mul`: `fp32::eval_mul` on the widened operands, then the epilogue.
    Bf16Mul,
    /// `bf16_add` (`bf16_add.rs`).
    Bf16Add,
    /// `fp32::eval_mul`.
    Fp32Mul,
    /// `fp32::eval_add` of non-negative operands.
    Fp32Add,
}

#[repr(C)]
struct ProductCols<T> {
    mul: MulCols<T>,
    cast: EpilogueCols<T>,
}

impl Gadget {
    fn width(self) -> usize {
        match self {
            Self::Bf16Mul => size_of::<ProductCols<u8>>(),
            Self::Bf16Add => NUM_ADD_COLS,
            Self::Fp32Mul => size_of::<MulCols<u8>>(),
            Self::Fp32Add => size_of::<AddCols<u8>>(),
        }
    }

    /// Fills one row and returns the result.
    fn fill(self, row: &mut [Val], a: u32, b: u32) -> Result<u32, OutOfScope> {
        match self {
            Self::Bf16Mul => {
                let r: &mut ProductCols<Val> = view_mut(row);
                let product = fp32::fill_mul(&mut r.mul, a << 16, b << 16)?;
                Ok(u32::from(epilogue::fill(&mut r.cast, product)))
            }
            Self::Bf16Add => bf16_add::fill(view_mut::<Val, Bf16AddCols<Val>>(row), a as u16, b as u16).map(u32::from),
            Self::Fp32Mul => fp32::fill_mul(view_mut::<Val, MulCols<Val>>(row), a, b),
            Self::Fp32Add => fp32::fill_add(view_mut::<Val, AddCols<Val>>(row), a, b),
        }
    }

    /// The result alone (the witness functions on a scratch row).
    fn eval(self, a: u32, b: u32) -> Result<u32, OutOfScope> {
        self.fill(&mut vec![Val::ZERO; self.width()], a, b)
    }

    fn trace(self, pairs: &[(u32, u32)]) -> RowMajorMatrix<Val> {
        let w = self.width();
        let height = pairs.len().next_power_of_two().max(4);
        let mut values = vec![Val::ZERO; height * w];
        for (i, row) in values.chunks_mut(w).enumerate() {
            let (a, b) = pairs.get(i).copied().unwrap_or((0, 0));
            self.fill(row, a, b).unwrap();
        }
        RowMajorMatrix::new(values, w)
    }
}

/// The gadget alone as an AIR, one pair per row, sending nothing: its constraints and
/// lookups (the tables come with it in `stark::check_batch`).
#[derive(Clone, Debug)]
struct GadgetAir(Gadget);

impl<F: Field> BaseAir<F> for GadgetAir {
    fn width(&self) -> usize {
        self.0.width()
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: InteractionBuilder> Air<AB> for GadgetAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let row: Vec<AB::Var> = builder.main().current_slice().to_vec();
        match self.0 {
            Gadget::Bf16Mul => {
                let r: &ProductCols<AB::Var> = view(&row);
                let (_, _, product) = fp32::eval_mul::<AB>(builder, &r.mul);
                epilogue::eval::<AB>(builder, &r.cast, product);
            }
            Gadget::Bf16Add => {
                bf16_add::eval::<AB>(builder, view(&row));
            }
            Gadget::Fp32Mul => {
                fp32::eval_mul::<AB>(builder, view(&row));
            }
            Gadget::Fp32Add => {
                fp32::eval_add::<AB>(builder, view(&row));
            }
        }
    }
}

/// The rows of the trace that break a constraint, and whether the lookups balance.
fn check(g: Gadget, trace: RowMajorMatrix<Val>) -> (Vec<usize>, bool) {
    let (rows, balanced) = stark::check_batch(&[GadgetAir(g)], vec![trace], &[vec![]]);
    (rows.into_iter().next().unwrap(), balanced)
}

// ---------------------------------------------------------------- random patterns

/// splitmix64
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// An FP32 pattern with this biased exponent (clamped to [0, 255]) and a fraction that is
    /// random, or 0, 1, all ones, or random above a tie pattern.
    fn fp32(&mut self, biased: i64) -> u32 {
        let frac = match self.below(6) {
            0 => 0,
            1 => 1,
            2 => 0x7F_FFFF,
            3 => {
                let k = self.below(24) as u32;
                ((self.next() as u32) << k | 1 << k.saturating_sub(1)) & 0x7F_FFFF
            }
            _ => self.next() as u32 & 0x7F_FFFF,
        };
        let sign = (self.next() as u32 & 1) << 31;
        sign | (biased.clamp(0, 255) as u32) << 23 | frac
    }

    /// A pair of FP32 patterns: uniform, or with biased exponents whose sum is near the
    /// subnormal results' range (sum around 103..151) or overflow (sum around 381).
    fn fp32_pair(&mut self) -> (u32, u32) {
        if self.below(4) == 0 {
            return (self.next() as u32, self.next() as u32);
        }
        let target = match self.below(3) {
            0 => 80 + self.below(80) as i64,
            1 => 370 + self.below(16) as i64,
            _ => self.below(512) as i64,
        };
        let ea = self.below(256) as i64;
        (self.fp32(ea), self.fp32(target - ea))
    }

    /// Non-negative FP32 patterns: uniform, or at exponent differences around the cap and
    /// both below 2^-126.
    fn fp32_add_pair(&mut self) -> (u32, u32) {
        let (a, b) = if self.below(3) == 0 {
            (self.next() as u32, self.next() as u32)
        } else {
            let ea = [0, 1, 2, 127, 253, 254, 255][self.below(7) as usize] as i64 + self.below(3) as i64 - 1;
            let d = [0, 1, 23, 24, 25, 26, 27, 30][self.below(8) as usize] as i64;
            let eb = if self.below(2) == 0 { ea - d } else { ea + d };
            (self.fp32(ea), self.fp32(eb))
        };
        (a & 0x7FFF_FFFF, b & 0x7FFF_FFFF)
    }
}

fn is_nan32(x: u32) -> bool {
    x & 0x7F80_0000 == 0x7F80_0000 && x & 0x7F_FFFF != 0
}

fn is_nan16(x: u32) -> bool {
    x & 0x7F80 == 0x7F80 && x & 0x7F != 0
}

/// The machine's FP32 (x86-64 SSE: IEEE round to nearest even, gradual underflow, the
/// default NaN 0xFFC00000, a NaN operand quieted).
fn native_mul(a: u32, b: u32) -> u32 {
    (black_box(f32::from_bits(a)) * black_box(f32::from_bits(b))).to_bits()
}

fn native_add(a: u32, b: u32) -> u32 {
    (black_box(f32::from_bits(a)) + black_box(f32::from_bits(b))).to_bits()
}

/// The pairs (a, b) for every pattern a and the given b where `bf16_mul` or `bf16_add`
/// differs from the machine's FP32: two NaNs that are not out of scope, or another result.
fn bf16_disagreements(g: Gadget, bs: &[u32]) -> Vec<(u32, u32, u32, u32)> {
    (0..1u32 << 16)
        .into_par_iter()
        .flat_map_iter(|a| {
            let mut row = vec![Val::ZERO; g.width()];
            bs.iter().filter_map(move |&b| {
                let got = g.fill(&mut row, a, b);
                if is_nan16(a) && is_nan16(b) {
                    return got.is_ok().then_some((a, b, 0, 0));
                }
                let (wa, wb) = (a << 16, b << 16);
                let want = u32::from(fp32_to_bf16_rne(if g == Gadget::Bf16Mul { native_mul(wa, wb) } else { native_add(wa, wb) }));
                (got != Ok(want)).then(|| (a, b, got.unwrap_or(u32::MAX), want))
            })
        })
        .collect()
}

/// The witness functions agree with the machine's FP32 on every pair that is not two
/// NaNs: `bf16_mul` and `bf16_add` with every pattern as a against 512 b each (half of
/// them random, half special; `exhaustive_bf16` takes every b), and 16 million random
/// pairs of FP32 patterns for each gadget, concentrated around the subnormal and overflow
/// boundaries.
#[test]
fn matches_native_fp32() {
    let t = Instant::now();
    let specials: Vec<u32> = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x00FF, 0x0100, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7F81, 0xFFC0]
        .into_iter()
        .chain((0..240).map(|i| (i * 0x0111 + 0x37) & 0xFFFF))
        .collect();
    let mut rng = Rng(1);
    let bs: Vec<u32> = specials.iter().copied().chain((0..256).map(|_| rng.next() as u32 & 0xFFFF)).collect();
    for g in [Gadget::Bf16Mul, Gadget::Bf16Add] {
        let bad = bf16_disagreements(g, &bs);
        assert!(bad.is_empty(), "{g:?}: {} of {} pairs differ, e.g. {:#x?}", bad.len(), bs.len() << 16, &bad[..bad.len().min(8)]);
        println!("{g:?}: {} pairs agree ({:.1?})", bs.len() << 16, t.elapsed());
    }

    const N: u64 = 16_000_000;
    for g in [Gadget::Fp32Mul, Gadget::Fp32Add] {
        let bad: Vec<(u32, u32, u32, u32)> = (0..N / 4096)
            .into_par_iter()
            .flat_map_iter(|chunk| {
                let mut rng = Rng(chunk + 100);
                let mut row = vec![Val::ZERO; g.width()];
                (0..4096).filter_map(move |_| {
                    let (a, b) = if g == Gadget::Fp32Mul { rng.fp32_pair() } else { rng.fp32_add_pair() };
                    let got = g.fill(&mut row, a, b);
                    if is_nan32(a) && is_nan32(b) || g == Gadget::Fp32Add && (is_nan32(a) || is_nan32(b)) {
                        return got.is_ok().then_some((a, b, 0, 0));
                    }
                    let want = if g == Gadget::Fp32Mul { native_mul(a, b) } else { native_add(a, b) };
                    (got != Ok(want)).then(|| (a, b, got.unwrap_or(u32::MAX), want))
                })
            })
            .collect();
        assert!(bad.is_empty(), "{g:?}: {} of {N} pairs differ, e.g. {:#x?}", bad.len(), &bad[..bad.len().min(8)]);
        println!("{g:?}: {N} pairs agree ({:.1?})", t.elapsed());
    }
}

/// `bf16_mul` and `bf16_add` agree with the machine's FP32 on every pair of BF16 patterns
/// (2^32 each, a few minutes on 4 cores), and reject exactly the pairs of two NaNs:
///     cargo test --release --test pointwise exhaustive_bf16 -- --ignored --nocapture
#[test]
#[ignore]
fn exhaustive_bf16() {
    let all: Vec<u32> = (0..1 << 16).collect();
    for g in [Gadget::Bf16Mul, Gadget::Bf16Add] {
        let t = Instant::now();
        let mut bad = vec![];
        for bs in all.chunks(4096) {
            bad.extend(bf16_disagreements(g, bs));
        }
        assert!(bad.is_empty(), "{g:?}: {} pairs differ, e.g. {:#x?}", bad.len(), &bad[..bad.len().min(8)]);
        println!("{g:?}: all 2^32 pairs agree ({:.1?})", t.elapsed());
    }
}

/// Random pairs for a gadget: BF16 patterns uniform and special, FP32 pairs as in
/// `matches_native_fp32`; never two NaNs (nor a NaN for the FP32 add).
fn random_pairs(g: Gadget, n: usize, seed: u64) -> Vec<(u32, u32)> {
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let (a, b) = match g {
            Gadget::Bf16Mul | Gadget::Bf16Add => {
                let pick = |rng: &mut Rng| {
                    // uniform, near the smallest and largest exponents, or near 2^-10
                    let (kind, edge, near) = (rng.below(3), rng.below(2) as i64, rng.below(40) as i64);
                    match kind {
                        0 => rng.next() as u32 & 0xFFFF,
                        1 => rng.fp32(edge * 254 + near % 3 - 1) >> 16,
                        _ => rng.fp32(110 + near) >> 16,
                    }
                };
                (pick(&mut rng), pick(&mut rng))
            }
            Gadget::Fp32Mul => rng.fp32_pair(),
            Gadget::Fp32Add => rng.fp32_add_pair(),
        };
        let nan = if g == Gadget::Fp32Add { is_nan32(a) || is_nan32(b) } else if g == Gadget::Fp32Mul { is_nan32(a) && is_nan32(b) } else { is_nan16(a) && is_nan16(b) };
        if !nan {
            out.push((a, b));
        }
    }
    out
}

/// The AIRs accept the witness on 2^14 random pairs of each gadget, and their lookups
/// balance.
#[test]
fn constraints_hold_random() {
    for g in [Gadget::Bf16Mul, Gadget::Bf16Add, Gadget::Fp32Mul, Gadget::Fp32Add] {
        let pairs = random_pairs(g, 1 << 14, 7);
        assert_eq!(check(g, g.trace(&pairs)), (vec![], true), "{g:?}");
    }
}

// ---------------------------------------------------------------- the vectors

#[derive(Deserialize)]
struct Vectors {
    bf16_mul: Vec<Group>,
    bf16_add: Vec<Group>,
    fp32_mul: Vec<Group>,
    fp32_add: Vec<Group>,
    /// (operation, a, b, numpy on scalars, numpy on arrays of length 1).
    both_nan: Vec<(String, u32, u32, u32, u32)>,
}

#[derive(Deserialize)]
struct Group {
    name: String,
    /// (a, b, result)
    cases: Vec<(u32, u32, u32)>,
}

fn vectors() -> &'static Vectors {
    static V: OnceLock<Vectors> = OnceLock::new();
    V.get_or_init(|| serde_json::from_str(include_str!("pointwise_vectors.json")).unwrap())
}

const GADGETS: [Gadget; 4] = [Gadget::Bf16Mul, Gadget::Bf16Add, Gadget::Fp32Mul, Gadget::Fp32Add];

impl Gadget {
    fn groups(self) -> &'static [Group] {
        let v = vectors();
        match self {
            Self::Bf16Mul => &v.bf16_mul,
            Self::Bf16Add => &v.bf16_add,
            Self::Fp32Mul => &v.fp32_mul,
            Self::Fp32Add => &v.fp32_add,
        }
    }

    fn name(self) -> &'static str {
        ["bf16_mul", "bf16_add", "fp32_mul", "fp32_add"][self as usize]
    }
}

fn u(x: Val) -> u64 {
    x.as_canonical_u64()
}

/// The witness reproduces numpy on every vector: the PoC's own `PointAir` for `bf16_mul`
/// and `bf16_add`, the FP32 gadgets on their own; two NaN operands are out of scope. The
/// vectors take every case of the gadgets.
#[test]
fn vectors_reproduced() {
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    let mut count = |what: &'static str, yes: bool| *seen.entry(what).or_default() += yes as usize;
    for g in GADGETS {
        let mut n = 0;
        for group in g.groups() {
            let pairs: Vec<(u16, u16)> = group.cases.iter().map(|&(a, b, _)| (a as u16, b as u16)).collect();
            let kind = match g {
                Gadget::Bf16Mul => Some(poc::Kind::Mul),
                Gadget::Bf16Add => Some(poc::Kind::Add),
                _ => None,
            };
            let from_poc = kind.map(|kind| poc::PointAir { kind, n: pairs.len() }.trace::<Val>(&pairs).unwrap().1);
            for (i, &(a, b, want)) in group.cases.iter().enumerate() {
                let mut row = vec![Val::ZERO; g.width()];
                let got = g.fill(&mut row, a, b).unwrap_or_else(|e| panic!("{} / {}: {a:#x}, {b:#x}: {}", g.name(), group.name, e.0));
                assert_eq!(got, want, "{} / {}: {a:#x}, {b:#x}: {got:#x}, numpy {want:#x}", g.name(), group.name);
                if let Some(out) = &from_poc {
                    assert_eq!(u32::from(out[i]), want, "{} / {}: PointAir", g.name(), group.name);
                }
                n += 1;
                // the cases the vectors take
                let mul = match g {
                    Gadget::Bf16Mul => Some(&view::<Val, ProductCols<Val>>(&row).mul),
                    Gadget::Fp32Mul => Some(view::<Val, MulCols<Val>>(&row)),
                    _ => None,
                };
                if let Some(c) = mul {
                    let r = &c.round;
                    let tie = u(r.sig.rem[0]) + (u(r.sig.rem[1]) << 16) == 1 << (u(r.shift) - 1).min(63) && u(r.shift) > 0;
                    count("mul: normal", u(c.nz) == 1 && u(r.sub) == 0);
                    count("mul: subnormal", u(r.sub) == 1 && u(r.capped) == 0);
                    count("mul: subnormal, capped", u(r.capped) == 1);
                    count("mul: folded", u(r.folded) == 1);
                    count("mul: tie at 2^-149, up", u(r.sub) == 1 && tie && u(r.sig.up) == 1);
                    count("mul: tie at 2^-149, down", u(r.sub) == 1 && tie && u(r.sig.up) == 0);
                    count("mul: subnormal to the smallest normal", u(r.sub) == 1 && got & 0x7FFF_FFFF == 0x80_0000);
                    count("mul: underflow to 0", u(r.sub) == 1 && u(r.sig.half[0]) + u(r.sig.half[1]) + u(r.sig.lsb) + u(r.sig.up) == 0);
                    count("mul: overflow", u(r.of) == 1);
                    count("mul: overflow by the carry", u(c.nz) == 1 && u(r.of) == 0 && u(c.out) & 0x7FFF_FFFF == 0x7F80_0000);
                    count("mul: inf · 0", u(c.invalid) == 1);
                    count("mul: NaN", u(c.nan_a) + u(c.nan_b) == 1);
                    count("mul: inf", u(c.fin) + u(c.invalid) + u(c.nan_a) + u(c.nan_b) == 0);
                }
                if g == Gadget::Fp32Add {
                    let c: &AddCols<Val> = view(&row);
                    count("add: subnormal sum", u(c.low) == 1);
                    count("add: overflow", u(c.of) == 1);
                    count("add: overflow by the carry", u(c.of) == 0 && u(c.out) == 0x7F80_0000);
                    count("add: capped", u(c.capped) == 1);
                    count("add: +inf operand", u(c.a.class.fin) * u(c.b.class.fin) == 0);
                }
                if g == Gadget::Bf16Add {
                    let c: &Bf16AddCols<Val> = view(&row);
                    count("res: subnormal FP32 sum", u(c.low) == 1);
                    count("res: overflow", u(c.of) == 1);
                    count("res: BF16 rounds to inf", u(c.of) == 0 && u(c.cast.carry) == 1 && got & 0x7FFF == 0x7F80);
                    count("res: capped", u(c.capped) == 1);
                    count("res: exact cancellation", u(c.nz) == 0 && u(c.a.sig) != 0);
                    count("res: -0 + -0", u(c.nz) == 0 && got == 0x8000);
                    count("res: inf - inf", u(c.invalid) == 1);
                    count("res: inf ± x", u(c.inf_a) + u(c.inf_b) > 0 && u(c.invalid) == 0);
                    count("res: NaN", (u(c.a_class.fin) == 0 && u(c.inf_a) == 0) || (u(c.b_class.fin) == 0 && u(c.inf_b) == 0));
                }
            }
        }
        println!("{}: {n} cases", g.name());
    }
    for &(ref op, a, b, scalar, one) in &vectors().both_nan {
        let g = GADGETS.into_iter().find(|g| g.name() == op).unwrap();
        assert!(g.eval(a, b).is_err(), "{op}: {a:#x}, {b:#x}: numpy gives {scalar:#x} (scalars) or {one:#x} (arrays)");
    }
    println!("{seen:#?}");
    for (what, n) in &seen {
        assert!(*n > 0, "no vector with {what}");
    }
}

/// The AIRs accept the witness of every vector, and the lookups balance.
#[test]
fn constraints_hold() {
    for g in GADGETS {
        let pairs: Vec<(u32, u32)> = g.groups().iter().flat_map(|gr| gr.cases.iter().map(|&(a, b, _)| (a, b))).collect();
        assert_eq!(check(g, g.trace(&pairs)), (vec![], true), "{}", g.name());
        println!("{}: {} rows", g.name(), pairs.len());
    }
}

// ---------------------------------------------------------------- statements

/// The statement of `mul` (BF16 product) or `res2` (residual add) elements with these
/// inputs and committed outputs, and its openings: element c has the inputs and output of
/// value c.
fn statement(mul: bool, inputs: &[(u16, u16)], outputs: &[u16]) -> (Statement, Opened) {
    let op = if mul { Op::Mul } else { Op::Res(2) };
    let st = common::statement(DIMS, op, Some(0), (0..inputs.len()).map(|c| vec![c]).collect());
    let uses = st.uses();
    let mut data = Data::random(st.layouts(), &uses.concat());
    for (u, (&(a, b), &y)) in uses.iter().zip(inputs.iter().zip(outputs)) {
        data.set(&u[0], &[a]);
        data.set(&u[1], &[b]);
        data.set(&u[2], &[y]);
    }
    opened(&st, &data)
}

/// The inputs and outputs of one statement.
type Batch = (Vec<(u16, u16)>, Vec<u16>);

/// The cases of a BF16 group in statements of up to 64 elements.
fn batches(g: &Group) -> Vec<Batch> {
    g.cases.chunks(64).map(|ch| (ch.iter().map(|&(a, b, _)| (a as u16, b as u16)).collect(), ch.iter().map(|&(_, _, y)| y as u16).collect())).collect()
}

fn check_statement(st: &Statement, o: &Opened) -> (Vec<Vec<usize>>, bool) {
    let traces = poc::traces(st, o).unwrap();
    stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]])
}

/// Every vector of `bf16_mul` and `bf16_add`, as the PoC's statements of 64 elements: the
/// prover's checks pass and the AIRs accept the traces.
#[test]
fn statements_hold() {
    for (mul, g) in [(true, Gadget::Bf16Mul), (false, Gadget::Bf16Add)] {
        let mut n = 0;
        for group in g.groups() {
            for (inputs, outputs) in batches(group) {
                let (st, o) = statement(mul, &inputs, &outputs);
                let (traces, _) = poc::witness(&st, &o).unwrap_or_else(|e| panic!("{} / {}: {e}", g.name(), group.name));
                assert_eq!(stark::check_batch(&st.airs().unwrap().0, traces.to_vec(), &[vec![], vec![]]), (vec![vec![], vec![]], true), "{}", group.name);
                n += 1;
            }
        }
        println!("{}: {n} statements", g.name());
    }
}

/// A proof of the special cases (every pair of special patterns but two NaNs: zeros,
/// subnormals, the extreme normals, infinities, NaN) and of the boundary cases of each
/// operation verifies, and not for another committed output.
#[test]
fn prove_and_verify() {
    let config = stark::hiding_config(HIDDEN_FRI);
    for (mul, g) in [(true, Gadget::Bf16Mul), (false, Gadget::Bf16Add)] {
        let specials = g.groups().iter().find(|gr| gr.name == "specials").unwrap();
        let boundary = g.groups().iter().find(|gr| gr.name == "random near the boundaries").unwrap();
        let mut picked = batches(specials);
        picked.truncate(3);
        picked.push(batches(boundary).swap_remove(0));
        for (inputs, outputs) in picked {
            let (st, o) = statement(mul, &inputs, &outputs);
            let t = Instant::now();
            let proof = poc::prove(HIDDEN_FRI, &config, &st, &o).unwrap();
            let proving = t.elapsed();
            poc::verify(HIDDEN_FRI, &config, &st, &proof).unwrap();
            println!("{}: {} elements, prove {proving:.2?}, proof {:.1} MB", g.name(), inputs.len(), postcard::to_allocvec(&proof).unwrap().len() as f64 / 1e6);
            let mut out = outputs.clone();
            out[inputs.len() - 1] ^= 1;
            let (other, _) = statement(mul, &inputs, &out);
            assert!(poc::verify(HIDDEN_FRI, &config, &other, &proof).is_err(), "{}", g.name());
        }
    }
}

/// A committed output with a flipped bit has no witness and no accepting traces: subnormal
/// results and their ties, underflow to ±0, overflow, results that round to inf, exact
/// cancellation, signed zeros, inf and NaN.
#[test]
fn wrong_outputs_rejected() {
    let cases: [(bool, u16, u16); 16] = [
        (true, 0x0003, 0x3700),  // 1.5 · 2^-149: a tie, up to 2^-148
        (true, 0x0005, 0x3700),  // 2.5 · 2^-149: a tie, down to 2^-148
        (true, 0x8001, 0x3700),  // -2^-150: -0
        (true, 0x0001, 0x3701),  // just above 2^-150: 2^-149
        (true, 0x5F80, 0x5F80),  // 2^128: +inf
        (true, 0x5F12, 0x5FE0),  // (2 - 2^-8) · 2^127: rounds to BF16 inf
        (true, 0x7F80, 0x8000),  // inf · -0: the default NaN
        (true, 0x7F81, 0x3F80),  // a signalling NaN, quieted
        (true, 0x3F80, 0xFFBF),  // the second operand's NaN
        (false, 0x0080, 0x8001), // 2^-126 - 2^-133: a subnormal sum
        (false, 0x3F80, 0xBF80), // exact cancellation: +0
        (false, 0x8000, 0x8000), // -0 + -0: -0
        (false, 0x7F7F, 0x7F7F), // FP32 overflow: +inf
        (false, 0x7F7F, 0x7B00), // a tie that rounds to BF16 inf
        (false, 0x7F80, 0xFF80), // inf - inf: the default NaN
        (false, 0xFF80, 0x3F80), // -inf + 1: -inf
    ];
    for (mul, a, b) in cases {
        let g = if mul { Gadget::Bf16Mul } else { Gadget::Bf16Add };
        let y = g.eval(u32::from(a), u32::from(b)).unwrap() as u16;
        for bit in [0, 6, 7, 15] {
            let (st, o) = statement(mul, &[(a, b), (0x3F80, 0x3F80)], &[y ^ 1 << bit, if mul { 0x3F80 } else { 0x4000 }]);
            assert!(matches!(poc::witness(&st, &o), Err(Error::Relation(_))), "{}: {a:#06x}, {b:#06x}: bit {bit}", g.name());
            let (rows, balanced) = check_statement(&st, &o);
            assert!(!balanced || rows.iter().any(|r| !r.is_empty()), "{}: {a:#06x}, {b:#06x}: bit {bit}", g.name());
        }
    }
}

// ---------------------------------------------------------------- wrong cases

/// What a tampered row breaks: one of its constraints (the lookups balance), or a range
/// check (a lookup is no table entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Breaks {
    Row,
    Lookup,
}

/// The rounding of a multiply at another shift t: returns sig + up.
fn reround(c: &mut ToFp32Cols<Val>, x: u64, t: u32) -> u64 {
    (c.shift, c.pow) = (Val::from_u32(t), Val::from_u64(1 << t));
    fp32::fill_round(&mut c.sig, x, t)
}

fn mul_cols(row: &mut [Val]) -> &mut MulCols<Val> {
    view_mut(row)
}

/// A prover that claims another case than the reference's, with the other columns of the
/// row made to fit it (and the claimed result as the output), breaks the one constraint
/// or range check that excludes that case. Disabling that check makes this test fail.
#[test]
fn wrong_cases_rejected() {
    type Tamper = fn(&mut [Val]);
    let cases: [(Gadget, u32, u32, &str, Breaks, Tamper); 18] = [
        (Gadget::Fp32Mul, 0x3FC0_0000, 0x0000_0200, "a normal result for the subnormal 1.5 · 2^-140", Breaks::Row, |row| {
            let c = mul_cols(row);
            c.round.sub = Val::ZERO;
            let sig = reround(&mut c.round, 3 << 31, 9); // s = lead - 23, P = 3 · 2^31
            let e = 9 - 23; // s - (151 - Ba - Bb) < 0: no limb
            c.round.biased_min = [Val::ZERO];
            range::fill(&mut c.round.biased_max, 253 - e);
            c.out = Val::from_i64((e << 23) + sig as i64);
        }),
        (Gadget::Fp32Mul, 0x3FC0_0000, 0x0100_0000, "a subnormal result for the normal 1.5 · 2^-125", Breaks::Lookup, |row| {
            let c = mul_cols(row);
            c.round.sub = Val::ONE; // e = 0: s = 151 - Ba - Bb = 22
            let sig = reround(&mut c.round, 3 << 45, 22); // 3 · 2^23: no leading 1 at bit 23
            range::fill(&mut c.round.sig.half, (sig >> 1) as i64);
            (c.round.biased_min, c.round.biased_max) = ([Val::ZERO], [Val::ZERO]);
            c.out = Val::from_u64(sig);
        }),
        (Gadget::Fp32Mul, 0x7F00_0000, 0x3FC0_0000, "overflow for the normal 1.5 · 2^127", Breaks::Row, |row| {
            let c = mul_cols(row);
            c.round.of = Val::ONE;
            (c.round.biased_min, c.round.biased_max) = ([Val::ZERO], [Val::ZERO]); // e - 254 < 0
            c.out = Val::from_u32(0x7F80_0000);
        }),
        (Gadget::Fp32Mul, 0x7F40_0000, 0x4000_0000, "a normal result (a NaN pattern) for the overflow 1.5 · 2^128", Breaks::Row, |row| {
            let c = mul_cols(row);
            c.round.of = Val::ZERO;
            range::fill(&mut c.round.biased_min, 254);
            c.round.biased_max = [Val::ZERO]; // 253 - e < 0
            c.out = Val::from_u32(0x7FC0_0000);
        }),
        (Gadget::Fp32Mul, 0x4040_0000, 0x0000_0002, "the cap s = 49 (0) for the subnormal 6 · 2^-149, s = 22", Breaks::Row, |row| {
            let c = mul_cols(row);
            (c.round.capped, c.round.folded) = (Val::ONE, Val::ONE);
            range::fill(&mut c.round.fold_slack, 24);
            c.round.cap_slack = [Val::ZERO]; // 151 - Ba - Bb - 49 < 0
            let sig = reround(&mut c.round, 3, 26); // X = 2 · (P >> 24) + sticky
            c.out = Val::from_u64(sig);
        }),
        (Gadget::Fp32Mul, 0x3F80_0001, 0x3F80_0001, "a folded rounding at t = 0 for (1 + 2^-23)^2", Breaks::Row, |row| {
            let c = mul_cols(row);
            c.round.folded = Val::ONE;
            c.round.fold_slack = [Val::ZERO]; // t - 2 < 0
            let sig = reround(&mut c.round, (1 << 23) + 3, 0); // the sticky bit as the last kept bit
            c.out = Val::from_u64((126 << 23) + sig);
        }),
        (Gadget::Fp32Mul, 0x0000_0003, 0x3E2A_AAAB, "sticky 0 for (2^25 + 1) · 2^-175: 0 instead of 2^-149", Breaks::Row, |row| {
            let c = mul_cols(row);
            (c.round.sticky, c.round.sticky_inv) = (Val::ZERO, Val::ZERO);
            let sig = reround(&mut c.round, 4, 3); // a tie, to even
            c.out = Val::from_u64(sig);
        }),
        (Gadget::Fp32Mul, 0x7F80_0000, 0x0000_0000, "+inf for inf · 0", Breaks::Row, |row| {
            let c = mul_cols(row);
            c.invalid = Val::ZERO;
            c.out = Val::from_u32(0x7F80_0000);
        }),
        (Gadget::Fp32Mul, 0x7F80_0001, 0x3F80_0000, "a signalling NaN, not quieted", Breaks::Row, |row| {
            let c = mul_cols(row);
            c.quiet = Val::ONE;
            c.out = Val::from_u32(0x7F80_0001);
        }),
        (Gadget::Fp32Mul, 0x7FC0_0000, 0x3F80_0000, "the result of two NaN operands (b = a)", Breaks::Row, |row| {
            let c = mul_cols(row);
            poc_zk::decode::fill_operand(&mut c.b, 0x7FC0_0000);
            c.nan_b = Val::ONE;
        }),
        (Gadget::Bf16Add, 0x0080, 0x8001, "a normal FP32 sum for the subnormal 2^-126 - 2^-133", Breaks::Row, |row| {
            let c: &mut Bf16AddCols<Val> = view_mut(row);
            c.low = Val::ZERO;
            (c.z, c.pz) = (Val::from_u32(12), Val::from_u32(1 << 12)); // the leading bit's z
            let frac = (127 << 12) - (1 << 18);
            range::fill(&mut c.frac, frac);
            c.biased_min = [Val::ZERO]; // biased - 1 = -1
            range::fill(&mut c.biased_max, 254);
            c.out = Val::from_u16(epilogue::fill(&mut c.cast, (frac as u32) << 5));
        }),
        (Gadget::Bf16Add, 0x0200, 0x0001, "a subnormal FP32 sum for the normal 2^-124 + 2^-133", Breaks::Lookup, |row| {
            let c: &mut Bf16AddCols<Val> = view_mut(row);
            c.low = Val::ONE;
            (c.z, c.pz) = (Val::from_u32(11), Val::from_u32(1 << 11)); // biased 1
            let n = 1025 << 11; // N >= 2^18
            range::fill(&mut c.frac, n);
            (c.biased_min, c.biased_max) = ([Val::ZERO], [Val::ZERO]);
            c.out = Val::from_u16(epilogue::fill(&mut c.cast, (n as u32) << 5));
        }),
        (Gadget::Bf16Add, 0x7F7F, 0x7F7F, "a normal FP32 sum (a NaN pattern) for the overflow", Breaks::Row, |row| {
            let c: &mut Bf16AddCols<Val> = view_mut(row);
            c.of = Val::ZERO;
            range::fill(&mut c.biased_min, 254);
            c.biased_max = [Val::ZERO]; // 254 - 255 < 0
            c.out = Val::from_u16(epilogue::fill(&mut c.cast, (255 << 23) | (260_096 << 5)));
        }),
        (Gadget::Bf16Add, 0x0000, 0x8000, "-0 for +0 + -0: P = 0 claimed non-zero, -0 as the big operand", Breaks::Row, |row| {
            let c: &mut Bf16AddCols<Val> = view_mut(row);
            (c.swap, c.big_sign) = (Val::ONE, Val::ONE);
            (c.nz, c.low) = (Val::ONE, Val::ONE); // lead = 0
            (c.z, c.pz) = (Val::from_u32(11), Val::from_u32(1 << 11)); // biased 1
            (c.frac, c.of) = ([Val::ZERO; 2], Val::ZERO);
            (c.biased_min, c.biased_max) = ([Val::ZERO], [Val::ZERO]);
            c.out = Val::from_u16(epilogue::fill(&mut c.cast, 0x8000_0000));
        }),
        (Gadget::Bf16Add, 0x7F80, 0xFF80, "+inf for inf - inf", Breaks::Row, |row| {
            let c: &mut Bf16AddCols<Val> = view_mut(row);
            c.invalid = Val::ZERO;
            c.out = Val::from_u32(0x7F80);
        }),
        (Gadget::Fp32Add, 0x0080_0000, 0x0000_0001, "a subnormal sum for 2^-126 + 2^-149", Breaks::Lookup, |row| {
            let c: &mut AddCols<Val> = view_mut(row);
            c.low = Val::ONE;
            range::fill(&mut c.round.half, ((1 << 23) + 1) >> 1); // sig = P >= 2^23
            c.biased_max = [Val::ZERO];
        }),
        (Gadget::Fp32Add, 0x7F7F_FFFF, 0x7F7F_FFFF, "a normal sum (a NaN pattern) for the overflow", Breaks::Row, |row| {
            let c: &mut AddCols<Val> = view_mut(row);
            c.of = Val::ZERO;
            c.biased_max = [Val::ZERO]; // 254 - 255 < 0
            c.out = Val::from_u32(0x7FFF_FFFF);
        }),
        (Gadget::Bf16Mul, 0x7F00, 0x3FC0, "BF16 +inf for the product 1.5 · 2^127", Breaks::Row, |row| {
            let r: &mut ProductCols<Val> = view_mut(row);
            r.mul.round.of = Val::ONE;
            (r.mul.round.biased_min, r.mul.round.biased_max) = ([Val::ZERO], [Val::ZERO]); // e - 254 < 0
            r.mul.out = Val::from_u32(0x7F80_0000);
            epilogue::fill(&mut r.cast, 0x7F80_0000);
        }),
    ];
    let mut wrong = vec![];
    for (g, a, b, claim, breaks, tamper) in cases {
        let want = g.eval(a, b);
        let mut trace = g.trace(&[(a, b)]);
        tamper(&mut trace.values[..g.width()]);
        let (rows, balanced) = check(g, trace);
        println!("{} {a:#x}, {b:#x} (reference {want:x?}): claims {claim}: rows {rows:?}, lookups balance: {balanced}", g.name());
        let expect = match breaks {
            Breaks::Row => (vec![0], true),
            Breaks::Lookup => (vec![], false),
        };
        if (rows, balanced) != expect {
            wrong.push(format!("{}: {claim}", g.name()));
        }
    }
    assert!(wrong.is_empty(), "not rejected as expected: {wrong:?}");
}

/// Where both roundings of a multiply apply (25 <= s <= 31), the one on X = P is accepted
/// too, with the same result: a subnormal product with s = 29.
#[test]
fn both_roundings_agree() {
    let g = Gadget::Fp32Mul;
    let (a, b) = (0x1E40_0001u32, 0x1F7F_FFFFu32);
    let mut trace = g.trace(&[(a, b)]);
    let c = mul_cols(&mut trace.values[..g.width()]);
    assert_eq!((u(c.round.folded), u(c.round.shift), u(c.round.sub)), (1, 6, 1), "the witness folds at s = 29");
    let out = c.out;
    c.round.folded = Val::ZERO;
    c.round.fold_slack = [Val::ZERO];
    let sig = reround(&mut c.round, 0xC0_0001 * 0xFF_FFFF, 29);
    assert_eq!(Val::from_u64(sig), out);
    assert_eq!(check(g, trace), (vec![], true));
}

/// Every constraint of the product, the residual add, the FP32 gadgets, RMSNorm (and
/// QK-norm), RoPE and FlashAttention's scores, state, probabilities, value blocks and final
/// division has degree at most 3 (`max_constraint_degree` of the AIRs).
#[test]
fn constraint_degrees() {
    use p3_batch_stark::symbolic::get_max_constraint_degree;
    use p3_lookup::{InteractionSymbolicBuilder, LogUpGadget};
    use p3_uni_stark::AirLayout;
    use poc_zk::fa2::{ValueAir, ValueBlock, scale_log2, score_air};
    use poc_zk::fa2_norm::{Head, NormAir};
    use poc_zk::fa2_soft::{Key, SoftAir};
    use poc_zk::fa2_state::{StateAir, Tile};
    use poc_zk::poc::{Kind, PocAir, PointAir};
    use poc_zk::rmsnorm::HiddenRmsNormAir;
    use poc_zk::rope::{RopeAir, RopeElement};
    use poc_zk::stark::Challenge;

    fn degree<A: BaseAir<Val> + Air<InteractionSymbolicBuilder<Val, Challenge>>>(air: &A, h: usize) -> usize {
        get_max_constraint_degree::<Val, Challenge, _, _>(air, AirLayout::from_air::<Val>(air), h, &[], &LogUpGadget::new())
    }
    for g in GADGETS {
        assert!(degree(&GadgetAir(g), 64) <= 3, "{g:?}: {}", degree(&GadgetAir(g), 64));
    }
    for (name, air) in [
        ("mul", PocAir::Point(PointAir { kind: Kind::Mul, n: 64 })),
        ("res", PocAir::Point(PointAir { kind: Kind::Add, n: 64 })),
        ("rms", PocAir::Rms(HiddenRmsNormAir { h: 2560, weights: vec![0] })),
        ("qk_norm", PocAir::Rms(HiddenRmsNormAir { h: 128, weights: vec![0, 1] })),
        ("rope", PocAir::Rope(RopeAir { d: 128, elements: vec![RopeElement { stream: 1, j: 3, cos: 0x3F80, sin: 0 }] })),
        ("fa2_score", PocAir::KWalk(score_air(128, &[(1, 2)]))),
        ("fa2_state", PocAir::State(StateAir { c: scale_log2(128), tiles: vec![Tile::new(32, 98, 3, 0)] })),
        ("fa2_soft", PocAir::Soft(SoftAir { c: scale_log2(128), keys: vec![Key::new(32, 98, 3, 0)] })),
        ("fa2_value", PocAir::Value(ValueAir { d: 128, blocks: vec![ValueBlock::new(32, 8, 98, 3, 0)] })),
        ("fa2_norm", PocAir::Norm(NormAir { d: 128, heads: vec![Head::new(32, 98, 3)] })),
    ] {
        let d = degree(&air, air.height());
        println!("{name}: degree {d}, {} columns", BaseAir::<Val>::width(&air));
        assert!(d <= 3, "{name}: degree {d}");
    }
}
