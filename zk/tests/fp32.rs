//! FlashAttention's FP32 operations: the signed add (`fp32::eval_signed_add`), `fma32`
//! (`fma32.rs`, the fused multiply-add) and the maximum (`fp32::eval_max`, `eval_at_most`), on
//! the vectors of `fp32_vectors.json`, written by `gen_fp32_vectors.py` with numpy and
//! `poc/bf16.py` and checked there against an exact model (exact and 1-ulp cancellation,
//! subtractions around the cap, signed zeros, subnormal results, overflow, infinities; for
//! `fma32` the H100's results, sums next to a float32 tie that two roundings would round the
//! other way, folds whose sticky bit decides the result, every placement of the smaller term,
//! and the softmax's own operands), and on millions of random operands against the machine's
//! float32 and fused multiply-add. The witness reproduces them and the constraints accept them;
//! NaN operands, a maximum that numpy leaves ambiguous, and wrong cases are rejected.

use std::hint::black_box;
use std::sync::OnceLock;

use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::InteractionBuilder;
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use poc_zk::cols::{view, view_mut};
use poc_zk::decode::OutOfScope;
use poc_zk::fma32::{self, Fma32Cols};
use poc_zk::fp32::{self, MaxCols, OrderCols, SignedAddCols};
use poc_zk::gadgets::fill::{fe, nonzero};
use poc_zk::range;
use poc_zk::stark::{self, Val};
use serde::Deserialize;

// ---------------------------------------------------------------- the gadgets

/// A gadget alone, one case per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gadget {
    SignedAdd,
    Fma32,
    /// Python's `max(a, b)`.
    Max,
    /// a <= b for numpy's tile maximum.
    AtMost,
}

#[repr(C)]
struct AtMostCols<T> {
    a: OrderCols<T>,
    b: OrderCols<T>,
    slack: [T; 2],
}

impl Gadget {
    fn width(self) -> usize {
        match self {
            Self::SignedAdd => size_of::<SignedAddCols<u8>>(),
            Self::Fma32 => size_of::<Fma32Cols<u8>>(),
            Self::Max => size_of::<MaxCols<u8>>(),
            Self::AtMost => size_of::<AtMostCols<u8>>(),
        }
    }

    /// Fills one row and returns the result (`AtMost`: 0 if a <= b holds).
    fn fill(self, row: &mut [Val], x: &[u32]) -> Result<u32, OutOfScope> {
        match self {
            Self::SignedAdd => fp32::fill_signed_add(view_mut::<Val, SignedAddCols<Val>>(row), x[0], x[1]),
            Self::Fma32 => fma32::fill(view_mut::<Val, Fma32Cols<Val>>(row), x[0], x[1], x[2]),
            Self::Max => fp32::fill_max(view_mut::<Val, MaxCols<Val>>(row), x[0], x[1]),
            Self::AtMost => {
                let c: &mut AtMostCols<Val> = view_mut(row);
                fp32::fill_order(&mut c.a, x[0])?;
                fp32::fill_order(&mut c.b, x[1])?;
                fp32::fill_at_most(&mut c.slack, x[0], x[1]).map(|_| 0)
            }
        }
    }

    fn eval(self, x: &[u32]) -> Result<u32, OutOfScope> {
        self.fill(&mut vec![Val::ZERO; self.width()], x)
    }

    /// The trace of these cases, padded with zeros.
    fn trace(self, cases: &[Vec<u32>]) -> RowMajorMatrix<Val> {
        let w = self.width();
        let mut values = vec![Val::ZERO; cases.len().next_power_of_two().max(4) * w];
        for (i, row) in values.chunks_mut(w).enumerate() {
            self.fill(row, cases.get(i).map_or(&[0, 0, 0][..], |c| c)).unwrap();
        }
        RowMajorMatrix::new(values, w)
    }
}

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
            Gadget::SignedAdd => {
                fp32::eval_signed_add::<AB>(builder, view(&row));
            }
            Gadget::Fma32 => {
                fma32::eval::<AB>(builder, view(&row));
            }
            Gadget::Max => {
                fp32::eval_max::<AB>(builder, view(&row));
            }
            Gadget::AtMost => {
                let c: &AtMostCols<AB::Var> = view(&row);
                fp32::eval_order::<AB>(builder, &c.a);
                fp32::eval_order::<AB>(builder, &c.b);
                fp32::eval_at_most::<AB>(builder, &c.a, &c.b, &c.slack);
            }
        }
    }
}

/// The failing constraints (row, index), and whether the lookups balance.
fn check(g: Gadget, trace: RowMajorMatrix<Val>) -> (Vec<(usize, usize)>, bool) {
    let failures = p3_air::check_all_constraints(&GadgetAir(g), &trace, &[], None).failures.iter().map(|f| (f.row, f.constraint)).collect();
    let (_, balanced) = stark::check_batch(&[GadgetAir(g)], vec![trace], &[vec![]]);
    (failures, balanced)
}

// ---------------------------------------------------------------- the references

/// numpy's float32 add and `fma32` of `poc/bf16.py`, in the machine's float32 and its fused
/// multiply-add (x86-64: round to nearest even, gradual underflow, the default NaN 0xFFC00000).
fn native_add(a: u32, b: u32) -> u32 {
    (black_box(f32::from_bits(a)) + black_box(f32::from_bits(b))).to_bits()
}

fn native_fma32(a: u32, b: u32, c: u32) -> u32 {
    black_box(f32::from_bits(a)).mul_add(f32::from_bits(b), f32::from_bits(c)).to_bits()
}

/// a·b + c rounded twice: the sum to float64, then to float32.
fn twice(a: u32, b: u32, c: u32) -> u32 {
    let w = |x: u32| f64::from(black_box(f32::from_bits(x)));
    ((w(a) * w(b) + w(c)) as f32).to_bits()
}

fn is_nan(x: u32) -> bool {
    x & 0x7F80_0000 == 0x7F80_0000 && x & 0x7F_FFFF != 0
}

fn u(x: Val) -> u64 {
    x.as_canonical_u64()
}

/// A field element as a signed integer.
fn i(x: Val) -> i64 {
    let v = x.as_canonical_u64();
    if v > Val::ORDER_U64 / 2 { -((Val::ORDER_U64 - v) as i64) } else { v as i64 }
}

// ---------------------------------------------------------------- the vectors

#[derive(Deserialize)]
struct Vectors {
    signed_add: Vec<Group>,
    fma32: Vec<Group>,
    nan: Nan,
    /// (a, b, Python's max(a, b))
    max: Vec<(u32, u32, u32)>,
    /// (the tile, numpy's max)
    tile_max: Vec<(Vec<u32>, u32)>,
    tile_max_ambiguous: Vec<(Vec<u32>, u32)>,
}

#[derive(Deserialize)]
struct Group {
    name: String,
    /// The operands, then the result.
    cases: Vec<Vec<u32>>,
}

#[derive(Deserialize)]
struct Nan {
    signed_add: Vec<Vec<u32>>,
    fma32: Vec<Vec<u32>>,
}

fn vectors() -> &'static Vectors {
    static V: OnceLock<Vectors> = OnceLock::new();
    V.get_or_init(|| serde_json::from_str(include_str!("fp32_vectors.json")).unwrap())
}

impl Gadget {
    fn groups(self) -> &'static [Group] {
        match self {
            Self::SignedAdd => &vectors().signed_add,
            Self::Fma32 => &vectors().fma32,
            _ => &[],
        }
    }

    fn native(self, x: &[u32]) -> u32 {
        match self {
            Self::SignedAdd => native_add(x[0], x[1]),
            _ => native_fma32(x[0], x[1], x[2]),
        }
    }
}

/// The witness reproduces numpy on every vector, as does the machine; NaN operands are out of
/// scope. The vectors take every case of the gadgets.
#[test]
fn vectors_reproduced() {
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    let mut count = |what: &'static str, yes: bool| *seen.entry(what).or_default() += yes as usize;
    for g in [Gadget::SignedAdd, Gadget::Fma32] {
        let mut row = vec![Val::ZERO; g.width()];
        for group in g.groups() {
            for case in &group.cases {
                let (x, want) = case.split_at(case.len() - 1);
                let got = g.fill(&mut row, x).unwrap_or_else(|e| panic!("{g:?} / {}: {x:#x?}: {}", group.name, e.0));
                assert_eq!((got, g.native(x)), (want[0], want[0]), "{g:?} / {}: {x:#x?}", group.name);
                if g == Gadget::SignedAdd {
                    let c: &SignedAddCols<Val> = view(&row);
                    count("add: near (X = P·2^24)", u(c.near) == 1 && u(c.nz) == 1);
                    count("add: cancellation to fewer than 24 bits", u(c.near) == 1 && u(c.sh) < 24 && u(c.nz) == 1);
                    count("add: capped", u(c.capped) == 1);
                    count("add: subtraction, capped", u(c.capped) == 1 && u(c.sub) == 1);
                    count("add: subnormal sum", u(c.low) == 1);
                    count("add: overflow", u(c.of) == 1);
                    count("add: exact cancellation", u(c.nz) == 0 && u(c.fin) == 1 && u(c.big_sig) != 0);
                    count("add: -0 + -0", u(c.fin) == 1 && got == 0x8000_0000);
                    count("add: inf - inf", u(c.invalid) == 1);
                    count("add: inf + x", u(c.fin) == 0 && u(c.invalid) == 0);
                } else {
                    let c: &Fma32Cols<Val> = view(&row);
                    let (sp, al, r) = (&c.special, &c.align, &c.round);
                    let fin = u(sp.fin) == 1 && u(c.sum.nz) == 1;
                    count("fma: left", fin && u(al.small_nz) == 1 && u(al.left) == 1);
                    count("fma: shallow fold", fin && u(al.shallow) == 1);
                    count("fma: deep fold", fin && u(al.deep) == 1 && u(al.dropped) == 0);
                    count("fma: deep fold, all sticky", fin && u(al.dropped) == 1);
                    count("fma: a fold's sticky bit", fin && u(al.left) == 0 && u(al.sticky) == 1);
                    count("fma: the addend is the big term", fin && u(al.c_big) == 1 && u(al.small_nz) == 1);
                    count("fma: the small term outweighs the big one (neg)", u(c.sum.neg) == 1);
                    count("fma: near (M = X·2^24)", fin && u(c.sum.near) == 1);
                    count("fma: folded rounding", u(r.folded) == 1);
                    count("fma: subnormal result", u(r.sub) == 1 && u(r.capped) == 0);
                    count("fma: capped", u(r.capped) == 1);
                    count("fma: overflow", u(r.of) == 1);
                    count("fma: exact cancellation", u(sp.fin) == 1 && u(c.sum.nz) == 0 && u(al.small_nz) == 1);
                    count("fma: -0 + -0", u(sp.fin) == 1 && got == 0x8000_0000);
                    count("fma: subnormal operand", (0..3).any(|k| x[k] & 0x7F80_0000 == 0 && x[k] & 0x7F_FFFF != 0));
                    count("fma: inf · 0 or inf - inf", u(sp.invalid) == 1);
                    count("fma: inf · x", u(sp.product_fin) + u(sp.inf_zero) == 0 && u(sp.invalid) == 0);
                    count("fma: x · y + inf", u(sp.product_fin) == 1 && u(sp.fin) == 0);
                    count("fma: two roundings differ from one", !is_nan(got) && got != twice(x[0], x[1], x[2]));
                    count("fma: the H100's", group.name == "H100");
                }
            }
        }
    }
    for x in &vectors().nan.signed_add {
        assert!(Gadget::SignedAdd.eval(x).is_err(), "{x:#x?}");
    }
    for x in &vectors().nan.fma32 {
        assert!(Gadget::Fma32.eval(x).is_err(), "{x:#x?}");
    }
    println!("{seen:#?}");
    for (what, n) in &seen {
        assert!(*n > 0, "no vector with {what}");
    }
}

/// Python's `max` and numpy's tile maximum on the vectors; a tile whose maximum is 0, attained
/// by zeros of both signs, is out of scope (numpy keeps either), and `eval_at_most` cannot
/// order its zeros.
#[test]
fn max_reproduced() {
    for &(a, b, want) in &vectors().max {
        assert_eq!((fp32::max_of(a, b), Gadget::Max.eval(&[a, b])), (Ok(want), Ok(want)), "max({a:#x}, {b:#x})");
    }
    for (tile, want) in &vectors().tile_max {
        assert_eq!(fp32::tile_max(tile), Ok(*want), "{tile:#x?}");
        for &x in tile {
            assert_eq!(Gadget::AtMost.eval(&[x, *want]), Ok(0), "{x:#x} <= {want:#x}");
        }
    }
    for (tile, numpy) in &vectors().tile_max_ambiguous {
        assert!(fp32::tile_max(tile).is_err(), "{tile:#x?}: numpy gives {numpy:#x}");
        for zero in [0, 0x8000_0000] {
            assert!(tile.iter().any(|&x| Gadget::AtMost.eval(&[x, zero]).is_err()), "{tile:#x?} <= {zero:#x}");
        }
    }
    for x in [0x7FC0_0000, 0xFF80_0001] {
        assert!(Gadget::Max.eval(&[x, 0]).is_err() && Gadget::AtMost.eval(&[0, x]).is_err());
    }
}

/// The constraints accept every vector, and the lookups balance.
#[test]
fn constraints_hold() {
    for g in [Gadget::SignedAdd, Gadget::Fma32] {
        let cases: Vec<Vec<u32>> = g.groups().iter().flat_map(|gr| gr.cases.iter().map(|c| c[..c.len() - 1].to_vec())).collect();
        assert_eq!(check(g, g.trace(&cases)), (vec![], true), "{g:?}");
        println!("{g:?}: {} rows", cases.len());
    }
    let max: Vec<Vec<u32>> = vectors().max.iter().map(|&(a, b, _)| vec![a, b]).collect();
    assert_eq!(check(Gadget::Max, Gadget::Max.trace(&max)), (vec![], true));
    let at_most: Vec<Vec<u32>> = vectors().tile_max.iter().flat_map(|(t, m)| t.iter().map(move |&x| vec![x, *m])).collect();
    assert_eq!(check(Gadget::AtMost, Gadget::AtMost.trace(&at_most)), (vec![], true));
}

// ---------------------------------------------------------------- random operands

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

    /// An FP32 pattern with this biased exponent (clamped to [0, 254]) and a fraction that is
    /// random, or 0, 1 or all ones; either sign.
    fn fp32(&mut self, biased: i64) -> u32 {
        let frac = match self.below(5) {
            0 => 0,
            1 => 1,
            2 => 0x7F_FFFF,
            _ => self.next() as u32 & 0x7F_FFFF,
        };
        (self.next() as u32 & 1) << 31 | (biased.clamp(0, 254) as u32) << 23 | frac
    }

    /// Operands of the signed add: uniform, at exponent differences around the cap, or
    /// cancelling (b = -a a few places off).
    fn add_pair(&mut self) -> Vec<u32> {
        match self.below(4) {
            0 => vec![self.next() as u32, self.next() as u32],
            1 => {
                let biased = self.below(255) as i64;
                let a = self.fp32(biased);
                vec![a, (a ^ 1 << 31).wrapping_add(self.below(9) as u32).wrapping_sub(4)]
            }
            _ => {
                let ea = [0, 1, 2, 3, 127, 253, 254][self.below(7) as usize] + self.below(3) as i64;
                let d = [0, 1, 2, 23, 24, 25, 26, 27, 31, 40][self.below(10) as usize];
                let eb = if self.below(2) == 0 { ea - d } else { ea + d };
                vec![self.fp32(ea), self.fp32(eb)]
            }
        }
    }

    /// Operands of `fma32`: uniform, or with the product's and the addend's exponents at a
    /// chosen gap (a cancellation, each placement, far apart), around 2^-149 and 2^128.
    fn fma_triple(&mut self) -> Vec<u32> {
        if self.below(5) == 0 {
            return vec![self.next() as u32, self.next() as u32, self.next() as u32];
        }
        let target = match self.below(3) {
            0 => 254 + self.below(30) as i64 - 50,
            1 => 30 + self.below(80) as i64,
            _ => 230 + self.below(60) as i64,
        };
        let ea = self.below(255) as i64;
        let (a, b) = (self.fp32(ea), self.fp32(target - ea));
        let gap = [0, 0, 1, 2, 8, 9, 20, 31, 32, 40, 61, 62, 90][self.below(13) as usize] * if self.below(2) == 0 { 1 } else { -1 };
        let lp = i64::from((a >> 23) & 0xFF) + i64::from((b >> 23) & 0xFF) - 127;
        vec![a, b, self.fp32(lp + gap)]
    }
}

/// The witness agrees with the machine on 4 million random operands of each operation (none
/// NaN), concentrated around cancellation, the caps and placements, and the ends of the range.
#[test]
fn matches_native() {
    const N: u64 = 4_000_000;
    for g in [Gadget::SignedAdd, Gadget::Fma32] {
        let bad: Vec<(Vec<u32>, u32, u32)> = (0..N / 4096)
            .into_par_iter()
            .flat_map_iter(|chunk| {
                let mut rng = Rng(chunk + 1000);
                let mut row = vec![Val::ZERO; g.width()];
                (0..4096).filter_map(move |_| {
                    let x = if g == Gadget::SignedAdd { rng.add_pair() } else { rng.fma_triple() };
                    let got = g.fill(&mut row, &x);
                    if x.iter().any(|&v| is_nan(v)) {
                        return got.is_ok().then_some((x, 0, 0));
                    }
                    let want = g.native(&x);
                    (got != Ok(want)).then(|| (x, got.unwrap_or(u32::MAX), want))
                })
            })
            .collect();
        assert!(bad.is_empty(), "{g:?}: {} of {N} differ, e.g. {:#x?}", bad.len(), &bad[..bad.len().min(8)]);
        println!("{g:?}: {N} random cases agree");
    }
}

/// The constraints accept 2^13 random cases of each operation.
#[test]
fn constraints_hold_random() {
    let mut rng = Rng(7);
    for g in [Gadget::SignedAdd, Gadget::Fma32, Gadget::Max] {
        let cases: Vec<Vec<u32>> = std::iter::repeat_with(|| match g {
            Gadget::SignedAdd | Gadget::Max => rng.add_pair(),
            _ => rng.fma_triple(),
        })
        .filter(|x| !x.iter().any(|&v| is_nan(v)))
        .take(1 << 13)
        .collect();
        assert_eq!(check(g, g.trace(&cases)), (vec![], true), "{g:?}");
    }
}

// ---------------------------------------------------------------- wrong cases

/// What a tampered row breaks: exactly one of its constraints (the lookups balance), or a
/// range check (a lookup is no table entry; no constraint fails).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Breaks {
    Row,
    Lookup,
}

fn add_cols(row: &mut [Val]) -> &mut SignedAddCols<Val> {
    view_mut(row)
}

fn fma_cols(row: &mut [Val]) -> &mut Fma32Cols<Val> {
    view_mut(row)
}

/// The shift that puts the last place of fma32's M at 2^-149.
fn below(c: &Fma32Cols<Val>) -> i64 {
    fma32::TOP - 149 - i(c.align.big_exp) + 24 * i(c.sum.near)
}

/// fma32's rounding again for M, with the sum's sign. Returns the result.
fn refit_round(c: &mut Fma32Cols<Val>, m: u64) -> u32 {
    let b = below(c);
    let mag = fp32::fill_to_fp32(&mut c.round, fma32::SUM, m, b);
    let out = ((u(c.align.big_sign) ^ u(c.sum.neg)) as u32) << 31 | mag;
    c.out = Val::from_u32(out);
    out
}

/// fma32 again from S on: the sum and the rounding. Returns the result.
fn refit_sum(c: &mut Fma32Cols<Val>, s: i64) -> u32 {
    let (m, _) = fma32::fill_sum(&mut c.sum, s);
    refit_round(c, m)
}

/// S of the alignment's columns.
fn sum_of(c: &Fma32Cols<Val>) -> i64 {
    let big = ((u(c.align.big_hi) << 24) + u(c.align.big_lo)) as i64;
    let aligned = u(c.align.aligned) as i64;
    (big << (fma32::TOP - 47)) + if u(c.special.sub) == 1 { -aligned } else { aligned }
}

/// The small term placed `left` (0), `shallow` (1) or `deep` (2) with k (0 <= k < 32), every
/// column of the placement made to fit, k - 2 and 24 - k in a limb also where negative.
fn place(c: &mut Fma32Cols<Val>, placement: usize, k: i64) {
    let a = &mut c.align;
    let (hi, lo) = (u(a.small_hi) as i64, u(a.small_lo) as i64);
    (a.left, a.shallow, a.deep) = (Val::from_bool(placement == 0), Val::from_bool(placement == 1), Val::from_bool(placement == 2));
    (a.k, a.pow, a.dropped) = (fe(k), fe(1 << k), Val::ZERO);
    a.k_min = [if placement > 0 { fe(k - 2) } else { Val::ZERO }];
    a.k_max = [if placement == 1 { fe(24 - k) } else { Val::ZERO }];
    let y = [0, lo, 2 * hi + i64::from(lo != 0)][placement];
    let (q, r) = (y >> k, y & ((1 << k) - 1));
    range::fill(&mut a.q, q);
    range::fill(&mut a.r, r);
    range::fill(&mut a.r_slack, (1 << k) - 1 - r);
    (a.sticky, a.sticky_inv) = nonzero(r);
    a.pow_hi = if placement == 1 { fe(1 << (24 - k)) } else { Val::ZERO };
    let aligned = match placement {
        0 => ((hi << 24) + lo) << k,
        1 => 2 * (hi << (24 - k)) + 2 * q + i64::from(r != 0),
        _ => 2 * q + i64::from(r != 0),
    };
    a.aligned = Val::from_i64(aligned);
}

/// fma32's rounding of M at the shift s, as a normal or (`sub`) a subnormal result, the other
/// columns made to fit: e's bounds 0 if negative, sig's limbs whatever it is. Returns the
/// result.
fn reround(c: &mut Fma32Cols<Val>, m: u64, s: i64, sub: bool) -> u32 {
    let e = s - below(c);
    let sign = ((u(c.align.big_sign) ^ u(c.sum.neg)) as u32) << 31;
    let r = &mut c.round;
    let fold = fma32::SUM.fold_bits as i64;
    let folded = s > fold;
    let t = if folded { s - fold + 1 } else { s };
    let x = if folded { 2 * (m >> fold) + u64::from(m & ((1 << fold) - 1) != 0) } else { m };
    (r.sub, r.capped, r.cap_slack) = (Val::from_bool(sub), Val::ZERO, [Val::ZERO]);
    (r.folded, r.fold_slack) = (Val::from_bool(folded), [if folded { fe(t - 2) } else { Val::ZERO }]);
    (r.shift, r.pow) = (fe(t), fe(1 << t));
    let sig = fp32::fill_round(&mut r.sig, x, t as u32);
    if sub {
        range::fill(&mut r.sig.half, (x >> t >> 1) as i64); // no leading 1: sig = 2·half + lsb
        (r.biased_min, r.biased_max) = ([Val::ZERO], [Val::ZERO]);
        c.out = Val::from_u64(u64::from(sign) + sig);
    } else {
        r.biased_min = [if e >= 0 { fe(e) } else { Val::ZERO }];
        r.biased_max = [fe(253 - e)];
        c.out = Val::from_i64(i64::from(sign) + (e << 23) + sig as i64);
    }
    u(c.out) as u32
}

/// The first vector of `fma32` with `want` on its row.
fn fma_vector(want: impl Fn(&Fma32Cols<Val>, &[u32], u32) -> bool) -> Vec<u32> {
    let mut row = vec![Val::ZERO; Gadget::Fma32.width()];
    vectors()
        .fma32
        .iter()
        .flat_map(|g| &g.cases)
        .find(|case| {
            let x = &case[..3];
            let got = Gadget::Fma32.fill(&mut row, x).unwrap();
            want(view(&row), x, got)
        })
        .map(|case| case[..3].to_vec())
        .expect("no such vector")
}

/// A vector of the rounded sum whose small term is non-zero at this gap.
fn at_gap(gap: u64) -> Vec<u32> {
    fma_vector(move |c, _, _| u(c.special.fin) == 1 && u(c.sum.nz) == 1 && u(c.align.small_nz) == 1 && u(c.align.gap[0]) == gap)
}

/// A prover that claims another case than the reference's, with the other columns of the row
/// made to fit it, breaks the one constraint or range check that excludes that case. Disabling
/// that check makes this test fail.
#[test]
fn wrong_cases_rejected() {
    type Tamper = Box<dyn Fn(&mut [Val])>;
    let fin = |c: &Fma32Cols<Val>| u(c.special.fin) == 1 && u(c.sum.nz) == 1;
    // a sum next to a float32 tie, which the float64 rounding makes a tie
    let tie = fma_vector(|c, x, got| fin(c) && got != twice(x[0], x[1], x[2]));
    let twice_tie = twice(tie[0], tie[1], tie[2]);
    let near = fma_vector(|c, _, _| fin(c) && u(c.sum.near) == 0 && u(c.sum.x) < 1 << 28);
    let subnormal = fma_vector(|c, _, _| fin(c) && u(c.round.sub) == 1 && u(c.round.capped) == 0);
    let low_normal = fma_vector(|c, _, _| fin(c) && u(c.round.sub) == 0 && u(c.round.of) == 0 && (1..4).contains(&u(c.round.biased_min[0])));
    let sticky = vec![0x3F80_0B50, 0x3FFF_E962, 0x4C00_0000]; // 2^25 + 2 + 4688·2^-45
    let cancelling = fma_vector(|c, _, _| fin(c) && u(c.special.sub) == 1 && u(c.align.small_nz) == 1 && u(c.align.gap[0]) == 1);
    let cases: Vec<(Gadget, Vec<u32>, &str, Breaks, Tamper)> = vec![
        (Gadget::SignedAdd, vec![0x3F80_0000, 0xBF80_0000], "-0 for 1 - 1 (the negative operand as the big one)", Breaks::Row, Box::new(|row| {
            let c = add_cols(row);
            (c.swap, c.big_sign) = (Val::ONE, Val::ONE);
            c.out = Val::from_u32(0x8000_0000);
        })),
        (Gadget::SignedAdd, vec![0x4080_0000, 0xBF80_0000], "near for 4 - 1 (shift 2)", Breaks::Row, Box::new(|row| {
            let c = add_cols(row);
            c.near = Val::ONE;
            (c.sh, c.pow_sh) = (Val::from_u32(25), Val::from_u32(1 << 25));
            fp32::fill_round(&mut c.round, 3 << 47, 25);
        })),
        (Gadget::SignedAdd, vec![0xBFC0_0000, 0x3FA0_0000], "+0.25 for -1.5 + 1.25 (the smaller operand as the big one)", Breaks::Row, Box::new(|row| {
            let c = add_cols(row);
            (c.swap, c.big_sign, c.big_sig) = (Val::ONE, Val::ZERO, Val::from_u32(0xA0_0000));
            c.p = fe(-(1 << 21));
            c.nz_inv = c.p.inverse();
            c.out = Val::from_u32(0x3E80_0000);
        })),
        (Gadget::SignedAdd, vec![0x3F80_0000, 0xB340_0000], "the cap for 1 - 1.5 · 2^-25 (d = 25): 1.0 instead of 1 - 2^-24", Breaks::Lookup, Box::new(|row| {
            let c = add_cols(row);
            (c.capped, c.shift, c.pow) = (Val::ONE, Val::from_u32(26), Val::from_u64(1 << 26));
            c.cap_slack = [Val::NEG_ONE]; // d - 26 < 0
            let p = (1u64 << 49) - 0xC0_0000;
            (c.p, c.nz_inv) = (Val::from_u64(p), Val::from_u64(p).inverse());
            (c.sh, c.pow_sh) = (Val::from_u32(25), Val::from_u32(1 << 25)); // biased 127 - 26 + 25
            let sig = fp32::fill_round(&mut c.round, p, 25);
            range::fill(&mut c.biased_min, 125);
            range::fill(&mut c.biased_max, 128);
            c.out = Val::from_u64((125 << 23) + sig);
            assert_eq!(u(c.out), 0x3F80_0000);
        })),
        (Gadget::SignedAdd, vec![0x0080_0000, 0x0000_0001], "a subnormal sum for 2^-126 + 2^-149", Breaks::Lookup, Box::new(|row| {
            let c = add_cols(row);
            c.low = Val::ONE;
            range::fill(&mut c.round.half, ((1 << 23) + 1) >> 1); // sig = P >= 2^23
            (c.biased_min, c.biased_max) = ([Val::ZERO], [Val::ZERO]);
        })),
        (Gadget::SignedAdd, vec![0x7F7F_FFFF, 0x7F7F_FFFF], "a normal sum (a NaN pattern) for the overflow", Breaks::Lookup, Box::new(|row| {
            let c = add_cols(row);
            c.of = Val::ZERO;
            range::fill(&mut c.biased_min, 254);
            c.biased_max = [Val::NEG_ONE]; // 254 - 255 < 0
            c.out = Val::from_u32(0x7FFF_FFFF);
        })),
        (Gadget::SignedAdd, vec![0x7F80_0000, 0xFF80_0000], "+inf for inf - inf", Breaks::Row, Box::new(|row| {
            let c = add_cols(row);
            c.invalid = Val::ZERO;
            c.out = Val::from_u32(0x7F80_0000);
        })),
        (Gadget::Fma32, vec![0x7F80_0000, 0, 0x3F80_0000], "+inf for inf · 0 + 1", Breaks::Row, Box::new(|row| {
            let c = fma_cols(row);
            (c.special.inf_zero, c.special.invalid) = (Val::ZERO, Val::ZERO);
            c.out = Val::from_u32(0x7F80_0000);
        })),
        (Gadget::Fma32, vec![0x7F80_0000, 0x3F80_0000, 0xFF80_0000], "+inf for inf · 1 - inf", Breaks::Row, Box::new(|row| {
            let c = fma_cols(row);
            c.special.invalid = Val::ZERO;
            c.out = Val::from_u32(0x7F80_0000);
        })),
        (Gadget::Fma32, vec![0x3F80_0000, 0x3F80_0000, 0xBF80_0000], "-0 for 1 · 1 - 1 (the addend as the big term)", Breaks::Row, Box::new(|row| {
            let c = fma_cols(row);
            (c.align.c_big, c.align.big_sign) = (Val::ONE, Val::ONE);
            c.out = Val::from_u32(0x8000_0000);
        })),
        (Gadget::Fma32, cancelling, "the smaller term as the big one (gap -1, placed left at k = 9)", Breaks::Row, Box::new(|row| {
            let c = fma_cols(row);
            let a = &mut c.align;
            a.c_big = Val::from_u64(1 - u(a.c_big));
            a.big_exp -= Val::ONE;
            a.big_sign = Val::from_u64(1 - u(a.big_sign));
            (a.big_hi, a.small_hi) = (a.small_hi, a.big_hi);
            (a.big_lo, a.small_lo) = (a.small_lo, a.big_lo);
            a.gap = [Val::ZERO]; // -1
            place(c, 0, 9);
            refit_sum(c, sum_of(c));
        })),
        (Gadget::Fma32, at_gap(9), "the small term placed left at gap 9: k = -1", Breaks::Lookup, Box::new(|row| {
            let c = fma_cols(row);
            place(c, 0, 0);
            c.align.k = Val::NEG_ONE; // (-1, 1, 0) is no entry of Pow2
            refit_sum(c, sum_of(c));
        })),
        (Gadget::Fma32, at_gap(8), "the small term folded shallow at gap 8: k = 1", Breaks::Lookup, Box::new(|row| {
            let c = fma_cols(row);
            place(c, 1, 1); // k - 2 < 0
            refit_sum(c, sum_of(c));
        })),
        (Gadget::Fma32, at_gap(31), "the small term folded deep at gap 31: k = 1", Breaks::Lookup, Box::new(|row| {
            let c = fma_cols(row);
            place(c, 2, 1); // k - 2 < 0
            refit_sum(c, sum_of(c));
        })),
        (Gadget::Fma32, sticky.clone(), "the fold's sticky bit 0: 2^25, a tie, instead of 2^25 + 4", Breaks::Row, Box::new(|row| {
            let c = fma_cols(row);
            assert_eq!((u(c.align.shallow), u(c.align.sticky), u(c.out)), (1, 1, 0x4C00_0001));
            (c.align.sticky, c.align.sticky_inv) = (Val::ZERO, Val::ZERO);
            c.align.aligned -= Val::ONE;
            assert_eq!(refit_sum(c, sum_of(c)), 0x4C00_0000);
        })),
        (Gadget::Fma32, tie.clone(), "rounded twice: X replaced by the float64 sum", Breaks::Row, Box::new(move |row| {
            let c = fma_cols(row);
            let x = u(c.sum.x);
            let sh = 63 - x.leading_zeros() - 52;
            let (q, rem, half) = (x >> sh, x & ((1 << sh) - 1), 1 << (sh - 1));
            let x53 = (q + u64::from(rem > half || (rem == half && q & 1 == 1))) << sh;
            let s = if u(c.sum.neg) == 1 { -(x53 as i64) } else { x53 as i64 };
            assert_eq!(refit_sum(c, s), twice_tie);
        })),
        (Gadget::Fma32, tie, "rounded twice: the rounding the other way", Breaks::Row, Box::new(move |row| {
            let c = fma_cols(row);
            let up = u(c.round.sig.up);
            c.round.sig.up = Val::from_u64(1 - up);
            let out = (u(c.out) as u32).wrapping_add(1).wrapping_sub(2 * up as u32);
            c.out = Val::from_u32(out);
            assert_eq!(out, twice_tie);
        })),
        (Gadget::Fma32, near, "M = X·2^24 for X >= 2^24", Breaks::Lookup, Box::new(|row| {
            let c = fma_cols(row);
            let x = u(c.sum.x);
            c.sum.near = Val::ONE;
            range::fill(&mut c.sum.near_x, x as i64); // >= 2^24: no limbs
            refit_round(c, x << 24);
        })),
        (Gadget::Fma32, subnormal, "a normal result for a subnormal one", Breaks::Row, Box::new(|row| {
            let c = fma_cols(row);
            let m = (u(c.round.hi[0]) + (u(c.round.hi[1]) << 16)) << 29 | (u(c.round.lo[0]) + (u(c.round.lo[1]) << 16));
            reround(c, m, 63 - i64::from(m.leading_zeros()) - 23, false); // e < 0
        })),
        (Gadget::Fma32, low_normal, "a subnormal result for a normal one", Breaks::Lookup, Box::new(|row| {
            let c = fma_cols(row);
            let m = (u(c.round.hi[0]) + (u(c.round.hi[1]) << 16)) << 29 | (u(c.round.lo[0]) + (u(c.round.lo[1]) << 16));
            reround(c, m, below(c), true); // sig >= 2^24
        })),
        (Gadget::Fma32, vec![0x7F7F_FFFF, 0x4000_0000, 0], "a normal result (a NaN pattern) for the overflow 2^129", Breaks::Lookup, Box::new(|row| {
            let c = fma_cols(row);
            let r = &c.round;
            let e = i(r.shift) + 28 * i(r.folded) - below(c);
            assert_eq!(e, 254);
            let sig = u(r.sig.lsb) + 2 * (u(r.sig.half[0]) + (u(r.sig.half[1]) << 16)) + (1 << 23) + u(r.sig.up);
            let r = &mut c.round;
            r.of = Val::ZERO;
            range::fill(&mut r.biased_min, e);
            r.biased_max = [Val::NEG_ONE]; // 253 - 254 < 0
            c.out = Val::from_u64((254 << 23) + sig);
        })),
        (Gadget::Max, vec![0x3F80_0000, 0x4000_0000], "max(1, 2) = 1", Breaks::Lookup, Box::new(|row| {
            let c: &mut MaxCols<Val> = view_mut(row);
            c.gt = Val::ZERO;
            c.slack = [fe(0x3F80_0000 - 0x4000_0000), Val::ZERO]; // < 0: no limb
        })),
        (Gadget::AtMost, vec![0x8000_0000, 0x8000_0000], "+0 <= -0", Breaks::Lookup, Box::new(|row| {
            let c: &mut AtMostCols<Val> = view_mut(row);
            fp32::fill_order(&mut c.a, 0).unwrap();
            c.slack = [Val::NEG_ONE, Val::ZERO]; // 0 - 0 - 1 < 0
        })),
        (Gadget::AtMost, vec![0x7F80_0000, 0x7F80_0000], "+inf <= the NaN 0x7FC00000, above every number as a key", Breaks::Lookup, Box::new(|row| {
            let c: &mut AtMostCols<Val> = view_mut(row);
            range::fill(&mut c.b.mag, 0x7FC0_0000);
            c.b.nan_slack = [fe(0x7F80_0000 - 0x7FC0_0000), Val::ZERO]; // < 0: no limb
            range::fill(&mut c.slack, 0x7FC0_0000 - 0x7F80_0000);
        })),
    ];
    let mut wrong = vec![];
    for (g, x, claim, breaks, tamper) in cases {
        let want = g.eval(&x);
        let mut trace = g.trace(std::slice::from_ref(&x));
        tamper(&mut trace.values[..g.width()]);
        let (failures, balanced) = check(g, trace);
        println!("{g:?} {x:#x?} (reference {want:x?}): claims {claim}: failing constraints {failures:?}, lookups balance: {balanced}");
        let ok = match breaks {
            Breaks::Row => failures.len() == 1 && failures[0].0 == 0 && balanced,
            Breaks::Lookup => failures.is_empty() && !balanced,
        };
        if !ok {
            wrong.push(format!("{g:?}: {claim}"));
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

    for g in [Gadget::SignedAdd, Gadget::Fma32, Gadget::Max, Gadget::AtMost] {
        let air = GadgetAir(g);
        let d = get_max_constraint_degree::<Val, Challenge, _, _>(&air, AirLayout::from_air::<Val>(&air), 64, &[], &LogUpGadget::new());
        println!("{g:?}: degree {d}, {} columns", g.width());
        assert!(d <= 3, "{g:?}: degree {d}");
    }
}
