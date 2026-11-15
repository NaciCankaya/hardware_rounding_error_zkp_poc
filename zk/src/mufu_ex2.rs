//! The H100's MUFU.EX2, as FlashAttention's softmax uses it (`fa2_state` and `fa2_prob` of
//! `poc/slices.py`): `ex2(x)`, this crate's model of its datapath.
//!
//! The model (`tests/gen_mufu_ex2_rom.py` recovers the ROM from the H100's outputs and checks
//! the model on every pattern): a range reduction to fixed point, then MUFU.RSQ's quadratic
//! interpolator (`mufu.rs`) with EX2's own segments, coefficient weights and rounding
//! constant. For a pattern x that is not NaN:
//!   * U = trunc(|x|·2^23), |x| in fixed point with 23 fraction bits, truncated toward zero
//!     (0 for |x| < 2^-23); n = U >> 23 and g = U mod 2^23;
//!   * 2^x = 2^p · 2^(f·2^-23): for x >= 0, p = n and f = g; for x < 0, the complement of U:
//!     p = −n − 1 and f = 2^23 − 1 − g, except for g = 0, which is exact: p = −n and f = 0;
//!   * the segment s = the top 6 bits of f selects (C0, C1, C2); xl = the low 17 bits;
//!     q = MUFU.RSQ's squarer (`mufu::square`) on xl, >> 18;
//!   * Y = ⌊(C0·2^14 + 12229 + C1·2xl + C2·q) / 2^16⌋, the significand of 2^(f·2^-23) in
//!     [1, 2) (2^-23 units);
//!   * with the biased exponent e = 127 + p, the result is (e − 1)·2^23 + Y; +inf for
//!     e >= 255 (x >= 128), +0 for e <= 0 (x < −126: the H100 flushes to zero).
//!
//! U is taken at |x| = 2^8 for every larger |x| (and ±inf), where the result is +inf or +0
//! all the same.
//!
//! This is the emulator's `MUFUEmulator.ex2` (`emulator/mufu_emulator.py`) on the H100's
//! table: the correctly rounded 2^x (float64, then float32) plus the correction of x's
//! pattern (`mufu_ex2_full.npy`), and +0 for a subnormal result, on every pattern but NaN
//! (`tests/mufu.rs`: `exhaustive_ex2`). NaN is out of scope: the emulator adds a correction
//! to the quieted NaN. NaN reaches the softmax's arguments from inputs without NaN only through
//! infinities (with s = max = ±inf, fma32(s, c, −max·c) is inf − inf, the default NaN, and so
//! is prev_max − max); such an element is out of scope.
//!
//! Constraints (`eval`):
//!   * x's pattern is sign·2^31 + biased·2^23 + mant, with sign a bit, biased < 2^8 (a limb)
//!     and mant < 2^23 (two limbs); not NaN: biased = 255 (`fin` = 0) has mant = 0.
//!   * U = ⌊(2^23 + mant)·2^8 / 2^d⌋ with d = 135 − biased, or d = 0 for biased >= 136
//!     (`big`: biased − 136 in a limb; else d is a key of `Pow2`, so biased <= 135). As in
//!     `align.rs`: (2^23 + mant)·2^8 = U·2^d + r with 0 <= r < 2^d for d < 32, U = 0 for
//!     d >= 32 (`dropped`); there |x| < 2^-23, so the leading 1 taken for a subnormal x is
//!     never used. U = n·2^23 + g with n < 2^9 (a limb).
//!   * f = s·2^17 + Σ x_i·2^i with s < 2^6 (a limb) and the x_i bits; f = g for x >= 0, and
//!     for x < 0 f = nz·(2^23 − 1 − g) with nz = 1 iff g != 0 (`is_nonzero`). So g < 2^23,
//!     and p = n − sign·(2n + nz), a column (it keeps the result's degree at 2).
//!   * (s, C0, C1, C2) is looked up on the bus `ROM_BUS`, whose table is the ROM
//!     (`eval_rom`); C0·2^14 + 12229 + C1·2xl + C2·q = Y·2^16 + rem (`mufu::eval_floor`).
//!   * Exactly one of `of` (e >= 255), `uf` (e <= 0) and kept (1 − of − uf, 1 <= e <= 254)
//!     holds, each bound checked in one limb, so the prover cannot choose. The result is
//!     kept·((e − 1)·2^23 + Y) + of·0x7F800000.
//!   * The ROM lookup counts `count`: with 0 it is off and C0, C1, C2, and so Y and the result,
//!     are unconstrained; a caller may read the result only where `count` = 1.
//!
//! No wrap-around: U < 2^32 and 2^d <= 2^31, so U·2^d + r < 2^63 + 2^32; the interpolator's
//! sum lies in [0, 2^41); e in (−2^10, 2^10).

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder, LookupBus};

use crate::decode::OutOfScope;
use crate::gadgets::fill::{fe, nonzero};
use crate::gadgets::{bits_value, is_nonzero, not};
use crate::mufu::{self, RomCols, XL_BITS, Y_BITS};
use crate::range::{self, checked_value, num_limbs, range_check};
use crate::table::{DROPPED_FROM, lookup_pow2};

pub const ROM_BUS: LookupBus<'static> = LookupBus::new("MUFU.EX2 ROM");

/// The bits of f that select the segment, f's bits, the rounding constant, and the
/// squarer's shift.
pub const SEGMENT_BITS: usize = 6;
pub const FRAC_BITS: usize = 23;
pub const ROUNDING: u64 = 12229;
pub const SQUARER_SHIFT: usize = 18;
pub const SEGMENTS: usize = 1 << SEGMENT_BITS;
/// U = trunc(|x|·2^23) is (2^23 + mant)·2^8 >> d, d = this minus biased (|x| = 2^8 at d = 0).
pub const CAP_BIASED: i64 = 135;
/// n = U >> 23 < 2^9.
pub const N_BITS: usize = 9;

/// The pattern of +inf.
pub const INF: u32 = 0x7F80_0000;

/// The ROM: (C0, C1, C2) per segment.
pub const ROM: [(u64, u64, u64); SEGMENTS] = [
    (33554435, 22713, 494), (33919818, 22960, 501), (34289182, 23210, 506), (34662565, 23463, 511),
    (35040018, 23718, 518), (35421577, 23977, 521), (35807292, 24238, 527), (36197209, 24502, 532),
    (36591372, 24768, 541), (36989825, 25038, 546), (37392616, 25311, 551), (37799797, 25586, 559),
    (38211409, 25865, 564), (38627504, 26147, 568), (39048131, 26431, 577), (39473337, 26719, 583),
    (39903173, 27010, 589), (40337690, 27304, 596), (40776937, 27602, 600), (41220970, 27902, 609),
    (41669836, 28206, 615), (42123592, 28513, 622), (42582286, 28824, 627), (43045977, 29138, 633),
    (43514717, 29455, 641), (43988561, 29776, 647), (44467565, 30100, 655), (44951786, 30428, 661),
    (45441278, 30759, 670), (45936101, 31094, 677), (46436314, 31432, 686), (46941971, 31775, 691),
    (47453135, 32121, 699), (47969867, 32471, 705), (48492225, 32824, 715), (49020269, 33182, 721),
    (49554065, 33543, 730), (50093674, 33908, 739), (50639159, 34277, 748), (51190582, 34651, 753),
    (51748011, 35028, 763), (52311510, 35409, 773), (52881146, 35795, 779), (53456983, 36185, 787),
    (54039091, 36579, 796), (54627538, 36977, 806), (55222393, 37380, 813), (55823725, 37787, 822),
    (56431607, 38198, 833), (57046106, 38614, 842), (57667297, 39035, 849), (58295254, 39460, 858),
    (58930048, 39889, 870), (59571754, 40324, 877), (60220447, 40763, 887), (60876205, 41207, 896),
    (61539104, 41655, 909), (62209220, 42109, 917), (62886634, 42568, 925), (63571424, 43031, 938),
    (64263672, 43500, 946), (64963458, 43973, 959), (65670863, 44452, 969), (66385972, 44936, 980),
];

/// The fields of a pattern that is not NaN: (sign, biased, mant).
fn split(x: u32) -> Result<(u32, i64, u64), OutOfScope> {
    let (biased, mant) = (i64::from((x >> 23) & 0xFF), u64::from(x & 0x7F_FFFF));
    if biased == 255 && mant != 0 {
        return Err(OutOfScope(format!("ex2 of the NaN {x:#010x}")));
    }
    Ok((x >> 31, biased, mant))
}

/// The truncation's shift d of (2^23 + mant)·2^8.
fn shift(biased: i64) -> i64 {
    (CAP_BIASED - biased).max(0)
}

/// U = trunc(|x|·2^23), taken at |x| = 2^8 from there on.
fn fixed(biased: i64, mant: u64) -> u64 {
    let d = shift(biased);
    if d >= DROPPED_FROM as i64 { 0 } else { ((1 << FRAC_BITS | mant) << 8) >> d }
}

/// (p, f) with 2^x = 2^p · 2^(f·2^-23), from x's sign and U.
fn reduce(sign: u32, u: u64) -> (i64, u64) {
    let (n, g) = ((u >> FRAC_BITS) as i64, u & ((1 << FRAC_BITS) - 1));
    match (sign, g) {
        (0, _) => (n, g),
        (_, 0) => (-n, 0),
        _ => (-n - 1, (1 << FRAC_BITS) - 1 - g),
    }
}

/// The interpolator's sum for f, whose floor >> 16 is Y.
fn sum(f: u64) -> u64 {
    let (c0, c1, c2) = ROM[(f >> XL_BITS) as usize];
    let xl = f & ((1 << XL_BITS) - 1);
    (c0 << 14) + ROUNDING + c1 * 2 * xl + c2 * mufu::square(xl, SQUARER_SHIFT)
}

/// MUFU.EX2(x) for every x but NaN.
pub fn ex2(x: u32) -> Result<u32, OutOfScope> {
    let (sign, biased, mant) = split(x)?;
    let (p, f) = reduce(sign, fixed(biased, mant));
    let e = 127 + p;
    Ok(match e {
        255.. => INF,
        ..=0 => 0,
        _ => (((e - 1) as u64) << 23) as u32 + (sum(f) >> 16) as u32,
    })
}

/// The MUFU.EX2 of one value.
#[repr(C)]
pub struct Ex2Cols<T> {
    /// Bit 31 of x. **Reference value** (`sign` in `split`).
    pub sign: T,
    /// Bits 23..31 of x, one limb. **Reference value** (`biased` in `split`).
    pub biased: [T; 1],
    /// Bits 0..23 of x, two limbs. **Reference value** (`mant` in `split`).
    pub mant: [T; 2],
    /// 1 iff biased != 255. **Proof helper**: x is not NaN.
    pub fin: T,
    /// 1 / (255 − biased), or anything if it is 0. **Proof helper** for `fin`.
    pub fin_inv: T,
    /// 1 iff biased >= 136: d = 0. **Proof helper** (U taken at |x| = 2^8).
    pub big: T,
    /// biased − 136 if big, else 0; one limb. **Proof helper**.
    pub big_slack: [T; 1],
    /// d, the truncation's shift. **Proof helper** (`shift`).
    pub d: T,
    /// 2^d, or 0 if d >= 32. **Proof helper**.
    pub pow: T,
    /// 1 iff d >= 32: U = 0. **Proof helper**.
    pub dropped: T,
    /// U >> 23, one limb (9 bits). **Reference value** (`n` in `reduce`).
    pub n: [T; 1],
    /// U mod 2^23. **Reference value** (`g` in `reduce`).
    pub g: T,
    /// 1 iff g != 0. **Proof helper** (the exact case of x < 0).
    pub nz: T,
    /// 1 / g, or anything if it is 0. **Proof helper** for `nz`.
    pub nz_inv: T,
    /// p = n − sign·(2n + nz): 2^x = 2^p · 2^(f·2^-23). **Reference value** (`p` in `reduce`).
    pub p: T,
    /// The bits the truncation drops, (2^23 + mant)·2^8 − U·2^d, two limbs. **Proof helper**.
    pub r: [T; 2],
    /// 2^d − 1 − r if d < 32, else 0; two limbs. **Proof helper**: r < 2^d.
    pub r_slack: [T; 2],
    /// The top 6 bits of f, one limb. **Reference value** (the segment).
    pub s: [T; 1],
    /// xl's bits, least significant first. **Reference value** (the low 17 bits of f).
    pub xl: [T; XL_BITS],
    /// The ROM entry of the segment: C0, C1, C2. **Reference value** (`ROM[s]`).
    pub c0: T,
    pub c1: T,
    pub c2: T,
    /// Y − 2^23 in 16-bit limbs (24 bits). **Reference value** (`sum >> 16`).
    pub y: [T; num_limbs(Y_BITS)],
    /// The 16 bits below Y, one limb. **Proof helper**.
    pub rem: [T; 1],
    /// 1 iff e >= 255: +inf. **Proof helper**.
    pub of: T,
    /// 1 iff e <= 0: +0. **Proof helper** (the flush to zero).
    pub uf: T,
    /// e − 1 for a normal result, e − 255 if of, −e if uf; one limb. **Proof helper**.
    pub e_min: [T; 1],
    /// 254 − e for a normal result, else 0; one limb. **Proof helper**.
    pub e_max: [T; 1],
}

/// `ex2(x)`, x any pattern but NaN. Returns the patterns of x and of the result; the ROM
/// lookup counts `count` (0 or 1), and the result is unconstrained where it is 0.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &Ex2Cols<AB::Var>, count: AB::Expr) -> (AB::Expr, AB::Expr) {
    // x = sign·2^31 + biased·2^23 + mant, not NaN
    builder.assert_bool(c.sign);
    let biased = checked_value::<AB>(builder, &c.biased, 8);
    let mant = checked_value::<AB>(builder, &c.mant, FRAC_BITS);
    let x = AB::Expr::from_u64(1 << 31) * c.sign + biased.clone() * AB::Expr::from_u64(1 << 23) + mant.clone();
    is_nonzero::<AB>(builder, AB::Expr::from_u64(255) - biased.clone(), c.fin, c.fin_inv);
    builder.when(not::<AB>(c.fin)).assert_zero(mant.clone());

    // U = trunc((2^23 + mant)·2^8 / 2^d), d = 135 − biased, or 0 from biased 136 on
    builder.assert_bool(c.big);
    range_check::<AB>(builder, (biased.clone() - AB::Expr::from_i64(CAP_BIASED + 1)) * c.big, &c.big_slack, 16);
    builder.assert_eq(c.d, not::<AB>(c.big) * (AB::Expr::from_i64(CAP_BIASED) - biased));
    lookup_pow2::<AB>(builder, c.d.into(), c.pow.into(), c.dropped.into());
    let n = checked_value::<AB>(builder, &c.n, N_BITS);
    let u = n.clone() * AB::Expr::from_u64(1 << FRAC_BITS) + c.g;
    let r = checked_value::<AB>(builder, &c.r, 32);
    let sig = (mant + AB::Expr::from_u64(1 << FRAC_BITS)) * AB::Expr::from_u64(1 << 8);
    builder.when(not::<AB>(c.dropped)).assert_eq(sig, u * c.pow + r.clone());
    range_check::<AB>(builder, (AB::Expr::from(c.pow) - AB::Expr::ONE - r.clone()) * not::<AB>(c.dropped), &c.r_slack, 32);
    builder.when(c.dropped).assert_zero(n.clone());
    builder.when(c.dropped).assert_zero(c.g);
    builder.when(c.dropped).assert_zero(r);

    // x >= 0: (p, f) = (n, g); x < 0: (−n − 1, 2^23 − 1 − g), or (−n, 0) for g = 0
    is_nonzero::<AB>(builder, c.g.into(), c.nz, c.nz_inv);
    let s = checked_value::<AB>(builder, &c.s, SEGMENT_BITS);
    let xl = bits_value::<AB>(&c.xl);
    for &b in &c.xl {
        builder.assert_bool(b);
    }
    let f = s.clone() * AB::Expr::from_u64(1 << XL_BITS) + xl.clone();
    builder.when(not::<AB>(c.sign)).assert_eq(f.clone(), c.g);
    builder.when(c.sign).assert_eq(f, AB::Expr::from(c.nz) * (AB::Expr::from_u64((1 << FRAC_BITS) - 1) - c.g));
    builder.assert_eq(c.p, n.clone() - AB::Expr::from(c.sign) * (n * AB::Expr::TWO + c.nz));

    // (C0, C1, C2) = ROM[s]; y = (C0·2^14 + 12229 + C1·2xl + C2·(sq >> 18)) >> 16
    ROM_BUS.lookup_key(builder, [s, c.c0.into(), c.c1.into(), c.c2.into()], Count::bounded(count, 1));
    let q = mufu::eval_square::<AB>(&c.xl.map(Into::into), SQUARER_SHIFT);
    let sum = AB::Expr::from(c.c0) * AB::Expr::from_u64(1 << 14) + AB::Expr::from_u64(ROUNDING) + AB::Expr::from(c.c1) * xl * AB::Expr::TWO
        + AB::Expr::from(c.c2) * q;
    let y = mufu::eval_floor::<AB>(builder, sum, &c.y, &c.rem);

    // e = 127 + p: +inf from 255 on, +0 up to 0 (flush to zero), else (e − 1)·2^23 + y
    let e = AB::Expr::from_u64(127) + c.p;
    builder.assert_bool(c.of);
    builder.assert_bool(c.uf);
    let kept = AB::Expr::ONE - c.of - c.uf;
    builder.assert_bool(kept.clone());
    let low = kept.clone() * (e.clone() - AB::Expr::ONE) + AB::Expr::from(c.of) * (e.clone() - AB::Expr::from_u64(255)) - AB::Expr::from(c.uf) * e.clone();
    range_check::<AB>(builder, low, &c.e_min, 16);
    range_check::<AB>(builder, kept.clone() * (AB::Expr::from_u64(254) - e.clone()), &c.e_max, 16);
    let out = kept * ((e - AB::Expr::ONE) * AB::Expr::from_u64(1 << 23) + y) + AB::Expr::from(c.of) * AB::Expr::from_u32(INF);
    (x, out)
}

/// The ROM as a table, as `mufu::eval_rom`: the entry (s, C0, C1, C2) of preprocessed
/// columns on a row with `rom` = 1, looked up `count` times.
pub fn eval_rom<AB: InteractionBuilder>(builder: &mut AB, rom: &RomCols<AB::Var>, count: AB::Var) {
    mufu::eval_rom_of::<AB>(builder, ROM_BUS, rom, count);
}

/// The ROM's entry s: (s, C0, C1, C2).
pub fn rom_entry(s: usize) -> [u64; 4] {
    let (c0, c1, c2) = ROM[s];
    [s as u64, c0, c1, c2]
}

// ---------------------------------------------------------------- witness

/// Fills the columns for x and returns (`ex2(x)`, its segment).
pub fn fill<F: Field>(c: &mut Ex2Cols<F>, x: u32) -> Result<(u32, usize), OutOfScope> {
    let (sign, biased, mant) = split(x)?;
    let d = shift(biased);
    let dropped = d >= DROPPED_FROM as i64;
    let u = fixed(biased, mant);
    let (p, f) = reduce(sign, u);
    let g = u & ((1 << FRAC_BITS) - 1);
    let e = 127 + p;
    c.sign = F::from_u32(sign);
    range::fill(&mut c.biased, biased);
    range::fill(&mut c.mant, mant as i64);
    (c.fin, c.fin_inv) = nonzero(255 - biased);
    c.big = F::from_bool(biased > CAP_BIASED);
    range::fill(&mut c.big_slack, (biased - CAP_BIASED - 1).max(0));
    c.d = F::from_i64(d);
    (c.pow, c.dropped) = if dropped { (F::ZERO, F::ONE) } else { (fe(1 << d), F::ZERO) };
    range::fill(&mut c.n, (u >> FRAC_BITS) as i64);
    c.g = F::from_u64(g);
    (c.nz, c.nz_inv) = nonzero(g as i64);
    c.p = fe(p);
    let r = if dropped { 0 } else { ((1 << FRAC_BITS | mant) << 8) & ((1 << d) - 1) };
    range::fill(&mut c.r, r as i64);
    range::fill(&mut c.r_slack, if dropped { 0 } else { (1 << d) - 1 - r as i64 });
    range::fill(&mut c.s, (f >> XL_BITS) as i64);
    for (i, b) in c.xl.iter_mut().enumerate() {
        *b = F::from_u64((f >> i) & 1);
    }
    let (c0, c1, c2) = ROM[(f >> XL_BITS) as usize];
    (c.c0, c.c1, c.c2) = (F::from_u64(c0), F::from_u64(c1), F::from_u64(c2));
    mufu::fill_floor(&mut c.y, &mut c.rem, sum(f));
    let (of, uf) = (e >= 255, e <= 0);
    c.of = F::from_bool(of);
    c.uf = F::from_bool(uf);
    range::fill(&mut c.e_min, if of { e - 255 } else if uf { -e } else { e - 1 });
    range::fill(&mut c.e_max, if of || uf { 0 } else { 254 - e });
    Ok((ex2(x)?, (f >> XL_BITS) as usize))
}
