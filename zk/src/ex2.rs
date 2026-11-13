//! MUFU.EX2 on the H100, 2^x in FP32: `MUFUEmulator.ex2` of the emulator
//! (`emulator/mufu_emulator.py`) as a closed form, `research/ex2_datapath.py`, which checks
//! it against the emulator's measured table on every input that is not NaN.
//!
//! The datapath is the quadratic interpolator of Oberman and Siu (ARITH-17, 2005) that
//! `mufu.rs` has for MUFU.RSQ, with another ROM (recovered from the H100's outputs):
//!   * t = ⌊|x| · 2^23⌋ (the bits of |x| below 2^-23 are dropped), n = t >> 23,
//!     fr = t mod 2^23;
//!   * S(f), the significand of 2^(f / 2^23) in [1, 2) (2^-23 units): the segment
//!     s = f >> 17 selects (C0, C1, C2), xl = f mod 2^17,
//!     sq = the partial products of xl^2 of weight ≥ 2^19 (the squarer of MUFU.RSQ),
//!     S = ⌊(C0·2^13 + C1·xl + C2·(sq >> 19) + 6114) / 2^15⌋;
//!   * x > 0: 2^n · S(fr); x < 0: 2^-n exactly if fr = 0, else 2^(-n-1) · S(~fr), with the
//!     fraction's bits inverted (~fr = 2^23 - 1 - fr);
//!   * |x| < 2^-23 gives 1; x ≥ 128 (and +inf) +inf; a result below 2^-126 (and -inf) +0:
//!     subnormal results are flushed to zero.
//!
//! NaN is out of scope: the hardware returns 0x7FFFFFFF for every NaN, and so does the emulator;
//! the circuit rejects it.
//!
//! Constraints (`eval`), three cases by the biased exponent, which range checks on one limb
//! each tell apart: tiny (≤ 103), mid (104..133), big (≥ 134).
//!   * the pattern is sign·2^31 + biased·2^23 + mant, with biased below 2^8 and mant below
//!     2^23; `inf` = 1 forces biased = 255 and mant = 0, `inf` = 0 biased ≤ 254: no NaN.
//!   * mid: with sig = 2^23 + mant, t = sig · 2^shift for biased ≥ 127 (`left`, shift =
//!     biased - 127), else sig = t · 2^shift + rem with 0 ≤ rem < 2^shift (shift = 127 -
//!     biased); (shift, 2^shift) is an entry of `Pow2`. At biased = 127 both give t = sig.
//!   * t = n·2^23 + fr, n below 2^7; f = hi·2^17 + xl (hi a 6-bit limb, xl 17 bits) is fr,
//!     or its complement for a negative x with fr ≠ 0 (`comp`): fr = f + comp·(2^23-1-2f).
//!     Both lie in [0, 2^23), so n and fr are those of t.
//!   * (hi, C0, C1, C2) is an entry of the ROM (`table::Table::Ex2Rom`); the division with
//!     remainder C0·2^13 + C1·xl + C2·q + 6114 = (2^23 + s)·2^15 + s_rem gives S = 2^23 + s.
//!   * the result: 1.0 (tiny); +inf or +0 by the sign (big); for mid (127 + n)·2^23 + s if
//!     x > 0, else with be = 126 - n + whole (whole: fr = 0) the pattern be·2^23 + s, without
//!     s if whole, or +0 if be < 1 (`ftz`, one limb proves either bound).
//!
//! Outside mid, the witness takes shift = 0 (t = sig); the columns of the interpolation are
//! then filled like any others and not used.
//!
//! No wrap-around: sig·2^shift < 2^56 and t·2^shift + rem < 2^63 (shift < 32 from `Pow2`,
//! t < 2^31); the interpolation's sum is below 2^41.

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};

use crate::decode::OutOfScope;
use crate::gadgets::fill::nonzero;
use crate::gadgets::{bits_value, is_nonzero, not};
use crate::range::{self, checked_value, range_check};
use crate::table::{EX2_ROM, lookup_pow2};

pub const SEGMENT_BITS: usize = 6;
pub const XL_BITS: usize = 17;
pub const SQUARER_CUT: usize = 19;
pub const BIAS: u64 = 6114;
const MASK: u64 = (1 << 23) - 1;
const ONE: u32 = 0x3F80_0000;
const INF: u32 = 0x7F80_0000;

/// (C0, C1, C2) per segment of the fraction (26, 16 and 10 bits).
pub const ROM: [(u64, u64, u64); 1 << SEGMENT_BITS] = [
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

/// The kept partial products of xl^2 (weight ≥ 2^19), >> 19.
pub fn square(xl: u64) -> u64 {
    crate::mufu::square(xl) >> 2
}

/// S(f) for a 23-bit fraction f.
pub fn significand(f: u64) -> u64 {
    let (c0, c1, c2) = ROM[(f >> XL_BITS) as usize];
    let xl = f & ((1 << XL_BITS) - 1);
    ((c0 << 13) + c1 * xl + c2 * square(xl) + BIAS) >> 15
}

/// The emulator's MUFU.EX2 of an FP32 pattern; NaN is out of scope.
pub fn ex2(bits: u32) -> Result<u32, OutOfScope> {
    let (sign, biased, mant) = (bits >> 31, (bits >> 23) & 0xFF, u64::from(bits & 0x7F_FFFF));
    if biased == 255 && mant != 0 {
        return Err(OutOfScope(format!("exp2 of the NaN {bits:#010x}")));
    }
    if biased <= 103 {
        return Ok(ONE);
    }
    if biased >= 134 {
        return Ok(if sign == 0 { INF } else { 0 });
    }
    let sig = (1 << 23) | mant;
    let t = if biased >= 127 { sig << (biased - 127) } else { sig >> (127 - biased) };
    let (n, fr) = (t >> 23, t & MASK);
    if sign == 0 {
        return Ok((((127 + n) << 23) + significand(fr) - (1 << 23)) as u32);
    }
    let whole = fr == 0;
    let be = 126 + i64::from(whole) - n as i64;
    Ok(if be < 1 { 0 } else { ((be as u64) << 23) as u32 + if whole { 0 } else { (significand(MASK - fr) - (1 << 23)) as u32 } })
}

/// The MUFU.EX2 of one value.
#[repr(C)]
pub struct Ex2Cols<T> {
    /// The sign bit, the biased exponent (one limb) and the mantissa (two limbs, 23 bits).
    pub sign: T,
    pub biased: [T; 1],
    pub mant: [T; 2],
    /// 1 iff x is ±inf; 254 - biased if not, one limb. **Proof helpers**: no NaN.
    pub inf: T,
    pub fin_slack: [T; 1],
    /// 1 iff biased ≤ 103; 1 iff biased ≥ 134. **Proof helpers**, with the slack of the case's
    /// bounds, one limb each.
    pub tiny: T,
    pub big: T,
    pub case_lo: [T; 1],
    pub case_hi: [T; 1],
    /// 1 iff the significand is shifted left (biased ≥ 127); the shift and 2^shift.
    pub left: T,
    pub shift: T,
    pub pow: T,
    /// sig mod 2^shift for a right shift, and 2^shift - 1 - that; two limbs each (23 bits).
    pub rem: [T; 2],
    pub rem_slack: [T; 2],
    /// t >> 23, one limb (7 bits), and t. **Reference values** (the integer part of |x|).
    pub n: [T; 1],
    pub t: T,
    /// The interpolator's argument f: its top 6 bits (the segment), one limb, and the bits of
    /// its low 17, least significant first.
    pub hi: [T; 1],
    pub xl: [T; XL_BITS],
    /// 1 iff fr ≠ 0, with the inverse of fr; sign · that: f is the complement of fr.
    pub fr_nz: T,
    pub fr_inv: T,
    pub comp: T,
    /// The ROM entry of the segment.
    pub c0: T,
    pub c1: T,
    pub c2: T,
    /// S(f) - 2^23, two limbs (23 bits), and the 15 bits below it, one limb.
    pub s: [T; 2],
    pub s_rem: [T; 1],
    /// The fraction bits of a negative x's result: s, or 0 for a whole x.
    pub mant_n: T,
    /// 1 iff a negative x's result is flushed to zero, and the slack of that bound, one limb.
    pub ftz: T,
    pub be_slack: [T; 1],
    /// The result for a negative x; for a mid x; the result.
    pub neg: T,
    pub mid_out: T,
    pub out: T,
}

/// MUFU.EX2 of a value that is not NaN. Returns the patterns of the value and of the result.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &Ex2Cols<AB::Var>) -> (AB::Expr, AB::Expr) {
    let k = |v: u64| AB::Expr::from_u64(v);
    for b in [c.sign, c.inf, c.tiny, c.big, c.left, c.ftz].into_iter().chain(c.xl) {
        builder.assert_bool(b);
    }
    // the pattern: finite or ±inf
    let biased = checked_value::<AB>(builder, &c.biased, 8);
    let mant = checked_value::<AB>(builder, &c.mant, 23);
    let x = k(1 << 31) * c.sign + k(1 << 23) * biased.clone() + mant.clone();
    range_check::<AB>(builder, not::<AB>(c.inf) * (k(254) - biased.clone()), &c.fin_slack, 16);
    builder.when(c.inf).assert_eq(biased.clone(), k(255));
    builder.when(c.inf).assert_zero(mant.clone());

    // the case
    let mid = AB::Expr::ONE - c.tiny - c.big;
    builder.assert_bool(mid.clone());
    let lo = (k(103) - biased.clone()) * c.tiny + mid.clone() * (biased.clone() - k(104)) + (biased.clone() - k(134)) * c.big;
    range_check::<AB>(builder, lo, &c.case_lo, 16);
    range_check::<AB>(builder, mid.clone() * (k(133) - biased.clone()), &c.case_hi, 16);

    // t = ⌊sig · 2^(biased - 127)⌋
    lookup_pow2::<AB>(builder, c.shift.into(), c.pow.into(), AB::Expr::ZERO);
    builder.assert_zero(mid.clone() * c.left * (biased.clone() - k(127) - c.shift));
    builder.assert_zero(mid.clone() * not::<AB>(c.left) * (k(127) - biased - c.shift));
    let sig = k(1 << 23) + mant;
    let rem = checked_value::<AB>(builder, &c.rem, 23);
    builder.when(c.left).assert_eq(sig.clone() * c.pow, c.t);
    builder.when(c.left).assert_zero(rem.clone());
    builder.when(not::<AB>(c.left)).assert_eq(sig, AB::Expr::from(c.t) * c.pow + rem.clone());
    range_check::<AB>(builder, not::<AB>(c.left) * (AB::Expr::from(c.pow) - AB::Expr::ONE - rem), &c.rem_slack, 23);

    // t = n · 2^23 + fr, and f is fr or its complement
    let n = checked_value::<AB>(builder, &c.n, 7);
    let hi = checked_value::<AB>(builder, &c.hi, SEGMENT_BITS);
    let xl = bits_value::<AB>(&c.xl);
    let f = hi.clone() * k(1 << XL_BITS) + xl.clone();
    builder.assert_eq(c.comp, AB::Expr::from(c.sign) * c.fr_nz);
    let fr = f.clone() + (k(MASK) - f * AB::Expr::TWO) * c.comp;
    is_nonzero::<AB>(builder, fr.clone(), c.fr_nz, c.fr_inv);
    builder.assert_eq(c.t, n.clone() * k(1 << 23) + fr);

    // S(f)
    EX2_ROM.lookup_key(builder, [hi, c.c0.into(), c.c1.into(), c.c2.into()], Count::bounded(AB::Expr::ONE, 1));
    let mut q = AB::Expr::ZERO;
    for i in 0..XL_BITS {
        if 2 * i >= SQUARER_CUT {
            q += AB::Expr::from(c.xl[i]) * k(1 << (2 * i - SQUARER_CUT));
        }
        for j in (i + 1).max(SQUARER_CUT.saturating_sub(i + 1))..XL_BITS {
            q += AB::Expr::from(c.xl[i]) * c.xl[j] * k(1 << (i + j + 1 - SQUARER_CUT));
        }
    }
    let sum = AB::Expr::from(c.c0) * k(1 << 13) + AB::Expr::from(c.c1) * xl + AB::Expr::from(c.c2) * q + k(BIAS);
    let s = checked_value::<AB>(builder, &c.s, 23);
    let s_rem = checked_value::<AB>(builder, &c.s_rem, 15);
    builder.assert_eq(sum, (s.clone() + k(1 << 23)) * k(1 << 15) + s_rem);

    // the result
    let whole = AB::Expr::from(c.sign) - c.comp;
    let pos = (n.clone() + k(127)) * k(1 << 23) + s.clone();
    let be = k(126) - n + whole.clone();
    builder.assert_eq(c.mant_n, (AB::Expr::ONE - whole) * s);
    range_check::<AB>(builder, (be.clone() - AB::Expr::ONE) * not::<AB>(c.ftz) - be.clone() * c.ftz, &c.be_slack, 16);
    builder.assert_eq(c.neg, not::<AB>(c.ftz) * (be * k(1 << 23) + c.mant_n));
    builder.assert_eq(c.mid_out, not::<AB>(c.sign) * pos + AB::Expr::from(c.sign) * c.neg);
    let out = k(u64::from(ONE)) * c.tiny + not::<AB>(c.sign) * k(u64::from(INF)) * c.big + mid * c.mid_out;
    builder.assert_eq(c.out, out);
    (x, c.out.into())
}

// ---------------------------------------------------------------- witness

/// Fills the columns for the value `bits` and returns `ex2(bits)`.
pub fn fill<F: Field>(c: &mut Ex2Cols<F>, bits: u32) -> Result<u32, OutOfScope> {
    let out = ex2(bits)?;
    let filled = fill_fields(c, u64::from(bits >> 31), i64::from((bits >> 23) & 0xFF), u64::from(bits & 0x7F_FFFF));
    debug_assert_eq!(filled, u64::from(out));
    Ok(out)
}

/// Fills the columns from the fields of a pattern, sign·2^31 + biased·2^23 + mant, and returns
/// the result column's value. `fill` calls it with a pattern's own fields; tests of the
/// constraints call it with fields that are not (a mantissa of 24 bits under the exponent
/// below), which a prover could claim for the same pattern: the range checks reject them.
pub fn fill_fields<F: Field>(c: &mut Ex2Cols<F>, sign: u64, biased: i64, mant: u64) -> u64 {
    let (tiny, big) = (biased <= 103, biased >= 134);
    let mid = !tiny && !big;
    let inf = biased == 255;
    c.sign = F::from_u64(sign);
    range::fill(&mut c.biased, biased);
    range::fill(&mut c.mant, mant as i64);
    c.inf = F::from_bool(inf);
    range::fill(&mut c.fin_slack, if inf { 0 } else { 254 - biased });
    (c.tiny, c.big) = (F::from_bool(tiny), F::from_bool(big));
    range::fill(&mut c.case_lo, if tiny { 103 - biased } else if big { biased - 134 } else { biased - 104 });
    range::fill(&mut c.case_hi, if mid { 133 - biased } else { 0 });
    // the shift: outside mid, none
    let sig = (1 << 23) + mant;
    let left = !mid || biased >= 127;
    let shift = if mid { (biased - 127).unsigned_abs() } else { 0 };
    let (t, rem) = if left { (sig << shift, 0) } else { (sig >> shift, sig & ((1 << shift) - 1)) };
    c.left = F::from_bool(left);
    (c.shift, c.pow) = (F::from_u64(shift), F::from_u64(1 << shift));
    range::fill(&mut c.rem, rem as i64);
    range::fill(&mut c.rem_slack, if left { 0 } else { (1 << shift) - 1 - rem as i64 });
    let (n, fr) = (t >> 23, t & MASK);
    range::fill(&mut c.n, n as i64);
    c.t = F::from_u64(t);
    let comp = sign == 1 && fr != 0;
    let f = if comp { MASK - fr } else { fr };
    let (hi, xl) = (f >> XL_BITS, f & ((1 << XL_BITS) - 1));
    range::fill(&mut c.hi, hi as i64);
    for (i, b) in c.xl.iter_mut().enumerate() {
        *b = F::from_u64((xl >> i) & 1);
    }
    (c.fr_nz, c.fr_inv) = nonzero(fr as i64);
    c.comp = F::from_bool(comp);
    let (c0, c1, c2) = ROM[hi as usize];
    (c.c0, c.c1, c.c2) = (F::from_u64(c0), F::from_u64(c1), F::from_u64(c2));
    let sum = (c0 << 13) + c1 * xl + c2 * square(xl) + BIAS;
    let s = (sum >> 15) - (1 << 23);
    range::fill(&mut c.s, s as i64);
    range::fill(&mut c.s_rem, (sum & 0x7FFF) as i64);
    // the result
    let whole = sign == 1 && fr == 0;
    let mant_n = if whole { 0 } else { s };
    let be = 126 - n as i64 + i64::from(whole);
    let ftz = be < 1;
    let neg = if ftz { 0 } else { ((be as u64) << 23) + mant_n };
    let mid_out = if sign == 0 { ((127 + n) << 23) + s } else { neg };
    let out = if tiny { u64::from(ONE) } else if big { (1 - sign) * u64::from(INF) } else { mid_out };
    c.mant_n = F::from_u64(mant_n);
    c.ftz = F::from_bool(ftz);
    range::fill(&mut c.be_slack, if ftz { -be } else { be - 1 });
    (c.neg, c.mid_out, c.out) = (F::from_u64(neg), F::from_u64(mid_out), F::from_u64(out));
    out
}
