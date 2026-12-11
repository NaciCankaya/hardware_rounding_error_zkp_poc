//! MUFU.LG2 on the H100, log2(x) in FP32 (`lg2.approx.ftz.f32`; FlashAttention's `logf` and
//! `__logf` under `--use_fast_math` are this times ln 2): `poc/lg2.py`'s emulator on the measured
//! table (`mufu_lg2.npy`) as a closed form, `research/lg2_datapath.py`, which checks it against
//! that table on every positive normal input.
//!
//! The quadratic interpolator of `mufu.rs`, `ex2.rs` and `rcp.rs` with its own ROM, for
//! x = 2^n · x0, x0 = 1 + m / 2^23 in [1, 2):
//!   * the segment s = m >> 17 (6 bits) selects (C0, C1, C2), xl = m mod 2^17;
//!   * sq = the partial products of xl^2 of weight ≥ 2^19 (the squarer of MUFU.RSQ);
//!   * F = ⌊(C0·2^12 + C1·xl - C2·(sq >> 19) + 837) / 4⌋, log2(x0) in units of 2^-36;
//!   * S = n·2^36 + F, two's complement; its magnitude as the unit takes it is S for S ≥ 0
//!     and ~S = -S - 1 (the bits inverted) for S < 0;
//!   * the result is that magnitude truncated to its top 24 bits, with the sign of S:
//!     ±sig · 2^(msb - 23 - 36), msb the magnitude's leading bit; never subnormal;
//!   * x = 1.0 gives +0 (the datapath would give F(0) · 2^-36).
//!
//! Scope: a positive normal x (biased exponent 1..254), which includes FlashAttention's
//! decode inputs, softmax sums ≥ 1. Zero, subnormal, negative, infinite and NaN values are
//! rejected (the hardware gives -inf, -inf, NaN, +inf and NaN; `poc/lg2.py`).
//!
//! Constraints (`eval`):
//!   * the pattern is biased·2^23 + seg·2^17 + xl, with biased - 1 and 254 - biased one limb
//!     each, seg a 6-bit limb and xl 17 bits;
//!   * `neg` = [biased ≤ 126]: neg·(126 - biased) + (1 - neg)·(biased - 127) is one limb;
//!   * (seg, C0, C1, C2) is an entry of the ROM (`table::Table::Lg2Rom`); the division with
//!     remainder C0·2^12 + C1·xl - C2·q + 837 = 4·F + f_rem, F below 2^36, f_rem below 4;
//!   * mag = S + neg·(-2·S - 1), S = (biased - 127)·2^36 + F;
//!   * the leading bit, by a shift from the Pow2 table (shift, 2^shift): to the right
//!     (`left` = 0), mag = sig·2^shift + rem with 0 ≤ rem < 2^shift; to the left, for a
//!     magnitude below 2^23, sig = mag·2^shift with 1 ≤ shift ≤ 16 (one 4-bit limb); in
//!     both sig = 2^23 + frac, frac below 2^23. That pins the shift and the direction:
//!     a right shift needs mag ≥ 2^23, a left one mag < 2^23;
//!   * nz = [x ≠ 1.0] (`is_nonzero` of x - 0x3F800000); the result is
//!     nz·(neg·2^31 + (114 + shift - 2·left·shift)·2^23 + frac): the biased exponent
//!     msb - 36 + 127 with msb = 23 ± shift.
//!
//! No wrap-around: the interpolation's sum and 4·F + f_rem lie in [0, 2^38]; |S| and mag are
//! below 2^43; sig·2^shift + rem < 2^24·2^31 + 2^31 (shift < 32 from `Pow2`) and
//! mag·2^shift < 2^43·2^16 in the left case; the pattern and the result are below 2^32.

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};

use crate::decode::OutOfScope;
use crate::gadgets::fill::{fe, nonzero};
use crate::gadgets::{bits_value, is_nonzero, not};
use crate::range::{self, checked_value, range_check};
use crate::table::{LG2_ROM, lookup_pow2};

pub const SEGMENT_BITS: usize = 6;
pub const XL_BITS: usize = 17;
pub const SQUARER_CUT: usize = 19;
pub const C0_SHIFT: u32 = 12;
pub const BIAS: u64 = 837;
/// The fraction bits of F and S.
pub const FRAC: u32 = 36;
/// The pattern of 1.0, whose result is +0.
pub const ONE: u32 = 0x3F80_0000;
/// The largest left shift: the magnitude is at least 813 (2^9), so 23 - 9 = 14 suffices.
pub const MAX_LEFT_SHIFT: u64 = 16;

/// (C0, C1, C2) per segment of the mantissa (26, 16 and 11 bits).
pub const ROM: [(u64, u64, u64); 1 << SEGMENT_BITS] = [
    (7, 47272, 1454), (1501082, 46545, 1410), (2979248, 45840, 1370), (4435178, 45156, 1330),
    (5869541, 44492, 1292), (7282962, 43847, 1254), (8676044, 43221, 1220), (10049363, 42612, 1184),
    (11403483, 42020, 1152), (12738917, 41444, 1118), (14056184, 40884, 1088), (15355769, 40339, 1060),
    (16638140, 39809, 1036), (17903743, 39292, 1008), (19153023, 38788, 982), (20386388, 38297, 958),
    (21604233, 37818, 932), (22806955, 37351, 910), (23994917, 36896, 890), (25168476, 36451, 866),
    (26327983, 36018, 850), (27473763, 35594, 828), (28606145, 35180, 808), (29725438, 34776, 792),
    (30831938, 34380, 770), (31925933, 33994, 754), (33007706, 33616, 736), (34077525, 33247, 722),
    (35135650, 32886, 708), (36182341, 32532, 692), (37217834, 32186, 678), (38242366, 31847, 662),
    (39256173, 31516, 652), (40259472, 31191, 638), (41252485, 30872, 622), (42235415, 30561, 614),
    (43208464, 30255, 600), (44171830, 29955, 586), (45125709, 29662, 578), (46070275, 29374, 566),
    (47005716, 29091, 552), (47932209, 28814, 542), (48849920, 28542, 532), (49759008, 28276, 524),
    (50659645, 28014, 514), (51551985, 27757, 506), (52436169, 27505, 498), (53312352, 27257, 488),
    (54180676, 27013, 476), (55041283, 26774, 468), (55894308, 26540, 464), (56739878, 26309, 454),
    (57578134, 26082, 446), (58409191, 25859, 438), (59233179, 25640, 432), (60050209, 25424, 422),
    (60860399, 25213, 418), (61663869, 25004, 408), (62460730, 24799, 402), (63251080, 24598, 398),
    (64035037, 24399, 390), (64812691, 24204, 384), (65584149, 24012, 378), (66349508, 23823, 372),
];

/// The kept partial products of xl^2 (weight ≥ 2^19), >> 19.
pub fn square(xl: u64) -> u64 {
    crate::mufu::square(xl) >> 2
}

/// The interpolation's sum for a mantissa m: 4·F(m) + f_rem.
pub fn sum(m: u64) -> u64 {
    let (c0, c1, c2) = ROM[(m >> XL_BITS) as usize];
    let xl = m & ((1 << XL_BITS) - 1);
    (c0 << C0_SHIFT) + c1 * xl + BIAS - c2 * square(xl)
}

/// F(m), log2(1 + m/2^23) in units of 2^-36.
pub fn log_fixed(m: u64) -> u64 {
    sum(m) >> 2
}

/// The result for S = n·2^36 + F: the magnitude (S, or ~S for S < 0) truncated to 24 bits, signed.
pub fn convert(s: i64) -> u32 {
    let mag = if s < 0 { !s } else { s } as u64;
    let msb = 63 - mag.leading_zeros();
    let sig = if msb >= 23 { mag >> (msb - 23) } else { mag << (23 - msb) };
    (u32::from(s < 0) << 31) | ((msb + 127 - FRAC) << 23) | (sig as u32 & 0x7F_FFFF)
}

/// The emulator's MUFU.LG2 of a positive normal FP32 pattern.
pub fn lg2(bits: u32) -> Result<u32, OutOfScope> {
    let biased = bits >> 23;
    if !(1..=254).contains(&biased) {
        return Err(OutOfScope(format!("log2 of {bits:#010x}: not a positive normal value")));
    }
    if bits == ONE {
        return Ok(0);
    }
    Ok(convert(((i64::from(biased) - 127) << FRAC) + log_fixed(u64::from(bits & 0x7F_FFFF)) as i64))
}

/// The MUFU.LG2 of one value.
#[repr(C)]
pub struct Lg2Cols<T> {
    /// The biased exponent, with biased - 1 and 254 - biased, one limb each.
    pub biased: T,
    pub lo_slack: [T; 1],
    pub hi_slack: [T; 1],
    /// 1 iff biased ≤ 126 (S < 0), with the slack of that bound, one limb.
    pub neg: T,
    pub side: [T; 1],
    /// The mantissa's top 6 bits (the segment), one limb, and the bits of its low 17.
    pub seg: [T; 1],
    pub xl: [T; XL_BITS],
    /// The ROM entry of the segment.
    pub c0: T,
    pub c1: T,
    pub c2: T,
    /// F, three limbs (36 bits), and the 2 bits below it, one limb.
    pub f: [T; 3],
    pub f_rem: [T; 1],
    /// |S| as the unit takes it: S, or -S - 1.
    pub mag: T,
    /// 1 iff the magnitude is shifted left (below 2^23); the shift and 2^shift.
    pub left: T,
    pub shift: T,
    pub pow: T,
    /// left · (shift - 1), one limb of 4 bits: 1 ≤ shift ≤ 16 for a left shift.
    pub shift_slack: [T; 1],
    /// The 23 fraction bits of the result, two limbs.
    pub frac: [T; 2],
    /// The bits dropped by a right shift, and 2^shift - 1 - that; two limbs each.
    pub rem: [T; 2],
    pub rem_slack: [T; 2],
    /// 1 iff x ≠ 1.0, with the inverse of x - 1.0's pattern.
    pub nz: T,
    pub nz_inv: T,
    /// The result's pattern.
    pub out: T,
}

/// MUFU.LG2 of a positive normal value. Returns the patterns of the value and of the result.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &Lg2Cols<AB::Var>) -> (AB::Expr, AB::Expr) {
    let k = |v: u64| AB::Expr::from_u64(v);
    for b in [c.neg, c.left].into_iter().chain(c.xl) {
        builder.assert_bool(b);
    }
    // the pattern: a positive normal value
    let biased: AB::Expr = c.biased.into();
    range_check::<AB>(builder, biased.clone() - AB::Expr::ONE, &c.lo_slack, 16);
    range_check::<AB>(builder, k(254) - biased.clone(), &c.hi_slack, 16);
    let side = AB::Expr::from(c.neg) * (k(126) - biased.clone()) + not::<AB>(c.neg) * (biased.clone() - k(127));
    range_check::<AB>(builder, side, &c.side, 16);
    let seg = checked_value::<AB>(builder, &c.seg, SEGMENT_BITS);
    let xl = bits_value::<AB>(&c.xl);
    let x = biased.clone() * k(1 << 23) + seg.clone() * k(1 << XL_BITS) + xl.clone();

    // F = (C0·2^12 + C1·xl - C2·q + 837) >> 2
    LG2_ROM.lookup_key(builder, [seg, c.c0.into(), c.c1.into(), c.c2.into()], Count::bounded(AB::Expr::ONE, 1));
    let mut q = AB::Expr::ZERO;
    for i in 0..XL_BITS {
        if 2 * i >= SQUARER_CUT {
            q += AB::Expr::from(c.xl[i]) * k(1 << (2 * i - SQUARER_CUT));
        }
        for j in (i + 1).max(SQUARER_CUT.saturating_sub(i + 1))..XL_BITS {
            q += AB::Expr::from(c.xl[i]) * c.xl[j] * k(1 << (i + j + 1 - SQUARER_CUT));
        }
    }
    let sum = AB::Expr::from(c.c0) * k(1 << C0_SHIFT) + AB::Expr::from(c.c1) * xl - AB::Expr::from(c.c2) * q + k(BIAS);
    let f = checked_value::<AB>(builder, &c.f, FRAC as usize);
    let f_rem = checked_value::<AB>(builder, &c.f_rem, 2);
    builder.assert_eq(sum, f.clone() * k(4) + f_rem);

    // the magnitude: S, or ~S = -S - 1 for S < 0
    let s = (biased - k(127)) * k(1 << FRAC) + f;
    builder.assert_eq(c.mag, s.clone() - AB::Expr::from(c.neg) * (s * AB::Expr::TWO + AB::Expr::ONE));

    // its top 24 bits: sig = 2^23 + frac
    lookup_pow2::<AB>(builder, c.shift.into(), c.pow.into(), AB::Expr::ZERO);
    let frac = checked_value::<AB>(builder, &c.frac, 23);
    let sig = frac.clone() + k(1 << 23);
    let rem = checked_value::<AB>(builder, &c.rem, 32);
    builder.when(not::<AB>(c.left)).assert_eq(c.mag, sig.clone() * c.pow + rem.clone());
    range_check::<AB>(builder, not::<AB>(c.left) * (AB::Expr::from(c.pow) - AB::Expr::ONE - rem.clone()), &c.rem_slack, 32);
    builder.when(c.left).assert_eq(sig, AB::Expr::from(c.mag) * c.pow);
    builder.when(c.left).assert_zero(rem);
    range_check::<AB>(builder, AB::Expr::from(c.left) * (AB::Expr::from(c.shift) - AB::Expr::ONE), &c.shift_slack, 4);

    // x = 1.0: +0
    is_nonzero::<AB>(builder, x.clone() - k(u64::from(ONE)), c.nz, c.nz_inv);
    let shift: AB::Expr = c.shift.into();
    let biased_out = k(114) + shift.clone() - AB::Expr::from(c.left) * shift * AB::Expr::TWO;
    let out = AB::Expr::from(c.nz) * (AB::Expr::from(c.neg) * k(1 << 31) + biased_out * k(1 << 23) + frac);
    builder.assert_eq(c.out, out);
    (x, c.out.into())
}

// ---------------------------------------------------------------- witness

/// Fills the columns for the value `bits` and returns `lg2(bits)`.
pub fn fill<F: Field>(c: &mut Lg2Cols<F>, bits: u32) -> Result<u32, OutOfScope> {
    let out = lg2(bits)?;
    let filled = fill_fields(c, i64::from(bits >> 23), u64::from(bits & 0x7F_FFFF));
    debug_assert_eq!(filled, u64::from(out));
    Ok(out)
}

/// Fills the columns from the fields of a pattern, biased·2^23 + m, and returns the result
/// column's value. `fill` calls it with a pattern's own fields; tests of the constraints call
/// it with a biased exponent outside 1..254 (the sign bit as 256 more), which a prover could
/// claim for the same pattern: a slack that is negative is then a field element, and its range
/// check rejects it.
pub fn fill_fields<F: Field>(c: &mut Lg2Cols<F>, biased: i64, m: u64) -> u64 {
    let slack = |limbs: &mut [F], v: i64| {
        if (0..1 << 16).contains(&v) {
            range::fill(limbs, v);
        } else {
            limbs[0] = fe(v);
        }
    };
    c.biased = fe(biased);
    slack(&mut c.lo_slack, biased - 1);
    slack(&mut c.hi_slack, 254 - biased);
    let neg = biased <= 126;
    c.neg = F::from_bool(neg);
    slack(&mut c.side, if neg { 126 - biased } else { biased - 127 });
    let (seg, xl) = (m >> XL_BITS, m & ((1 << XL_BITS) - 1));
    range::fill(&mut c.seg, seg as i64);
    for (i, b) in c.xl.iter_mut().enumerate() {
        *b = F::from_u64((xl >> i) & 1);
    }
    let (c0, c1, c2) = ROM[seg as usize];
    (c.c0, c.c1, c.c2) = (F::from_u64(c0), F::from_u64(c1), F::from_u64(c2));
    let total = sum(m);
    range::fill(&mut c.f, (total >> 2) as i64);
    range::fill(&mut c.f_rem, (total & 3) as i64);
    let s = ((biased - 127) << FRAC) + (total >> 2) as i64;
    let mag = if s < 0 { !s } else { s };
    c.mag = fe(mag);
    let msb = 63 - i64::from(mag.leading_zeros());
    let left = msb < 23;
    let shift = (msb - 23).abs();
    c.left = F::from_bool(left);
    (c.shift, c.pow) = (fe(shift), fe(1 << shift));
    range::fill(&mut c.shift_slack, if left { shift - 1 } else { 0 });
    let (sig, rem) = if left { (mag << shift, 0) } else { (mag >> shift, mag & ((1 << shift) - 1)) };
    range::fill(&mut c.frac, sig - (1 << 23));
    range::fill(&mut c.rem, rem);
    range::fill(&mut c.rem_slack, if left { 0 } else { (1 << shift) - 1 - rem });
    let x = (biased << 23) + m as i64;
    (c.nz, c.nz_inv) = nonzero(x - i64::from(ONE));
    let out = if x == i64::from(ONE) { 0 } else { (u64::from(neg) << 31) + (((msb + 127 - i64::from(FRAC)) as u64) << 23) + (sig as u64 & 0x7F_FFFF) };
    c.out = F::from_u64(out);
    out
}
