//! FP32 fused multiply-add, fma(a, b, c) = a · b + c with one rounding to nearest, ties to
//! even: the operation behind `fma32` of the sampled-replay PoC (`poc/bf16.py`), which
//! FlashAttention uses for the softmax's exponent, fma(score, c, -max · c), and for a lane sum's
//! first add of a tile, fma(sum, rescale, p). With b = 1 it is the FP32 add of any signs.
//!
//! `fma32` evaluates a · b + c in float64 and rounds the result to float32. That is the fused
//! multiply-add wherever the float64 sum is exact, which it is whenever the exact sum has at most
//! 53 significant bits; beyond that it can round twice (`tests/fma.rs`, `double_rounding`,
//! has such inputs). This gadget is the one-rounding operation, as the hardware computes it.
//!
//! Scope: every operand ±0 or a normal number, and a result that is ±0 or a normal number.
//! Subnormal, infinite and NaN operands, and results that overflow or fall below 2^-126, are
//! rejected.
//!
//! With the product's exact significand P = sig_a · sig_b < 2^48, of weight 2^(Ba + Bb - 300),
//! and the addend's C = sig_c of weight 2^(Bc - 150) (B: the biased exponents), the exact sum
//! is ±P · 2^(Ba + Bb - 300) ± C · 2^(Bc - 150). If the product is zero, the result is c (or a
//! zero of sign s_p · s_c if c is zero too). Otherwise the two terms are aligned to integers pt
//! and ct of one weight, by the distance Δ = Bc + 150 - Ba - Bb of their last places:
//!
//! ```text
//! c = 0            pt = P                    ct = 0
//! A   Δ <= 0       pt = 2 · P                ct = 2·(C >> u) + sc    u = min(-Δ, 24)
//! B1  1..26        pt = P                    ct = C · 2^Δ
//! B2  Δ >= 27      pt = 2·(P >> 24) + sp     ct = C · 2^u            u = min(Δ, 53) - 23
//! ```
//!
//! B1 is exact. In A the addend's places below the product's last one become one sticky bit,
//! sc = 1 iff C mod 2^u != 0, half a place of P: the true sum then lies strictly between the
//! same two even integers (in half places) as pt ± ct, and the rounding, which keeps nothing
//! below place 22 of a sum of at least 2^46, takes both alike (the folding of
//! `fp32::eval_mul`). In B2 the same holds for the product's low 24 bits, sp = 1 iff
//! P mod 2^24 != 0, under a sum of at least 2^26. From Δ = 53 on, the folded P < 2^25 lies
//! more than 3 places below the last kept one, at 2^29 or above, as does the true product:
//! the result is c.
//!
//! The sum is M = pt ± ct (- iff the signs differ), X = |M| < 2^56, with `neg` = 1 iff M < 0:
//! the result then has the addend's sign, else the product's. X = 0 (an exact cancellation)
//! gives +0. Else X is normalised and rounded: a small X < 2^24 is first shifted left by z
//! (exactly), then `fp32::eval_round` rounds X · 2^z at sh with the leading 1 at bit 23, and
//! the biased exponent is unit + sh - z + 150 for the weight 2^unit of X's last place. It must
//! lie in [1, 253] (a carry of the rounding may raise it to 254).
//!
//! Every case's bound is range-checked in one limb: Δ and the exponents are integers of
//! absolute value below 2^10, so the checks hold over the integers and the bounds of the cases
//! exclude each other.
//!
//! No wrap-around: P < 2^48 and the shifts are at most 26 (B1) and 30 (B2), so pt and ct are
//! below 2^55 and |M| below 2^56; in A, C = (C >> u) · 2^u + C mod 2^u with both parts below
//! 2^24; X is decomposed by the rounding into a significand
//! below 2^24 times 2^sh <= 2^31 plus a remainder below it, so X = -|M| modulo p is excluded.
//! X · 2^z < 2^47 for a small X.

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::decode::{self, OperandCols, OutOfScope};
use crate::fp32::{self, EXP_DIFF_BITS, FOLD_BITS, RoundCols};
use crate::gadgets::fill::nonzero;
use crate::gadgets::{is_nonzero, not, xor};
use crate::range::{self, checked_value, range_check};
use crate::table::lookup_pow2;

/// The cap of A's shift, the last Δ of B1, and the cap of B2's Δ.
pub const A_CAP: i64 = 24;
pub const B1_MAX: i64 = 26;
pub const B2_CAP: i64 = 53;
/// The largest biased exponent before the rounding's carry.
pub const BIASED_MAX: i64 = 253;

/// fma(a, b, c).
#[repr(C)]
pub struct FmaCols<T> {
    pub a: OperandCols<T>,
    pub b: OperandCols<T>,
    pub c: OperandCols<T>,
    /// Per operand: the top 8 bits of its significand minus 128 if it is not zero, else 0; one
    /// limb. **Proof helpers**: a non-zero operand is a normal number.
    pub normal: [[T; 1]; 3],
    /// P >> 24 and P mod 2^24 for P = sig_a · sig_b, two limbs each, and whether P mod 2^24 != 0.
    pub p_hi: [T; 2],
    pub p_lo: [T; 2],
    pub sticky: T,
    pub sticky_inv: T,
    /// The product's sign; 1 iff it is not zero; 1 iff neither it nor the addend is; 1 iff
    /// their signs differ.
    pub sp: T,
    pub pnz: T,
    pub both: T,
    pub sub: T,
    /// The alignment (one of them is 1 iff `both`), and whether A's or B2's shift is capped.
    pub m_a: T,
    pub m_b1: T,
    pub m_b2: T,
    pub cap_a: T,
    pub cap_b2: T,
    /// The slack of the alignment's bounds on Δ, one limb each. **Proof helpers**.
    pub delta_lo: [T; 1],
    pub delta_hi: [T; 1],
    pub cap_slack: [T; 1],
    /// The shift u and 2^u.
    pub shift: T,
    pub pow: T,
    /// A: C >> u and C mod 2^u with 2^u - 1 - that, two limbs each, and whether C mod 2^u != 0.
    pub c_hi: [T; 2],
    pub c_lo: [T; 2],
    pub c_lo_slack: [T; 2],
    pub c_sticky: T,
    pub c_sticky_inv: T,
    /// The aligned terms.
    pub pt: T,
    pub ct: T,
    /// 1 iff the addend outweighs the product (M < 0); X = |M|; 1 iff X != 0.
    pub neg: T,
    pub x: T,
    pub nz: T,
    pub nz_inv: T,
    /// 1 iff X < 2^24 is shifted left by z (else z = 0), with small · X in two limbs; 2^z.
    pub small: T,
    pub x_small: [T; 2],
    pub z: T,
    pub pow_z: T,
    /// X · 2^z, and the rounding's shift sh with 2^sh.
    pub xn: T,
    pub sh: T,
    pub pow_sh: T,
    pub round: RoundCols<T>,
    /// biased - 1 and 253 - biased for a non-zero result, one limb each. **Proof helpers**.
    pub biased_min: [T; 1],
    pub biased_max: [T; 1],
    /// The result for a non-zero product; for a zero one; the result.
    pub main: T,
    pub alt: T,
    pub out: T,
}

/// fma(a, b, c) on operands that are ±0 or normal, with a result that is. Returns the three
/// operand patterns and the result's.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &FmaCols<AB::Var>) -> ([AB::Expr; 3], AB::Expr) {
    let k = |v: i64| if v >= 0 { AB::Expr::from_u64(v as u64) } else { -AB::Expr::from_u64(v.unsigned_abs()) };
    let (a_bits, a) = decode::eval_operand::<AB>(builder, &c.a);
    let (b_bits, b) = decode::eval_operand::<AB>(builder, &c.b);
    let (c_bits, cc) = decode::eval_operand::<AB>(builder, &c.c);
    // finite, and normal unless zero
    for (o, slack) in [&c.a, &c.b, &c.c].into_iter().zip(&c.normal) {
        builder.assert_one(o.class.fin);
        range_check::<AB>(builder, (AB::Expr::from(o.hi.sig) - k(128)) * o.class.snz, slack, EXP_DIFF_BITS);
    }
    let (ba, bb, bc): (AB::Expr, AB::Expr, AB::Expr) = (c.a.hi.biased.into(), c.b.hi.biased.into(), c.c.hi.biased.into());
    let cnz = c.c.class.snz;

    // P = sig_a · sig_b, its low 24 bits as one sticky bit, and the signs
    let p_hi = checked_value::<AB>(builder, &c.p_hi, FOLD_BITS);
    let p_lo = checked_value::<AB>(builder, &c.p_lo, FOLD_BITS);
    let p = p_hi.clone() * k(1 << FOLD_BITS) + p_lo.clone();
    builder.assert_eq(p.clone(), a.sig * b.sig);
    is_nonzero::<AB>(builder, p_lo, c.sticky, c.sticky_inv);
    builder.assert_eq(c.sp, xor::<AB>(a.sign, b.sign));
    builder.assert_eq(c.pnz, AB::Expr::from(c.a.class.snz) * c.b.class.snz);
    builder.assert_eq(c.both, AB::Expr::from(c.pnz) * cnz);
    builder.assert_eq(c.sub, xor::<AB>(c.sp.into(), cc.sign.clone()));

    // the alignment by Δ = Bc + 150 - Ba - Bb
    for flag in [c.m_a, c.m_b1, c.m_b2, c.cap_a, c.cap_b2, c.neg, c.small] {
        builder.assert_bool(flag);
    }
    builder.assert_eq(AB::Expr::from(c.m_a) + c.m_b1 + c.m_b2, c.both);
    builder.assert_zero(AB::Expr::from(c.cap_a) * not::<AB>(c.m_a));
    builder.assert_zero(AB::Expr::from(c.cap_b2) * not::<AB>(c.m_b2));
    let delta = bc.clone() + k(150) - ba.clone() - bb.clone();
    let (free_a, free_b2) = (AB::Expr::from(c.m_a) - c.cap_a, AB::Expr::from(c.m_b2) - c.cap_b2);
    let lo = -delta.clone() * c.m_a + (delta.clone() - k(1)) * c.m_b1 + (delta.clone() - k(B1_MAX + 1)) * c.m_b2;
    range_check::<AB>(builder, lo, &c.delta_lo, EXP_DIFF_BITS);
    range_check::<AB>(builder, (k(B1_MAX) - delta.clone()) * c.m_b1, &c.delta_hi, EXP_DIFF_BITS);
    let cap = free_a.clone() * (delta.clone() + k(A_CAP)) - (delta.clone() + k(A_CAP + 1)) * c.cap_a
        + free_b2.clone() * (k(B2_CAP) - delta.clone())
        + (delta.clone() - k(B2_CAP + 1)) * c.cap_b2;
    range_check::<AB>(builder, cap, &c.cap_slack, EXP_DIFF_BITS);
    lookup_pow2::<AB>(builder, c.shift.into(), c.pow.into(), AB::Expr::ZERO);
    builder.assert_zero(free_a * (delta.clone() + c.shift));
    builder.when(c.cap_a).assert_eq(c.shift, k(A_CAP));
    builder.when(c.m_b1).assert_eq(c.shift, delta.clone());
    builder.assert_zero(free_b2 * (delta - k(FOLD_BITS as i64 - 1) - c.shift));
    builder.when(c.cap_b2).assert_eq(c.shift, k(B2_CAP - (FOLD_BITS as i64 - 1)));

    // A: C = (C >> u) · 2^u + C mod 2^u
    let c_hi = checked_value::<AB>(builder, &c.c_hi, 24);
    let c_lo = checked_value::<AB>(builder, &c.c_lo, 24);
    builder.when(c.m_a).assert_eq(cc.sig.clone(), c_hi.clone() * c.pow + c_lo.clone());
    builder.when(not::<AB>(c.m_a)).assert_zero(c_hi.clone()); // unused outside A
    builder.when(not::<AB>(c.m_a)).assert_zero(c_lo.clone());
    range_check::<AB>(builder, (AB::Expr::from(c.pow) - AB::Expr::ONE - c_lo.clone()) * c.m_a, &c.c_lo_slack, 24);
    is_nonzero::<AB>(builder, c_lo, c.c_sticky, c.c_sticky_inv);

    // the aligned terms, their sum M and X = |M|
    let only = AB::Expr::from(c.pnz) - c.both; // a zero addend: pt = P
    let folded = p_hi * AB::Expr::TWO + c.sticky;
    builder.assert_eq(c.pt, p.clone() * AB::Expr::TWO * c.m_a + (AB::Expr::from(c.m_b1) + only.clone()) * p + folded * c.m_b2);
    builder.assert_eq(c.ct, (c_hi * AB::Expr::TWO + c.c_sticky) * c.m_a + (AB::Expr::from(c.m_b1) + c.m_b2) * cc.sig.clone() * c.pow);
    let m = AB::Expr::from(c.pt) + (AB::Expr::ONE - AB::Expr::from(c.sub) * AB::Expr::TWO) * c.ct;
    builder.assert_eq(c.x, (AB::Expr::ONE - AB::Expr::from(c.neg) * AB::Expr::TWO) * m);
    is_nonzero::<AB>(builder, c.x.into(), c.nz, c.nz_inv);

    // normalise a small X exactly, round at sh
    let x_small = checked_value::<AB>(builder, &c.x_small, 24);
    builder.assert_eq(x_small, AB::Expr::from(c.small) * c.x);
    lookup_pow2::<AB>(builder, c.z.into(), c.pow_z.into(), AB::Expr::ZERO);
    builder.assert_zero(not::<AB>(c.small) * c.z);
    builder.assert_eq(c.xn, AB::Expr::from(c.x) * c.pow_z);
    lookup_pow2::<AB>(builder, c.sh.into(), c.pow_sh.into(), AB::Expr::ZERO);
    let sig = fp32::eval_round::<AB>(builder, &c.round, c.xn.into(), c.pow_sh.into(), c.nz.into());

    // the exponent: the weight of X's last place is 2^unit
    let product = ba + bb - k(300);
    let unit = (product.clone() - AB::Expr::ONE) * c.m_a + (AB::Expr::from(c.m_b1) + only) * product + (bc - k(150) - c.shift) * c.m_b2;
    let biased = unit + c.sh - c.z + k(150);
    range_check::<AB>(builder, (biased.clone() - k(1)) * c.nz, &c.biased_min, EXP_DIFF_BITS);
    range_check::<AB>(builder, (k(BIASED_MAX) - biased.clone()) * c.nz, &c.biased_max, EXP_DIFF_BITS);

    // the result: the rounded sum with the sign of the larger term, +0 after a cancellation;
    // for a zero product the addend, or the zero of both signs' AND
    let sign = AB::Expr::from(c.sp) + (cc.sign.clone() - c.sp) * c.neg;
    builder.assert_eq(c.main, (sign * k(1 << 31) + (biased - k(1)) * k(1 << 23) + sig) * c.nz);
    builder.assert_eq(c.alt, c_bits.clone() * cnz + AB::Expr::from(c.sp) * cc.sign * not::<AB>(cnz) * k(1 << 31));
    builder.assert_eq(c.out, AB::Expr::from(c.main) * c.pnz + not::<AB>(c.pnz) * c.alt);
    ([a_bits, b_bits, c_bits], c.out.into())
}

// ---------------------------------------------------------------- witness

/// fma(a, b, c) of the gadget: the columns' values, or why the inputs are out of scope.
struct Parts {
    mode: (bool, bool, bool),
    caps: (bool, bool),
    delta: i64,
    shift: u32,
    pt: u64,
    ct: u64,
    neg: bool,
    x: u64,
    z: u32,
    sh: u32,
    biased: i64,
    out: u32,
}

fn normal_or_zero(bits: u32) -> bool {
    let biased = (bits >> 23) & 0xFF;
    bits & 0x7FFF_FFFF == 0 || (1..=254).contains(&biased)
}

fn parts(a: u32, b: u32, c: u32) -> Result<Parts, OutOfScope> {
    let at = |why: &str| OutOfScope(format!("fma({a:#010x}, {b:#010x}, {c:#010x}): {why}"));
    if ![a, b, c].into_iter().all(normal_or_zero) {
        return Err(at("an operand is subnormal, infinite or NaN"));
    }
    let dec = |v: u32| (v >> 31, i64::from(((v >> 23) & 0xFF).max(1)), if v & 0x7FFF_FFFF == 0 { 0 } else { u64::from(v & 0x7F_FFFF) | 1 << 23 });
    let ((sa, ba, ma), (sb, bb, mb), (sc, bc, mc)) = (dec(a), dec(b), dec(c));
    let (sp, p) = (sa ^ sb, ma * mb);
    let mut r = Parts { mode: (false, false, false), caps: (false, false), delta: bc + 150 - ba - bb, shift: 0, pt: 0, ct: 0, neg: false, x: 0, z: 0, sh: 0, biased: 0, out: 0 };
    if p == 0 {
        r.out = if mc != 0 { c } else { (sp & sc) << 31 };
        return Ok(r);
    }
    let d = r.delta;
    let unit;
    if mc == 0 {
        (r.pt, unit) = (p, ba + bb - 300);
    } else if d <= 0 {
        r.mode.0 = true;
        r.caps.0 = -d > A_CAP;
        r.shift = (-d).min(A_CAP) as u32;
        (r.pt, r.ct, unit) = (2 * p, 2 * (mc >> r.shift) + u64::from(mc & ((1 << r.shift) - 1) != 0), ba + bb - 301);
    } else if d <= B1_MAX {
        r.mode.1 = true;
        r.shift = d as u32;
        (r.pt, r.ct, unit) = (p, mc << r.shift, ba + bb - 300);
    } else {
        r.mode.2 = true;
        r.caps.1 = d > B2_CAP;
        r.shift = (d.min(B2_CAP) - (FOLD_BITS as i64 - 1)) as u32;
        (r.pt, r.ct, unit) = (2 * (p >> FOLD_BITS) + u64::from(p & ((1 << FOLD_BITS) - 1) != 0), mc << r.shift, bc - 150 - i64::from(r.shift));
    }
    let m = r.pt as i64 + if sp != sc { -(r.ct as i64) } else { r.ct as i64 };
    (r.neg, r.x) = (m < 0, m.unsigned_abs());
    if r.x == 0 {
        return Ok(r); // an exact cancellation: +0
    }
    let msb = 63 - r.x.leading_zeros();
    (r.z, r.sh) = if msb < 23 { (23 - msb, 0) } else { (0, msb - 23) };
    r.biased = unit + i64::from(r.sh) - i64::from(r.z) + 150;
    if !(1..=BIASED_MAX).contains(&r.biased) {
        return Err(at("the result overflows or is below 2^-126"));
    }
    // sig + up, with the carry into the exponent
    let (xn, pow) = (r.x << r.z, 1u64 << r.sh);
    let (sig, rem) = (xn >> r.sh, xn & (pow - 1));
    let up = u64::from(2 * rem > pow || (2 * rem == pow && sig & 1 == 1));
    let sign = if r.neg { sc } else { sp };
    r.out = (sign << 31) + (((r.biased - 1) as u32) << 23) + (sig + up) as u32;
    Ok(r)
}

/// fma(a, b, c) for operands that are ±0 or normal and a result that is.
pub fn fma(a: u32, b: u32, c: u32) -> Result<u32, OutOfScope> {
    parts(a, b, c).map(|r| r.out)
}

/// Fills the columns and returns `fma(a, b, c)`.
pub fn fill<F: Field>(c: &mut FmaCols<F>, a: u32, b: u32, cc: u32) -> Result<u32, OutOfScope> {
    let r = parts(a, b, cc)?;
    let (sa, _, ma) = decode::fill_operand(&mut c.a, a);
    let (sb, _, mb) = decode::fill_operand(&mut c.b, b);
    let (sc, _, mc) = decode::fill_operand(&mut c.c, cc);
    for ((slack, bits), sig) in c.normal.iter_mut().zip([a, b, cc]).zip([ma, mb, mc]) {
        range::fill(slack, if sig == 0 { 0 } else { i64::from((bits >> 16) & 0x7F) });
    }
    let p = (ma * mb) as u64;
    range::fill(&mut c.p_hi, (p >> FOLD_BITS) as i64);
    range::fill(&mut c.p_lo, (p & ((1 << FOLD_BITS) - 1)) as i64);
    (c.sticky, c.sticky_inv) = nonzero((p & ((1 << FOLD_BITS) - 1)) as i64);
    let (sp, pnz, both) = (sa ^ sb, p != 0, p != 0 && mc != 0);
    (c.sp, c.pnz, c.both, c.sub) = (F::from_u64(sp as u64), F::from_bool(pnz), F::from_bool(both), F::from_u64((sp ^ sc) as u64));
    (c.m_a, c.m_b1, c.m_b2) = (F::from_bool(r.mode.0), F::from_bool(r.mode.1), F::from_bool(r.mode.2));
    (c.cap_a, c.cap_b2) = (F::from_bool(r.caps.0), F::from_bool(r.caps.1));
    let d = r.delta;
    range::fill(&mut c.delta_lo, if r.mode.0 { -d } else if r.mode.1 { d - 1 } else if r.mode.2 { d - B1_MAX - 1 } else { 0 });
    range::fill(&mut c.delta_hi, if r.mode.1 { B1_MAX - d } else { 0 });
    let cap = match (r.mode, r.caps) {
        ((true, ..), (false, _)) => d + A_CAP,
        ((true, ..), (true, _)) => -d - A_CAP - 1,
        ((_, _, true), (_, false)) => B2_CAP - d,
        ((_, _, true), (_, true)) => d - B2_CAP - 1,
        _ => 0,
    };
    range::fill(&mut c.cap_slack, cap);
    (c.shift, c.pow) = (F::from_u32(r.shift), F::from_u64(1 << r.shift));
    let (c_hi, c_lo) = if r.mode.0 { ((mc as u64) >> r.shift, mc as u64 & ((1 << r.shift) - 1)) } else { (0, 0) };
    range::fill(&mut c.c_hi, c_hi as i64);
    range::fill(&mut c.c_lo, c_lo as i64);
    range::fill(&mut c.c_lo_slack, if r.mode.0 { (1 << r.shift) - 1 - c_lo as i64 } else { 0 });
    (c.c_sticky, c.c_sticky_inv) = nonzero(c_lo as i64);
    (c.pt, c.ct) = (F::from_u64(r.pt), F::from_u64(r.ct));
    (c.neg, c.x) = (F::from_bool(r.neg), F::from_u64(r.x));
    (c.nz, c.nz_inv) = nonzero(r.x as i64);
    let small = r.z > 0;
    c.small = F::from_bool(small);
    range::fill(&mut c.x_small, if small { r.x as i64 } else { 0 });
    (c.z, c.pow_z) = (F::from_u32(r.z), F::from_u64(1 << r.z));
    let xn = r.x << r.z;
    c.xn = F::from_u64(xn);
    (c.sh, c.pow_sh) = (F::from_u32(r.sh), F::from_u64(1 << r.sh));
    fp32::fill_round(&mut c.round, xn, r.sh);
    let nz = r.x != 0;
    range::fill(&mut c.biased_min, if nz { r.biased - 1 } else { 0 });
    range::fill(&mut c.biased_max, if nz { BIASED_MAX - r.biased } else { 0 });
    let alt = if mc != 0 { u64::from(cc) } else { ((sp & sc) as u64) << 31 };
    let main = if pnz { u64::from(r.out) } else { 0 };
    (c.main, c.alt, c.out) = (F::from_u64(main), F::from_u64(alt), F::from_u32(r.out));
    Ok(r.out)
}
