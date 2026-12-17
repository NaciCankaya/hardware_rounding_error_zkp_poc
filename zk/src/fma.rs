//! FP32 fused multiply-add, fma(a, b, c) = a · b + c with one rounding to nearest, ties to
//! even: the operation behind `fma32` of the sampled-replay PoC (`poc/bf16.py`), which
//! FlashAttention uses for the softmax's exponent, fma(score, c, -max · c), and for a lane sum's
//! first add of a tile, fma(sum, rescale, p). With b = 1 it is the FP32 add of any signs.
//!
//! One rounding, as the H100's fused multiply-add instruction: `tests/fma.rs` compares the
//! function with the hardware's results on operand triples that tell one rounding from two
//! (`../tests/fma32_h100_vectors.json`), and `fma32` is tested against the same. A product and
//! sum in float64 that is then rounded to float32 rounds twice, and differs on such triples
//! (`double_rounding`).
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

#[cfg(test)]
mod tests {
    //! A witness per constraint that holds every other one (`faults.rs`).
    //!
    //! `fill_over` fills a row as the constraints derive it, column by column, from the operands
    //! and from what a prover claims in place of any derived value (`Over`): one false value,
    //! and everything after it fitted to it. With no claim it is `fill`.

    use std::collections::BTreeSet;

    use p3_air::{Air, BaseAir, WindowAccess};
    use p3_field::PrimeField64;
    use p3_matrix::dense::RowMajorMatrix;

    use super::*;
    use crate::cols::{view, view_mut};
    use crate::faults::{Broken, breaks};
    use crate::stark::Val;
    use crate::table::Table;

    /// One fused multiply-add per row: y = fma(a, b, c).
    #[repr(C)]
    struct Row<T> {
        a: T,
        b: T,
        c: T,
        y: T,
        f: FmaCols<T>,
    }

    const WIDTH: usize = size_of::<Row<u8>>();

    #[derive(Clone, Copy, Debug)]
    struct Probe;

    impl<F: Field> BaseAir<F> for Probe {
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

    impl<AB: InteractionBuilder> Air<AB> for Probe
    where
        AB::F: Field,
    {
        fn eval(&self, builder: &mut AB) {
            let row: Vec<AB::Var> = builder.main().current_slice().to_vec();
            let r: &Row<AB::Var> = view(&row);
            let ([a, b, c], y) = eval::<AB>(builder, &r.f);
            builder.assert_eq(a, r.a);
            builder.assert_eq(b, r.b);
            builder.assert_eq(c, r.c);
            builder.assert_eq(y, r.y);
        }
    }

    fn f(v: u64) -> Val {
        Val::from_u64(v)
    }

    fn fi(v: i128) -> Val {
        if v >= 0 { f(v as u64) } else { -f((-v) as u64) }
    }

    /// A field element as the integer of least absolute value.
    fn int(v: Val) -> i128 {
        let c = v.as_canonical_u64();
        if c > Val::ORDER_U64 / 2 { i128::from(c) - i128::from(Val::ORDER_U64) } else { i128::from(c) }
    }

    /// The limbs of a value below 2^(16 N); any other value goes whole into the first limb,
    /// which is then no entry of `Range`.
    fn limbs<const N: usize>(x: Val) -> [Val; N] {
        let v = x.as_canonical_u64();
        core::array::from_fn(|k| if v >> (16 * N).min(63) == 0 { f((v >> (16 * k)) & 0xFFFF) } else if k == 0 { x } else { Val::ZERO })
    }

    /// (nz, inv) of `is_nonzero` for x, or for a claimed nz.
    fn flag(x: Val, claim: Option<Val>) -> (Val, Val) {
        (claim.unwrap_or(Val::from_bool(x != Val::ZERO)), if x == Val::ZERO { Val::ZERO } else { x.inverse() })
    }

    /// 2^v for an integer v in [0, 64), else 0.
    fn pow2(v: Val) -> Val {
        match int(v) {
            e @ 0..64 => f(1 << e),
            _ => Val::ZERO,
        }
    }

    /// What a prover claims in place of a derived value; `None`: what the constraints give.
    #[derive(Clone, Default)]
    struct Over {
        /// (P >> 24, P mod 2^24) and whether the low part is not 0.
        p: Option<(Val, Val)>,
        sticky: Option<Val>,
        sp: Option<Val>,
        pnz: Option<Val>,
        both: Option<Val>,
        sub: Option<Val>,
        /// (m_a, m_b1, m_b2) and (cap_a, cap_b2).
        m: Option<[Val; 3]>,
        caps: Option<[Val; 2]>,
        shift: Option<Val>,
        pow: Option<Val>,
        /// (C >> u, C mod 2^u) and whether the low part is not 0.
        split: Option<(Val, Val)>,
        c_sticky: Option<Val>,
        pt: Option<Val>,
        ct: Option<Val>,
        neg: Option<Val>,
        x: Option<Val>,
        nz: Option<Val>,
        small: Option<Val>,
        x_small: Option<Val>,
        z: Option<Val>,
        pow_z: Option<Val>,
        xn: Option<Val>,
        sh: Option<Val>,
        pow_sh: Option<Val>,
        main: Option<Val>,
        alt: Option<Val>,
        out: Option<Val>,
    }

    /// Values of a filled row that claims are made from.
    #[derive(Clone, Copy, Debug)]
    struct Got {
        out: Val,
        pow: Val,
        split: (Val, Val),
        pt: Val,
        ct: Val,
        x: Val,
        z: Val,
        sh: Val,
        main: Val,
        alt: Val,
    }

    fn fill_over(c: &mut FmaCols<Val>, a: u32, b: u32, cc: u32, o: &Over) -> Got {
        let (zero, one, two) = (Val::ZERO, Val::ONE, Val::TWO);
        let (sa, ba, ma) = decode::fill_operand(&mut c.a, a);
        let (sb, bb, mb) = decode::fill_operand(&mut c.b, b);
        let (sc, bc, mc) = decode::fill_operand(&mut c.c, cc);
        for (slack, sig) in c.normal.iter_mut().zip([ma, mb, mc]) {
            *slack = limbs(fi(if sig == 0 { 0 } else { i128::from(sig >> 16) - 128 }));
        }
        // P, the signs, the classes
        let p_int = (ma * mb) as u64;
        let (p_hi, p_lo) = o.p.unwrap_or((f(p_int >> FOLD_BITS), f(p_int & ((1 << FOLD_BITS) - 1))));
        (c.p_hi, c.p_lo) = (limbs(p_hi), limbs(p_lo));
        let p = p_hi * f(1 << FOLD_BITS) + p_lo;
        let sticky;
        (sticky, c.sticky_inv) = flag(p_lo, o.sticky);
        c.sticky = sticky;
        let (sc, cnz, c_sig) = (f(sc as u64), Val::from_bool(mc != 0), f(mc as u64));
        let sp = o.sp.unwrap_or(f((sa ^ sb) as u64));
        let pnz = o.pnz.unwrap_or(Val::from_bool(ma != 0 && mb != 0));
        let both = o.both.unwrap_or(pnz * cnz);
        let sub = o.sub.unwrap_or(sp + sc - two * sp * sc);
        (c.sp, c.pnz, c.both, c.sub) = (sp, pnz, both, sub);
        // the alignment: the honest one for Δ, unless claimed
        let delta = bc + 150 - ba - bb;
        let d = fi(i128::from(delta));
        let honest = if both != one {
            ([zero; 3], [zero; 2], 0)
        } else if delta <= 0 {
            ([one, zero, zero], [Val::from_bool(-delta > A_CAP), zero], (-delta).min(A_CAP))
        } else if delta <= B1_MAX {
            ([zero, one, zero], [zero; 2], delta)
        } else {
            ([zero, zero, one], [zero, Val::from_bool(delta > B2_CAP)], delta.min(B2_CAP) - (FOLD_BITS as i64 - 1))
        };
        let [m_a, m_b1, m_b2] = o.m.unwrap_or(honest.0);
        let [cap_a, cap_b2] = o.caps.unwrap_or(honest.1);
        let shift = o.shift.unwrap_or(fi(i128::from(honest.2)));
        let pow = o.pow.unwrap_or(pow2(shift));
        (c.m_a, c.m_b1, c.m_b2, c.cap_a, c.cap_b2, c.shift, c.pow) = (m_a, m_b1, m_b2, cap_a, cap_b2, shift, pow);
        let k = |v: i64| fi(i128::from(v));
        let (free_a, free_b2) = (m_a - cap_a, m_b2 - cap_b2);
        c.delta_lo = limbs(-d * m_a + (d - one) * m_b1 + (d - k(B1_MAX + 1)) * m_b2);
        c.delta_hi = limbs((k(B1_MAX) - d) * m_b1);
        c.cap_slack = limbs(free_a * (d + k(A_CAP)) - (d + k(A_CAP + 1)) * cap_a + free_b2 * (k(B2_CAP) - d) + (d - k(B2_CAP + 1)) * cap_b2);
        // A: the addend's split
        let honest_split = if m_a == one && (0..32).contains(&int(shift)) { (f(mc as u64 >> int(shift)), f(mc as u64 & ((1 << int(shift)) - 1))) } else { (zero, zero) };
        let (c_hi, c_lo) = o.split.unwrap_or(honest_split);
        (c.c_hi, c.c_lo) = (limbs(c_hi), limbs(c_lo));
        c.c_lo_slack = limbs((pow - one - c_lo) * m_a);
        let c_sticky;
        (c_sticky, c.c_sticky_inv) = flag(c_lo, o.c_sticky);
        c.c_sticky = c_sticky;
        // the aligned terms, their sum and its magnitude
        let only = pnz - both;
        let pt = o.pt.unwrap_or(p * two * m_a + (m_b1 + only) * p + (p_hi * two + sticky) * m_b2);
        let ct = o.ct.unwrap_or((c_hi * two + c_sticky) * m_a + (m_b1 + m_b2) * c_sig * pow);
        let m = pt + (one - sub * two) * ct;
        let neg = o.neg.unwrap_or(Val::from_bool(int(m) < 0));
        let x = o.x.unwrap_or((one - neg * two) * m);
        (c.pt, c.ct, c.neg, c.x) = (pt, ct, neg, x);
        let nz;
        (nz, c.nz_inv) = flag(x, o.nz);
        c.nz = nz;
        // normalise and round: the honest shifts for X, unless claimed
        let msb = |v: i128| if v > 0 { 127 - v.leading_zeros() as i128 } else { 23 };
        let z_honest = (23 - msb(int(x))).max(0);
        let small = o.small.unwrap_or(Val::from_bool(z_honest > 0));
        let z = o.z.unwrap_or(fi(z_honest));
        let pow_z = o.pow_z.unwrap_or(pow2(z));
        let xn = o.xn.unwrap_or(x * pow_z);
        let sh = o.sh.unwrap_or(fi((msb(int(xn)) - 23).max(0)));
        let pow_sh = o.pow_sh.unwrap_or(pow2(sh));
        (c.small, c.x_small, c.z, c.pow_z, c.xn, c.sh, c.pow_sh) = (small, limbs(o.x_small.unwrap_or(small * x)), z, pow_z, xn, sh, pow_sh);
        let rounded = f(fp32::fill_round(&mut c.round, xn.as_canonical_u64(), pow_sh.as_canonical_u64().trailing_zeros().min(40)));
        // the exponent and the result
        let product = k(ba + bb - 300);
        let unit = (product - one) * m_a + (m_b1 + only) * product + (k(bc - 150) - shift) * m_b2;
        let biased = unit + sh - z + k(150);
        c.biased_min = limbs((biased - one) * nz);
        c.biased_max = limbs((k(BIASED_MAX) - biased) * nz);
        let sign = sp + (sc - sp) * neg;
        let main = o.main.unwrap_or((sign * f(1 << 31) + (biased - one) * f(1 << 23) + rounded) * nz);
        let alt = o.alt.unwrap_or(f(u64::from(cc)) * cnz + sp * sc * (one - cnz) * f(1 << 31));
        let out = o.out.unwrap_or(main * pnz + (one - pnz) * alt);
        (c.main, c.alt, c.out) = (main, alt, out);
        Got { out, pow, split: (c_hi, c_lo), pt, ct, x, z, sh, main, alt }
    }

    /// The trace whose first row is the claim on the triple; the others are fma(0, 0, 0).
    fn trace((a, b, c): (u32, u32, u32), o: &Over) -> (RowMajorMatrix<Val>, Got) {
        let mut values = Val::zero_vec(WIDTH * 256);
        let mut got = None;
        for (i, row) in values.chunks_mut(WIDTH).enumerate() {
            let r: &mut Row<Val> = view_mut(row);
            if i == 0 {
                let g = fill_over(&mut r.f, a, b, c, o);
                (r.a, r.b, r.c, r.y) = (Val::from_u32(a), Val::from_u32(b), Val::from_u32(c), g.out);
                got = Some(g);
            } else {
                fill(&mut r.f, 0, 0, 0).unwrap();
            }
        }
        (RowMajorMatrix::new(values, WIDTH), got.unwrap())
    }

    fn cheat(triple: (u32, u32, u32), o: Over) -> Broken {
        breaks(&Probe, &trace(triple, &o).0)
    }

    /// The honest row's values.
    fn got(triple: (u32, u32, u32)) -> Got {
        trace(triple, &Over::default()).1
    }

    /// 1.5 and 1.25 with low bits set (P mod 2^24 is not 0), and an addend 2^e with fraction
    /// bits: Δ = 23 + e.
    const A: u32 = 0x3FC0_0001;
    const B: u32 = 0x3FA0_0003;

    fn addend(delta: i64) -> u32 {
        (((127 + delta - 23) as u32) << 23) | 0x2A_BCDE
    }

    fn at(delta: i64) -> (u32, u32, u32) {
        (A, B, addend(delta))
    }

    /// What a cheat must break: one constraint, the lookups of one range check, or one lookup
    /// in `Pow2`.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Only {
        Constraint,
        Range(usize),
        Pow2,
    }

    #[test]
    fn every_constraint_is_needed() {
        use Only::*;
        let (zero, one, two) = (Val::ZERO, Val::ONE, Val::TWO);
        let mut found: Vec<(&str, Only, Broken)> = vec![];
        let mut add = |name: &'static str, only: Only, triple: (u32, u32, u32), o: Over| found.push((name, only, cheat(triple, o)));

        // --- the operands
        // a subnormal multiplicand, 2^-127 · 2^100 + 2^-27: the bound of a normal significand
        add("normal", Range(1), (0x0040_0000, 0x7180_0000, 0x3200_0000), Over::default());
        // --- the product
        let g = got(at(23));
        let (p_hi, p_lo) = {
            let p = (u64::from(A & 0x7F_FFFF | 1 << 23)) * u64::from(B & 0x7F_FFFF | 1 << 23);
            (f(p >> FOLD_BITS), f(p & ((1 << FOLD_BITS) - 1)))
        };
        add("the range of p_lo", Range(1), at(23), Over { p: Some((p_hi + one, p_lo - f(1 << FOLD_BITS))), ..Over::default() });
        add("the range of p_hi", Range(1), at(23), Over { p: Some((p_hi - f(1 << FOLD_BITS).inverse(), p_lo + one)), ..Over::default() });
        add("P = sig_a · sig_b", Constraint, at(23), Over { p: Some((p_hi, p_lo + one)), ..Over::default() });
        add("the product's sticky bit", Constraint, at(36), Over { sticky: Some(zero), ..Over::default() });
        add("the product's sign", Constraint, at(23), Over { sp: Some(one), ..Over::default() });
        // a product taken for zero: the result is the addend; an addend taken for zero: the product
        add("pnz", Constraint, at(23), Over { pnz: Some(zero), ..Over::default() });
        add("both", Constraint, at(23), Over { both: Some(zero), ..Over::default() });
        add("sub", Constraint, at(23), Over { sub: Some(one), ..Over::default() });

        // --- the alignment (`research/fma_alignment_check.py` has a witness per constraint)
        add("cap_a is a bit", Constraint, at(-24), Over { caps: Some([-one, zero]), ..Over::default() });
        add("cap_b2 is a bit", Constraint, at(53), Over { caps: Some([zero, -one]), ..Over::default() });
        // a mode for a zero addend: the product then counts three times
        add("the modes' sum", Constraint, (A, B, 0), Over { m: Some([one, zero, zero]), caps: Some([one, zero]), shift: Some(f(24)), ..Over::default() });
        add("the lower bound of Δ", Range(1), at(0), Over { m: Some([zero, one, zero]), ..Over::default() });
        add("the upper bound of Δ", Range(1), at(27), Over { m: Some([zero, one, zero]), shift: Some(f(27)), ..Over::default() });
        // the cap claimed at Δ = -10: the addend shrinks to its sticky bit
        add("the cap's bound", Range(1), at(-10), Over { caps: Some([one, zero]), shift: Some(f(24)), ..Over::default() });
        add("2^shift", Pow2, at(23), Over { pow: Some(g.pow * two), ..Over::default() });
        add("A's shift", Constraint, at(-7), Over { shift: Some(zero), ..Over::default() });
        add("A's capped shift", Constraint, at(-34), Over { shift: Some(zero), ..Over::default() });
        add("B1's shift", Constraint, at(23), Over { shift: Some(zero), ..Over::default() });
        add("B2's shift", Constraint, at(36), Over { shift: Some(zero), ..Over::default() });
        add("B2's capped shift", Constraint, at(96), Over { shift: Some(zero), ..Over::default() });

        // --- A's split of the addend, C = c_hi · 2^u + c_lo
        let a7 = got(at(-7));
        let (c_hi, c_lo) = a7.split;
        add("the range of c_lo", Range(1), at(-7), Over { split: Some((c_hi + one, c_lo - a7.pow)), ..Over::default() });
        add("the split", Constraint, at(-7), Over { split: Some((c_hi + one, c_lo)), ..Over::default() });
        add("c_lo < 2^u", Range(1), at(-7), Over { split: Some((c_hi - one, c_lo + a7.pow)), ..Over::default() });
        add("the addend's sticky bit", Constraint, at(-7), Over { c_sticky: Some(zero), ..Over::default() });
        add("c_hi outside A", Constraint, at(23), Over { split: Some((f(5), zero)), ..Over::default() });
        add("c_lo outside A", Constraint, at(23), Over { split: Some((zero, f(5))), ..Over::default() });
        // a low part that is not the addend's: the high part is then the field element
        // (C - c_lo) / 2^24, which for some c_lo is an integer below 2^52: a sum that fits
        // every later range, of nothing like the operands
        let c_sig = f(u64::from(addend(-24) & 0x7F_FFFF | 1 << 23));
        let inv = f(1 << 24).inverse();
        let forged = (1..1u64 << 24).map(|lo| ((c_sig - f(lo)) * inv, f(lo))).find(|(hi, _)| (1 << 24..1u64 << 52).contains(&hi.as_canonical_u64())).unwrap();
        add("the range of c_hi", Range(1), at(-24), Over { split: Some(forged), ..Over::default() });

        // --- the sum
        add("pt", Constraint, at(23), Over { pt: Some(g.pt + one), ..Over::default() });
        add("ct", Constraint, at(23), Over { ct: Some(g.ct + one), ..Over::default() });
        add("X", Constraint, at(23), Over { x: Some(g.x + one), ..Over::default() });
        // neg = 1/2: X = 0 whatever the sum, the result +0
        add("neg is a bit", Constraint, at(23), Over { neg: Some(two.inverse()), ..Over::default() });
        // a sum taken for zero: rounded one place higher, without its leading bit, the result +0
        add("nz", Constraint, at(23), Over { nz: Some(zero), sh: Some(g.sh + one), ..Over::default() });

        // --- the normalisation and the exponent
        // the rounded product with the other sign cancels down to the rounding error (small:
        // shifted left); 4 units off it leaves X between 2^24 and 2^32
        let rounded = (f32::from_bits(A) * f32::from_bits(B)).to_bits();
        let (tiny, mid) = ((A, B, rounded ^ 1 << 31), (A, B, (rounded + 4) ^ 1 << 31));
        let (gt, gm) = (got(tiny), got(mid));
        assert!(int(gt.z) > 0 && (1 << 24..1i128 << 32).contains(&int(gm.x)));
        add("small is a bit", Constraint, (0x3FC0_0000, 0x4000_0000, 0xC040_0000), Over { small: Some(two), ..Over::default() });
        add("the range of a small X", Range(1), mid, Over { small: Some(one), ..Over::default() });
        add("small · X", Constraint, tiny, Over { x_small: Some(zero), ..Over::default() });
        add("2^z", Pow2, tiny, Over { z: Some(gt.z + one), pow_z: Some(pow2(gt.z)), ..Over::default() });
        add("z without small", Constraint, at(23), Over { z: Some(one), ..Over::default() });
        add("X · 2^z", Constraint, at(23), Over { xn: Some(g.x + one), ..Over::default() });
        add("2^sh", Pow2, at(23), Over { sh: Some(g.sh + one), pow_sh: Some(pow2(g.sh)), ..Over::default() });
        // 2^-70 · 2^-70 and 2^100 · 2^100: below 2^-126, and an overflow
        add("the exponent's lower bound", Range(1), (0x1C80_0000, 0x1C80_0000, 0), Over::default());
        add("the exponent's upper bound", Range(1), (0x7180_0000, 0x7180_0000, 0), Over::default());

        // --- the result
        add("main", Constraint, at(23), Over { main: Some(g.main + one), ..Over::default() });
        let z = got((0, B, addend(3)));
        add("alt", Constraint, (0, B, addend(3)), Over { alt: Some(z.alt + one), ..Over::default() });
        add("out", Constraint, at(23), Over { out: Some(g.out + one), ..Over::default() });

        // an infinite multiplicand taken for a zero: its significand is 0, as a zero's
        let (mut t, _) = trace((0, B, addend(3)), &Over::default());
        let r: &mut Row<Val> = view_mut(&mut t.values[..WIDTH]);
        decode::fill_operand(&mut r.f.a, 0x7F80_0000);
        r.a = f(0x7F80_0000);
        found.push(("finite", Constraint, breaks(&Probe, &t)));

        let mut hit = BTreeSet::new();
        let mut wrong = vec![];
        for (name, only, broken) in &found {
            let ok = match only {
                Constraint => broken.lookups.is_empty() && broken.constraints.len() == 1 && broken.constraints[0].0 == 0,
                Range(n) => broken.constraints.is_empty() && broken.lookups == vec![(Table::Range, 0); *n],
                Pow2 => broken.constraints.is_empty() && broken.lookups == vec![(Table::Pow2, 0)],
            };
            if !ok {
                wrong.push(format!("{name}: expected {only:?}, breaks {broken:?}"));
            } else if *only == Constraint {
                hit.insert(broken.constraints[0].1);
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        // 31 constraints, each broken alone by a witness above; 12 range checks and 3 lookups of
        // a power of two. The booleanity of the three modes and the two "a cap only in its
        // mode" constraints are implied by the others (`research/fma_alignment_check.py`).
        assert_eq!((found.len(), hit.len()), (46, 31), "{hit:?}");
    }

    #[test]
    fn mirror_is_fill() {
        let mut triples: Vec<(u32, u32, u32)> = (-60..=100).map(at).collect();
        triples.extend([(A, B, 0), (0, B, addend(3)), (0, B, 0), (A, B ^ 1 << 31, addend(0)), (0x3FC0_0000, 0x4000_0000, 0xC040_0000)]);
        for (a, b, c) in triples {
            let mut honest = FmaCols::<Val> { ..unsafe { core::mem::zeroed() } };
            let out = fill(&mut honest, a, b, c).unwrap();
            let mut mirror = FmaCols::<Val> { ..unsafe { core::mem::zeroed() } };
            assert_eq!(fill_over(&mut mirror, a, b, c, &Over::default()).out, Val::from_u32(out), "{a:#x} {b:#x} {c:#x}");
            let cells = |c: &FmaCols<Val>| unsafe { core::slice::from_raw_parts(c as *const FmaCols<Val> as *const Val, size_of::<FmaCols<u8>>()) }.to_vec();
            assert_eq!(cells(&honest), cells(&mirror), "{a:#x} {b:#x} {c:#x}");
            assert!(cheat((a, b, c), Over::default()).nothing());
        }
    }

    /// The honest rows of the uniqueness check (`export.rs`).
    #[test]
    fn export() {
        use crate::export::{columns, export, fp32_patterns};

        let idx = columns::<Row<usize>>();
        let r: &Row<usize> = view(&idx);
        let patterns = fp32_patterns(1500, 6);
        let mut triples: Vec<(u32, u32, u32)> = (-60..=100).map(at).collect();
        triples.extend([(A, B, 0), (0, B, addend(3)), (0, B, 0), (A, B ^ 1 << 31, addend(0)), (0x3FC0_0000, 0x4000_0000, 0xC040_0000)]);
        triples.extend(patterns.chunks(3).map(|p| (p[0], p[1], p[2])));
        // the product near the addend, with either sign: cancellation
        triples.extend(patterns.chunks(3).take(120).map(|p| (p[0], p[1], (f32::from_bits(p[0]) * f32::from_bits(p[1])).to_bits() ^ ((p[2] & 1) << 31) ^ (p[2] >> 8 & 3))));
        // the last row: the exponent of the split-KV soft circuit's key that is its tile's only key
        // (`zk/tests/splitkv.rs`, `export`, key 4096): score · c - RN(score · c), the product's
        // rounding error. The uniqueness check of that soft row takes this row's output as given
        // (`research/constraint_uniqueness.py --pin`)
        triples.push((0xC166_556D, 0x3E02_93EE, 0x3FEA_F8F5));
        let mut rows = vec![];
        for (a, b, c) in triples {
            if fma(a, b, c).is_ok() {
                rows.push(trace((a, b, c), &Over::default()).0.values[..WIDTH].to_vec());
            }
        }
        let inputs = [r.f.a.hi.pattern, r.f.a.lo[0], r.f.b.hi.pattern, r.f.b.lo[0], r.f.c.hi.pattern, r.f.c.lo[0]];
        export("fma", &Probe, &[], &inputs, &[r.y], &rows);
    }
}
