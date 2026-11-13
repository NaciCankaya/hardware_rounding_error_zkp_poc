//! FP32 multiply, and add of non-negative values, rounding to nearest even with gradual
//! underflow (IEEE-754 binary32), as numpy computes them on x86-64: the product of
//! `bf16_mul` (`poc/slices.py`), and the multiplies and adds of RMSNorm (the emulator's
//! `fp32_add`).
//!
//! Operands (`decode::eval_operand`): every pattern. Its value is sig · 2^(B - 150), with
//! B = max(biased, 1) (255 for inf and NaN) and sig the 24-bit significand, with the leading
//! 1 only for a normal number; its class (`decode::ClassCols`) tells inf and NaN (B = 255)
//! and a zero significand apart. B is the biased exponent below.
//!
//! Rounding (`eval_round`): an exact magnitude P with its last kept bit at sh is split as
//! P = sig · 2^sh + rem, 0 <= rem < 2^sh, sig in [2^23, 2^24) for a result with the leading 1
//! (`lead`), else below 2^23 (a subnormal result, or 0). The epilogue's carry trick, scaled
//! by 2, decides the rounding:
//!     2·rem + lsb + 2^sh - 1 = up · 2^(sh+1) + rest,   0 <= rest < 2^(sh+1),
//! so up = 1 iff 2·rem + lsb > 2^sh, i.e. rem > half, or rem = half and sig is odd. The
//! pattern `e · 2^23 + sig + up`, e = biased - 1 for a normal result and 0 for a subnormal
//! one, carries into the exponent if sig + up = 2^24, which is the renormalisation, and
//! makes a subnormal that rounds up to 2^23 the smallest normal number.
//!
//! Multiply (`eval_mul`), every pair of patterns but two NaNs, whose result numpy takes from
//! the first operand in some code paths and from the second in others (out of scope):
//!   * a NaN operand: the result is that operand with its quiet bit (bit 22) set; inf · ±0:
//!     the default NaN 0xFFC00000; inf times anything else: ±inf. The operands' classes fix
//!     the flags `nan_a`, `nan_b`, `invalid` and `fin` (both finite), and with
//!     inf = 1 - fin - nan_a - nan_b - invalid exactly one of the five is 1 and picks the
//!     result (two NaNs would make inf = -1, which no output satisfies either);
//!   * finite operands: P = sig_a · sig_b < 2^48, the product is P · 2^(Ba + Bb - 300). Its
//!     last place is 2^-149 or the 24th bit of P, whichever is higher, so the rounding
//!     drops s = max(lead - 23, 151 - Ba - Bb) bits (lead: P's leading bit), and
//!     e = s + Ba + Bb - 151. A normal result (`normal`: sig in [2^23, 2^24), which pins s)
//!     needs e >= 0, i.e. lead - 23 >= 151 - Ba - Bb; a subnormal one (`sub`: e = 0, so
//!     s = 151 - Ba - Bb) needs sig < 2^23, i.e. lead - 23 < 151 - Ba - Bb. The two exclude
//!     each other. For s >= 49, P < 2^(s-1) rounds to 0, as it does at s = 49, where s is
//!     capped (`capped`; up to s = 54 either may be taken, both give 0). e >= 254
//!     overflows to ±inf (`of`), and so does e = 253 with sig + up = 2^24, by the carry
//!     into the pattern of inf. The sign is sign_a ^ sign_b, for 0 as well.
//!   * s up to 49 does not fit `Pow2`: the rounding is of X = P at t = s < 32, or of
//!     X = 2 · (P >> 24) + sticky at t = s - 23 >= 2 (`folded`), with sticky = 1 iff
//!     P mod 2^24 != 0. P's round bit (s - 1 >= 24) is bit t - 1 of X, and P's bits below
//!     it are 0 iff X's are, so both round P alike; the prover may take either where both
//!     apply (25 <= s <= 31).
//!
//! Add (`eval_add`) of non-negative values, +0, subnormal, normal or +inf (NaN is out of
//! scope): +inf counts as 2^128 (B = 255, sig = 2^23), whose sums overflow to +inf. With d
//! the exponent difference, P = sig_big · 2^d + sig_small, so sh = d + carry with carry = 1
//! iff P >= 2^(24 + d), and the result's biased exponent is B_big + carry. For d >= 25 the
//! result is the big operand (the small one lies below half an ulp of it), so d is capped
//! at 26: P = sig_big · 2^26 + sig_small rounds to the same significand (there too
//! sig_small < 2^24 lies below half an ulp, 2^25, without a carry). Operands below 2^-126
//! (B = 1, d = 0) sum exactly: P < 2^25, and for
//! P < 2^23 (`low`) sh = 0 and the sum is the subnormal P. A biased exponent of 255 or more
//! is +inf (`of`).
//!
//! Every case's bound on the exponent is range-checked in one limb: the exponents are
//! integers in (-2^10, 2^10), so the checks hold over the integers, and the bounds of the
//! cases exclude each other: a prover cannot choose another case than the reference's.
//!
//! Values are range-checked as 16-bit limbs (`range.rs`), below 2^32 (two limbs) unless
//! stated otherwise; that is enough for no equation to wrap around modulo p.

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::decode::{self, OperandCols, OutOfScope};
use crate::gadgets::fill::{fe, nonzero};
use crate::gadgets::{is_nonzero, not, xor};
use crate::range::{self, checked_value, num_limbs, range_check};
use crate::table::lookup_pow2;

/// rem, rest and their slacks: below 2^32.
pub const WIDE_BITS: usize = 32;
/// (sig mod 2^23) >> 1: 22 bits.
pub const HALF_SIG_BITS: usize = 22;
/// Differences of exponents to their bounds: one limb.
pub const EXP_DIFF_BITS: usize = 16;
/// The largest e (biased - 1 before the rounding carry) that does not overflow.
pub const E_MAX: u64 = 253;
/// The cap of the exponent difference of an add.
pub const SHIFT_CAP: u64 = 26;
/// A multiply's shift s at the last place 2^-149 is this minus Ba + Bb.
pub const SUB_SHIFT: u64 = 151;
/// The cap of a multiply's shift: P < 2^48 rounds to 0 at it.
pub const MUL_CAP: u64 = 49;
/// The low bits of P that a folded multiply's rounding takes as one sticky bit.
pub const FOLD_BITS: usize = 24;
/// The smallest shift of a folded rounding: its round bit lies above the sticky bit.
pub const FOLD_MIN: u64 = 2;
/// The NaN operand's stored fraction below its quiet bit, in its high half: 6 bits.
pub const PAYLOAD_BITS: usize = 6;
/// The default NaN of an invalid operation (x86).
pub const DEFAULT_NAN: u32 = 0xFFC0_0000;
/// The pattern of +inf.
pub const INF: u32 = 0x7F80_0000;
/// The quiet bit of an FP32 NaN.
pub const QUIET: u32 = 1 << 22;

/// Rounding of an exact magnitude P to its kept bits.
#[repr(C)]
pub struct RoundCols<T> {
    /// (sig mod 2^23) >> 1 for sig = floor(P / 2^sh), in 16-bit limbs (22 bits). **Proof
    /// helper**: pins sig to [2^23, 2^24) with the leading 1, else to [0, 2^23).
    pub half: [T; num_limbs(HALF_SIG_BITS)],
    /// sig & 1. **Reference value** (Python `sig & 1`).
    pub lsb: T,
    /// P mod 2^sh, in 16-bit limbs. **Reference value** (Python `rem`).
    pub rem: [T; num_limbs(WIDE_BITS)],
    /// 2^sh - 1 - rem. **Proof helper**: proves rem < 2^sh.
    pub rem_slack: [T; num_limbs(WIDE_BITS)],
    /// 1 iff sig is rounded up. **Reference value** (Python's
    /// `rem > half or (rem == half and sig & 1)`).
    pub up: T,
    /// (2·rem + lsb + 2^sh - 1) mod 2^(sh+1). **Proof helper**.
    pub rest: [T; num_limbs(WIDE_BITS)],
    /// 2^(sh+1) - 1 - rest. **Proof helper**: proves rest < 2^(sh+1).
    pub rest_slack: [T; num_limbs(WIDE_BITS)],
}

/// The significand of P rounded at sh, given pow = 2^sh <= 2^32 and lead = 1 iff the
/// result has its leading 1 at bit 23: returns sig + up, in [2^23, 2^24] if lead, else in
/// [0, 2^23].
///
/// No wrap-around: P < 2^56, sig · 2^sh + rem < 2^24 · 2^32 + 2^32, and
/// 2·rem + lsb + 2^sh - 1 < 2^34, all non-negative.
pub fn eval_round<AB: InteractionBuilder>(
    builder: &mut AB,
    c: &RoundCols<AB::Var>,
    p: AB::Expr,
    pow: AB::Expr,
    lead: AB::Expr,
) -> AB::Expr {
    // sig = P >> sh in [2^23, 2^24) (lead) or [0, 2^23), rem = P mod 2^sh
    builder.assert_bool(c.lsb);
    let half = checked_value::<AB>(builder, &c.half, HALF_SIG_BITS);
    let sig = lead * AB::Expr::from_u64(1 << 23) + half * AB::Expr::TWO + c.lsb;
    let rem = checked_value::<AB>(builder, &c.rem, WIDE_BITS);
    builder.assert_eq(p, sig.clone() * pow.clone() + rem.clone());
    range_check::<AB>(builder, pow.clone() - AB::Expr::ONE - rem.clone(), &c.rem_slack, WIDE_BITS);

    // up = rem > half or (rem == half and sig & 1)
    builder.assert_bool(c.up);
    let rest = checked_value::<AB>(builder, &c.rest, WIDE_BITS);
    builder.assert_eq(
        rem * AB::Expr::TWO + c.lsb + pow.clone() - AB::Expr::ONE,
        pow.clone() * AB::Expr::TWO * c.up + rest.clone(),
    );
    range_check::<AB>(builder, pow * AB::Expr::TWO - AB::Expr::ONE - rest, &c.rest_slack, WIDE_BITS);
    sig + c.up
}

/// `fp32_mul(a, b)`, every pair of patterns but two NaNs.
#[repr(C)]
pub struct MulCols<T> {
    /// The operand `a_bits`.
    pub a: OperandCols<T>,
    /// The operand `b_bits`.
    pub b: OperandCols<T>,
    /// 1 iff a is NaN. **Proof helper**.
    pub nan_a: T,
    /// 1 iff b is NaN. **Proof helper**.
    pub nan_b: T,
    /// 1 iff both operands are finite. **Proof helper**.
    pub fin: T,
    /// 1 iff one operand is ±inf and the other ±0: the default NaN. **Proof helper**.
    pub invalid: T,
    /// The NaN operand's quiet bit (bit 22), unused without one. **Proof helper**.
    pub quiet: T,
    /// The NaN operand's bits 16..22, one limb (6 bits). **Proof helper**.
    pub payload: [T; 1],
    /// P >> 24 for P = sig_a · sig_b (0 unless both operands are finite), two limbs (24
    /// bits). **Reference value** (with `p_lo`, Python `ma * mb`).
    pub p_hi: [T; 2],
    /// P mod 2^24, two limbs (24 bits).
    pub p_lo: [T; 2],
    /// 1 iff P mod 2^24 != 0. **Proof helper**.
    pub sticky: T,
    /// 1 / (P mod 2^24), or anything if it is 0. **Proof helper** for `sticky`.
    pub sticky_inv: T,
    /// 1 iff P != 0. **Proof helper** (Python's `ma == 0 or mb == 0`).
    pub nz: T,
    /// 1 iff P != 0 and the result is subnormal or 0: its last place is 2^-149. **Proof
    /// helper**.
    pub sub: T,
    /// 1 iff `sub` with 151 - Ba - Bb >= 49, and s = 49. **Proof helper**.
    pub capped: T,
    /// 151 - Ba - Bb - 49 if capped, else 0; one limb. **Proof helper**.
    pub cap_slack: [T; 1],
    /// 1 iff the rounding is of X = 2 · (P >> 24) + sticky at t = s - 23. **Proof helper**.
    pub folded: T,
    /// t - 2 if folded, else 0; one limb. **Proof helper**.
    pub fold_slack: [T; 1],
    /// t, the rounding's shift of X. **Proof helper**.
    pub shift: T,
    /// 2^t. **Proof helper**.
    pub pow: T,
    pub round: RoundCols<T>,
    /// 1 iff the result overflows: normal with e >= 254. **Proof helper**.
    pub of: T,
    /// e for a normal result, e - 254 if it overflows, else 0; one limb. **Proof helper**:
    /// proves e >= 0 or e >= 254.
    pub biased_min: [T; 1],
    /// 253 - e for a normal result that does not overflow, else 0; one limb. **Proof
    /// helper**: proves e <= 253.
    pub biased_max: [T; 1],
    /// The result pattern. **Reference value** (Python `fp32_mul`'s return value).
    pub out: T,
}

/// Python `fp32_mul(a_bits, b_bits)`. Returns the two operand patterns and the result
/// pattern (the column `out`).
///
/// No wrap-around: P = (P >> 24) · 2^24 + P mod 2^24 < 2^48 and fin · sig_a · sig_b < 2^48;
/// X < 2^48 and 2^t <= 2^31 for the rounding; e lies in (-2^8, 2^9).
pub fn eval_mul<AB: InteractionBuilder>(builder: &mut AB, c: &MulCols<AB::Var>) -> (AB::Expr, AB::Expr, AB::Expr) {
    // sa, ea, ma = decode(a_bits); sb, eb, mb = decode(b_bits), every pattern
    let (a_bits, a) = decode::eval_operand::<AB>(builder, &c.a);
    let (b_bits, b) = decode::eval_operand::<AB>(builder, &c.b);
    let (ca, cb) = (&c.a.class, &c.b.class);

    // NaN: not finite, a non-zero fraction; inf: not finite, fraction 0; zero: finite, sig 0
    builder.assert_eq(c.nan_a, not::<AB>(ca.fin) * ca.snz);
    builder.assert_eq(c.nan_b, not::<AB>(cb.fin) * cb.snz);
    builder.assert_zero(AB::Expr::from(c.nan_a) * c.nan_b);
    let inf_a = not::<AB>(ca.fin) - c.nan_a;
    let inf_b = not::<AB>(cb.fin) - c.nan_b;
    let zero_a = AB::Expr::from(ca.fin) * not::<AB>(ca.snz);
    let zero_b = AB::Expr::from(cb.fin) * not::<AB>(cb.snz);
    builder.assert_eq(c.invalid, inf_a.clone() * zero_b + zero_a * inf_b.clone());
    builder.assert_eq(c.fin, AB::Expr::from(ca.fin) * cb.fin);
    // the result is ±inf: an infinite operand, no NaN, not invalid
    let inf = AB::Expr::ONE - c.fin - c.nan_a - c.nan_b - c.invalid;

    // the NaN operand's bits 16..23: quiet bit and payload
    builder.assert_bool(c.quiet);
    let payload = checked_value::<AB>(builder, &c.payload, PAYLOAD_BITS);
    let mant = AB::Expr::from_u64(1 << PAYLOAD_BITS) * c.quiet + payload;
    builder.when(c.nan_a).assert_eq(c.a.hi.sig, mant.clone());
    builder.when(c.nan_b).assert_eq(c.b.hi.sig, mant);

    // P = ma * mb of finite operands, and its low 24 bits as one sticky bit
    let p_hi = checked_value::<AB>(builder, &c.p_hi, FOLD_BITS);
    let p_lo = checked_value::<AB>(builder, &c.p_lo, FOLD_BITS);
    let p = p_hi.clone() * AB::Expr::from_u64(1 << FOLD_BITS) + p_lo.clone();
    builder.assert_eq(p.clone(), a.sig * b.sig * c.fin);
    is_nonzero::<AB>(builder, p_lo, c.sticky, c.sticky_inv);
    builder.assert_eq(c.nz, AB::Expr::from(c.fin) * ca.snz * cb.snz);

    // the case: normal, sub (capped or not), or a zero product
    builder.assert_bool(c.sub);
    builder.assert_bool(c.capped);
    builder.assert_bool(c.folded);
    let normal = AB::Expr::from(c.nz) - c.sub;
    builder.assert_bool(normal.clone());
    builder.when(c.capped).assert_one(c.sub);

    // s = t + 23 · folded and e = s + Ba + Bb - 151
    let s = AB::Expr::from(c.shift) + AB::Expr::from_u64(FOLD_BITS as u64 - 1) * c.folded;
    let below = AB::Expr::from_u64(SUB_SHIFT) - c.a.hi.biased - c.b.hi.biased;
    let e = s.clone() - below.clone();
    // sub: s = 151 - Ba - Bb, or capped: s = 49 <= 151 - Ba - Bb
    builder.assert_zero((AB::Expr::from(c.sub) - c.capped) * e.clone());
    builder.when(c.capped).assert_eq(s, AB::Expr::from_u64(MUL_CAP));
    range_check::<AB>(builder, (below - AB::Expr::from_u64(MUL_CAP)) * c.capped, &c.cap_slack, EXP_DIFF_BITS);

    // round X = P (t = s) or X = 2 · (P >> 24) + sticky (t = s - 23 >= 2), with pow = 2^t
    lookup_pow2::<AB>(builder, c.shift.into(), c.pow.into(), AB::Expr::ZERO);
    range_check::<AB>(builder, (AB::Expr::from(c.shift) - AB::Expr::from_u64(FOLD_MIN)) * c.folded, &c.fold_slack, EXP_DIFF_BITS);
    let x = p.clone() + (p_hi * AB::Expr::TWO + c.sticky - p) * c.folded;
    let sig = eval_round::<AB>(builder, &c.round, x, c.pow.into(), normal.clone());

    // normal: 0 <= e <= 253, or e >= 254 (of)
    builder.assert_bool(c.of);
    builder.assert_zero(AB::Expr::from(c.of) * (AB::Expr::ONE - normal.clone()));
    let kept = normal - c.of;
    let low = kept.clone() * e.clone() + AB::Expr::from(c.of) * (e.clone() - AB::Expr::from_u64(E_MAX + 1));
    range_check::<AB>(builder, low, &c.biased_min, EXP_DIFF_BITS);
    range_check::<AB>(builder, kept.clone() * (AB::Expr::from_u64(E_MAX) - e.clone()), &c.biased_max, EXP_DIFF_BITS);

    // the result: e · 2^23 + sig + up, ±inf, the default NaN, or the quiet NaN operand
    let sign = xor::<AB>(a.sign, b.sign) * AB::Expr::from_u64(1 << 31);
    let mag = kept * e * AB::Expr::from_u64(1 << 23) + not::<AB>(c.of) * sig + AB::Expr::from(c.of) * AB::Expr::from_u32(INF);
    builder.when(c.fin).assert_eq(c.out, sign.clone() + mag);
    builder.when(inf).assert_eq(c.out, sign + AB::Expr::from_u32(INF));
    builder.when(c.invalid).assert_eq(c.out, AB::Expr::from_u32(DEFAULT_NAN));
    let quieted = |bits: AB::Expr| bits + not::<AB>(c.quiet) * AB::Expr::from_u32(QUIET);
    builder.when(c.nan_a).assert_eq(c.out, quieted(a_bits.clone()));
    builder.when(c.nan_b).assert_eq(c.out, quieted(b_bits.clone()));
    (a_bits, b_bits, c.out.into())
}

/// `fp32_add(a, b)` of non-negative a and b.
#[repr(C)]
pub struct AddCols<T> {
    /// The operand `a_bits`.
    pub a: OperandCols<T>,
    /// The operand `b_bits`.
    pub b: OperandCols<T>,
    /// 1 iff b is the big operand (its exponent is larger; either if they are equal).
    /// **Proof helper**.
    pub swap: T,
    /// min(d, 26) for d = the big operand's biased exponent minus the small one's.
    /// **Proof helper** (Python `ea - e` or `eb - e`).
    pub shift: T,
    /// 1 iff shift = 26 <= d. **Proof helper**.
    pub capped: T,
    /// d - 26 if capped, else 0; one limb. **Proof helper**: proves d >= 26.
    pub cap_slack: [T; 1],
    /// 2^shift. **Proof helper**.
    pub pow: T,
    /// 1 iff the exact sum's leading bit lies one above the big operand's. **Proof helper**.
    pub carry: T,
    /// 1 iff a or b is non-zero. **Proof helper** (Python's `mb == 0`, `ma == 0`).
    pub nz: T,
    /// 1 iff the sum is subnormal: both operands below 2^-126 and P < 2^23. **Proof
    /// helper**.
    pub low: T,
    pub round: RoundCols<T>,
    /// 1 iff the sum overflows to +inf: biased exponent >= 255. **Proof helper**.
    pub of: T,
    /// biased - 255 if the sum overflows, else 254 - biased for the big operand's biased
    /// exponent + carry, 0 for a zero sum; one limb. **Proof helper**.
    pub biased_max: [T; 1],
    /// The result pattern. **Reference value** (Python `fp32_add`'s return value).
    pub out: T,
}

/// Python `fp32_add(a_bits, b_bits)` for non-negative operands, none NaN. Returns the two
/// operand patterns; the result pattern is the column `out`.
///
/// No wrap-around: P = sig_big · 2^shift + sig_small < 2^24 · 2^31 + 2^24.
pub fn eval_add<AB: InteractionBuilder>(builder: &mut AB, c: &AddCols<AB::Var>) -> (AB::Expr, AB::Expr) {
    let (a_bits, a) = decode::eval_operand::<AB>(builder, &c.a);
    let (b_bits, b) = decode::eval_operand::<AB>(builder, &c.b);
    builder.assert_zero(a.sign);
    builder.assert_zero(b.sign);
    // no NaN: B = 255 has fraction 0, +inf, which counts as 2^128
    let (ca, cb) = (&c.a.class, &c.b.class);
    builder.assert_zero(not::<AB>(ca.fin) * ca.snz);
    builder.assert_zero(not::<AB>(cb.fin) * cb.snz);
    let sig_a = a.sig + not::<AB>(ca.fin) * AB::Expr::from_u64(1 << 23);
    let sig_b = b.sig + not::<AB>(cb.fin) * AB::Expr::from_u64(1 << 23);

    // the big operand and the small one
    builder.assert_bool(c.swap);
    let pick = |x: AB::Expr, y: AB::Expr| x.clone() + (y - x) * c.swap;
    let big_biased = pick(c.a.hi.biased.into(), c.b.hi.biased.into());
    let big_sig = pick(sig_a.clone(), sig_b.clone());
    let small_biased = AB::Expr::from(c.a.hi.biased) + c.b.hi.biased - big_biased.clone();
    let small_sig = sig_a + sig_b - big_sig.clone();

    // shift = min(d, 26) for d = big - small >= 0, and pow = 2^shift
    let d = big_biased.clone() - small_biased;
    builder.assert_bool(c.capped);
    builder.when(not::<AB>(c.capped)).assert_eq(c.shift, d.clone());
    builder.when(c.capped).assert_eq(c.shift, AB::Expr::from_u64(SHIFT_CAP));
    range_check::<AB>(builder, (d - AB::Expr::from_u64(SHIFT_CAP)) * c.capped, &c.cap_slack, EXP_DIFF_BITS);
    lookup_pow2::<AB>(builder, c.shift.into(), c.pow.into(), AB::Expr::ZERO);

    // if mb == 0: return a_bits; if ma == 0: return b_bits (a zero is the small operand)
    let nz_a = AB::Expr::from(ca.snz) + not::<AB>(ca.fin);
    let nz_b = AB::Expr::from(cb.snz) + not::<AB>(cb.fin);
    builder.assert_eq(c.nz, nz_a.clone() + nz_b.clone() - nz_a * nz_b);

    // round P = (ma << (ea - e)) + (mb << (eb - e)) at d + carry, or exactly (low)
    builder.assert_bool(c.carry);
    builder.assert_bool(c.low);
    let lead = AB::Expr::from(c.nz) - c.low;
    builder.assert_bool(lead.clone());
    let p = big_sig * c.pow + small_sig;
    let pow = AB::Expr::from(c.pow) * (AB::Expr::ONE + c.carry);
    let sig = eval_round::<AB>(builder, &c.round, p, pow, lead.clone());
    let biased = big_biased + c.carry;
    // low: both operands below 2^-126 (biased 1, so d = 0) and no carry: sig = P < 2^23
    builder.when(c.low).assert_one(biased.clone());

    // biased <= 254, or biased >= 255 (of): +inf
    builder.assert_bool(c.of);
    builder.assert_zero(AB::Expr::from(c.of) * (AB::Expr::ONE - lead.clone()));
    let kept = lead - c.of;
    let bound = kept.clone() * (AB::Expr::from_u64(E_MAX + 1) - biased.clone()) + AB::Expr::from(c.of) * (biased.clone() - AB::Expr::from_u64(E_MAX + 2));
    range_check::<AB>(builder, bound, &c.biased_max, EXP_DIFF_BITS);
    let out = kept * (biased - AB::Expr::ONE) * AB::Expr::from_u64(1 << 23) + not::<AB>(c.of) * sig + AB::Expr::from(c.of) * AB::Expr::from_u32(INF);
    builder.assert_eq(c.out, out);
    (a_bits, b_bits)
}

// ---------------------------------------------------------------- witness

/// Fills the columns for P rounded at sh (P = 0 allowed), with sig = P >> sh below 2^24,
/// and returns sig + up.
pub fn fill_round<F: Field>(c: &mut RoundCols<F>, p: u64, sh: u32) -> u64 {
    let pow = 1u64 << sh;
    let (sig, rem) = (p >> sh, p & (pow - 1));
    debug_assert!(sig < 1 << 24);
    let lsb = sig & 1;
    let t = 2 * rem + lsb + pow - 1;
    let up = t >> (sh + 1);
    let rest = t & (2 * pow - 1);
    range::fill(&mut c.half, ((sig & 0x7F_FFFF) >> 1) as i64);
    c.lsb = F::from_u64(lsb);
    range::fill(&mut c.rem, rem as i64);
    range::fill(&mut c.rem_slack, (pow - 1 - rem) as i64);
    c.up = F::from_u64(up);
    range::fill(&mut c.rest, rest as i64);
    range::fill(&mut c.rest_slack, (2 * pow - 1 - rest) as i64);
    sig + up
}

/// Fills the columns and returns `fp32_mul(a_bits, b_bits)`; two NaN operands are out of
/// scope.
pub fn fill_mul<F: Field>(c: &mut MulCols<F>, a_bits: u32, b_bits: u32) -> Result<u32, OutOfScope> {
    let (sa, ba, ma) = decode::fill_operand(&mut c.a, a_bits);
    let (sb, bb, mb) = decode::fill_operand(&mut c.b, b_bits);
    let (nan_a, nan_b) = (ba == 255 && ma != 0, bb == 255 && mb != 0);
    if nan_a && nan_b {
        return Err(OutOfScope(format!("two NaN operands {a_bits:#010x} · {b_bits:#010x}: numpy's result depends on its code path")));
    }
    let (inf_a, inf_b) = (ba == 255 && ma == 0, bb == 255 && mb == 0);
    let (zero_a, zero_b) = (ba != 255 && ma == 0, bb != 255 && mb == 0);
    let fin = ba != 255 && bb != 255;
    let invalid = (inf_a && zero_b) || (zero_a && inf_b);
    c.nan_a = F::from_bool(nan_a);
    c.nan_b = F::from_bool(nan_b);
    c.fin = F::from_bool(fin);
    c.invalid = F::from_bool(invalid);
    // the NaN operand's quiet bit and payload, in its high half
    let mant = if nan_a { a_bits >> 16 } else if nan_b { b_bits >> 16 } else { 0 } & 0x7F;
    c.quiet = F::from_u32(mant >> PAYLOAD_BITS);
    range::fill(&mut c.payload, i64::from(mant & 0x3F));

    let p = if fin { (ma * mb) as u64 } else { 0 };
    let (p_hi, p_lo) = (p >> FOLD_BITS, p & ((1 << FOLD_BITS) - 1));
    range::fill(&mut c.p_hi, p_hi as i64);
    range::fill(&mut c.p_lo, p_lo as i64);
    (c.sticky, c.sticky_inv) = nonzero(p_lo as i64);
    c.nz = F::from_bool(p != 0);

    // s = max(lead - 23, 151 - Ba - Bb), capped at 49
    let below = SUB_SHIFT as i64 - ba - bb;
    let lead = 63 - i64::from(p.leading_zeros());
    let sub = p != 0 && lead - 23 < below;
    let s = if p == 0 { 0 } else if sub { below.min(MUL_CAP as i64) } else { lead - 23 };
    let capped = sub && below >= MUL_CAP as i64;
    let folded = s > FOLD_BITS as i64;
    let t = if folded { s - (FOLD_BITS as i64 - 1) } else { s };
    let x = if folded { 2 * p_hi + u64::from(p_lo != 0) } else { p };
    c.sub = F::from_bool(sub);
    c.capped = F::from_bool(capped);
    range::fill(&mut c.cap_slack, if capped { below - MUL_CAP as i64 } else { 0 });
    c.folded = F::from_bool(folded);
    range::fill(&mut c.fold_slack, if folded { t - FOLD_MIN as i64 } else { 0 });
    c.shift = F::from_i64(t);
    c.pow = fe(1 << t);
    let sig = fill_round(&mut c.round, x, t as u32);

    let normal = p != 0 && !sub;
    let e = s - below;
    let of = normal && e > E_MAX as i64;
    c.of = F::from_bool(of);
    let (low, high) = match (normal, of) {
        (_, true) => (e - E_MAX as i64 - 1, 0),
        (true, _) => (e, E_MAX as i64 - e),
        _ => (0, 0),
    };
    range::fill(&mut c.biased_min, low);
    range::fill(&mut c.biased_max, high);

    let sign = ((sa ^ sb) as u32) << 31;
    let out = if nan_a {
        a_bits | QUIET
    } else if nan_b {
        b_bits | QUIET
    } else if invalid {
        DEFAULT_NAN
    } else if !fin || of {
        sign | INF
    } else if normal {
        sign | (((e as u32) << 23) + sig as u32)
    } else {
        sign | sig as u32
    };
    c.out = F::from_u32(out);
    Ok(out)
}

/// Fills the columns and returns `fp32_add(a_bits, b_bits)` for non-negative operands; NaN
/// is out of scope.
pub fn fill_add<F: Field>(c: &mut AddCols<F>, a_bits: u32, b_bits: u32) -> Result<u32, OutOfScope> {
    let (sa, ba, ma) = decode::fill_operand(&mut c.a, a_bits);
    let (sb, bb, mb) = decode::fill_operand(&mut c.b, b_bits);
    assert!(sa == 0 && sb == 0, "fp32_add takes non-negative values: {a_bits:#010x}, {b_bits:#010x}");
    if (ba == 255 && ma != 0) || (bb == 255 && mb != 0) {
        return Err(OutOfScope(format!("NaN operand of fp32_add: {a_bits:#010x}, {b_bits:#010x}")));
    }
    // +inf counts as 2^128
    let (ma, mb) = (if ba == 255 { 1 << 23 } else { ma }, if bb == 255 { 1 << 23 } else { mb });
    let swap = bb > ba;
    let ((big_biased, big_sig), (small_biased, small_sig)) = if swap { ((bb, mb), (ba, ma)) } else { ((ba, ma), (bb, mb)) };
    let d = big_biased - small_biased;
    let capped = d >= SHIFT_CAP as i64;
    let shift = d.min(SHIFT_CAP as i64) as u32;
    let p = ((big_sig as u64) << shift) + small_sig as u64;
    // below 2^-126 both, the sum is exact: P < 2^23 is subnormal, else carries as above
    let low = p != 0 && p < 1 << 23;
    let carry = if low { 0 } else { (p >> (24 + shift)) as u32 };
    c.swap = F::from_bool(swap);
    c.shift = F::from_u32(shift);
    c.capped = F::from_bool(capped);
    range::fill(&mut c.cap_slack, if capped { d - SHIFT_CAP as i64 } else { 0 });
    c.pow = fe(1 << shift);
    c.carry = F::from_u32(carry);
    c.nz = F::from_bool(p != 0);
    c.low = F::from_bool(low);
    let sig = fill_round(&mut c.round, p, shift + carry);
    let biased = big_biased + i64::from(carry);
    let of = p != 0 && biased > E_MAX as i64 + 1;
    c.of = F::from_bool(of);
    let bound = match (p != 0 && !low, of) {
        (_, true) => biased - E_MAX as i64 - 2,
        (true, _) => E_MAX as i64 + 1 - biased,
        _ => 0,
    };
    range::fill(&mut c.biased_max, bound);
    let out = if of {
        INF
    } else if p != 0 && !low {
        (((biased - 1) as u32) << 23) + sig as u32
    } else {
        sig as u32
    };
    c.out = F::from_u32(out);
    Ok(out)
}
