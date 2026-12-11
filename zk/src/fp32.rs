//! FP32 multiply (`fp32_mul`), and add of non-negative values (`fp32_add`), rounding to
//! nearest even with gradual underflow (IEEE-754 binary32), as numpy computes them on
//! x86-64: the product of `bf16_mul` (`poc/slices.py`), and the multiplies and adds of
//! RMSNorm (the emulator's `fp32_add`).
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
//! cases exclude each other: a prover cannot choose another case than numpy's.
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
    /// sig & 1. **Reference value** (the last kept bit).
    pub lsb: T,
    /// P mod 2^sh, in 16-bit limbs. **Reference value** (the bits the rounding drops).
    pub rem: [T; num_limbs(WIDE_BITS)],
    /// 2^sh - 1 - rem. **Proof helper**: proves rem < 2^sh.
    pub rem_slack: [T; num_limbs(WIDE_BITS)],
    /// 1 iff sig is rounded up. **Reference value** (round to nearest even:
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
    /// bits). **Reference value** (with `p_lo`, `ma * mb` in `fill_mul`).
    pub p_hi: [T; 2],
    /// P mod 2^24, two limbs (24 bits).
    pub p_lo: [T; 2],
    /// 1 iff P mod 2^24 != 0. **Proof helper**.
    pub sticky: T,
    /// 1 / (P mod 2^24), or anything if it is 0. **Proof helper** for `sticky`.
    pub sticky_inv: T,
    /// 1 iff P != 0. **Proof helper**.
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
    /// The result pattern. **Reference value** (numpy's float32 product).
    pub out: T,
}

/// `fp32_mul(a_bits, b_bits)`. Returns the two operand patterns and the result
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
    /// **Proof helper**.
    pub shift: T,
    /// 1 iff shift = 26 <= d. **Proof helper**.
    pub capped: T,
    /// d - 26 if capped, else 0; one limb. **Proof helper**: proves d >= 26.
    pub cap_slack: [T; 1],
    /// 2^shift. **Proof helper**.
    pub pow: T,
    /// 1 iff the exact sum's leading bit lies one above the big operand's. **Proof helper**.
    pub carry: T,
    /// 1 iff a or b is non-zero. **Proof helper**.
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
    /// The result pattern. **Reference value** (what the emulator's `fp32_add` returns).
    pub out: T,
}

/// `fp32_add(a_bits, b_bits)` for non-negative operands, none NaN. Returns the two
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

    // round P = sig_big · 2^shift + sig_small at shift + carry, or exactly (low)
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

#[cfg(test)]
mod tests {
    //! A witness per constraint that holds every other one (`faults.rs`).
    //!
    //! A gadget's row is filled as its constraints derive it, column by column, from the
    //! operands and from what a prover claims in place of a derived value (`…Over`): one false
    //! value, and everything after it fitted to it. With no claim that is the gadget's `fill`.
    //! A constraint without such a witness follows from the others; its argument stands at the
    //! test. The operands' decoding has its own tests in `decode.rs`.

    use std::collections::BTreeSet;

    use p3_field::PrimeField64;

    use super::*;
    use crate::cols::view;
    use crate::faults::{Broken, Only, bit, breaks, cells, f, fi, flag, int, limbs, pow2, probe, trace, verdicts, wide};
    use crate::stark::Val;
    use crate::table::Table;

    const ZERO: Val = Val::ZERO;
    const ONE: Val = Val::ONE;
    // ------------------------------------------------------------ the rounding

    /// y = the significand of x rounded at pow, with its leading 1 if lead.
    #[repr(C)]
    struct RoundRow<T> {
        x: T,
        pow: T,
        lead: T,
        y: T,
        round: RoundCols<T>,
    }

    fn round_eval<AB: InteractionBuilder>(builder: &mut AB, r: &RoundRow<AB::Var>) {
        let y = eval_round::<AB>(builder, &r.round, r.x.into(), r.pow.into(), r.lead.into());
        builder.assert_eq(y, r.y);
    }

    probe!(RoundProbe, RoundRow, round_eval);

    /// What a prover claims of a rounding in place of a derived value.
    #[derive(Clone, Copy, Default)]
    struct RoundOver {
        /// sig = X >> sh below the leading bit, as (half, lsb); the remainder follows.
        sig: Option<(Val, Val)>,
        rem: Option<Val>,
        rem_slack: Option<Val>,
        up: Option<Val>,
        rest: Option<Val>,
        rest_slack: Option<Val>,
    }

    /// Fills the rounding of x at pow as the constraints derive it; returns sig + up.
    fn round_over(c: &mut RoundCols<Val>, x: Val, pow: Val, lead: Val, o: &RoundOver) -> Val {
        let floor = if int(pow) > 0 && int(x) >= 0 { int(x) / int(pow) } else { 0 };
        let low = floor - int(lead) * (1 << 23);
        let (half, lsb) = o.sig.unwrap_or((fi(low >> 1), fi(low & 1)));
        let sig = lead * f(1 << 23) + half.double() + lsb;
        let rem = o.rem.unwrap_or(x - sig * pow);
        let t = rem.double() + lsb + pow - ONE;
        let up = o.up.unwrap_or(bit(int(t) >= int(pow.double())));
        let rest = o.rest.unwrap_or(t - pow.double() * up);
        (c.half, c.lsb, c.rem, c.up, c.rest) = (limbs(half), lsb, limbs(rem), up, limbs(rest));
        c.rem_slack = limbs(o.rem_slack.unwrap_or(pow - ONE - rem));
        c.rest_slack = limbs(o.rest_slack.unwrap_or(pow.double() - ONE - rest));
        sig + up
    }

    /// The rounding of x at 2^sh; `lead` if not the true one.
    fn round_cheat(x: u64, sh: u32, lead: Option<Val>, o: RoundOver) -> Broken {
        breaks(
            &RoundProbe,
            &trace(|r: &mut RoundRow<Val>, cheat| {
                let (x, sh, lead, o) = if cheat { (x, sh, lead, o) } else { (0, 0, None, RoundOver::default()) };
                (r.x, r.pow, r.lead) = (f(x), f(1 << sh), lead.unwrap_or(f(x >> sh >> 23)));
                r.y = round_over(&mut r.round, r.x, r.pow, r.lead, &o);
            }),
        )
    }

    #[test]
    fn round_mirror_is_fill() {
        for (x, sh) in [(0xAB_CDEF_12_3456u64, 24u32), (0xAB_CDEF_92_3456, 24), (0xAB_CDEE_80_0000, 24), (0xAB_CDEF_80_0000, 24), (0xFF_FFFF, 0), (0x7F_FFFF, 0), (0, 0), (0x1FF_FFFF, 1), (0xFFFF_FFFF_FFFF, 24), (0x12_3456, 31)] {
            let (mut y, mut y_mirror) = (0, ZERO);
            let honest = cells(|c: &mut RoundCols<Val>| y = fill_round(c, x, sh));
            let mirror = cells(|c: &mut RoundCols<Val>| y_mirror = round_over(c, f(x), f(1 << sh), f(x >> sh >> 23), &RoundOver::default()));
            assert_eq!((honest, f(y)), (mirror, y_mirror), "{x:#x} >> {sh}");
            assert!(round_cheat(x, sh, None, RoundOver::default()).nothing());
        }
    }

    /// The rounding at 2^24 of X = sig · 2^24 + rem with a 24-bit sig: `down` has a remainder
    /// below half, `up` above it, `tie` exactly half under an even sig.
    #[test]
    fn every_constraint_of_the_rounding_is_needed() {
        use Only::*;
        let d = RoundOver::default();
        let (sh, pow) = (24u32, f(1 << 24));
        let (down, up, tie) = (0xAB_CDEF_12_3456u64, 0xAB_CDEF_92_3456u64, 0xAB_CDEE_80_0000u64);
        let fields = |x: u64, delta: i128| {
            let sig = (i128::from(x >> sh) + delta) as u64;
            (f((sig & 0x7F_FFFF) >> 1), f(sig & 1))
        };
        let ((_, lsb), (even, _)) = (fields(down, 0), fields(tie, 0));
        let rem = |x: u64| f(x & 0xFF_FFFF);
        let cheat = |x: u64, o: RoundOver| round_cheat(x, sh, None, o);
        let found = vec![
            // a "bit" of 2 with one less in the half: the same sig, and its tie rounds up
            ("lsb is a bit", Constraint, cheat(tie, RoundOver { sig: Some((even - ONE, Val::TWO)), ..d })),
            // sig = 2^23 taken without a leading 1: any exponent's result with one more bit
            ("the range of half", Range(1), round_cheat(1 << 47 | 0x12_3456, sh, Some(ZERO), d)),
            // a tie under an even sig, as the sig above with the remainder -2^23: rounded up
            ("the range of rem", Range(1), cheat(tie, RoundOver { sig: Some(fields(tie, 1)), ..d })),
            ("X = sig · 2^sh + rem", Constraint, cheat(down, RoundOver { rem: Some(rem(down) + ONE), ..d })),
            // the sig below with the remainder a whole place more
            ("rem < 2^sh", Range(1), cheat(down, RoundOver { sig: Some(fields(down, -1)), ..d })),
            ("the slack of rem", Constraint, cheat(down, RoundOver { rem_slack: Some(pow - rem(down)), ..d })),
            // up = 1 / 2^25: the rest is one less, the result no integer
            ("up is a bit", Constraint, cheat(down, RoundOver { up: Some(pow.double().inverse()), ..d })),
            // rounded up below half: the rest is negative
            ("the range of rest", Range(1), cheat(down, RoundOver { up: Some(ONE), ..d })),
            ("the rest", Constraint, cheat(down, RoundOver { rest: Some(rem(down).double() + lsb + pow), ..d })),
            // rounded down above half: the rest is two places wide
            ("rest < 2^(sh+1)", Range(1), cheat(up, RoundOver { up: Some(ZERO), ..d })),
            ("the slack of rest", Constraint, cheat(down, RoundOver { rest_slack: Some(pow - rem(down).double()), ..d })),
        ];
        // every constraint of `eval_round`; the probe's own (y) follows them
        assert_eq!(verdicts(&found, 0), (0..6).collect());
    }

    // ------------------------------------------------------------ the multiply

    fn mul_eval<AB: InteractionBuilder>(builder: &mut AB, c: &MulCols<AB::Var>) {
        eval_mul::<AB>(builder, c);
    }

    probe!(MulProbe, MulCols, mul_eval);

    /// What a prover claims of a multiply in place of a derived value.
    #[derive(Clone, Copy, Default)]
    struct MulOver {
        nan_a: Option<Val>,
        nan_b: Option<Val>,
        fin: Option<Val>,
        invalid: Option<Val>,
        quiet: Option<Val>,
        payload: Option<Val>,
        /// P >> 24; the low half follows.
        p_hi: Option<Val>,
        p_lo: Option<Val>,
        sticky: Option<Val>,
        nz: Option<Val>,
        sub: Option<Val>,
        capped: Option<Val>,
        cap_slack: Option<Val>,
        folded: Option<Val>,
        fold_slack: Option<Val>,
        shift: Option<Val>,
        pow: Option<Val>,
        round: RoundOver,
        of: Option<Val>,
        biased_min: Option<Val>,
        biased_max: Option<Val>,
        out: Option<Val>,
    }

    /// Fills a multiply as the constraints derive it.
    fn mul_over(c: &mut MulCols<Val>, a_bits: u32, b_bits: u32, o: &MulOver) {
        let (sa, ba, ma) = decode::fill_operand(&mut c.a, a_bits);
        let (sb, bb, mb) = decode::fill_operand(&mut c.b, b_bits);
        let (fin_a, snz_a, fin_b, snz_b) = (c.a.class.fin, c.a.class.snz, c.b.class.fin, c.b.class.snz);

        // the classes
        let nan_a = o.nan_a.unwrap_or((ONE - fin_a) * snz_a);
        let nan_b = o.nan_b.unwrap_or((ONE - fin_b) * snz_b);
        let (inf_a, inf_b) = (ONE - fin_a - nan_a, ONE - fin_b - nan_b);
        let (zero_a, zero_b) = (fin_a * (ONE - snz_a), fin_b * (ONE - snz_b));
        let invalid = o.invalid.unwrap_or(inf_a * zero_b + zero_a * inf_b);
        let fin = o.fin.unwrap_or(fin_a * fin_b);
        let inf = ONE - fin - nan_a - nan_b - invalid;

        // the NaN operand's quiet bit and payload
        let mant = if nan_a != ZERO { c.a.hi.sig } else if nan_b != ZERO { c.b.hi.sig } else { ZERO };
        let quiet = o.quiet.unwrap_or(f(mant.as_canonical_u64() >> PAYLOAD_BITS));
        let payload = o.payload.unwrap_or(mant - f(1 << PAYLOAD_BITS) * quiet);

        // P, its halves and the sticky bit
        let product = f(ma as u64) * f(mb as u64) * fin;
        let p_hi = o.p_hi.unwrap_or(fi(int(product) >> FOLD_BITS));
        let p_lo = o.p_lo.unwrap_or(product - p_hi * f(1 << FOLD_BITS));
        let p = p_hi * f(1 << FOLD_BITS) + p_lo;
        let (sticky, sticky_inv) = flag(p_lo, o.sticky);
        let nz = o.nz.unwrap_or(fin * snz_a * snz_b);

        // the case: s = max(lead - 23, 151 - Ba - Bb), capped at 49
        let below = SUB_SHIFT as i64 - ba - bb;
        let exact = u64::try_from(int(product)).unwrap_or(0);
        let lead = 63 - i64::from(exact.leading_zeros());
        let is_sub = exact != 0 && lead - 23 < below;
        let s = if exact == 0 { 0 } else if is_sub { below.min(MUL_CAP as i64) } else { lead - 23 };
        let sub = o.sub.unwrap_or(bit(is_sub));
        let capped = o.capped.unwrap_or(bit(is_sub && below >= MUL_CAP as i64));
        let folded = o.folded.unwrap_or(bit(s > FOLD_BITS as i64));
        let shift = o.shift.unwrap_or(fi(i128::from(if s > FOLD_BITS as i64 { s - (FOLD_BITS as i64 - 1) } else { s })));
        let below = fi(i128::from(below));
        let e = shift + f(FOLD_BITS as u64 - 1) * folded - below;
        let cap_slack = o.cap_slack.unwrap_or((below - f(MUL_CAP)) * capped);
        let pow = o.pow.unwrap_or(pow2(shift));
        let fold_slack = o.fold_slack.unwrap_or((shift - f(FOLD_MIN)) * folded);

        // the rounding of X
        let x = p + (p_hi.double() + sticky - p) * folded;
        let normal = nz - sub;
        let sig = round_over(&mut c.round, x, pow, normal, &o.round);

        // the exponent's bounds and the result
        let of = o.of.unwrap_or(bit(normal == ONE && int(e) > E_MAX as i128));
        let kept = normal - of;
        let biased_min = o.biased_min.unwrap_or(kept * e + of * (e - f(E_MAX + 1)));
        let biased_max = o.biased_max.unwrap_or(kept * (f(E_MAX) - e));
        let sign = f(((sa ^ sb) as u64) << 31);
        let mag = kept * e * f(1 << 23) + (ONE - of) * sig + of * f(u64::from(INF));
        let quieted = |bits: u32| f(u64::from(bits)) + (ONE - quiet) * f(u64::from(QUIET));
        let out = o.out.unwrap_or(if fin != ZERO {
            sign + mag
        } else if inf != ZERO {
            sign + f(u64::from(INF))
        } else if invalid != ZERO {
            f(u64::from(DEFAULT_NAN))
        } else if nan_a != ZERO {
            quieted(a_bits)
        } else {
            quieted(b_bits)
        });

        (c.nan_a, c.nan_b, c.fin, c.invalid, c.quiet, c.payload) = (nan_a, nan_b, fin, invalid, quiet, limbs(payload));
        (c.p_hi, c.p_lo, c.sticky, c.sticky_inv, c.nz) = (limbs(p_hi), limbs(p_lo), sticky, sticky_inv, nz);
        (c.sub, c.capped, c.cap_slack, c.folded, c.fold_slack) = (sub, capped, limbs(cap_slack), folded, limbs(fold_slack));
        (c.shift, c.pow, c.of, c.biased_min, c.biased_max, c.out) = (shift, pow, of, limbs(biased_min), limbs(biased_max), out);
    }

    fn mul_cheat((a, b): (u32, u32), o: MulOver) -> Broken {
        breaks(
            &MulProbe,
            &trace(|c: &mut MulCols<Val>, cheat| {
                let (a, b, o) = if cheat { (a, b, o) } else { (0, 0, MulOver::default()) };
                mul_over(c, a, b, &o);
            }),
        )
    }

    /// The honest multiply's value of a column.
    fn mul_was((a, b): (u32, u32), col: fn(&MulCols<Val>) -> Val) -> Val {
        col(view(&cells(|c: &mut MulCols<Val>| {
            mul_over(c, a, b, &MulOver::default());
        })))
    }

    // Operand pairs of the multiply, by the case of their product.
    /// Normal, e = 127.
    const NORMAL: (u32, u32) = (0x3FC1_2345, 0x4023_4567);
    /// Subnormal, rounded at s = 151 - Ba - Bb = 26: folded, t = 3.
    const SUB: (u32, u32) = (0x0081_2345, 0x3E23_4567);
    /// The same place, P's low half 0 and X a tie under an even sig.
    const SUB_TIE: (u32, u32) = (0x0080_0000, 0x3E20_0004);
    /// Subnormal, rounded at s = 24: not folded.
    const SUB_24: (u32, u32) = (0x0080_0001, 0x3F00_0001);
    /// Subnormal with 151 - Ba - Bb = 49, the cap itself.
    const AT_CAP: (u32, u32) = (0x0081_2345, 0x32A3_4567);
    /// 151 - Ba - Bb = 149: capped, rounds to 0.
    const CAPPED: (u32, u32) = (0x0001_2345, 0x0081_2345);
    const ZERO_P: (u32, u32) = (0, 0x4023_4567);
    /// A zero product with 151 - Ba - Bb = 49.
    const ZERO_AT_CAP: (u32, u32) = (0, 0x32A3_4567);
    const OVERFLOW: (u32, u32) = (0x7F01_2345, 0x7F01_2345);
    const INF_P: (u32, u32) = (0x7F80_0000, 0x4023_4567);
    const INVALID: (u32, u32) = (0x7F80_0000, 0);
    /// A signalling NaN (the top bits of its fraction 0x21) and a quiet one (0x61).
    const SNAN: (u32, u32) = (0x7FA1_2345, 0x4023_4567);
    const QNAN: (u32, u32) = (0x7FE1_2345, 0x4023_4567);

    fn swapped((a, b): (u32, u32)) -> (u32, u32) {
        (b, a)
    }

    #[test]
    fn mul_mirror_is_fill() {
        let pairs = [NORMAL, SUB, SUB_TIE, SUB_24, AT_CAP, CAPPED, ZERO_P, ZERO_AT_CAP, OVERFLOW, INF_P, INVALID, SNAN, QNAN, (0, 0), (0x8000_0000, 0x3F80_0000), (0xBFC1_2345, 0x4023_4567), (0x7F7F_FFFF, 0x3F80_0001), (0x0000_0064, 0x7E23_4567), (0x7F80_0000, 0xFF80_0000), (0x3F7F_FFFF, 0x0080_0000)];
        for (a, b) in pairs.into_iter().flat_map(|p| [p, swapped(p)]) {
            let honest = cells(|c: &mut MulCols<Val>| {
                fill_mul(c, a, b).unwrap();
            });
            let mirror = cells(|c: &mut MulCols<Val>| {
                mul_over(c, a, b, &MulOver::default());
            });
            assert_eq!(honest, mirror, "{a:#010x} · {b:#010x}");
            assert!(mul_cheat((a, b), MulOver::default()).nothing(), "{a:#010x} · {b:#010x}");
        }
    }

    #[test]
    fn every_constraint_of_the_multiply_is_needed() {
        use Only::*;
        let d = MulOver::default();
        let half = Val::TWO.inverse();
        let more = |pair, col: fn(&MulCols<Val>) -> Val| Some(mul_was(pair, col) + ONE);
        // P's high half as (q + P - l) / 2^24 for the field's order q and l = (P + 1) mod 2^24
        let p = mul_was(CAPPED, |c| wide(c.p_hi) * f(1 << 24) + wide(c.p_lo));
        let wrapped = (p - f((p.as_canonical_u64() + 1) & 0xFF_FFFF)) * f(1 << 24).inverse();
        let found = vec![
            // the classes: +inf as a NaN (so is its product), inf · x as invalid, x · y as inf
            ("a is NaN", Constraint, mul_cheat(INF_P, MulOver { nan_a: Some(ONE), ..d })),
            ("b is NaN", Constraint, mul_cheat(swapped(INF_P), MulOver { nan_b: Some(ONE), ..d })),
            ("invalid", Constraint, mul_cheat(INF_P, MulOver { invalid: Some(ONE), ..d })),
            ("both finite", Constraint, mul_cheat(NORMAL, MulOver { fin: Some(ZERO), ..d })),
            // the NaN operand's fraction: a quiet "bit" of 1/2, a signalling NaN passed on as
            // it is, a quiet one's quiet bit added once more
            ("quiet is a bit", Constraint, mul_cheat(SNAN, MulOver { quiet: Some(half), ..d })),
            ("a's quiet bit", Constraint, mul_cheat(SNAN, MulOver { quiet: Some(ONE), payload: Some(f(0x21)), ..d })),
            ("b's quiet bit", Constraint, mul_cheat(swapped(SNAN), MulOver { quiet: Some(ONE), payload: Some(f(0x21)), ..d })),
            ("the range of the payload", Range(1), mul_cheat(QNAN, MulOver { quiet: Some(ZERO), ..d })),
            // a high half of 2^40 that wraps around to P: a product that rounds to 0 as 2^15
            // last places
            ("the range of P's high half", Range(1), mul_cheat(CAPPED, MulOver { p_hi: Some(wrapped), ..d })),
            // one less in the high half, 2^24 more in the low one: X is 2 less
            ("the range of P's low half", Range(1), mul_cheat(SUB, MulOver { p_hi: Some(mul_was(SUB, |c| wide(c.p_hi)) - ONE), ..d })),
            ("P = sig_a · sig_b", Constraint, mul_cheat(NORMAL, MulOver { p_lo: more(NORMAL, |c| wide(c.p_lo)), ..d })),
            // a tie under an even sig rounded up
            ("sticky of a zero low half", Constraint, mul_cheat(SUB_TIE, MulOver { sticky: Some(ONE), ..d })),
            ("sticky of a non-zero low half", Constraint, mul_cheat(SUB, MulOver { sticky: Some(ZERO), ..d })),
            // a normal product as a subnormal number: its significand one place down, no exponent
            ("P is not 0", Constraint, mul_cheat(NORMAL, MulOver { nz: Some(ZERO), shift: Some(f(24)), ..d })),
            // the case and the shift
            ("capped is a bit", Constraint, mul_cheat(AT_CAP, MulOver { capped: Some(half), ..d })),
            ("folded is a bit", Constraint, mul_cheat(ZERO_P, MulOver { folded: Some(half), shift: Some(f(2)), ..d })),
            ("capped only if sub", Constraint, mul_cheat(ZERO_AT_CAP, MulOver { capped: Some(ONE), folded: Some(ONE), shift: Some(f(26)), ..d })),
            // a subnormal result rounded one place up: half its value
            ("a subnormal result's place", Constraint, mul_cheat(SUB, MulOver { shift: Some(f(4)), ..d })),
            ("the cap's place", Constraint, mul_cheat(CAPPED, MulOver { shift: Some(f(25)), ..d })),
            // a subnormal result rounded at the cap: 0
            ("capped only from 49", Range(1), mul_cheat(SUB, MulOver { capped: Some(ONE), shift: Some(f(26)), ..d })),
            ("the cap's slack", Constraint, mul_cheat(CAPPED, MulOver { cap_slack: more(CAPPED, |c| c.cap_slack[0]), ..d })),
            ("2^t", Lookup(Table::Pow2), mul_cheat(SUB, MulOver { pow: Some(f(16)), ..d })),
            // folded at t = 1: the sticky bit is the round bit, and a remainder of 2^-24 a tie
            ("folded only from t = 2", Range(1), mul_cheat(SUB_24, MulOver { folded: Some(ONE), shift: Some(ONE), ..d })),
            ("the fold's slack", Constraint, mul_cheat(SUB, MulOver { fold_slack: more(SUB, |c| c.fold_slack[0]), ..d })),
            // the exponent's bounds: of = 1/2 (half the result, half inf), a subnormal result
            // as a normal one with e = -3, a finite one as inf, an overflow with e = 380
            ("of is a bit", Constraint, mul_cheat(NORMAL, MulOver { of: Some(half), ..d })),
            ("e >= 0", Range(1), mul_cheat(SUB, MulOver { sub: Some(ZERO), folded: Some(ZERO), shift: Some(f(23)), ..d })),
            ("e >= 254 of an overflow", Range(1), mul_cheat(NORMAL, MulOver { of: Some(ONE), ..d })),
            ("the low bound's slack", Constraint, mul_cheat(NORMAL, MulOver { biased_min: more(NORMAL, |c| c.biased_min[0]), ..d })),
            ("e <= 253", Range(1), mul_cheat(OVERFLOW, MulOver { of: Some(ZERO), ..d })),
            ("the high bound's slack", Constraint, mul_cheat(NORMAL, MulOver { biased_max: more(NORMAL, |c| c.biased_max[0]), ..d })),
            // the result of each class
            ("the finite result", Constraint, mul_cheat(NORMAL, MulOver { out: more(NORMAL, |c| c.out), ..d })),
            ("the infinite result", Constraint, mul_cheat(INF_P, MulOver { out: more(INF_P, |c| c.out), ..d })),
            ("the invalid result", Constraint, mul_cheat(INVALID, MulOver { out: more(INVALID, |c| c.out), ..d })),
            ("a NaN a's result", Constraint, mul_cheat(SNAN, MulOver { out: more(SNAN, |c| c.out), ..d })),
            ("a NaN b's result", Constraint, mul_cheat(swapped(SNAN), MulOver { out: more(swapped(SNAN), |c| c.out), ..d })),
        ];
        // `eval_mul`'s constraints by their place: 0..12 decode the operands (`decode.rs`) and
        // 34..40 are the rounding's (above). Of the others, these follow from the rest:
        //   14 (not two NaNs): with two, inf = -1 and the result is both the quieted a and
        //      ±inf, which differ.
        //   21 (sticky is a bit): the two other constraints of `is_nonzero` fix it to 0 or 1.
        //   25 (sub is a bit) and 28 (normal = nz - sub is a bit): nz is a bit. With nz = 1 each
        //      gives the other. With nz = 0, X = 0, so the rounding's sig is 0: a leading 1
        //      (sub = -1) makes it at least 2^23, and a leading -1 (sub = 1) needs half = 2^22.
        //   41 (of only if normal): otherwise the low bound is -254.
        let needed = [12, 13, 15, 16, 17, 18, 19, 20, 22, 23, 24, 26, 27, 29, 30, 31, 32, 33, 40, 42, 43, 44, 45, 46, 47, 48];
        assert_eq!(verdicts(&found, 0), BTreeSet::from(needed));
    }

    // ------------------------------------------------------------ the add

    fn add_eval<AB: InteractionBuilder>(builder: &mut AB, c: &AddCols<AB::Var>) {
        eval_add::<AB>(builder, c);
    }

    probe!(AddProbe, AddCols, add_eval);

    /// What a prover claims of an add in place of a derived value.
    #[derive(Clone, Copy, Default)]
    struct AddOver {
        swap: Option<Val>,
        capped: Option<Val>,
        shift: Option<Val>,
        cap_slack: Option<Val>,
        pow: Option<Val>,
        nz: Option<Val>,
        low: Option<Val>,
        carry: Option<Val>,
        round: RoundOver,
        of: Option<Val>,
        biased_max: Option<Val>,
        out: Option<Val>,
    }

    /// Fills an add as the constraints derive it, for any two patterns.
    fn add_over(c: &mut AddCols<Val>, a_bits: u32, b_bits: u32, o: &AddOver) {
        let (_, ba, ma) = decode::fill_operand(&mut c.a, a_bits);
        let (_, bb, mb) = decode::fill_operand(&mut c.b, b_bits);
        let (fin_a, snz_a, fin_b, snz_b) = (c.a.class.fin, c.a.class.snz, c.b.class.fin, c.b.class.snz);
        let (sig_a, sig_b) = (f(ma as u64) + (ONE - fin_a) * f(1 << 23), f(mb as u64) + (ONE - fin_b) * f(1 << 23));
        let (ba, bb) = (f(ba as u64), f(bb as u64));

        // the big operand and the shift
        let swap = o.swap.unwrap_or(bit(int(bb) > int(ba)));
        let pick = |x: Val, y: Val| x + (y - x) * swap;
        let (big_biased, big_sig) = (pick(ba, bb), pick(sig_a, sig_b));
        let d = big_biased.double() - ba - bb;
        let capped = o.capped.unwrap_or(bit(int(d) >= SHIFT_CAP as i128));
        let shift = o.shift.unwrap_or(if capped == ZERO { d } else { f(SHIFT_CAP) });
        let cap_slack = o.cap_slack.unwrap_or((d - f(SHIFT_CAP)) * capped);
        let pow = o.pow.unwrap_or(pow2(shift));

        // the rounding of P
        let (nz_a, nz_b) = (snz_a + ONE - fin_a, snz_b + ONE - fin_b);
        let nz = o.nz.unwrap_or(nz_a + nz_b - nz_a * nz_b);
        let p = big_sig * pow + sig_a + sig_b - big_sig;
        let low = o.low.unwrap_or(bit(p != ZERO && int(p) < 1 << 23));
        let carry = o.carry.unwrap_or(bit(low == ZERO && int(p) >= int(pow) << 24));
        let lead = nz - low;
        let sig = round_over(&mut c.round, p, pow * (ONE + carry), lead, &o.round);

        // the exponent's bound and the result
        let biased = big_biased + carry;
        let of = o.of.unwrap_or(bit(lead == ONE && int(biased) > E_MAX as i128 + 1));
        let kept = lead - of;
        let biased_max = o.biased_max.unwrap_or(kept * (f(E_MAX + 1) - biased) + of * (biased - f(E_MAX + 2)));
        let out = o.out.unwrap_or(kept * (biased - ONE) * f(1 << 23) + (ONE - of) * sig + of * f(u64::from(INF)));

        (c.swap, c.shift, c.capped, c.cap_slack, c.pow) = (swap, shift, capped, limbs(cap_slack), pow);
        (c.carry, c.nz, c.low, c.of, c.biased_max, c.out) = (carry, nz, low, of, limbs(biased_max), out);
    }

    fn add_cheat((a, b): (u32, u32), o: AddOver) -> Broken {
        breaks(
            &AddProbe,
            &trace(|c: &mut AddCols<Val>, cheat| {
                let (a, b, o) = if cheat { (a, b, o) } else { (0, 0, AddOver::default()) };
                add_over(c, a, b, &o);
            }),
        )
    }

    /// The honest add's value of a column.
    fn add_was((a, b): (u32, u32), col: fn(&AddCols<Val>) -> Val) -> Val {
        col(view(&cells(|c: &mut AddCols<Val>| {
            add_over(c, a, b, &AddOver::default());
        })))
    }

    // Operand pairs of the add, by the distance d of their exponents.
    /// d = 1, and the sum carries: biased exponent 129.
    const CARRY: (u32, u32) = (0x3FC1_2345, 0x4023_4567);
    /// d = 1, no carry.
    const PLAIN: (u32, u32) = (0x3F81_2345, 0x4023_4567);
    /// d = 0.
    const LEVEL: (u32, u32) = (0x3F81_2345, 0x3F92_3456);
    /// d = 0 with P >= 3 · 2^23.
    const TWICE: (u32, u32) = (0x3FF1_2345, 0x3FF1_2345);
    /// d = 26, the cap itself.
    const AT_26: (u32, u32) = (0x3F81_2345, 0x4CA3_4567);
    /// d = 37: capped.
    const FAR: (u32, u32) = (0x3F81_2345, 0x5223_4567);
    const TOO_BIG: (u32, u32) = (0x7F7F_FFFF, 0x7F7F_FFFF);

    #[test]
    fn add_mirror_is_fill() {
        let pairs = [CARRY, PLAIN, LEVEL, TWICE, AT_26, FAR, TOO_BIG, (0, 0), (0, 0x4023_4567), (0x0001_2345, 0x0002_3456), (0x0041_2345, 0x0042_3456), (0x7F80_0000, 0x3F81_2345), (0x7F80_0000, 0x7F80_0000), (0x0000_0001, 0x7F7F_FFFF), (0x3F80_0000, 0x3380_0000)];
        for (a, b) in pairs.into_iter().flat_map(|p| [p, swapped(p)]) {
            let honest = cells(|c: &mut AddCols<Val>| {
                fill_add(c, a, b).unwrap();
            });
            let mirror = cells(|c: &mut AddCols<Val>| {
                add_over(c, a, b, &AddOver::default());
            });
            assert_eq!(honest, mirror, "{a:#010x} + {b:#010x}");
            assert!(add_cheat((a, b), AddOver::default()).nothing(), "{a:#010x} + {b:#010x}");
        }
    }

    #[test]
    fn every_constraint_of_the_add_is_needed() {
        use Only::*;
        let d = AddOver::default();
        let half = Val::TWO.inverse();
        let more = |pair, col: fn(&AddCols<Val>) -> Val| Some(add_was(pair, col) + ONE);
        let found = vec![
            // operands out of scope: a negative one adds as its magnitude, a NaN as inf
            ("a >= 0", Constraint, add_cheat((0xBFC1_2345, 0x4023_4567), d)),
            ("b >= 0", Constraint, add_cheat((0x3FC1_2345, 0xC023_4567), d)),
            ("a is no NaN", Constraint, add_cheat((0x7FA1_2345, 0x3F81_2345), d)),
            ("b is no NaN", Constraint, add_cheat((0x3F81_2345, 0x7FA1_2345), d)),
            // the shift
            ("swap is a bit", Constraint, add_cheat(LEVEL, AddOver { swap: Some(half), ..d })),
            ("capped is a bit", Constraint, add_cheat(AT_26, AddOver { capped: Some(half), ..d })),
            // the big operand one place up: counted twice
            ("the shift", Constraint, add_cheat(PLAIN, AddOver { shift: Some(f(2)), ..d })),
            ("the cap's shift", Constraint, add_cheat(FAR, AddOver { shift: Some(f(25)), ..d })),
            // capped at d = 1: the small operand is 2^25 times too small, the sum the big one
            ("capped only from 26", Range(1), add_cheat(PLAIN, AddOver { capped: Some(ONE), ..d })),
            ("the cap's slack", Constraint, add_cheat(FAR, AddOver { cap_slack: more(FAR, |c| c.cap_slack[0]), ..d })),
            // the small operand as the big one, d = -1 with 2^d "=" 1: the sum at half its value
            ("2^shift", Lookup(Table::Pow2), add_cheat(CARRY, AddOver { swap: Some(ZERO), pow: Some(ONE), ..d })),
            // the rounding's case: a sum as a subnormal number, its significand without exponent
            ("the sum is not 0", Constraint, add_cheat(PLAIN, AddOver { nz: Some(ZERO), carry: Some(ONE), ..d })),
            ("low only at the lowest exponent", Constraint, add_cheat(PLAIN, AddOver { low: Some(ONE), carry: Some(ONE), ..d })),
            // a carry of 2: the sum divided by 3 at the fourfold place
            ("carry is a bit", Constraint, add_cheat(TWICE, AddOver { carry: Some(Val::TWO), ..d })),
            // the exponent's bound: of = -1/251 at biased 129 (the bound one more), a finite
            // sum as +inf, an overflow with the exponent 255
            ("of is a bit", Constraint, add_cheat(CARRY, AddOver { of: Some(-f(251).inverse()), ..d })),
            ("the bound of an overflow", Range(1), add_cheat(CARRY, AddOver { of: Some(ONE), ..d })),
            ("the exponent's bound", Range(1), add_cheat(TOO_BIG, AddOver { of: Some(ZERO), ..d })),
            ("the bound's slack", Constraint, add_cheat(CARRY, AddOver { biased_max: more(CARRY, |c| c.biased_max[0]), ..d })),
            ("the result", Constraint, add_cheat(CARRY, AddOver { out: more(CARRY, |c| c.out), ..d })),
        ];
        // `eval_add`'s constraints by their place: 0..12 decode the operands (`decode.rs`) and
        // 25..31 are the rounding's (above). Of the others, these follow from the rest:
        //   23 (low is a bit) and 24 (lead = nz - low is a bit): nz is a bit. With nz = 1 each
        //      gives the other. With nz = 0, P = 0, so the rounding's sig is 0: a leading 1
        //      (low = -1) makes it at least 2^23, and a leading -1 (low = 1) needs half = 2^22.
        //   33 (of only with a leading 1): otherwise the exponent is 1 or 2 and the bound
        //      2 · biased - 509 negative.
        let needed = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 31, 32, 34, 35];
        assert_eq!(verdicts(&found, 0), BTreeSet::from(needed));
    }

    /// The honest rows of the uniqueness check (`export.rs`).
    #[test]
    fn export() {
        use crate::export::{columns, export, fp32_patterns, numbers};

        // the rounding, with X, 2^sh and the leading bit given
        let idx = columns::<RoundRow<usize>>();
        let r: &RoundRow<usize> = view(&idx);
        let mut next = numbers(1);
        let mut rows = vec![];
        for sh in 0..32u32 {
            for kind in 0..6 {
                let sig = [0, 0xFF_FFFF, 0x80_0000, next() & 0xFF_FFFF, next() & 0x7F_FFFF, next() & 0xFF_FFFF][kind];
                let mask = (1u64 << sh) - 1;
                let rem = [1u64 << sh >> 1, next() & mask, (1u64 << sh >> 1).wrapping_sub(1) & mask][kind % 3];
                rows.push(cells(|r: &mut RoundRow<Val>| {
                    (r.x, r.pow, r.lead) = (f(sig << sh | rem), f(1 << sh), f(sig >> 23));
                    r.y = round_over(&mut r.round, r.x, r.pow, r.lead, &RoundOver::default());
                }));
            }
        }
        export("fp32_round", &RoundProbe, &[], &[r.x, r.pow, r.lead], &[r.y], &rows);

        let patterns = fp32_patterns(800, 2);
        let random = || patterns.chunks(2).map(|p| (p[0], p[1]));

        // the multiply
        let idx = columns::<MulCols<usize>>();
        let c: &MulCols<usize> = view(&idx);
        let named = [NORMAL, SUB, SUB_TIE, SUB_24, AT_CAP, CAPPED, ZERO_P, ZERO_AT_CAP, OVERFLOW, INF_P, INVALID, SNAN, QNAN];
        let mut rows = vec![];
        for (a, b) in named.into_iter().flat_map(|p| [p, swapped(p)]).chain(random()) {
            let mut ok = false;
            let row = cells(|c: &mut MulCols<Val>| ok = fill_mul(c, a, b).is_ok());
            rows.extend(ok.then_some(row));
        }
        export("fp32_mul", &MulProbe, &[], &[c.a.hi.pattern, c.a.lo[0], c.b.hi.pattern, c.b.lo[0]], &[c.out], &rows);

        // the add of non-negative operands
        let idx = columns::<AddCols<usize>>();
        let c: &AddCols<usize> = view(&idx);
        let named = [CARRY, PLAIN, LEVEL, TWICE, AT_26, FAR, TOO_BIG, (0, 0), (0, 0x4023_4567), (0x0001_2345, 0x0002_3456), (0x0041_2345, 0x0042_3456), (0x7F80_0000, 0x3F81_2345)];
        let mut rows = vec![];
        for (a, b) in named.into_iter().flat_map(|p| [p, swapped(p)]).chain(random().map(|(a, b)| (a & 0x7FFF_FFFF, b & 0x7FFF_FFFF))) {
            let nan = |x: u32| x > 0x7F80_0000;
            if !nan(a) && !nan(b) {
                rows.push(cells(|c: &mut AddCols<Val>| {
                    fill_add(c, a, b).unwrap();
                }));
            }
        }
        export("fp32_add", &AddProbe, &[], &[c.a.hi.pattern, c.a.lo[0], c.b.hi.pattern, c.b.lo[0]], &[c.out], &rows);
    }
}
