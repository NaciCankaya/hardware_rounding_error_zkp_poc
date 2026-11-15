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
//! Rounding to FP32 (`eval_to_fp32`, the multiply's and `fma32.rs`'), of an exact magnitude
//! M < 2^w, w = fold + hi bits (`Magnitude`), whose last place is 2^(-149 - below): its last
//! kept place is 2^-149 or the 24th bit of M, whichever is higher, so the rounding drops
//! s = max(lead - 23, below) bits (lead: M's leading bit), and e = s - below is the biased
//! exponent - 1 before the rounding carry. A normal result (`normal`: sig in [2^23, 2^24), which pins s) needs e >= 0, i.e.
//! lead - 23 >= below; a subnormal one (`sub`: e = 0, so s = below) needs sig < 2^23, i.e.
//! lead - 23 < below. The two exclude each other. For s >= w + 1, M < 2^(s-1) rounds to 0, as
//! it does at s = w + 1, where s is capped (`capped`; up to s = fold + 30 either may be taken,
//! both give 0). e >= 254 overflows to inf (`of`), and so does e = 253 with sig + up = 2^24, by
//! the carry into the pattern of inf. s does not fit `Pow2` from 32 on: the rounding is of
//! X = M at t = s < 32, or of X = 2 · (M >> fold) + sticky at t = s - fold + 1 >= 2 (`folded`),
//! with sticky = 1 iff M mod 2^fold != 0. M's round bit (s - 1 >= fold) is bit t - 1 of X, and
//! M's bits below it are 0 iff X's are, so both round M alike; the prover may take either where
//! both apply (fold < s < 32). The cap is a folded shift, t = w + 2 - fold <= 31.
//!
//! Multiply (`eval_mul`), every pair of patterns but two NaNs, whose result numpy takes from
//! the first operand in some code paths and from the second in others (out of scope):
//!   * a NaN operand: the result is that operand with its quiet bit (bit 22) set; inf · ±0:
//!     the default NaN 0xFFC00000; inf times anything else: ±inf. The operands' classes fix
//!     the flags `nan_a`, `nan_b`, `invalid` and `fin` (both finite), and with
//!     inf = 1 - fin - nan_a - nan_b - invalid exactly one of the five is 1 and picks the
//!     result (two NaNs would make inf = -1, which no output satisfies either);
//!   * finite operands: P = sig_a · sig_b < 2^48, the product is P · 2^(Ba + Bb - 300), rounded
//!     to FP32 (`PRODUCT`: folded at 24 bits, capped at s = 49) with below = 151 - Ba - Bb. The
//!     sign is sign_a ^ sign_b, for 0 as well.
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
//! Signed add (`eval_signed_add`), FlashAttention's FP32 adds and subtractions (`fa2_state`,
//! `fa2_lane_add`, `fa2_norm`): every pair of patterns but a NaN operand (out of scope).
//! +inf - inf is the default NaN, any other sum with an infinite operand that operand. NaN
//! reaches FlashAttention's values from inputs without NaN only through infinities (an
//! infinite score makes the running maximum infinite, and prev_max - max is then inf - inf);
//! an add that reads it is out of scope. Finite operands (inf counts as +0 on this
//! path, as in `bf16_add.rs`): the big operand has the larger magnitude, d the difference of
//! the biased exponents, and
//!     P = sig_big · 2^shift ± sig_small >= 0     (- iff the signs differ, `sub`)
//! for shift = min(d, 26) (`eval_add`'s cap: from d = 26 on the small operand lies below a
//! quarter of the big one's last place, so the sum rounds to the big operand, also just
//! below a power of two, as P does at the cap). P is exact; it is rounded as X = P
//! (sh = its leading bit - 23), or for a subtraction with shift <= 1 (`near`: a
//! cancellation may leave any number of bits) as X = P · 2^24 (sh = P's leading bit + 1),
//! and the biased exponent is B_big - shift + sh - 24·near. Both are exact, so the prover may
//! take either where both apply. A normal sum has the leading 1 (`eval_round`'s `lead`) and
//! 1 <= B <= 254, or overflows (B >= 255, `of`); a subnormal one (`low`) has B = 1 and no
//! leading 1; the bounds exclude each other. A zero sum takes the sign of the positive
//! operand if there is one (x - x = +0, -0 + -0 = -0): with P = 0 the big operand's sign is
//! the product of the signs. P is non-negative because the rounding decomposes X below 2^56:
//! a negative P · 2^(24·near) lies far above modulo p.
//!
//! Order (`eval_order`, `eval_at_most`, `eval_max`), FlashAttention's running maximum
//! (`fa2_state`): a pattern that is not NaN, sign·2^31 + mag with mag <= 0x7F800000, has the
//! order key (1 - 2·sign)·mag, which orders the values as numbers (±0 both 0). `eval_max` is
//! Python's `max(a, b)` of `fa2_state`: b if b > a, else a (also for zeros of both signs).
//! `eval_at_most` is a <= b for numpy's `max` over a tile, whose result is ambiguous when
//! zeros of both signs attain the maximum (numpy keeps one or the other by the array's length
//! and the zeros' places): zeros of both signs do not compare there (key_b - key_a >= 1 if
//! the signs differ), so such a tile has no witness.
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
use crate::gadgets::{is_nonzero, not, signed, xor};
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
/// No wrap-around: P is an integer in (-2^62, 2^62) (the callers'), sig · 2^sh + rem <
/// 2^24 · 2^32 + 2^32, so a negative P has no split, and 2·rem + lsb + 2^sh - 1 < 2^34, all
/// non-negative.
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

/// The shape of a magnitude that `eval_to_fp32` rounds: M < 2^(fold_bits + hi_bits), split at
/// fold_bits, whose low bits a folded rounding takes as one sticky bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Magnitude {
    pub fold_bits: usize,
    pub hi_bits: usize,
}

impl Magnitude {
    /// The cap of the shift: M < 2^(cap - 1) rounds to 0 at it.
    pub const fn cap(self) -> u64 {
        (self.fold_bits + self.hi_bits + 1) as u64
    }
}

/// A multiply's P = sig_a · sig_b < 2^48.
pub const PRODUCT: Magnitude = Magnitude { fold_bits: 24, hi_bits: 24 };

/// The rounding of an exact magnitude M to FP32 (`eval_to_fp32`).
#[repr(C)]
pub struct ToFp32Cols<T> {
    /// M >> fold_bits, two limbs. **Reference value** (with `lo`: the multiply's P,
    /// `ma * mb` in `fill_mul`; fma32's exact sum).
    pub hi: [T; 2],
    /// M mod 2^fold_bits, two limbs.
    pub lo: [T; 2],
    /// 1 iff M mod 2^fold_bits != 0. **Proof helper**.
    pub sticky: T,
    /// 1 / (M mod 2^fold_bits), or anything if it is 0. **Proof helper** for `sticky`.
    pub sticky_inv: T,
    /// 1 iff M != 0 and the result is subnormal or 0: its last place is 2^-149. **Proof
    /// helper**.
    pub sub: T,
    /// 1 iff `sub` with below >= the cap, and s = the cap. **Proof helper**.
    pub capped: T,
    /// below - the cap if capped, else 0; one limb. **Proof helper**.
    pub cap_slack: [T; 1],
    /// 1 iff the rounding is of X = 2 · (M >> fold_bits) + sticky at t = s - fold_bits + 1.
    /// **Proof helper**.
    pub folded: T,
    /// t - 2 if folded, else 0; one limb. **Proof helper**.
    pub fold_slack: [T; 1],
    /// t, the rounding's shift of X. **Proof helper**.
    pub shift: T,
    /// 2^t. **Proof helper**.
    pub pow: T,
    /// X rounded at t.
    pub sig: RoundCols<T>,
    /// 1 iff the result overflows: normal with e >= 254. **Proof helper**.
    pub of: T,
    /// e for a normal result, e - 254 if it overflows, else 0; one limb. **Proof helper**:
    /// proves e >= 0 or e >= 254.
    pub biased_min: [T; 1],
    /// 253 - e for a normal result that does not overflow, else 0; one limb. **Proof
    /// helper**: proves e <= 253.
    pub biased_max: [T; 1],
}

/// M rounded to FP32, to nearest even with gradual underflow and overflow to inf: M of the
/// shape `width`, with nz = 1 iff M != 0 and its last place at 2^(-149 - below), an integer in
/// (-2^15, 2^15). Returns the magnitude's pattern, e · 2^23 + sig + up, or that of inf.
///
/// No wrap-around: M = (M >> fold_bits) · 2^fold_bits + M mod 2^fold_bits below
/// 2^(fold_bits + hi_bits) <= 2^57, and so is X for the rounding (2^t <= 2^31); below and e
/// are integers in (-2^16, 2^16).
pub fn eval_to_fp32<AB: InteractionBuilder>(builder: &mut AB, c: &ToFp32Cols<AB::Var>, width: Magnitude, m: AB::Expr, nz: AB::Expr, below: AB::Expr) -> AB::Expr {
    debug_assert!(width.fold_bits + width.hi_bits <= 57);
    // M and its low bits as one sticky bit
    let hi = checked_value::<AB>(builder, &c.hi, width.hi_bits);
    let lo = checked_value::<AB>(builder, &c.lo, width.fold_bits);
    let split = hi.clone() * AB::Expr::from_u64(1 << width.fold_bits) + lo.clone();
    builder.assert_eq(m, split.clone());
    is_nonzero::<AB>(builder, lo, c.sticky, c.sticky_inv);

    // the case: normal, sub (capped or not), or M = 0
    builder.assert_bool(c.sub);
    builder.assert_bool(c.capped);
    builder.assert_bool(c.folded);
    let normal = nz - c.sub;
    builder.assert_bool(normal.clone());
    builder.when(c.capped).assert_one(c.sub);

    // s = t + (fold_bits - 1) · folded and e = s - below
    let s = AB::Expr::from(c.shift) + AB::Expr::from_u64(width.fold_bits as u64 - 1) * c.folded;
    let e = s.clone() - below.clone();
    // sub: s = below, or capped: s = cap <= below
    builder.assert_zero((AB::Expr::from(c.sub) - c.capped) * e.clone());
    builder.when(c.capped).assert_eq(s, AB::Expr::from_u64(width.cap()));
    range_check::<AB>(builder, (below - AB::Expr::from_u64(width.cap())) * c.capped, &c.cap_slack, EXP_DIFF_BITS);

    // round X = M (t = s) or X = 2 · (M >> fold_bits) + sticky (t = s - fold_bits + 1 >= 2)
    lookup_pow2::<AB>(builder, c.shift.into(), c.pow.into(), AB::Expr::ZERO);
    range_check::<AB>(builder, (AB::Expr::from(c.shift) - AB::Expr::from_u64(FOLD_MIN)) * c.folded, &c.fold_slack, EXP_DIFF_BITS);
    let x = split.clone() + (hi * AB::Expr::TWO + c.sticky - split) * c.folded;
    let sig = eval_round::<AB>(builder, &c.sig, x, c.pow.into(), normal.clone());

    // normal: 0 <= e <= 253, or e >= 254 (of)
    builder.assert_bool(c.of);
    builder.assert_zero(AB::Expr::from(c.of) * (AB::Expr::ONE - normal.clone()));
    let kept = normal - c.of;
    let low = kept.clone() * e.clone() + AB::Expr::from(c.of) * (e.clone() - AB::Expr::from_u64(E_MAX + 1));
    range_check::<AB>(builder, low, &c.biased_min, EXP_DIFF_BITS);
    range_check::<AB>(builder, kept.clone() * (AB::Expr::from_u64(E_MAX) - e.clone()), &c.biased_max, EXP_DIFF_BITS);
    kept * e * AB::Expr::from_u64(1 << 23) + not::<AB>(c.of) * sig + AB::Expr::from(c.of) * AB::Expr::from_u32(INF)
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
    /// 1 iff P = sig_a · sig_b (0 unless both operands are finite) is not 0. **Proof helper**.
    pub nz: T,
    /// P rounded to FP32 (`PRODUCT`).
    pub round: ToFp32Cols<T>,
    /// The result pattern. **Reference value** (numpy's float32 product).
    pub out: T,
}

/// `fp32_mul(a_bits, b_bits)`. Returns the two operand patterns and the result
/// pattern (the column `out`).
///
/// No wrap-around: fin · sig_a · sig_b < 2^48; Ba + Bb lies in [2, 510].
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

    // P = ma * mb of finite operands, rounded to FP32 at its last place 2^(Ba + Bb - 300)
    builder.assert_eq(c.nz, AB::Expr::from(c.fin) * ca.snz * cb.snz);
    let below = AB::Expr::from_u64(SUB_SHIFT) - c.a.hi.biased - c.b.hi.biased;
    let mag = eval_to_fp32::<AB>(builder, &c.round, PRODUCT, a.sig * b.sig * c.fin, c.nz.into(), below);

    // the result: the rounded product, ±inf, the default NaN, or the quiet NaN operand
    let sign = xor::<AB>(a.sign, b.sign) * AB::Expr::from_u64(1 << 31);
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

/// numpy's float32 `a + b` of any signs, neither NaN.
#[repr(C)]
pub struct SignedAddCols<T> {
    /// The operand `a_bits`.
    pub a: OperandCols<T>,
    /// The operand `b_bits`.
    pub b: OperandCols<T>,
    /// 1 iff the signs differ. **Proof helper**.
    pub sub: T,
    /// 1 iff both operands are finite. **Proof helper**.
    pub fin: T,
    /// 1 iff a and b are infinities of opposite signs: the default NaN. **Proof helper**.
    pub invalid: T,
    /// 1 iff b is the big operand: of the larger magnitude, or of an equal one and positive
    /// where a is negative. **Proof helper**.
    pub swap: T,
    /// The big operand's sign, biased exponent and significand (inf as +0). **Proof helpers**.
    pub big_sign: T,
    pub big_biased: T,
    pub big_sig: T,
    /// min(d, 26) for d = the big operand's biased exponent minus the small one's. **Proof
    /// helper**.
    pub shift: T,
    /// 1 iff shift = 26 <= d. **Proof helper**.
    pub capped: T,
    /// d - 26 if capped, else 0; one limb. **Proof helper**: proves d >= 26.
    pub cap_slack: [T; 1],
    /// 2^shift. **Proof helper**.
    pub pow: T,
    /// P = sig_big · 2^shift ± sig_small. **Reference value** (the exact sum, in units of the
    /// small operand's last place).
    pub p: T,
    /// 1 iff P != 0. **Proof helper**.
    pub nz: T,
    /// 1 / P, or anything if it is 0. **Proof helper** for `nz`.
    pub nz_inv: T,
    /// 1 iff X = P · 2^24, a subtraction with shift <= 1; else X = P. **Proof helper**.
    pub near: T,
    /// The rounding's shift sh of X, and 2^sh. **Proof helpers**.
    pub sh: T,
    pub pow_sh: T,
    pub round: RoundCols<T>,
    /// 1 iff the sum is subnormal: biased exponent 1 and no leading 1. **Proof helper**.
    pub low: T,
    /// 1 iff the sum overflows to ±inf: biased exponent >= 255. **Proof helper**.
    pub of: T,
    /// biased - 1 for a normal sum, biased - 255 if it overflows, else 0; one limb. **Proof
    /// helper**.
    pub biased_min: [T; 1],
    /// 254 - biased for a normal sum that does not overflow, else 0; one limb. **Proof
    /// helper**.
    pub biased_max: [T; 1],
    /// The result pattern. **Reference value** (numpy's float32 sum).
    pub out: T,
}

/// numpy's float32 `a_bits + b_bits`, neither NaN. Returns the two operand patterns; the
/// result pattern is the column `out`.
///
/// No wrap-around: P lies in (-2^24, 2^56) (sig < 2^24, 2^shift <= 2^31, a key of `Pow2`) and
/// X = P · 2^(24·near) in (-2^49, 2^56) (near: shift <= 1), which the rounding decomposes in
/// [0, 2^56); the exponents are integers in (-2^10, 2^10).
pub fn eval_signed_add<AB: InteractionBuilder>(builder: &mut AB, c: &SignedAddCols<AB::Var>) -> (AB::Expr, AB::Expr) {
    let (a_bits, a) = decode::eval_operand::<AB>(builder, &c.a);
    let (b_bits, b) = decode::eval_operand::<AB>(builder, &c.b);
    // no NaN: an operand that is not finite is ±inf
    let (ca, cb) = (&c.a.class, &c.b.class);
    builder.assert_zero(not::<AB>(ca.fin) * ca.snz);
    builder.assert_zero(not::<AB>(cb.fin) * cb.snz);
    builder.assert_eq(c.sub, xor::<AB>(a.sign.clone(), b.sign.clone()));
    builder.assert_eq(c.fin, AB::Expr::from(ca.fin) * cb.fin);
    builder.assert_eq(c.invalid, not::<AB>(ca.fin) * not::<AB>(cb.fin) * c.sub);

    // the finite path: inf counts as +0 (biased 1, significand 0)
    let biased_a = AB::Expr::from(c.a.hi.biased) - AB::Expr::from_u64(254) * not::<AB>(ca.fin);
    let biased_b = AB::Expr::from(c.b.hi.biased) - AB::Expr::from_u64(254) * not::<AB>(cb.fin);
    let sig_a = a.sig * ca.fin;
    let sig_b = b.sig * cb.fin;

    // the big operand and the small one; with P = 0 the big one's sign is sign_a · sign_b
    builder.assert_bool(c.swap);
    let pick = |x: AB::Expr, y: AB::Expr| x.clone() + (y - x) * c.swap;
    builder.assert_eq(c.big_sign, pick(a.sign.clone(), b.sign.clone()));
    builder.assert_eq(c.big_biased, pick(biased_a.clone(), biased_b.clone()));
    builder.assert_eq(c.big_sig, pick(sig_a.clone(), sig_b.clone()));
    let small_biased = biased_a + biased_b - c.big_biased;
    let small_sig = sig_a + sig_b - c.big_sig;
    builder.assert_zero(not::<AB>(c.nz) * (AB::Expr::from(c.big_sign) - a.sign * b.sign));

    // shift = min(d, 26) for d = big - small >= 0, and pow = 2^shift
    let d = AB::Expr::from(c.big_biased) - small_biased;
    builder.assert_bool(c.capped);
    builder.when(not::<AB>(c.capped)).assert_eq(c.shift, d.clone());
    builder.when(c.capped).assert_eq(c.shift, AB::Expr::from_u64(SHIFT_CAP));
    range_check::<AB>(builder, (d - AB::Expr::from_u64(SHIFT_CAP)) * c.capped, &c.cap_slack, EXP_DIFF_BITS);
    lookup_pow2::<AB>(builder, c.shift.into(), c.pow.into(), AB::Expr::ZERO);

    // P = sig_big · 2^shift ± sig_small
    builder.assert_eq(c.p, AB::Expr::from(c.big_sig) * c.pow + (AB::Expr::ONE - AB::Expr::from(c.sub) * AB::Expr::TWO) * small_sig);
    is_nonzero::<AB>(builder, c.p.into(), c.nz, c.nz_inv);

    // X = P, or P · 2^24 for a subtraction with shift <= 1, rounded at sh: with the leading 1
    // (lead), or subnormal (low), or P = 0
    builder.assert_bool(c.near);
    builder.assert_zero(AB::Expr::from(c.near) * not::<AB>(c.sub));
    builder.assert_zero(AB::Expr::from(c.near) * c.shift * (AB::Expr::from(c.shift) - AB::Expr::ONE));
    let x = AB::Expr::from(c.p) + AB::Expr::from(c.near) * c.p * AB::Expr::from_u64((1 << 24) - 1);
    lookup_pow2::<AB>(builder, c.sh.into(), c.pow_sh.into(), AB::Expr::ZERO);
    builder.assert_bool(c.low);
    let lead = AB::Expr::from(c.nz) - c.low;
    builder.assert_bool(lead.clone());
    let sig = eval_round::<AB>(builder, &c.round, x, c.pow_sh.into(), lead.clone());
    // the biased exponent: 1 for a subnormal sum
    let biased = AB::Expr::from(c.big_biased) - c.shift + c.sh - AB::Expr::from(c.near) * AB::Expr::from_u64(24);
    builder.when(c.low).assert_one(biased.clone());

    // lead: 1 <= biased <= 254, or biased >= 255 (of): ±inf
    builder.assert_bool(c.of);
    builder.assert_zero(AB::Expr::from(c.of) * (AB::Expr::ONE - lead.clone()));
    let kept = lead - c.of;
    let low = kept.clone() * (biased.clone() - AB::Expr::ONE) + AB::Expr::from(c.of) * (biased.clone() - AB::Expr::from_u64(E_MAX + 2));
    range_check::<AB>(builder, low, &c.biased_min, EXP_DIFF_BITS);
    range_check::<AB>(builder, kept.clone() * (AB::Expr::from_u64(E_MAX + 1) - biased.clone()), &c.biased_max, EXP_DIFF_BITS);
    let mag = kept * (biased - AB::Expr::ONE) * AB::Expr::from_u64(1 << 23) + not::<AB>(c.of) * sig + AB::Expr::from(c.of) * AB::Expr::from_u32(INF);

    // the result: the finite sum, the default NaN, or the infinite operand
    builder.when(c.fin).assert_eq(c.out, AB::Expr::from(c.big_sign) * AB::Expr::from_u64(1 << 31) + mag);
    builder.when(c.invalid).assert_eq(c.out, AB::Expr::from_u32(DEFAULT_NAN));
    // a is inf and b finite or inf of the same sign; b is inf and a finite
    builder.when(not::<AB>(ca.fin) * not::<AB>(c.invalid)).assert_eq(c.out, a_bits.clone());
    builder.when(not::<AB>(cb.fin) * ca.fin).assert_eq(c.out, b_bits.clone());
    (a_bits, b_bits)
}

/// A pattern that is not NaN, for its order key.
#[repr(C)]
pub struct OrderCols<T> {
    /// Bit 31 of the pattern. **Reference value**.
    pub sign: T,
    /// Bits 0..31 of the pattern, two limbs (31 bits). **Reference value**.
    pub mag: [T; 2],
    /// 0x7F800000 - mag, two limbs (31 bits). **Proof helper**: the pattern is not NaN.
    pub nan_slack: [T; 2],
}

/// The order key (1 - 2·sign)·mag of the columns (`eval_order` constrains them).
pub fn order_key<AB: AirBuilder>(c: &OrderCols<AB::Var>) -> AB::Expr {
    signed::<AB>(c.sign.into(), range::limbs_value::<AB>(&c.mag))
}

/// The pattern's halves [lo, hi] of the columns (`eval_order` constrains them), as
/// `hidden::BUS` carries an FP32 value: hi is mag's high limb (15 bits) and the sign bit.
pub fn order_halves<AB: AirBuilder>(c: &OrderCols<AB::Var>) -> [AB::Expr; 2] {
    [c.mag[0].into(), AB::Expr::from(c.mag[1]) + AB::Expr::from_u64(1 << 15) * c.sign]
}

/// A pattern that is not NaN: returns it and its order key, in [-0x7F800000, 0x7F800000].
pub fn eval_order<AB: InteractionBuilder>(builder: &mut AB, c: &OrderCols<AB::Var>) -> (AB::Expr, AB::Expr) {
    builder.assert_bool(c.sign);
    let mag = checked_value::<AB>(builder, &c.mag, 31);
    range_check::<AB>(builder, AB::Expr::from_u32(INF) - mag.clone(), &c.nan_slack, 31);
    (AB::Expr::from_u64(1 << 31) * c.sign + mag, order_key::<AB>(c))
}

/// a <= b for numpy's `max` over a tile, of columns that `eval_order` constrains: zeros of
/// both signs do not compare, key_b - key_a - (sign_a XOR sign_b) >= 0 in two limbs (a
/// difference of keys lies in (-2^32, 2^32)).
pub fn eval_at_most<AB: InteractionBuilder>(builder: &mut AB, a: &OrderCols<AB::Var>, b: &OrderCols<AB::Var>, slack: &[AB::Var; 2]) {
    let gap = order_key::<AB>(b) - order_key::<AB>(a) - xor::<AB>(a.sign.into(), b.sign.into());
    range_check::<AB>(builder, gap, slack, WIDE_BITS);
}

/// Python's `max(a, b)` of two FP32 values (`fa2_state`), neither NaN: b if b > a, else a.
#[repr(C)]
pub struct MaxCols<T> {
    /// The operand a. **Reference value** (`fa2_state`'s tile maximum).
    pub a: OrderCols<T>,
    /// The operand b. **Reference value** (`fa2_state`'s `prev_max`).
    pub b: OrderCols<T>,
    /// 1 iff b > a. **Proof helper**.
    pub gt: T,
    /// key_b - key_a - 1 if gt, else key_a - key_b; two limbs. **Proof helper**.
    pub slack: [T; 2],
}

/// `max(a, b)`: returns the patterns of a, b and of the result.
pub fn eval_max<AB: InteractionBuilder>(builder: &mut AB, c: &MaxCols<AB::Var>) -> (AB::Expr, AB::Expr, AB::Expr) {
    let (a, key_a) = eval_order::<AB>(builder, &c.a);
    let (b, key_b) = eval_order::<AB>(builder, &c.b);
    builder.assert_bool(c.gt);
    let diff = key_b - key_a;
    range_check::<AB>(builder, AB::Expr::from(c.gt) * (diff.clone() - AB::Expr::ONE) - not::<AB>(c.gt) * diff, &c.slack, WIDE_BITS);
    let out = a.clone() + (b.clone() - a.clone()) * c.gt;
    (a, b, out)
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

/// Fills the columns for M of the shape `width` with its last place at 2^(-149 - below), and
/// returns the magnitude's pattern (`eval_to_fp32`).
pub fn fill_to_fp32<F: Field>(c: &mut ToFp32Cols<F>, width: Magnitude, m: u64, below: i64) -> u32 {
    let (hi, lo) = (m >> width.fold_bits, m & ((1 << width.fold_bits) - 1));
    range::fill(&mut c.hi, hi as i64);
    range::fill(&mut c.lo, lo as i64);
    (c.sticky, c.sticky_inv) = nonzero(lo as i64);

    // s = max(lead - 23, below), capped
    let cap = width.cap() as i64;
    let lead = 63 - i64::from(m.leading_zeros());
    let sub = m != 0 && lead - 23 < below;
    let s = if m == 0 { 0 } else if sub { below.min(cap) } else { lead - 23 };
    let capped = sub && below >= cap;
    let folded = s > width.fold_bits as i64;
    let t = if folded { s - (width.fold_bits as i64 - 1) } else { s };
    let x = if folded { 2 * hi + u64::from(lo != 0) } else { m };
    c.sub = F::from_bool(sub);
    c.capped = F::from_bool(capped);
    range::fill(&mut c.cap_slack, if capped { below - cap } else { 0 });
    c.folded = F::from_bool(folded);
    range::fill(&mut c.fold_slack, if folded { t - FOLD_MIN as i64 } else { 0 });
    c.shift = F::from_i64(t);
    c.pow = fe(1 << t);
    let sig = fill_round(&mut c.sig, x, t as u32);

    let normal = m != 0 && !sub;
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
    if of {
        INF
    } else if normal {
        ((e as u32) << 23) + sig as u32
    } else {
        sig as u32
    }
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
    c.nz = F::from_bool(p != 0);
    let mag = fill_to_fp32(&mut c.round, PRODUCT, p, SUB_SHIFT as i64 - ba - bb);

    let sign = ((sa ^ sb) as u32) << 31;
    let out = if nan_a {
        a_bits | QUIET
    } else if nan_b {
        b_bits | QUIET
    } else if invalid {
        DEFAULT_NAN
    } else if !fin {
        sign | INF
    } else {
        sign | mag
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

/// Fills the columns and returns numpy's float32 `a_bits + b_bits`; a NaN operand is out of
/// scope.
pub fn fill_signed_add<F: Field>(c: &mut SignedAddCols<F>, a_bits: u32, b_bits: u32) -> Result<u32, OutOfScope> {
    let (sa, ba, ma) = decode::fill_operand(&mut c.a, a_bits);
    let (sb, bb, mb) = decode::fill_operand(&mut c.b, b_bits);
    if (ba == 255 && ma != 0) || (bb == 255 && mb != 0) {
        return Err(OutOfScope(format!("NaN operand of an FP32 add: {a_bits:#010x}, {b_bits:#010x}")));
    }
    let (fa, fb, sub) = (ba != 255, bb != 255, sa != sb);
    let invalid = !fa && !fb && sub;
    c.sub = F::from_bool(sub);
    c.fin = F::from_bool(fa && fb);
    c.invalid = F::from_bool(invalid);

    // the finite path, inf as +0; the big operand has the larger magnitude, or an equal one
    // and the sign of a zero sum
    let finite = |biased: i64, sig: i64, f: bool| if f { (biased, sig) } else { (1, 0) };
    let ((ba, ma), (bb, mb)) = (finite(ba, ma, fa), finite(bb, mb, fb));
    let swap = (bb, mb) > (ba, ma) || ((bb, mb) == (ba, ma) && sa > sb);
    let ((big_sign, big_biased, big_sig), (small_biased, small_sig)) = if swap { ((sb, bb, mb), (ba, ma)) } else { ((sa, ba, ma), (bb, mb)) };
    let d = big_biased - small_biased;
    let capped = d >= SHIFT_CAP as i64;
    let shift = d.min(SHIFT_CAP as i64);
    let p = (big_sig << shift) + if sub { -small_sig } else { small_sig };
    let near = sub && shift <= 1;
    let x = (p as u64) << (24 * u32::from(near));
    // the leading 1 at bit 23 of x >> sh if the biased exponent is then at least 1, else
    // subnormal: the biased exponent 1
    let base = big_biased - shift - 24 * i64::from(near);
    let top = 63 - i64::from(x.leading_zeros());
    let normal = p != 0 && top >= 23 && base + top - 23 >= 1;
    let low = p != 0 && !normal;
    let sh = if normal { top - 23 } else if low { 1 - base } else { 0 };
    debug_assert!(sh >= 0);
    let biased = base + sh;
    let of = normal && biased > E_MAX as i64 + 1;
    c.swap = F::from_bool(swap);
    (c.big_sign, c.big_biased, c.big_sig) = (F::from_i64(big_sign), F::from_i64(big_biased), F::from_i64(big_sig));
    c.shift = F::from_i64(shift);
    c.capped = F::from_bool(capped);
    range::fill(&mut c.cap_slack, if capped { d - SHIFT_CAP as i64 } else { 0 });
    c.pow = fe(1 << shift);
    c.p = F::from_i64(p);
    (c.nz, c.nz_inv) = nonzero(p);
    c.near = F::from_bool(near);
    c.sh = F::from_i64(sh);
    c.pow_sh = fe(1 << sh);
    let sig = fill_round(&mut c.round, x, sh as u32);
    c.low = F::from_bool(low);
    c.of = F::from_bool(of);
    let (min, max) = match (normal, of) {
        (_, true) => (biased - E_MAX as i64 - 2, 0),
        (true, _) => (biased - 1, E_MAX as i64 + 1 - biased),
        _ => (0, 0),
    };
    range::fill(&mut c.biased_min, min);
    range::fill(&mut c.biased_max, max);
    let mag = if of {
        INF
    } else if normal {
        (((biased - 1) as u32) << 23) + sig as u32
    } else {
        sig as u32
    };
    let out = if invalid {
        DEFAULT_NAN
    } else if !fa {
        a_bits
    } else if !fb {
        b_bits
    } else {
        (big_sign as u32) << 31 | mag
    };
    c.out = F::from_u32(out);
    Ok(out)
}

/// The order key of a pattern that is not NaN: ±mag, ordered as the values (±0 both 0).
pub fn order_key_of(x: u32) -> Result<i64, OutOfScope> {
    let mag = i64::from(x & 0x7FFF_FFFF);
    if mag > i64::from(INF) {
        return Err(OutOfScope(format!("the NaN {x:#010x} has no order")));
    }
    Ok(if x >> 31 == 1 { -mag } else { mag })
}

/// Python's `max(a, b)` (`fa2_state`), neither NaN: b if b > a, else a.
pub fn max_of(a: u32, b: u32) -> Result<u32, OutOfScope> {
    Ok(if order_key_of(b)? > order_key_of(a)? { b } else { a })
}

/// numpy's `max` over a tile (`fa2_state`), none NaN; out of scope if the maximum is 0 and
/// attained by zeros of both signs (numpy returns either).
pub fn tile_max(xs: &[u32]) -> Result<u32, OutOfScope> {
    let mut keys = vec![];
    for &x in xs {
        keys.push(order_key_of(x)?);
    }
    let top = *keys.iter().max().ok_or_else(|| OutOfScope("the maximum of no value".into()))?;
    let at: Vec<u32> = xs.iter().zip(&keys).filter(|&(_, &k)| k == top).map(|(&x, _)| x).collect();
    if at.iter().any(|&x| x != at[0]) {
        return Err(OutOfScope("the maximum of a tile is 0, attained by zeros of both signs".into()));
    }
    Ok(at[0])
}

/// Fills the columns of a pattern that is not NaN and returns its order key.
pub fn fill_order<F: Field>(c: &mut OrderCols<F>, x: u32) -> Result<i64, OutOfScope> {
    let key = order_key_of(x)?;
    c.sign = F::from_u32(x >> 31);
    range::fill(&mut c.mag, i64::from(x & 0x7FFF_FFFF));
    range::fill(&mut c.nan_slack, i64::from(INF - (x & 0x7FFF_FFFF)));
    Ok(key)
}

/// Fills the slack of `eval_at_most` for a <= b; out of scope otherwise (also for zeros of
/// both signs).
pub fn fill_at_most<F: Field>(slack: &mut [F; 2], a: u32, b: u32) -> Result<(), OutOfScope> {
    let gap = order_key_of(b)? - order_key_of(a)? - i64::from((a ^ b) >> 31);
    if gap < 0 {
        return Err(OutOfScope(format!("{a:#010x} <= {b:#010x} does not hold (zeros of both signs do not compare)")));
    }
    range::fill(slack, gap);
    Ok(())
}

/// Fills the columns and returns Python's `max(a, b)`.
pub fn fill_max<F: Field>(c: &mut MaxCols<F>, a: u32, b: u32) -> Result<u32, OutOfScope> {
    let (key_a, key_b) = (fill_order(&mut c.a, a)?, fill_order(&mut c.b, b)?);
    let gt = key_b > key_a;
    c.gt = F::from_bool(gt);
    range::fill(&mut c.slack, if gt { key_b - key_a - 1 } else { key_a - key_b });
    max_of(a, b)
}
