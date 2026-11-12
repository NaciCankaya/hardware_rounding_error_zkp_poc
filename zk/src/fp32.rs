//! Layer 0 of the RMSNorm reference: `fp32_mul`, and `fp32_add` of
//! non-negative values, both rounding to nearest even (`round_fp32`).
//!
//! Python decodes both operands (`decode_fp32`: ±0 or normal), forms the exact result as
//! an integer magnitude times a power of two, and rounds it to 24 significant bits. Here
//! the magnitude P is formed so that its leading bit lies `sh` bits above the 24 kept ones,
//! and `eval_round` divides by 2^sh with remainder and rounds:
//!   * multiply: P = sig_a · sig_b in [2^46, 2^48), so sh = 23 + carry with carry = 1 iff
//!     P >= 2^47; the result exponent is exp_a + exp_b + carry;
//!   * add of non-negatives: P = sig_big · 2^d + sig_small for the exponent difference d,
//!     so sh = d + carry with carry = 1 iff P >= 2^(24 + d); the result exponent is
//!     exp_big + carry. For d >= 25 the result is the big operand (the small one lies
//!     below half an ulp of it), so d is capped at 26: P = sig_big · 2^26 + sig_small
//!     rounds to the same significand: there too sig_small < 2^24 lies below half an
//!     ulp, 2^25, and there is no carry.
//!
//! Rounding (`round_fp32`): sig = floor(P / 2^sh) is pinned to [2^23, 2^24) by its
//! limbs, which also pins the carry; P = sig · 2^sh + rem with 0 <= rem < 2^sh. The
//! epilogue's carry trick, scaled by 2, decides the rounding:
//!     2·rem + lsb + 2^sh - 1 = up · 2^(sh+1) + rest,   0 <= rest < 2^(sh+1),
//! so up = 1 iff 2·rem + lsb > 2^sh, i.e. rem > half, or rem = half and sig is odd.
//! sig + up may be 2^24; the pattern `(biased - 1) · 2^23 + sig + up` then carries into
//! the exponent, which is the renormalisation.
//!
//! Exponents: the biased exponent before the rounding carry is checked to lie in
//! [1, 253], so the result is normal. Python accepts 254 as well; neither bound is
//! reachable in scope: with BF16 exponents in [-40, 40] every exponent stays far from both.
//!
//! Values are range-checked as 16-bit limbs (`range.rs`), below 2^32 (two limbs) unless
//! stated otherwise; that is enough for no equation to wrap around modulo p.

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::decode::{self, Fp32Cols, OutOfScope};
use crate::gadgets::fill::fe;
use crate::gadgets::{not, xor};
use crate::range::{self, checked_value, num_limbs, range_check};
use crate::table::lookup_pow2;

/// rem, rest and their slacks: below 2^32.
pub const WIDE_BITS: usize = 32;
/// (sig - 2^23) >> 1: 22 bits.
pub const HALF_SIG_BITS: usize = 22;
/// Differences of exponents to their bounds: one limb.
pub const EXP_DIFF_BITS: usize = 16;
/// The largest biased exponent before the rounding carry.
pub const BIASED_MAX: u64 = 253;
/// The cap of the exponent difference of an add.
pub const SHIFT_CAP: u64 = 26;
/// sh - carry of a multiply.
pub const MUL_SHIFT: u64 = 23;

/// Rounding of an exact magnitude P to 24 significant bits.
#[repr(C)]
pub struct RoundCols<T> {
    /// (sig - 2^23) >> 1 for sig = floor(P / 2^sh), 0 if P = 0, in 16-bit limbs (22
    /// bits). **Proof helper**: pins sig to [2^23, 2^24).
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

/// Python `round_fp32`'s significand for P with its leading bit at 23 + sh, given
/// pow = 2^sh and nz = 1 iff P != 0: returns sig + up, in [2^23, 2^24], or 0.
///
/// No wrap-around: P < 2^56, sig · 2^sh + rem < 2^24 · 2^32 + 2^32, and
/// 2·rem + lsb + 2^sh - 1 < 2^34, all non-negative.
pub fn eval_round<AB: InteractionBuilder>(
    builder: &mut AB,
    c: &RoundCols<AB::Var>,
    p: AB::Expr,
    pow: AB::Expr,
    nz: AB::Expr,
) -> AB::Expr {
    // sig = P >> sh in [2^23, 2^24) (0 for P = 0), rem = P mod 2^sh
    builder.assert_bool(c.lsb);
    let half = checked_value::<AB>(builder, &c.half, HALF_SIG_BITS);
    let sig = nz * AB::Expr::from_u64(1 << 23) + half * AB::Expr::TWO + c.lsb;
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

/// `fp32_mul(a, b)`.
#[repr(C)]
pub struct MulCols<T> {
    /// The operand `a_bits`.
    pub a: Fp32Cols<T>,
    /// The operand `b_bits`.
    pub b: Fp32Cols<T>,
    /// sig_a · sig_b, below 2^48. **Reference value** (Python `ma * mb`).
    pub raw: T,
    /// 1 iff raw >= 2^47: the exponent of the product is exp_a + exp_b + 1. **Proof helper**.
    pub carry: T,
    /// 1 iff raw != 0, i.e. neither operand is zero. **Proof helper** (Python's
    /// `ma == 0 or mb == 0`).
    pub nz: T,
    pub round: RoundCols<T>,
    /// biased - 1 (0 for a zero product), one limb. **Proof helper**: no underflow.
    pub biased_min: [T; 1],
    /// 253 - biased (0 for a zero product), one limb. **Proof helper**: no overflow.
    pub biased_max: [T; 1],
}

/// Python `fp32_mul(a_bits, b_bits)`. Returns the two operand patterns and the result
/// pattern (of degree 2).
pub fn eval_mul<AB: InteractionBuilder>(builder: &mut AB, c: &MulCols<AB::Var>) -> (AB::Expr, AB::Expr, AB::Expr) {
    // sa, ea, ma = decode_fp32(a_bits); sb, eb, mb = decode_fp32(b_bits)
    let (a_bits, a) = decode::eval_fp32::<AB>(builder, &c.a);
    let (b_bits, b) = decode::eval_fp32::<AB>(builder, &c.b);
    builder.assert_eq(c.raw, a.sig * b.sig);

    // if ma == 0 or mb == 0: return (sa ^ sb) << 31
    builder.assert_bool(c.nz);
    builder.when(not::<AB>(c.nz)).assert_zero(c.raw);

    // round_fp32(sa ^ sb, ma * mb, ea + eb - 46), with the leading bit of ma * mb at 46 + carry
    builder.assert_bool(c.carry);
    let pow = AB::Expr::from_u64(1 << MUL_SHIFT) * (AB::Expr::ONE + c.carry);
    let sig = eval_round::<AB>(builder, &c.round, c.raw.into(), pow, c.nz.into());
    let biased = AB::Expr::from(c.a.biased) + c.b.biased - AB::Expr::from_u64(127) + c.carry;
    range_check::<AB>(builder, (biased.clone() - AB::Expr::ONE) * c.nz, &c.biased_min, EXP_DIFF_BITS);
    range_check::<AB>(builder, (AB::Expr::from_u64(BIASED_MAX) - biased.clone()) * c.nz, &c.biased_max, EXP_DIFF_BITS);

    let sign = xor::<AB>(a.sign, b.sign);
    let out = sign * AB::Expr::from_u64(1 << 31) + (biased - AB::Expr::ONE) * c.nz * AB::Expr::from_u64(1 << 23) + sig;
    (a_bits, b_bits, out)
}

/// `fp32_add(a, b)` of non-negative a and b.
#[repr(C)]
pub struct AddCols<T> {
    /// The operand `a_bits`.
    pub a: Fp32Cols<T>,
    /// The operand `b_bits`.
    pub b: Fp32Cols<T>,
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
    pub round: RoundCols<T>,
    /// 253 - (the big operand's biased exponent + carry), 0 for a zero sum; one limb.
    /// **Proof helper**: no overflow.
    pub biased_max: [T; 1],
    /// The result pattern. **Reference value** (Python `fp32_add`'s return value).
    pub out: T,
}

/// Python `fp32_add(a_bits, b_bits)` for non-negative operands. Returns the two operand
/// patterns; the result pattern is the column `out`.
///
/// No wrap-around: P = sig_big · 2^shift + sig_small < 2^24 · 2^31 + 2^24.
pub fn eval_add<AB: InteractionBuilder>(builder: &mut AB, c: &AddCols<AB::Var>) -> (AB::Expr, AB::Expr) {
    let (a_bits, a) = decode::eval_fp32::<AB>(builder, &c.a);
    let (b_bits, b) = decode::eval_fp32::<AB>(builder, &c.b);
    builder.assert_zero(a.sign);
    builder.assert_zero(b.sign);

    // the big operand and the small one
    builder.assert_bool(c.swap);
    let pick = |x: AB::Expr, y: AB::Expr| x.clone() + (y - x) * c.swap;
    let big_biased = pick(c.a.biased.into(), c.b.biased.into());
    let big_sig = pick(a.sig.clone(), b.sig.clone());
    let small_biased = AB::Expr::from(c.a.biased) + c.b.biased - big_biased.clone();
    let small_sig = a.sig + b.sig - big_sig.clone();

    // shift = min(d, 26) for d = big - small >= 0, and pow = 2^shift
    let d = big_biased.clone() - small_biased;
    builder.assert_bool(c.capped);
    builder.when(not::<AB>(c.capped)).assert_eq(c.shift, d.clone());
    builder.when(c.capped).assert_eq(c.shift, AB::Expr::from_u64(SHIFT_CAP));
    range_check::<AB>(builder, (d - AB::Expr::from_u64(SHIFT_CAP)) * c.capped, &c.cap_slack, EXP_DIFF_BITS);
    lookup_pow2::<AB>(builder, c.shift.into(), c.pow.into(), AB::Expr::ZERO);

    // if mb == 0: return a_bits; if ma == 0: return b_bits (a zero is the small operand)
    builder.assert_eq(c.nz, AB::Expr::from(c.a.nz) + c.b.nz - AB::Expr::from(c.a.nz) * c.b.nz);

    // round_fp32(0, (ma << (ea - e)) + (mb << (eb - e)), e - 23), with e the small exponent
    builder.assert_bool(c.carry);
    let p = big_sig * c.pow + small_sig;
    let pow = AB::Expr::from(c.pow) * (AB::Expr::ONE + c.carry);
    let sig = eval_round::<AB>(builder, &c.round, p, pow, c.nz.into());
    let biased = big_biased + c.carry;
    range_check::<AB>(builder, (AB::Expr::from_u64(BIASED_MAX) - biased.clone()) * c.nz, &c.biased_max, EXP_DIFF_BITS);
    builder.assert_eq(c.out, (biased - AB::Expr::ONE) * c.nz * AB::Expr::from_u64(1 << 23) + sig);
    (a_bits, b_bits)
}

// ---------------------------------------------------------------- witness

/// Fills the columns for P with its leading bit at 23 + sh (P = 0 allowed) and returns
/// sig + up.
pub fn fill_round<F: Field>(c: &mut RoundCols<F>, p: u64, sh: u32) -> u64 {
    let pow = 1u64 << sh;
    let (sig, rem) = (p >> sh, p & (pow - 1));
    debug_assert!(p == 0 || (1 << 23..1 << 24).contains(&sig));
    let lsb = sig & 1;
    let t = 2 * rem + lsb + pow - 1;
    let up = t >> (sh + 1);
    let rest = t & (2 * pow - 1);
    range::fill(&mut c.half, (sig.saturating_sub(1 << 23) >> 1) as i64);
    c.lsb = F::from_u64(lsb);
    range::fill(&mut c.rem, rem as i64);
    range::fill(&mut c.rem_slack, (pow - 1 - rem) as i64);
    c.up = F::from_u64(up);
    range::fill(&mut c.rest, rest as i64);
    range::fill(&mut c.rest_slack, (2 * pow - 1 - rest) as i64);
    sig + up
}

/// The result pattern from the rounded significand (0 for a zero result) and the biased
/// exponent before the rounding carry.
fn pattern(sign: u64, biased: i64, sig: u64) -> Result<u32, OutOfScope> {
    if sig == 0 {
        return Ok((sign << 31) as u32);
    }
    if !(1..=BIASED_MAX as i64).contains(&biased) {
        return Err(OutOfScope(format!("FP32 result with biased exponent {biased} is not normal")));
    }
    Ok(((sign << 31) + (((biased - 1) as u64) << 23) + sig) as u32)
}

/// Fills the columns and returns `fp32_mul(a_bits, b_bits)`.
pub fn fill_mul<F: Field>(c: &mut MulCols<F>, a_bits: u32, b_bits: u32) -> Result<u32, OutOfScope> {
    let (sa, _, ma) = decode::fill_fp32(&mut c.a, a_bits)?;
    let (sb, _, mb) = decode::fill_fp32(&mut c.b, b_bits)?;
    let raw = (ma * mb) as u64;
    let carry = (raw >> 47) as u32;
    c.raw = F::from_u64(raw);
    c.carry = F::from_u32(carry);
    c.nz = F::from_bool(raw != 0);
    let sig = fill_round(&mut c.round, raw, MUL_SHIFT as u32 + carry);
    let biased = ((a_bits >> 23) & 0xFF) as i64 + ((b_bits >> 23) & 0xFF) as i64 - 127 + carry as i64;
    let nz = (raw != 0) as i64;
    range::fill(&mut c.biased_min, ((biased - 1) * nz).max(0));
    range::fill(&mut c.biased_max, ((BIASED_MAX as i64 - biased) * nz).max(0));
    pattern((sa ^ sb) as u64, biased, sig)
}

/// Fills the columns and returns `fp32_add(a_bits, b_bits)` for non-negative operands.
pub fn fill_add<F: Field>(c: &mut AddCols<F>, a_bits: u32, b_bits: u32) -> Result<u32, OutOfScope> {
    let (sa, _, ma) = decode::fill_fp32(&mut c.a, a_bits)?;
    let (sb, _, mb) = decode::fill_fp32(&mut c.b, b_bits)?;
    assert!(sa == 0 && sb == 0, "fp32_add takes non-negative values: {a_bits:#010x}, {b_bits:#010x}");
    let (ba, bb) = (((a_bits >> 23) & 0xFF) as i64, ((b_bits >> 23) & 0xFF) as i64);
    let swap = bb > ba;
    let ((big_biased, big_sig), (small_biased, small_sig)) = if swap { ((bb, mb), (ba, ma)) } else { ((ba, ma), (bb, mb)) };
    let d = big_biased - small_biased;
    let capped = d >= SHIFT_CAP as i64;
    let shift = d.min(SHIFT_CAP as i64) as u32;
    let p = ((big_sig as u64) << shift) + small_sig as u64;
    let carry = (p >> (24 + shift)) as u32;
    c.swap = F::from_bool(swap);
    c.shift = F::from_u32(shift);
    c.capped = F::from_bool(capped);
    range::fill(&mut c.cap_slack, if capped { d - SHIFT_CAP as i64 } else { 0 });
    c.pow = fe(1 << shift);
    c.carry = F::from_u32(carry);
    c.nz = F::from_bool(p != 0);
    let sig = fill_round(&mut c.round, p, shift + carry);
    let biased = big_biased + carry as i64;
    range::fill(&mut c.biased_max, if p != 0 { (BIASED_MAX as i64 - biased).max(0) } else { 0 });
    let out = pattern(0, biased, sig)?;
    c.out = F::from_u32(out);
    Ok(out)
}
