//! `bf16_add(a, b)` of the sampled-replay PoC (`poc/slices.py`), the residual add: both
//! BF16 operands widened to FP32, added (round to nearest even), and the sum rounded to
//! BF16 (`fp32_to_bf16_rne`).
//!
//! The operands have 8-bit significands sig_a, sig_b (0 for ±0). With the big operand the
//! one of larger magnitude and d the difference of the biased exponents, the exact sum is
//! ±P · 2^(biased_small − 134) for
//!
//! ```text
//! P = sig_big · 2^d ± sig_small        (− iff the signs differ)
//! ```
//!
//! For d < 10, P < 2^18 is exact in FP32, so the FP32 sum is P, normalised: the gadget
//! forms its pattern and rounds it with `epilogue::eval`. For d >= 10 the small operand
//! lies below a quarter of the big one's last BF16 place, and so does the FP32 sum's
//! distance to the big operand, which is therefore the result (also just below a power of
//! two, where the tie at a quarter goes to the even big operand); the gadget caps d at 10,
//! where P rounds to the big operand as well.
//!
//! Normalisation: N = P · 2^z in [2^18, 2^19) for a z in 1..=18, so the FP32 significand
//! is N · 2^5 and the biased exponent biased_big − shift + 11 − z. A zero sum is +0, or −0
//! for two negative zeros.
//!
//! Scope: the operands are entries of the `Bf16InScope` table (±0 or exponents in
//! [-40, 40]; `decode::eval_bf16`, not the GEMM's table of every pattern), so the sum's
//! biased exponent lies in [69, 178]: normal, no check needed.
//!
//! No wrap-around: shift and z are entries of `Pow2` below 32, so −2^8 < P < 2^39, and N
//! is checked to be 0 or in [2^18, 2^19). P · 2^z = N modulo p ~ 2^64 holds over the
//! integers:
//!   * P < 0: |P| · 2^z < 2^39, so p − |P| · 2^z is far above 2^19;
//!   * P >= 0, z <= 24: P · 2^z < 2^63 < p;
//!   * P >= 0, z >= 25: P · 2^z = N + k·p with 1 <= k < 2^7 needs N + k = 0 modulo 2^25
//!     (p = 1 modulo 2^32), but 0 < N + k < 2^20.

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::decode::{self, Bf16Cols, OutOfScope};
use crate::epilogue::{self, EpilogueCols};
use crate::gadgets::{not, xor};
use crate::range::{self, checked_value, range_check};
use crate::table::lookup_pow2;

/// The cap of the exponent difference.
pub const SHIFT_CAP: i64 = 10;
/// The leading bit of N.
const LEAD: usize = 18;
/// Differences of exponents to their bounds: one limb.
const EXP_DIFF_BITS: usize = 16;

#[repr(C)]
pub struct Bf16AddCols<T> {
    pub a: Bf16Cols<T>,
    pub b: Bf16Cols<T>,
    /// 1 iff b is the big operand: its exponent is larger, or equal with sig_b >= sig_a.
    /// **Proof helper**.
    pub swap: T,
    /// The big operand's sign, biased exponent and significand.
    pub big_sign: T,
    pub big_biased: T,
    pub big_sig: T,
    /// 1 iff the signs differ.
    pub sub: T,
    /// min(d, 10). **Proof helper**.
    pub shift: T,
    /// 1 iff shift = 10 <= d. **Proof helper**.
    pub capped: T,
    /// d − 10 if capped, else 0; one limb. **Proof helper**: proves d >= 10.
    pub cap_slack: [T; 1],
    /// 2^shift. **Proof helper**.
    pub pow: T,
    /// P.
    pub p: T,
    /// z and 2^z: P · 2^z = N. **Proof helpers**.
    pub z: T,
    pub pz: T,
    /// 1 iff P != 0.
    pub nz: T,
    /// N − 2^18 (0 for P = 0), 18 bits: the FP32 fraction is this · 2^5.
    pub frac: [T; 2],
    /// The sum as BF16.
    pub cast: EpilogueCols<T>,
}

pub const NUM_ADD_COLS: usize = size_of::<Bf16AddCols<u8>>();

/// Returns the patterns of a, b and of `bf16_add(a, b)`.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &Bf16AddCols<AB::Var>) -> (AB::Expr, AB::Expr, AB::Expr)
where
    AB::F: Field,
{
    let (a_bits, a) = decode::eval_bf16::<AB>(builder, &c.a);
    let (b_bits, b) = decode::eval_bf16::<AB>(builder, &c.b);

    // the big operand and the small one
    builder.assert_bool(c.swap);
    let pick = |x: AB::Expr, y: AB::Expr| x.clone() + (y - x) * c.swap;
    builder.assert_eq(c.big_sign, pick(a.sign.clone(), b.sign.clone()));
    builder.assert_eq(c.big_biased, pick(c.a.biased.into(), c.b.biased.into()));
    builder.assert_eq(c.big_sig, pick(a.sig.clone(), b.sig.clone()));
    let small_biased = AB::Expr::from(c.a.biased) + c.b.biased - c.big_biased;
    let small_sig = a.sig + b.sig - c.big_sig;

    // shift = min(d, 10) for d = big − small >= 0, and pow = 2^shift
    let d = AB::Expr::from(c.big_biased) - small_biased;
    builder.assert_bool(c.capped);
    builder.when(not::<AB>(c.capped)).assert_eq(c.shift, d.clone());
    builder.when(c.capped).assert_eq(c.shift, AB::Expr::from_u64(SHIFT_CAP as u64));
    range_check::<AB>(builder, (d - AB::Expr::from_u64(SHIFT_CAP as u64)) * c.capped, &c.cap_slack, EXP_DIFF_BITS);
    lookup_pow2::<AB>(builder, c.shift.into(), c.pow.into(), AB::Expr::ZERO);

    // P = sig_big · 2^shift ± sig_small >= 0
    builder.assert_eq(c.sub, xor::<AB>(a.sign.clone(), b.sign.clone()));
    builder.assert_eq(c.p, AB::Expr::from(c.big_sig) * c.pow + (AB::Expr::ONE - AB::Expr::from(c.sub) * AB::Expr::TWO) * small_sig);

    // N = P · 2^z in [2^18, 2^19), or P = 0
    builder.assert_bool(c.nz);
    builder.when(not::<AB>(c.nz)).assert_zero(c.p);
    lookup_pow2::<AB>(builder, c.z.into(), c.pz.into(), AB::Expr::ZERO);
    let frac = checked_value::<AB>(builder, &c.frac, LEAD);
    builder.assert_eq(AB::Expr::from(c.p) * c.pz, AB::Expr::from_u64(1 << LEAD) * c.nz + frac.clone());

    // the FP32 sum: the big operand's sign; a zero sum is −0 only for two negative zeros
    let sign = AB::Expr::from(c.nz) * c.big_sign + not::<AB>(c.nz) * a.sign * b.sign;
    let biased = AB::Expr::from(c.big_biased) - c.shift + AB::Expr::from_u64(LEAD as u64 - 7) - c.z;
    let bits = sign * AB::Expr::from_u64(1 << 31) + biased * c.nz * AB::Expr::from_u64(1 << 23) + frac * AB::Expr::from_u64(1 << (23 - LEAD));
    (a_bits, b_bits, epilogue::eval::<AB>(builder, &c.cast, bits))
}

/// Fills the columns and returns `bf16_add(a, b)`.
pub fn fill<F: Field>(c: &mut Bf16AddCols<F>, a: u16, b: u16) -> Result<u16, OutOfScope> {
    let (sa, _, ma) = decode::fill_bf16(&mut c.a, a)?;
    let (sb, _, mb) = decode::fill_bf16(&mut c.b, b)?;
    let (ba, bb) = (((a >> 7) & 0xFF) as i64, ((b >> 7) & 0xFF) as i64);
    let swap = (bb, mb) > (ba, ma);
    let ((big_sign, big_biased, big_sig), (small_biased, small_sig)) = if swap { ((sb, bb, mb), (ba, ma)) } else { ((sa, ba, ma), (bb, mb)) };
    let d = big_biased - small_biased;
    let capped = d >= SHIFT_CAP;
    let shift = d.min(SHIFT_CAP);
    let sub = sa != sb;
    let p = (big_sig << shift) + if sub { -small_sig } else { small_sig };
    let nz = p != 0;
    let z = if nz { LEAD as i64 - p.ilog2() as i64 } else { 0 };
    let frac = (p << z) - ((nz as i64) << LEAD);

    c.swap = F::from_bool(swap);
    (c.big_sign, c.big_biased, c.big_sig) = (F::from_i64(big_sign), F::from_i64(big_biased), F::from_i64(big_sig));
    c.sub = F::from_bool(sub);
    c.shift = F::from_i64(shift);
    c.capped = F::from_bool(capped);
    range::fill(&mut c.cap_slack, if capped { d - SHIFT_CAP } else { 0 });
    c.pow = F::from_u64(1 << shift);
    c.p = F::from_i64(p);
    (c.z, c.pz) = (F::from_i64(z), F::from_u64(1 << z));
    c.nz = F::from_bool(nz);
    range::fill(&mut c.frac, frac);

    let sign = if nz { big_sign } else { sa & sb };
    let biased = if nz { big_biased - shift + LEAD as i64 - 7 - z } else { 0 };
    let bits = ((sign as u32) << 31) | ((biased as u32) << 23) | ((frac as u32) << (23 - LEAD));
    Ok(epilogue::fill(&mut c.cast, bits))
}
