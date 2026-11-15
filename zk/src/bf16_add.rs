//! `bf16_add(a, b)` of the sampled-replay PoC (`poc/slices.py`), the residual add: both
//! BF16 operands widened to FP32, added (round to nearest even), and the sum rounded to
//! BF16 (`fp32_to_bf16_rne`). Every pair of patterns but two NaNs, whose result numpy takes
//! from the first operand in some code paths and from the second in others (out of scope).
//!
//! The operands are entries of the `Bf16` table (`decode::eval_parts`, `extract_parts`):
//! 8-bit significands sig_a, sig_b without the leading 1 below 2^-126 (biased 1, as for the
//! smallest normal numbers), and their classes (`decode::eval_class`).
//!
//! Special operands (`inf_a`, `inf_b`; NaN: not finite and not inf), each case with a gate
//! on the result, exactly one open:
//!   * a NaN operand: the result is that operand with its quiet bit (bit 6) set;
//!   * +inf + -inf (`invalid`): the default NaN 0xFFC0 (FP32 0xFFC00000);
//!   * any other sum with an infinite operand: that operand.
//!
//! Finite operands (inf and NaN replaced by +0 on this path): with the big operand the one
//! of larger magnitude and d the difference of the biased exponents, the exact sum is
//! ±P · 2^(biased_small − 134) for
//!
//! ```text
//! P = sig_big · 2^d ± sig_small        (− iff the signs differ)
//! ```
//!
//! For d < 10, P < 2^18 is exact in FP32 (its last place is at least 2^-133), so the FP32
//! sum is P, normalised: the gadget forms its pattern and rounds it with `epilogue::eval`.
//! For d >= 10 the small operand lies below a quarter of the big one's last BF16 place
//! (sig_small < 2^8, also for a subnormal), and so does the FP32 sum's distance to the big
//! operand, which is therefore the result (also just below a power of two, where the tie at
//! a quarter goes to the even big operand); the gadget caps d at 10, where P rounds to the
//! big operand as well.
//!
//! Normalisation: N = P · 2^z, z in 0..=18, so the FP32 biased exponent is
//! biased_big − shift + 11 − z. Either N lies in [2^18, 2^19) (`lead`) and the biased
//! exponent in [1, 254], or it is 255 (`of`): the sum overflows to ±inf; or the sum is
//! subnormal (`low`): the biased exponent is 1 and N < 2^18, i.e. the z of exponent 1,
//! biased_big − shift + 10, is below the leading bit's. The FP32 fraction is
//! (N − 2^18 · lead) · 2^5, the pattern (biased · lead) · 2^23 + fraction. These cases
//! exclude each other: for `lead` z is the leading bit's and the exponent at least 1, for
//! `low` z lies below it and the exponent is 1. The exponent is at most biased_big + 1,
//! i.e. 255. A zero sum is +0, or −0 for two negative zeros.
//!
//! No wrap-around: shift and z are entries of `Pow2` below 32, so −2^8 < P < 2^39, which is 0
//! modulo p only if it is 0 (`nz`, `is_nonzero`: a zero sum cannot claim the big operand's
//! sign), and N is checked to be in [0, 2^19). P · 2^z = N modulo p ~ 2^64 holds over the
//! integers:
//!   * P < 0: |P| · 2^z < 2^39, so p − |P| · 2^z is far above 2^19;
//!   * P >= 0, z <= 24: P · 2^z < 2^63 < p;
//!   * P >= 0, z >= 25: P · 2^z = N + k·p with 1 <= k < 2^7 needs N + k = 0 modulo 2^25
//!     (p = 1 modulo 2^32), but 0 < N + k < 2^20.
//!
//! The exponent's bounds are integers in (−2^9, 2^9), checked in one limb each.

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::decode::{self, Bf16Cols, ClassCols, OutOfScope};
use crate::epilogue::{self, EpilogueCols};
use crate::gadgets::fill::nonzero;
use crate::gadgets::{is_nonzero, not, xor};
use crate::range::{self, checked_value, range_check};
use crate::table::lookup_pow2;

/// The cap of the exponent difference.
pub const SHIFT_CAP: i64 = 10;
/// The leading bit of N.
const LEAD: usize = 18;
/// Differences of exponents to their bounds: one limb.
const EXP_DIFF_BITS: usize = 16;
/// The largest biased exponent of the FP32 sum: its overflow.
const BIASED_INF: u64 = 255;
/// The NaN operand's stored fraction below its quiet bit: 6 bits.
const PAYLOAD_BITS: usize = 6;
/// The default NaN of an invalid operation (x86), as BF16.
pub const DEFAULT_NAN: u16 = 0xFFC0;
/// The quiet bit of a BF16 NaN.
const QUIET: u16 = 1 << 6;

#[repr(C)]
pub struct Bf16AddCols<T> {
    pub a: Bf16Cols<T>,
    pub b: Bf16Cols<T>,
    /// The operands' classes.
    pub a_class: ClassCols<T>,
    pub b_class: ClassCols<T>,
    /// 1 iff a is ±inf. **Proof helper**.
    pub inf_a: T,
    /// 1 iff b is ±inf. **Proof helper**.
    pub inf_b: T,
    /// 1 iff a and b are infinities of opposite signs: the default NaN. **Proof helper**.
    pub invalid: T,
    /// The NaN operand's quiet bit (bit 6), unused without one. **Proof helper**.
    pub quiet: T,
    /// The NaN operand's bits 0..6, one limb (6 bits). **Proof helper**.
    pub payload: [T; 1],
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
    /// 1 iff P != 0. **Proof helper**.
    pub nz: T,
    /// 1 / P, or anything if it is 0. **Proof helper** for `nz`.
    pub nz_inv: T,
    /// 1 iff the FP32 sum is subnormal: N < 2^18 at biased exponent 1. **Proof helper**.
    pub low: T,
    /// N − 2^18 · lead (0 for P = 0), 18 bits: the FP32 fraction is this · 2^5.
    pub frac: [T; 2],
    /// 1 iff the FP32 sum overflows to ±inf: biased exponent 255. **Proof helper**.
    pub of: T,
    /// biased − 1 for a normal sum, biased − 255 if it overflows, else 0; one limb.
    /// **Proof helper**.
    pub biased_min: [T; 1],
    /// 254 − biased for a normal sum that does not overflow, else 0; one limb. **Proof
    /// helper**.
    pub biased_max: [T; 1],
    /// The finite sum as BF16.
    pub cast: EpilogueCols<T>,
    /// The result. **Reference value** (`bf16_add`'s return value).
    pub out: T,
}

pub const NUM_ADD_COLS: usize = size_of::<Bf16AddCols<u8>>();

/// Returns the patterns of a, b and of `bf16_add(a, b)`.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &Bf16AddCols<AB::Var>) -> (AB::Expr, AB::Expr, AB::Expr)
where
    AB::F: Field,
{
    let (a_bits, a) = decode::eval_parts::<AB>(builder, &c.a);
    let (b_bits, b) = decode::eval_parts::<AB>(builder, &c.b);
    decode::eval_class::<AB>(builder, &c.a_class, c.a.biased.into(), a.sig.clone());
    decode::eval_class::<AB>(builder, &c.b_class, c.b.biased.into(), b.sig.clone());
    let (fa, fb) = (c.a_class.fin, c.b_class.fin);

    // inf: not finite, significand 0; NaN: not finite, significand != 0; not both NaN
    builder.assert_eq(c.inf_a, not::<AB>(fa) * not::<AB>(c.a_class.snz));
    builder.assert_eq(c.inf_b, not::<AB>(fb) * not::<AB>(c.b_class.snz));
    let nan_a = not::<AB>(fa) - c.inf_a;
    let nan_b = not::<AB>(fb) - c.inf_b;
    builder.assert_zero(nan_a.clone() * nan_b.clone());
    builder.assert_eq(c.invalid, AB::Expr::from(c.inf_a) * c.inf_b * c.sub);
    // the NaN operand's quiet bit and payload: its significand, the stored bits
    builder.assert_bool(c.quiet);
    let payload = checked_value::<AB>(builder, &c.payload, PAYLOAD_BITS);
    let mant = AB::Expr::from_u64(1 << PAYLOAD_BITS) * c.quiet + payload;
    builder.when(nan_a.clone()).assert_eq(a.sig.clone(), mant.clone());
    builder.when(nan_b.clone()).assert_eq(b.sig.clone(), mant);

    // the finite path: inf and NaN count as +0 (biased 1, significand 0)
    let biased_a = AB::Expr::from(c.a.biased) - AB::Expr::from_u64(254) * not::<AB>(fa);
    let biased_b = AB::Expr::from(c.b.biased) - AB::Expr::from_u64(254) * not::<AB>(fb);
    let sig_a = a.sig * fa;
    let sig_b = b.sig * fb;

    // the big operand and the small one
    builder.assert_bool(c.swap);
    let pick = |x: AB::Expr, y: AB::Expr| x.clone() + (y - x) * c.swap;
    builder.assert_eq(c.big_sign, pick(a.sign.clone(), b.sign.clone()));
    builder.assert_eq(c.big_biased, pick(biased_a.clone(), biased_b.clone()));
    builder.assert_eq(c.big_sig, pick(sig_a.clone(), sig_b.clone()));
    let small_biased = biased_a + biased_b - c.big_biased;
    let small_sig = sig_a + sig_b - c.big_sig;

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

    // N = P · 2^z in [2^18, 2^19) (lead), below 2^18 at biased 1 (low), or P = 0
    is_nonzero::<AB>(builder, c.p.into(), c.nz, c.nz_inv);
    builder.assert_bool(c.low);
    let lead = AB::Expr::from(c.nz) - c.low;
    builder.assert_bool(lead.clone());
    lookup_pow2::<AB>(builder, c.z.into(), c.pz.into(), AB::Expr::ZERO);
    let frac = checked_value::<AB>(builder, &c.frac, LEAD);
    builder.assert_eq(AB::Expr::from(c.p) * c.pz, AB::Expr::from_u64(1 << LEAD) * lead.clone() + frac.clone());
    let biased = AB::Expr::from(c.big_biased) - c.shift + AB::Expr::from_u64(LEAD as u64 - 7) - c.z;
    builder.when(c.low).assert_one(biased.clone());

    // lead: 1 <= biased <= 254, or biased = 255 (of)
    builder.assert_bool(c.of);
    builder.assert_zero(AB::Expr::from(c.of) * (AB::Expr::ONE - lead.clone()));
    let kept = lead - c.of;
    let low = kept.clone() * (biased.clone() - AB::Expr::ONE) + AB::Expr::from(c.of) * (biased.clone() - AB::Expr::from_u64(BIASED_INF));
    range_check::<AB>(builder, low, &c.biased_min, EXP_DIFF_BITS);
    range_check::<AB>(builder, kept.clone() * (AB::Expr::from_u64(BIASED_INF - 1) - biased.clone()), &c.biased_max, EXP_DIFF_BITS);

    // the FP32 sum: the big operand's sign; a zero sum is −0 only for two negative zeros
    let sign = AB::Expr::from(c.nz) * c.big_sign + not::<AB>(c.nz) * a.sign * b.sign;
    let bits = sign * AB::Expr::from_u64(1 << 31)
        + (kept * biased + AB::Expr::from(c.of) * AB::Expr::from_u64(BIASED_INF)) * AB::Expr::from_u64(1 << 23)
        + not::<AB>(c.of) * frac * AB::Expr::from_u64(1 << (23 - LEAD));
    let cast = epilogue::eval::<AB>(builder, &c.cast, bits);

    // the result: the finite sum, the quiet NaN operand, the default NaN, or the inf operand
    builder.when(AB::Expr::from(fa) * fb).assert_eq(c.out, cast);
    let quieted = |bits: AB::Expr| bits + not::<AB>(c.quiet) * AB::Expr::from_u64(QUIET as u64);
    builder.when(nan_a).assert_eq(c.out, quieted(a_bits.clone()));
    builder.when(nan_b).assert_eq(c.out, quieted(b_bits.clone()));
    builder.when(c.invalid).assert_eq(c.out, AB::Expr::from_u64(DEFAULT_NAN as u64));
    // a is inf and b finite or inf of the same sign; b is inf and a finite
    builder.when(AB::Expr::from(c.inf_a) * (AB::Expr::from(fb) + c.inf_b - c.invalid)).assert_eq(c.out, a_bits.clone());
    builder.when(AB::Expr::from(c.inf_b) * fa).assert_eq(c.out, b_bits.clone());
    (a_bits, b_bits, c.out.into())
}

/// Fills the columns and returns `bf16_add(a, b)`; two NaN operands are out of scope.
pub fn fill<F: Field>(c: &mut Bf16AddCols<F>, a: u16, b: u16) -> Result<u16, OutOfScope> {
    let (sa, _, ma) = decode::fill_parts(&mut c.a, a);
    let (sb, _, mb) = decode::fill_parts(&mut c.b, b);
    let (ba, bb) = (((a >> 7) & 0xFF).max(1) as i64, ((b >> 7) & 0xFF).max(1) as i64);
    decode::fill_class(&mut c.a_class, ba, ma);
    decode::fill_class(&mut c.b_class, bb, mb);
    let (inf_a, inf_b) = (ba == 255 && ma == 0, bb == 255 && mb == 0);
    let (nan_a, nan_b) = (ba == 255 && ma != 0, bb == 255 && mb != 0);
    if nan_a && nan_b {
        return Err(OutOfScope(format!("two NaN operands {a:#06x} + {b:#06x}: numpy's result depends on its code path")));
    }
    let invalid = inf_a && inf_b && sa != sb;
    c.inf_a = F::from_bool(inf_a);
    c.inf_b = F::from_bool(inf_b);
    c.invalid = F::from_bool(invalid);
    let mant = if nan_a { ma } else if nan_b { mb } else { 0 };
    c.quiet = F::from_i64(mant >> PAYLOAD_BITS);
    range::fill(&mut c.payload, mant & 0x3F);

    // the finite path, inf and NaN as +0
    let finite = |biased: i64, sig: i64| if biased == 255 { (1, 0) } else { (biased, sig) };
    let ((ba, ma), (bb, mb)) = (finite(ba, ma), finite(bb, mb));
    let swap = (bb, mb) > (ba, ma);
    let ((big_sign, big_biased, big_sig), (small_biased, small_sig)) = if swap { ((sb, bb, mb), (ba, ma)) } else { ((sa, ba, ma), (bb, mb)) };
    let d = big_biased - small_biased;
    let capped = d >= SHIFT_CAP;
    let shift = d.min(SHIFT_CAP);
    let sub = sa != sb;
    let p = (big_sig << shift) + if sub { -small_sig } else { small_sig };
    let nz = p != 0;
    // z: the leading bit's, or less where the exponent would fall below 1 (subnormal)
    let z_lead = if nz { LEAD as i64 - p.ilog2() as i64 } else { 0 };
    let low = nz && big_biased - shift + LEAD as i64 - 7 - z_lead < 1;
    let z = if low { big_biased - shift + LEAD as i64 - 8 } else { z_lead };
    let lead = nz && !low;
    let frac = (p << z) - ((lead as i64) << LEAD);
    let biased = big_biased - shift + LEAD as i64 - 7 - z;
    let of = lead && biased >= BIASED_INF as i64;

    c.swap = F::from_bool(swap);
    (c.big_sign, c.big_biased, c.big_sig) = (F::from_i64(big_sign), F::from_i64(big_biased), F::from_i64(big_sig));
    c.sub = F::from_bool(sub);
    c.shift = F::from_i64(shift);
    c.capped = F::from_bool(capped);
    range::fill(&mut c.cap_slack, if capped { d - SHIFT_CAP } else { 0 });
    c.pow = F::from_u64(1 << shift);
    c.p = F::from_i64(p);
    (c.z, c.pz) = (F::from_i64(z), F::from_u64(1 << z));
    (c.nz, c.nz_inv) = nonzero(p);
    c.low = F::from_bool(low);
    range::fill(&mut c.frac, frac);
    c.of = F::from_bool(of);
    let (min, max) = match (lead, of) {
        (_, true) => (biased - BIASED_INF as i64, 0),
        (true, _) => (biased - 1, BIASED_INF as i64 - 1 - biased),
        _ => (0, 0),
    };
    range::fill(&mut c.biased_min, min);
    range::fill(&mut c.biased_max, max);

    let sign = if nz { big_sign } else { sa & sb };
    let bits = match (lead, of) {
        (_, true) => ((sign as u32) << 31) | 0x7F80_0000,
        (true, _) => ((sign as u32) << 31) | ((biased as u32) << 23) | ((frac as u32) << (23 - LEAD)),
        _ => ((sign as u32) << 31) | ((frac as u32) << (23 - LEAD)),
    };
    let cast = epilogue::fill(&mut c.cast, bits);

    let out = if nan_a {
        a | QUIET
    } else if nan_b {
        b | QUIET
    } else if invalid {
        DEFAULT_NAN
    } else if inf_a {
        a
    } else if inf_b {
        b
    } else {
        cast
    };
    c.out = F::from_u16(out);
    Ok(out)
}
