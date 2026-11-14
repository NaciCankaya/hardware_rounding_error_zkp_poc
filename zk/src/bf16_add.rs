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
//! i.e. 255. A zero sum (`nz` = 0, which holds exactly for P = 0) is +0, or −0 for two
//! negative zeros.
//!
//! No wrap-around: shift and z are entries of `Pow2` below 32, so −2^8 < P < 2^39, and N
//! is checked to be in [0, 2^19). P · 2^z = N modulo p ~ 2^64 holds over the integers:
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
    /// 1 / P, or anything if P = 0. **Proof helper** for `nz`.
    pub p_inv: T,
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
    // nz = 1 iff P != 0, in both directions: a zero sum taken as non-zero would be a subnormal
    // number of fraction 0 with the big operand's sign, -0 for +0 + -0 or x - x
    is_nonzero::<AB>(builder, c.p.into(), c.nz, c.p_inv);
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
    (c.nz, c.p_inv) = nonzero(p);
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

#[cfg(test)]
mod tests {
    //! A witness per constraint that holds every other one (`faults.rs`): `over` fills an add as
    //! its constraints derive it, from the operands and from what a prover claims in place of a
    //! derived value. With no claim it is `fill`. A constraint without such a witness follows
    //! from the others.

    use std::collections::BTreeSet;

    use p3_field::PrimeField64;

    use super::*;
    use crate::cols::view;
    use crate::epilogue::tests as cast;
    use crate::faults::{Broken, Only, bit, breaks, cells, f, fi, flag, int, limbs, pow2, probe, trace, verdicts};
    use crate::stark::Val;
    use crate::table::Table;

    const ZERO: Val = Val::ZERO;
    const ONE: Val = Val::ONE;

    fn add_eval<AB: InteractionBuilder>(builder: &mut AB, c: &Bf16AddCols<AB::Var>)
    where
        AB::F: Field,
    {
        eval::<AB>(builder, c);
    }

    probe!(Probe, Bf16AddCols, add_eval);

    /// What a prover claims of an add in place of a derived value.
    #[derive(Clone, Copy, Default)]
    struct Over {
        inf_a: Option<Val>,
        inf_b: Option<Val>,
        invalid: Option<Val>,
        quiet: Option<Val>,
        payload: Option<Val>,
        swap: Option<Val>,
        big_sign: Option<Val>,
        big_biased: Option<Val>,
        big_sig: Option<Val>,
        sub: Option<Val>,
        capped: Option<Val>,
        shift: Option<Val>,
        cap_slack: Option<Val>,
        pow: Option<Val>,
        p: Option<Val>,
        nz: Option<Val>,
        low: Option<Val>,
        z: Option<Val>,
        pz: Option<Val>,
        frac: Option<Val>,
        of: Option<Val>,
        biased_min: Option<Val>,
        biased_max: Option<Val>,
        cast: cast::Over,
        out: Option<Val>,
    }

    fn over(c: &mut Bf16AddCols<Val>, a: u16, b: u16, o: &Over) {
        decode::fill_parts(&mut c.a, a);
        decode::fill_parts(&mut c.b, b);
        let ((sa, ba, ma), (sb, bb, mb)) = ((c.a.sign, c.a.biased, c.a.sig), (c.b.sign, c.b.biased, c.b.sig));
        decode::fill_class(&mut c.a_class, int(ba) as i64, int(ma) as i64);
        decode::fill_class(&mut c.b_class, int(bb) as i64, int(mb) as i64);
        let (fa, snz_a, fb, snz_b) = (c.a_class.fin, c.a_class.snz, c.b_class.fin, c.b_class.snz);

        // the special operands
        let inf_a = o.inf_a.unwrap_or((ONE - fa) * (ONE - snz_a));
        let inf_b = o.inf_b.unwrap_or((ONE - fb) * (ONE - snz_b));
        let (nan_a, nan_b) = (ONE - fa - inf_a, ONE - fb - inf_b);
        let sub = o.sub.unwrap_or(sa + sb - (sa * sb).double());
        let invalid = o.invalid.unwrap_or(inf_a * inf_b * sub);
        let mant = if nan_a != ZERO { ma } else if nan_b != ZERO { mb } else { ZERO };
        let quiet = o.quiet.unwrap_or(f(mant.as_canonical_u64() >> PAYLOAD_BITS));
        let payload = o.payload.unwrap_or(mant - f(1 << PAYLOAD_BITS) * quiet);

        // the finite path: the big operand, the shift and P
        let (biased_a, biased_b) = (ba - f(254) * (ONE - fa), bb - f(254) * (ONE - fb));
        let (sig_a, sig_b) = (ma * fa, mb * fb);
        let swap = o.swap.unwrap_or(bit((int(biased_b), int(sig_b)) > (int(biased_a), int(sig_a))));
        let pick = |x: Val, y: Val| x + (y - x) * swap;
        let big_sign = o.big_sign.unwrap_or(pick(sa, sb));
        let big_biased = o.big_biased.unwrap_or(pick(biased_a, biased_b));
        let big_sig = o.big_sig.unwrap_or(pick(sig_a, sig_b));
        let d = big_biased.double() - biased_a - biased_b;
        let capped = o.capped.unwrap_or(bit(int(d) >= SHIFT_CAP as i128));
        let shift = o.shift.unwrap_or(if capped == ZERO { d } else { f(SHIFT_CAP as u64) });
        let cap_slack = o.cap_slack.unwrap_or((d - f(SHIFT_CAP as u64)) * capped);
        let pow = o.pow.unwrap_or(pow2(shift));
        let p = o.p.unwrap_or(big_sig * pow + (ONE - sub.double()) * (sig_a + sig_b - big_sig));

        // the normalisation: z is the leading bit's, or less where the exponent would be below 1
        let (nz, p_inv) = flag(p, o.nz);
        let exponent = |z: i128| int(big_biased) - int(shift) + LEAD as i128 - 7 - z;
        let z_lead = if int(p) > 0 { LEAD as i128 - i128::from(int(p).ilog2()) } else { 0 };
        let is_low = p != ZERO && exponent(z_lead) < 1;
        let low = o.low.unwrap_or(bit(is_low));
        let z = o.z.unwrap_or(fi(if is_low { exponent(0) - 1 } else { z_lead }));
        let pz = o.pz.unwrap_or(pow2(z));
        let lead = nz - low;
        let frac = o.frac.unwrap_or(p * pz - f(1 << LEAD) * lead);
        let biased = big_biased - shift + f(LEAD as u64 - 7) - z;

        // the exponent's bounds, the FP32 sum and the result
        let of = o.of.unwrap_or(bit(lead == ONE && int(biased) >= BIASED_INF as i128));
        let kept = lead - of;
        let biased_min = o.biased_min.unwrap_or(kept * (biased - ONE) + of * (biased - f(BIASED_INF)));
        let biased_max = o.biased_max.unwrap_or(kept * (f(BIASED_INF - 1) - biased));
        let sign = nz * big_sign + (ONE - nz) * sa * sb;
        let bits = sign * f(1 << 31) + (kept * biased + of * f(BIASED_INF)) * f(1 << 23) + (ONE - of) * frac * f(1 << (23 - LEAD));
        let finite = cast::over(&mut c.cast, bits, &o.cast).0;
        let quieted = |bits: u16| f(u64::from(bits)) + (ONE - quiet) * f(u64::from(QUIET));
        let out = o.out.unwrap_or(if fa * fb != ZERO {
            finite
        } else if nan_a != ZERO {
            quieted(a)
        } else if nan_b != ZERO {
            quieted(b)
        } else if invalid != ZERO {
            f(u64::from(DEFAULT_NAN))
        } else if inf_a != ZERO {
            f(u64::from(a))
        } else {
            f(u64::from(b))
        });

        (c.inf_a, c.inf_b, c.invalid, c.quiet, c.payload) = (inf_a, inf_b, invalid, quiet, limbs(payload));
        (c.swap, c.big_sign, c.big_biased, c.big_sig, c.sub) = (swap, big_sign, big_biased, big_sig, sub);
        (c.shift, c.capped, c.cap_slack, c.pow, c.p) = (shift, capped, limbs(cap_slack), pow, p);
        (c.z, c.pz, c.nz, c.p_inv, c.low, c.frac) = (z, pz, nz, p_inv, low, limbs(frac));
        (c.of, c.biased_min, c.biased_max, c.out) = (of, limbs(biased_min), limbs(biased_max), out);
    }

    fn cheat((a, b): (u16, u16), o: Over) -> Broken {
        breaks(
            &Probe,
            &trace(|c: &mut Bf16AddCols<Val>, cheat| {
                let (a, b, o) = if cheat { (a, b, o) } else { (0, 0, Over::default()) };
                over(c, a, b, &o);
            }),
        )
    }

    /// One more than the honest add's value of a column.
    fn more((a, b): (u16, u16), col: fn(&Bf16AddCols<Val>) -> Val) -> Option<Val> {
        Some(col(view(&cells(|c: &mut Bf16AddCols<Val>| over(c, a, b, &Over::default())))) + ONE)
    }

    // Operand pairs, by the distance d of their exponents and the FP32 sum's biased exponent.
    /// d = 1, exponent 129.
    const SUM: (u16, u16) = (0x3FC1, 0x4023);
    /// Opposite signs, exponent 127.
    const DIFF: (u16, u16) = (0x3FC1, 0xC023);
    /// d = 0, exponent 128.
    const EVEN: (u16, u16) = (0x3F81, 0x3F83);
    const SAME: (u16, u16) = (0x3FC1, 0x3FC1);
    /// d = 10, the cap itself, and d = 11.
    const AT_10: (u16, u16) = (0x3FC1, 0x44A3);
    const FAR: (u16, u16) = (0x3FC1, 0x4523);
    /// Subnormal sums.
    const LOW: (u16, u16) = (0x0041, 0x0023);
    const TINY: (u16, u16) = (0x0001, 0x0002);
    const TOO_BIG: (u16, u16) = (0x7F7F, 0x7F7F);
    const INF: (u16, u16) = (0x7F80, 0x3FC1);
    const INVALID: (u16, u16) = (0x7F80, 0xFF80);
    /// A signalling NaN (stored fraction 0x21) and a quiet one (0x61).
    const SNAN: (u16, u16) = (0x7FA1, 0x3FC1);
    const QNAN: (u16, u16) = (0x7FE1, 0x3FC1);

    fn swapped((a, b): (u16, u16)) -> (u16, u16) {
        (b, a)
    }

    #[test]
    fn mirror_is_fill() {
        let pairs = [SUM, DIFF, EVEN, SAME, AT_10, FAR, LOW, TINY, TOO_BIG, INF, INVALID, SNAN, QNAN, (0, 0), (0x8000, 0x8000), (0, 0x8000), (0x3FC1, 0xBFC1), (0x7F80, 0x7F80), (0x0001, 0x8001), (0x0080, 0x8001), (0x7F7F, 0xFF7F), (0x3F80, 0xBF7F)];
        for (a, b) in pairs.into_iter().flat_map(|p| [p, swapped(p)]) {
            let honest = cells(|c: &mut Bf16AddCols<Val>| {
                fill(c, a, b).unwrap();
            });
            let mirror = cells(|c: &mut Bf16AddCols<Val>| over(c, a, b, &Over::default()));
            assert_eq!(honest, mirror, "{a:#06x} + {b:#06x}");
            assert!(cheat((a, b), Over::default()).nothing(), "{a:#06x} + {b:#06x}");
        }
    }

    #[test]
    fn every_constraint_is_needed() {
        use Only::*;
        let d = Over::default();
        let half = Val::TWO.inverse();
        let found = vec![
            // the special operands: inf as a NaN (the sum a NaN), two NaNs, inf + x as invalid
            ("a is inf", Constraint, cheat(INF, Over { inf_a: Some(ZERO), ..d })),
            ("b is inf", Constraint, cheat(swapped(INF), Over { inf_b: Some(ZERO), ..d })),
            ("not two NaNs", Constraint, cheat((0x7FA1, 0x7FA1), d)),
            ("invalid", Constraint, cheat(INF, Over { invalid: Some(ONE), ..d })),
            ("quiet is a bit", Constraint, cheat(SNAN, Over { quiet: Some(half), ..d })),
            ("a's quiet bit", Constraint, cheat(SNAN, Over { quiet: Some(ONE), payload: Some(f(0x21)), ..d })),
            ("b's quiet bit", Constraint, cheat(swapped(SNAN), Over { quiet: Some(ONE), payload: Some(f(0x21)), ..d })),
            ("the range of the payload", Range(1), cheat(QNAN, Over { quiet: Some(ZERO), ..d })),
            // the big operand: the sum with the small one's sign, at twice the exponent
            // difference, with one unit moved between the significands
            ("swap is a bit", Constraint, cheat(SAME, Over { swap: Some(half), ..d })),
            ("the big operand's sign", Constraint, cheat(DIFF, Over { big_sign: Some(ZERO), ..d })),
            ("the big operand's exponent", Constraint, cheat(SUM, Over { big_biased: more(SUM, |c| c.big_biased), ..d })),
            ("the big operand's significand", Constraint, cheat(SUM, Over { big_sig: more(SUM, |c| c.big_sig), ..d })),
            // the shift
            ("capped is a bit", Constraint, cheat(AT_10, Over { capped: Some(half), ..d })),
            ("the shift", Constraint, cheat(SUM, Over { shift: Some(f(2)), ..d })),
            ("the cap's shift", Constraint, cheat(FAR, Over { shift: Some(f(9)), ..d })),
            // capped at d = 1: the small operand 2^9 times too small
            ("capped only from 10", Range(1), cheat(SUM, Over { capped: Some(ONE), ..d })),
            ("the cap's slack", Constraint, cheat(FAR, Over { cap_slack: more(FAR, |c| c.cap_slack[0]), ..d })),
            // the small operand as the big one, d = -1 with 2^d "=" 1
            ("2^shift", Lookup(Table::Pow2), cheat(SUM, Over { swap: Some(ZERO), pow: Some(ONE), ..d })),
            // P: a sum as a difference
            ("sub", Constraint, cheat(SUM, Over { sub: Some(ONE), ..d })),
            ("P", Constraint, cheat(SUM, Over { p: more(SUM, |c| c.p), ..d })),
            // the normalisation: a sum as a zero with a fraction (a subnormal number), a
            // subnormal sum doubled, N one place below and above its leading bit
            ("P is not 0", Constraint, cheat(SUM, Over { nz: Some(ZERO), z: Some(ZERO), ..d })),
            // +0 + -0 and x - x as non-zero, subnormal with fraction 0: the big operand's sign,
            // -0. Found by the uniqueness check (`research/constraint_uniqueness.py`); the
            // constraint was missing.
            ("P is 0", Constraint, cheat((0x0000, 0x8000), Over { swap: Some(ONE), nz: Some(ONE), low: Some(ONE), z: Some(f(11)), ..d })),
            ("P is 0, x - x", Constraint, cheat((0x0001, 0x8001), Over { swap: Some(ONE), nz: Some(ONE), low: Some(ONE), z: Some(f(11)), ..d })),
            ("2^z", Lookup(Table::Pow2), cheat(TINY, Over { pz: Some(f(1 << 12)), ..d })),
            ("N >= 2^18", Range(1), cheat(SUM, Over { z: Some(f(8)), ..d })),
            ("N < 2^19", Range(1), cheat(SUM, Over { z: Some(f(10)), ..d })),
            ("N", Constraint, cheat(SUM, Over { frac: more(SUM, |c| c.frac[0]), ..d })),
            // a normal sum as a subnormal one
            ("low only at the lowest exponent", Constraint, cheat(SUM, Over { low: Some(ONE), z: Some(f(8)), ..d })),
            // the exponent's bounds: of = 1/2 (the mean of the sum and inf), a finite sum as
            // inf, a subnormal sum with the exponent 0 and a leading 1, an overflow as a NaN
            ("of is a bit", Constraint, cheat(EVEN, Over { of: Some(half), ..d })),
            ("the bound of an overflow", Range(1), cheat(SUM, Over { of: Some(ONE), ..d })),
            ("the lowest exponent", Range(1), cheat(LOW, Over { low: Some(ZERO), z: Some(f(12)), ..d })),
            ("the low bound's slack", Constraint, cheat(SUM, Over { biased_min: more(SUM, |c| c.biased_min[0]), ..d })),
            ("the highest exponent", Range(1), cheat(TOO_BIG, Over { of: Some(ZERO), ..d })),
            ("the high bound's slack", Constraint, cheat(SUM, Over { biased_max: more(SUM, |c| c.biased_max[0]), ..d })),
            // the result of each case
            ("the finite sum", Constraint, cheat(SUM, Over { out: more(SUM, |c| c.out), ..d })),
            ("a NaN a", Constraint, cheat(SNAN, Over { out: more(SNAN, |c| c.out), ..d })),
            ("a NaN b", Constraint, cheat(swapped(SNAN), Over { out: more(swapped(SNAN), |c| c.out), ..d })),
            ("the invalid sum", Constraint, cheat(INVALID, Over { out: more(INVALID, |c| c.out), ..d })),
            ("an infinite a", Constraint, cheat(INF, Over { out: more(INF, |c| c.out), ..d })),
            ("an infinite b", Constraint, cheat(swapped(INF), Over { out: more(swapped(INF), |c| c.out), ..d })),
        ];
        // `eval`'s constraints by their place: 0..12 are the operands' classes (`decode.rs`)
        // and 40..44 the conversion's (`epilogue.rs`). Of the others, these follow from the
        // rest:
        //   29 (nz is a bit): from the two others of `is_nonzero`.
        //   32, 33 (low and lead = nz - low are bits): each gives the other but for one case,
        //     where nz = 0 and so P = 0: lead = 1 needs N >= 2^18, and lead = -1 a fraction of
        //     2^18.
        //   37 (of only with a leading 1): otherwise the low bound's slack is -254.
        let needed: Vec<usize> = (12..29).chain([30, 31, 34, 35, 36, 38, 39]).chain(44..50).collect();
        assert_eq!(verdicts(&found, 0), BTreeSet::from_iter(needed));
    }

    /// The honest rows of the uniqueness check (`export.rs`).
    #[test]
    fn export() {
        use crate::export::{columns, export, fp32_patterns};

        let idx = columns::<Bf16AddCols<usize>>();
        let c: &Bf16AddCols<usize> = view(&idx);
        let patterns: Vec<u16> = fp32_patterns(1200, 5).into_iter().map(|p| (p >> 16) as u16).collect();
        let named = [SUM, DIFF, EVEN, SAME, AT_10, FAR, LOW, TINY, TOO_BIG, INF, INVALID, SNAN, QNAN, (0, 0), (0x8000, 0x8000), (0, 0x8000), (0x3FC1, 0xBFC1), (0x7F80, 0x7F80), (0x0001, 0x8001), (0x0080, 0x8001), (0x7F7F, 0xFF7F), (0x3F80, 0xBF7F)];
        let mut rows = vec![];
        for (a, b) in named.into_iter().flat_map(|p| [p, swapped(p)]).chain(patterns.chunks(2).map(|p| (p[0], p[1]))) {
            let mut ok = false;
            let row = cells(|c: &mut Bf16AddCols<Val>| ok = fill(c, a, b).is_ok());
            rows.extend(ok.then_some(row));
        }
        export("bf16_add", &Probe, &[], &[c.a.pattern, c.b.pattern], &[c.out], &rows);
    }
}
