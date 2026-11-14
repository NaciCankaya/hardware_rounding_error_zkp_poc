//! Decoding the operands and the accumulator: a bit pattern -> `(sign, exp, sig)`.
//!
//! The GEMM covers every input, as the emulator (`emulator/tc_emulator.py`) decodes it:
//!   * BF16, `extract_parts`: biased 0 gives exponent -126 and the significand the 7 stored
//!     bits, without a leading 1 (0 for ±0); biased 255 gives exponent 128 and again the
//!     stored bits (0 for ±inf, whose products therefore count as zero; 1..127 for NaN);
//!     otherwise exponent biased - 127 and the significand with the leading 1.
//!   * FP32 accumulator, `fp32_parts`: as `decode_fp32`, and ±inf (biased 255, fraction 0)
//!     with significand 0, a zero term. A block FMA's accumulator is the K-walk's +0 or a
//!     result of `fixed_to_fp32_trunc`, which is never subnormal or NaN; those stay rejected.
//!
//! The product, the residual add, RMSNorm and the FP32 operands of `fp32.rs` cover every
//! pattern too (RMSNorm rejects NaN), decoded as `extract_parts` does (`eval_operand` for
//! FP32): an FP32 pattern's high half is a BF16 pattern, whose entry gives the sign,
//! `exp + 127` (1 for biased 0, 255 for inf and NaN) and the top 8 bits of the significand;
//! the significand is those bits · 2^16 plus the low half, the stored fraction for biased 0
//! and 255. Its class (`ClassCols`, `eval_class`) tells whether the value is finite
//! (`exp + 127` != 255) and whether the significand is 0: ±0 and ±inf have significand 0,
//! subnormal and normal numbers and NaN do not.
//!
//! BF16, constraints: (pattern, sign, exp + 127, sig) is looked up in the table `Bf16`
//! (`table.rs`), all 65,536 patterns with `extract_parts` (`parts_entry`), for the GEMM, the
//! residual add, RMSNorm's inputs and the FP32 operands (`eval_parts`).
//!
//! FP32 accumulator, constraints: the pattern is committed as its three fields, the sign
//! bit, the biased exponent and the stored fraction, and the pattern is their weighted sum.
//! The fraction is range-checked exactly (16-bit limbs, `range.rs`), and the checks on the
//! biased exponent accept exactly the patterns `decode_fp32` accepts and ±inf (`eval_acc`).
//! These bounds make the fields those of the pattern: the fraction below 2^23, the biased
//! exponent below 2^8, the sign a bit.
//!
//! `exp` is an expression, `biased - 127` (BF16: `exp + 127` is the table's column). For a
//! zero it is -127 (FP32; emulator: -150) or -126 (BF16, `extract_parts`), for ±inf 128.
//! It is never used for those: every use of an exponent is gated by the term being
//! non-zero, i.e. by a non-zero significand.

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};

use crate::gadgets::fill::nonzero;
use crate::gadgets::{is_nonzero, not};
use crate::range::{self, checked_value, num_limbs, range_check};
use crate::table::BF16;

pub const FP32_MANT_BITS: usize = 23;
/// The differences of the biased exponent to its bounds, checked below 2^16 (one limb).
pub const EXP_DIFF_BITS: usize = 16;

/// A decoded value, as returned by `extract_parts` / `fp32_parts` (here and in the
/// emulator).
#[derive(Clone, Debug)]
pub struct Decoded<E> {
    /// Sign bit.
    pub sign: E,
    /// Unbiased exponent (unused for a zero significand).
    pub exp: E,
    /// Significand: 8 bits for BF16, 24 for FP32, with the implicit leading 1 of a normal
    /// number; the stored BF16 bits for biased 0 or 255 (`extract_parts`); 0 for a zero
    /// and ±inf.
    pub sig: E,
}

/// One BF16 operand (`a[i]` or `b[i]`): an entry of the `Bf16` table (`eval_parts`).
#[repr(C)]
pub struct Bf16Cols<T> {
    /// The input pattern. **Reference value**.
    pub pattern: T,
    /// Bit 15 of the pattern. **Reference value** (`extract_parts`' `signs[i]`).
    pub sign: T,
    /// `exp + 127`: bits 7..15 of the pattern, except 1 where they are 0 (`extract_parts`'
    /// exponent -126). **Reference value** (`extract_parts`' `exps[i]` + 127).
    pub biased: T,
    /// The significand (`Decoded::sig`). **Reference value** (`extract_parts`' `sigs[i]`).
    pub sig: T,
}

/// The FP32 accumulator `acc_in` (`AccCols`).
#[repr(C)]
pub struct Fp32Cols<T> {
    /// Bit 31 of the input pattern. **Reference value** (`fp32_parts`' `sign`).
    pub sign: T,
    /// Bits 23..31 of the input pattern. **Reference value** (`fp32_parts`' `biased`).
    pub biased: T,
    /// Bits 0..23 of the input pattern, in 16-bit limbs. **Reference value** (`fp32_parts`'
    /// `frac`).
    pub frac: [T; num_limbs(FP32_MANT_BITS)],
    /// 1 iff the biased exponent is non-zero, i.e. the accumulator is not ±0.
    /// **Proof helper** (`fp32_parts`' `biased == 0` test).
    pub nz: T,
    /// 1 / biased exponent, or anything if it is 0. **Proof helper** for `nz`.
    pub nz_inv: T,
    /// `biased - 1` (0 for a zero), one 16-bit limb. **Proof helper**: proves `biased >= 1`.
    pub above_min: [T; 1],
    /// `254 - biased` (0 for a zero), one 16-bit limb. **Proof helper**: excludes inf/NaN.
    pub below_max: [T; 1],
}

impl<T: Copy> Fp32Cols<T> {
    /// The columns that make up the pattern (`fp32_pattern`).
    pub fn pattern_columns(&self) -> Vec<T> {
        [self.sign, self.biased].into_iter().chain(self.frac).collect()
    }
}

/// The block FMA's accumulator `acc_in`: ±0, a normal number or ±inf. The columns of
/// `Fp32Cols`, with `above_min` and `below_max` 0 for ±inf as for a zero, and a flag for
/// ±inf.
#[repr(C)]
pub struct AccCols<T> {
    pub fp32: Fp32Cols<T>,
    /// 1 iff the accumulator is ±inf: biased exponent 255, fraction 0. **Proof helper**
    /// (the emulator's `biased == 255` branch of `fp32_parts`).
    pub inf: T,
}

/// The class of a decoded value: whether it is finite and whether its significand is 0.
#[repr(C)]
pub struct ClassCols<T> {
    /// 1 iff `exp + 127` != 255: ±0, a subnormal or a normal number. **Proof helper**.
    pub fin: T,
    /// 1 / (255 - (exp + 127)), or anything if it is 0. **Proof helper** for `fin`.
    pub fin_inv: T,
    /// 1 iff the significand is not 0. **Proof helper**.
    pub snz: T,
    /// 1 / the significand, or anything if it is 0. **Proof helper** for `snz`.
    pub snz_inv: T,
}

/// An FP32 operand (`fp32.rs`), every pattern: its high half an entry of the `Bf16` table,
/// its low half one limb.
#[repr(C)]
pub struct OperandCols<T> {
    /// Bits 16..32 of the pattern, decoded by `extract_parts`: the sign, `exp + 127` and the
    /// top 8 bits of the significand.
    pub hi: Bf16Cols<T>,
    /// Bits 0..16 of the pattern, one 16-bit limb. **Reference value** (the low bits of
    /// the significand).
    pub lo: [T; 1],
    pub class: ClassCols<T>,
}

impl<T: Copy> OperandCols<T> {
    /// The columns that make up the pattern (`operand_pattern`).
    pub fn pattern_columns(&self) -> Vec<T> {
        vec![self.hi.pattern, self.lo[0]]
    }
}

/// The FP32 bit pattern of the columns.
pub fn fp32_pattern<AB: AirBuilder>(c: &Fp32Cols<AB::Var>) -> AB::Expr {
    AB::Expr::from_u64(1 << 31) * c.sign + AB::Expr::from_u64(1 << 23) * c.biased + range::limbs_value::<AB>(&c.frac)
}

/// The FP32 bit pattern of an operand's columns.
pub fn operand_pattern<AB: AirBuilder>(c: &OperandCols<AB::Var>) -> AB::Expr {
    AB::Expr::from_u64(1 << 16) * c.hi.pattern + c.lo[0]
}

/// The emulator's `extract_parts` of one BF16 pattern, every pattern. Returns the bit
/// pattern and the decoded value.
pub fn eval_parts<AB: InteractionBuilder>(builder: &mut AB, c: &Bf16Cols<AB::Var>) -> (AB::Expr, Decoded<AB::Expr>) {
    // signs[i], exps[i], sigs[i] of extract_parts, an entry for every pattern
    BF16.lookup_key(builder, [c.pattern, c.sign, c.biased, c.sig], Count::bounded(AB::Expr::ONE, 1));
    let exp = AB::Expr::from(c.biased) - AB::Expr::from_u64(127);
    (c.pattern.into(), Decoded { sign: c.sign.into(), exp, sig: c.sig.into() })
}

/// The class of a value with `exp + 127` = biased in [1, 255] and significand sig.
///
/// No wrap-around: 255 - biased and sig are integers in [0, 2^24), 0 modulo p only if 0.
pub fn eval_class<AB: AirBuilder>(builder: &mut AB, c: &ClassCols<AB::Var>, biased: AB::Expr, sig: AB::Expr) {
    is_nonzero::<AB>(builder, AB::Expr::from_u64(255) - biased, c.fin, c.fin_inv);
    is_nonzero::<AB>(builder, sig, c.snz, c.snz_inv);
}

/// An FP32 operand, every pattern, decoded as `extract_parts` decodes its high half.
/// Returns the bit pattern and the decoded value, sig · 2^(exp - 23): `exp + 127` is
/// max(biased, 1), 255 for inf and NaN, and sig < 2^24 the significand (the stored fraction
/// for biased 0 and 255).
pub fn eval_operand<AB: InteractionBuilder>(builder: &mut AB, c: &OperandCols<AB::Var>) -> (AB::Expr, Decoded<AB::Expr>) {
    // the entry's significand is below 2^8 and lo below 2^16: sig < 2^24, the pattern < 2^32
    let (_, hi) = eval_parts::<AB>(builder, &c.hi);
    let lo = checked_value::<AB>(builder, &c.lo, 16);
    let sig = hi.sig * AB::Expr::from_u64(1 << 16) + lo;
    eval_class::<AB>(builder, &c.class, c.hi.biased.into(), sig.clone());
    (operand_pattern::<AB>(c), Decoded { sign: hi.sign, exp: hi.exp, sig })
}

/// The emulator's `fp32_parts(acc)` for an accumulator that is ±0, normal or ±inf.
/// Returns the bit pattern and the decoded value.
///
/// The three cases exclude each other and leave nothing else: `nz = 0` is biased 0 with
/// fraction 0; `inf` is biased 255 with fraction 0 (and then `nz = 1`, as biased != 0);
/// otherwise `nz - inf = 1` and 1 <= biased <= 254 (two limbs whose sum is 253, no
/// wrap-around). So subnormals and NaN are rejected and the biased exponent lies below 2^8.
pub fn eval_acc<AB: InteractionBuilder>(builder: &mut AB, c: &AccCols<AB::Var>) -> (AB::Expr, Decoded<AB::Expr>) {
    let f = &c.fp32;
    builder.assert_bool(f.sign);
    let frac = checked_value::<AB>(builder, &f.frac, FP32_MANT_BITS);
    let biased: AB::Expr = f.biased.into();

    // if biased == 0: zero, and a non-zero fraction would be a subnormal (never a result)
    is_nonzero::<AB>(builder, biased.clone(), f.nz, f.nz_inv);
    builder.when(not::<AB>(f.nz)).assert_zero(frac.clone());
    // elif biased == 255: inf, sig = frac = 0 (NaN is never a result)
    builder.assert_bool(c.inf);
    builder.when(c.inf).assert_eq(biased.clone(), AB::Expr::from_u64(255));
    builder.when(c.inf).assert_zero(frac.clone());
    // else 1 <= biased <= 254
    let normal = AB::Expr::from(f.nz) - c.inf;
    range_check::<AB>(builder, (biased.clone() - AB::Expr::ONE) * normal.clone(), &f.above_min, EXP_DIFF_BITS);
    range_check::<AB>(builder, (AB::Expr::from_u64(254) - biased.clone()) * normal.clone(), &f.below_max, EXP_DIFF_BITS);

    let sig = AB::Expr::from_u64(1 << FP32_MANT_BITS) * normal + frac; // frac | 0x800000, or 0
    (fp32_pattern::<AB>(f), Decoded { sign: f.sign.into(), exp: biased - AB::Expr::from_u64(127), sig })
}

// ---------------------------------------------------------------- witness

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutOfScope(pub String);

/// The emulator's `extract_parts` of a BF16 pattern, every pattern.
pub fn extract_parts(bits: u16) -> (i64, i64, i64) {
    let sign = (bits >> 15) as i64;
    let biased = ((bits >> 7) & 0xFF) as i64;
    let mant = (bits & 0x7F) as i64;
    match biased {
        0 => (sign, -126, mant),
        0xFF => (sign, 128, mant),
        _ => (sign, biased - 127, 0x80 | mant),
    }
}

/// The emulator's `fp32_parts` of ±0 or a normal accumulator. Zero: exponent -127 (unused).
pub fn decode_fp32(bits: u32) -> Result<(i64, i64, i64), OutOfScope> {
    let sign = (bits >> 31) as i64;
    let biased = ((bits >> 23) & 0xFF) as i64;
    let frac = (bits & 0x7F_FFFF) as i64;
    if biased == 0 {
        if frac != 0 {
            return Err(OutOfScope(format!("subnormal FP32 accumulator {bits:#010x}")));
        }
        return Ok((sign, -127, 0));
    }
    if biased == 0xFF {
        return Err(OutOfScope(format!("inf/NaN FP32 accumulator {bits:#010x}")));
    }
    Ok((sign, biased - 127, frac | 0x80_0000))
}

/// The emulator's `fp32_parts` of an accumulator, with the scope check: ±0 (exponent -127,
/// unused), normal, or ±inf (exponent 128, significand 0).
pub fn fp32_parts(bits: u32) -> Result<(i64, i64, i64), OutOfScope> {
    if bits & 0x7FFF_FFFF == 0x7F80_0000 {
        return Ok(((bits >> 31) as i64, 128, 0));
    }
    decode_fp32(bits)
}

/// The `Bf16` table's entry of any pattern: (pattern, sign, exp + 127, sig) of
/// `extract_parts` (±0: exp + 127 is 1; its exponent is never used).
pub fn parts_entry(bits: u16) -> [u64; 4] {
    let (sign, exp, sig) = extract_parts(bits);
    [bits as u64, sign as u64, (exp + 127) as u64, sig as u64]
}

/// Fills the columns of one GEMM operand (`extract_parts`) and returns its decoded (sign,
/// exp, sig).
pub fn fill_parts<F: Field>(c: &mut Bf16Cols<F>, bits: u16) -> (i64, i64, i64) {
    let [pattern, sign, biased, sig] = parts_entry(bits).map(F::from_u64);
    (c.pattern, c.sign, c.biased, c.sig) = (pattern, sign, biased, sig);
    extract_parts(bits)
}

/// Fills the class columns of a value with `exp + 127` = biased and significand sig.
pub fn fill_class<F: Field>(c: &mut ClassCols<F>, biased: i64, sig: i64) {
    (c.fin, c.fin_inv) = nonzero(255 - biased);
    (c.snz, c.snz_inv) = nonzero(sig);
}

/// Fills the columns of an FP32 operand, every pattern, and returns its decoded (sign,
/// exp + 127, sig) (`eval_operand`).
pub fn fill_operand<F: Field>(c: &mut OperandCols<F>, bits: u32) -> (i64, i64, i64) {
    let (sign, exp, hi) = fill_parts(&mut c.hi, (bits >> 16) as u16);
    range::fill(&mut c.lo, i64::from(bits & 0xFFFF));
    let sig = (hi << 16) | i64::from(bits & 0xFFFF);
    fill_class(&mut c.class, exp + 127, sig);
    (sign, exp + 127, sig)
}

/// Fills the columns of the accumulator and returns its decoded (sign, exp, sig).
pub fn fill_acc<F: Field>(c: &mut AccCols<F>, bits: u32) -> Result<(i64, i64, i64), OutOfScope> {
    let decoded = fp32_parts(bits)?;
    let inf = decoded.1 == 128;
    let biased = ((bits >> 23) & 0xFF) as i64;
    let normal = (biased != 0 && !inf) as i64;
    let f = &mut c.fp32;
    f.sign = F::from_u32(bits >> 31);
    f.biased = F::from_i64(biased);
    range::fill(&mut f.frac, (bits & 0x7F_FFFF) as i64);
    (f.nz, f.nz_inv) = nonzero(biased);
    range::fill(&mut f.above_min, (biased - 1) * normal);
    range::fill(&mut f.below_max, (254 - biased) * normal);
    c.inf = F::from_bool(inf);
    Ok(decoded)
}

#[cfg(test)]
mod tests {
    //! A witness per constraint that holds every other one (`faults.rs`): a row is filled as the
    //! constraints derive it, from the pattern and from what a prover claims in place of a
    //! derived value. A constraint without such a witness follows from the others.

    use std::collections::BTreeSet;

    use super::*;
    use crate::faults::{Broken, Only, bit, breaks, cells, f, flag, limbs, probe, trace, verdicts};
    use crate::stark::Val;
    use crate::table::Table;

    const ZERO: Val = Val::ZERO;
    const ONE: Val = Val::ONE;

    // ------------------------------------------------------------ an FP32 operand

    #[repr(C)]
    struct OperandRow<T> {
        bits: T,
        sig: T,
        c: OperandCols<T>,
    }

    fn operand_eval<AB: InteractionBuilder>(builder: &mut AB, r: &OperandRow<AB::Var>) {
        let (bits, value) = eval_operand::<AB>(builder, &r.c);
        builder.assert_eq(bits, r.bits);
        builder.assert_eq(value.sig, r.sig);
    }

    probe!(OperandProbe, OperandRow, operand_eval);

    #[derive(Clone, Copy, Default)]
    struct OperandOver {
        /// The pattern's high half; the low one follows.
        hi: Option<u16>,
        /// (sign, exp + 127, sig) of the high half.
        parts: Option<[Val; 3]>,
        fin: Option<Val>,
        snz: Option<Val>,
    }

    fn operand_over(r: &mut OperandRow<Val>, bits: u32, o: &OperandOver) {
        let entry = parts_entry(o.hi.unwrap_or((bits >> 16) as u16)).map(f);
        let [sign, biased, top] = o.parts.unwrap_or([entry[1], entry[2], entry[3]]);
        let lo = f(u64::from(bits)) - entry[0] * f(1 << 16);
        let sig = top * f(1 << 16) + lo;
        (r.c.hi.pattern, r.c.hi.sign, r.c.hi.biased, r.c.hi.sig, r.c.lo) = (entry[0], sign, biased, top, limbs(lo));
        (r.c.class.fin, r.c.class.fin_inv) = flag(f(255) - biased, o.fin);
        (r.c.class.snz, r.c.class.snz_inv) = flag(sig, o.snz);
        (r.bits, r.sig) = (f(u64::from(bits)), sig);
    }

    fn operand_cheat(bits: u32, o: OperandOver) -> Broken {
        breaks(
            &OperandProbe,
            &trace(|r: &mut OperandRow<Val>, cheat| {
                let (bits, o) = if cheat { (bits, o) } else { (0, OperandOver::default()) };
                operand_over(r, bits, &o);
            }),
        )
    }

    #[test]
    fn operand_mirror_is_fill() {
        for bits in [0u32, 0x8000_0000, 0x3FC1_2345, 0x0000_1234, 0x0081_2345, 0x7F80_0000, 0xFF80_0000, 0x7FA1_2345, 0x7F7F_FFFF] {
            let honest = cells(|r: &mut OperandRow<Val>| {
                fill_operand(&mut r.c, bits);
            });
            let mirror = cells(|r: &mut OperandRow<Val>| operand_over(r, bits, &OperandOver::default()));
            assert_eq!(honest[2..], mirror[2..], "{bits:#010x}");
            assert!(operand_cheat(bits, OperandOver::default()).nothing());
        }
    }

    #[test]
    fn every_constraint_of_an_operand_is_needed() {
        use Only::*;
        let d = OperandOver::default();
        let [_, sign, biased, top] = parts_entry(0x3FC1).map(f);
        let found = vec![
            // a normal number without its leading 1
            ("the parts of the high half", Lookup(Table::Bf16), operand_cheat(0x3FC1_2345, OperandOver { parts: Some([sign, biased, top - f(0x80)]), ..d })),
            // 0x3F80_1234 as the high half below and 2^16 more in the low one: the same
            // pattern, another value
            ("the range of the low half", Range(1), operand_cheat(0x3F80_1234, OperandOver { hi: Some(0x3F7F), ..d })),
            ("finite", Constraint, operand_cheat(0x3FC1_2345, OperandOver { fin: Some(ZERO), ..d })),
            ("not finite", Constraint, operand_cheat(0x7F80_0000, OperandOver { fin: Some(ONE), ..d })),
            ("sig is not 0", Constraint, operand_cheat(0x3FC1_2345, OperandOver { snz: Some(ZERO), ..d })),
            ("sig is 0", Constraint, operand_cheat(0, OperandOver { snz: Some(ONE), ..d })),
        ];
        // of each flag's three constraints (`gadgets::is_nonzero`) the first, that it is a
        // bit, follows from the two others: x = 0 gives the flag 0, x != 0 gives 1
        assert_eq!(verdicts(&found, 0), BTreeSet::from([1, 2, 4, 5]));
    }

    // ------------------------------------------------------------ the accumulator

    #[repr(C)]
    struct AccRow<T> {
        bits: T,
        sig: T,
        c: AccCols<T>,
    }

    fn acc_eval<AB: InteractionBuilder>(builder: &mut AB, r: &AccRow<AB::Var>) {
        let (bits, value) = eval_acc::<AB>(builder, &r.c);
        builder.assert_eq(bits, r.bits);
        builder.assert_eq(value.sig, r.sig);
    }

    probe!(AccProbe, AccRow, acc_eval);

    #[derive(Clone, Copy, Default)]
    struct AccOver {
        /// (sign, biased, frac) of the pattern.
        fields: Option<[Val; 3]>,
        nz: Option<Val>,
        inf: Option<Val>,
        above_min: Option<Val>,
        below_max: Option<Val>,
    }

    fn acc_over(r: &mut AccRow<Val>, bits: u32, o: &AccOver) {
        let [sign, biased, frac] = o.fields.unwrap_or([bits >> 31, (bits >> 23) & 0xFF, bits & 0x7F_FFFF].map(|v| f(u64::from(v))));
        let (nz, nz_inv) = flag(biased, o.nz);
        let inf = o.inf.unwrap_or(bit(bits & 0x7FFF_FFFF == 0x7F80_0000));
        let normal = nz - inf;
        let c = &mut r.c.fp32;
        (c.sign, c.biased, c.frac, c.nz, c.nz_inv) = (sign, biased, limbs(frac), nz, nz_inv);
        c.above_min = limbs(o.above_min.unwrap_or((biased - ONE) * normal));
        c.below_max = limbs(o.below_max.unwrap_or((f(254) - biased) * normal));
        r.c.inf = inf;
        (r.bits, r.sig) = (f(u64::from(bits)), f(1 << FP32_MANT_BITS) * normal + frac);
    }

    fn acc_cheat(bits: u32, o: AccOver) -> Broken {
        breaks(
            &AccProbe,
            &trace(|r: &mut AccRow<Val>, cheat| {
                let (bits, o) = if cheat { (bits, o) } else { (0, AccOver::default()) };
                acc_over(r, bits, &o);
            }),
        )
    }

    #[test]
    fn acc_mirror_is_fill() {
        for bits in [0u32, 0x8000_0000, 0x3FC1_2345, 0x4423_4567, 0x0080_0000, 0x7F7F_FFFF, 0x7F80_0000, 0xFF80_0000] {
            let honest = cells(|r: &mut AccRow<Val>| {
                fill_acc(&mut r.c, bits).unwrap();
            });
            let mirror = cells(|r: &mut AccRow<Val>| acc_over(r, bits, &AccOver::default()));
            assert_eq!(honest[2..], mirror[2..], "{bits:#010x}");
            assert!(acc_cheat(bits, AccOver::default()).nothing());
        }
    }

    #[test]
    fn every_constraint_of_the_accumulator_is_needed() {
        use Only::*;
        let d = AccOver::default();
        let frac = f(0x23_4567);
        let was = |bits: u32, col: fn(&AccCols<Val>) -> Val| {
            let row = cells(|r: &mut AccRow<Val>| acc_over(r, bits, &d));
            Some(col(&crate::cols::view::<Val, AccRow<Val>>(&row).c) + ONE)
        };
        let found = vec![
            // 0x4423_4567 with a sign "bit" of 1/2 and the exponent 128 lower: a term of weight 0
            ("sign is a bit", Constraint, acc_cheat(0x4423_4567, AccOver { fields: Some([Val::TWO.inverse(), f(8), frac]), ..d })),
            // the exponent below with 2^23 more in the fraction
            ("the range of the fraction", Range(1), acc_cheat(0x4423_4567, AccOver { fields: Some([ZERO, f(135), frac + f(1 << 23)]), ..d })),
            // a power of two as a zero
            ("a zero's exponent", Constraint, acc_cheat(0x4400_0000, AccOver { nz: Some(ZERO), ..d })),
            // out of scope: a subnormal accumulator
            ("a zero's fraction", Constraint, acc_cheat(0x0000_1234, d)),
            // a power of two as inf, a term of weight 0; and a NaN as inf (out of scope)
            ("inf's exponent", Constraint, acc_cheat(0x4400_0000, AccOver { inf: Some(ONE), ..d })),
            ("inf's fraction", Constraint, acc_cheat(0x7FA1_2345, AccOver { inf: Some(ONE), ..d })),
            // +inf as the sign 1 and the exponent -1: -2^-128
            ("biased >= 1", Range(1), acc_cheat(0x7F80_0000, AccOver { fields: Some([ONE, -ONE, ZERO]), inf: Some(ZERO), ..d })),
            ("the low bound's slack", Constraint, acc_cheat(0x4423_4567, AccOver { above_min: was(0x4423_4567, |c| c.fp32.above_min[0]), ..d })),
            // +inf as a normal number: 2^128
            ("biased <= 254", Range(1), acc_cheat(0x7F80_0000, AccOver { inf: Some(ZERO), ..d })),
            ("the high bound's slack", Constraint, acc_cheat(0x4423_4567, AccOver { below_max: was(0x4423_4567, |c| c.fp32.below_max[0]), ..d })),
        ];
        // `eval_acc`'s constraints by their place. These follow from the rest:
        //   1 (nz is a bit): from the two others of `is_nonzero`.
        //   3 (nz only for biased != 0): with nz = 1 at biased 0, inf is 0 (it needs biased 255)
        //     and the low bound's slack -1.
        //   5 (inf is a bit): inf != 0 gives biased = 255, and the two bounds' slacks
        //     254 · (1 - inf) and inf - 1 are both in range only for inf = 1.
        assert_eq!(verdicts(&found, 0), BTreeSet::from([0, 2, 4, 6, 7, 8, 9]));
    }

    /// The honest rows of the uniqueness check (`export.rs`).
    #[test]
    fn export() {
        use crate::cols::view;
        use crate::export::{columns, export, fp32_patterns};

        let patterns = fp32_patterns(300, 4);
        let idx = columns::<OperandRow<usize>>();
        let r: &OperandRow<usize> = view(&idx);
        let rows: Vec<Vec<Val>> = patterns.iter().map(|&bits| cells(|r: &mut OperandRow<Val>| operand_over(r, bits, &OperandOver::default()))).collect();
        export("decode_operand", &OperandProbe, &[], &[r.c.hi.pattern, r.c.lo[0]], &[r.bits, r.sig, r.c.hi.sign, r.c.hi.biased, r.c.class.fin, r.c.class.snz], &rows);

        // the accumulator: the pattern given, its fields sought
        let idx = columns::<AccRow<usize>>();
        let r: &AccRow<usize> = view(&idx);
        let rows: Vec<Vec<Val>> = patterns.iter().filter(|&&bits| fp32_parts(bits).is_ok()).map(|&bits| cells(|r: &mut AccRow<Val>| acc_over(r, bits, &AccOver::default()))).collect();
        export("decode_acc", &AccProbe, &[], &[r.bits], &[r.sig, r.c.fp32.sign, r.c.fp32.biased, r.c.fp32.nz, r.c.inf], &rows);
    }
}
