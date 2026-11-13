//! Layer 0 of the reference: decoding the operands and the accumulator.
//!
//! Python (`decode_bf16`, `decode_fp32`): a bit pattern -> `(sign, exp, sig)`. That reference
//! takes BF16 inputs that are ±0 or normal with `exp` in [-40, 40], and FP32 accumulators
//! that are ±0 or normal (biased in [1, 254]); the circuits take more.
//!
//! The GEMM covers every input, as the emulator (`emulator/tc_emulator.py`) decodes it:
//!   * BF16, `extract_parts`: biased 0 gives exponent -126 and the significand the 7 stored
//!     bits, without a leading 1 (0 for ±0); biased 255 gives exponent 128 and again the
//!     stored bits (0 for ±inf, whose products therefore count as zero; 1..127 for NaN);
//!     otherwise exponent biased - 127 and the significand with the leading 1.
//!   * FP32 accumulator, `fp32_parts`: as Python, and ±inf (biased 255, fraction 0) with
//!     significand 0, a zero term. A block FMA's accumulator is the K-walk's +0 or a result
//!     of `fixed_to_fp32_trunc`, which is never subnormal or NaN; those stay rejected.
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
//! biased exponent accept exactly the patterns Python accepts and ±inf (`eval_acc`). These
//! bounds make the fields those of the pattern: the fraction below 2^23, the biased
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

/// A decoded value, as returned by Python `decode_bf16` / `decode_fp32` (the emulator's
/// `extract_parts` / `fp32_parts`).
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
    /// The input pattern. **Reference value** (Python `bits`).
    pub pattern: T,
    /// Bit 15 of the pattern. **Reference value** (Python `sign`).
    pub sign: T,
    /// `exp + 127`: bits 7..15 of the pattern, except 1 where they are 0 (`extract_parts`'
    /// exponent -126). **Reference value** (Python `biased`).
    pub biased: T,
    /// The significand (`Decoded::sig`). **Reference value** (Python `sig`, returned by
    /// `decode_bf16`; the emulator's `sigs[i]` of `extract_parts`).
    pub sig: T,
}

/// The FP32 accumulator `acc_in` (`AccCols`).
#[repr(C)]
pub struct Fp32Cols<T> {
    /// Bit 31 of the input pattern. **Reference value** (Python `sign`).
    pub sign: T,
    /// Bits 23..31 of the input pattern. **Reference value** (Python `biased`).
    pub biased: T,
    /// Bits 0..23 of the input pattern, in 16-bit limbs. **Reference value** (Python `frac`).
    pub frac: [T; num_limbs(FP32_MANT_BITS)],
    /// 1 iff the biased exponent is non-zero, i.e. the accumulator is not ±0.
    /// **Proof helper** (Python's `biased == 0` test).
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

/// Python `decode_fp32`. Zero: exponent -127 (unused).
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
