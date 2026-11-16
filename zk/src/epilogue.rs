//! The epilogue, `fp32_to_bf16_rne(bits)`: the CUTLASS conversion of an FP32 result to
//! BF16 (round to nearest, ties to even), as the PoC's `f32_to_bf16` (`poc/bf16.py`):
//!
//! ```text
//!     rounding_bias = 0x7FFF + ((bits >> 16) & 1)
//!     return ((bits + rounding_bias) >> 16) & 0xFFFF
//! ```
//!
//! Constraints: bits = (2h + lsb)·2^16 + lo splits the pattern, so lsb = (bits >> 16) & 1;
//! lo + rounding_bias = carry·2^16 + rest gives (bits + rounding_bias) >> 16 = hi + carry,
//! with hi = bits >> 16. h, lo and rest are one 16-bit limb each (`range.rs`).
//!
//! `& 0xFFFF` is a no-op here: `bits` is a block FMA result, +0, a normal number or ±inf
//! (0x7F800000 / 0xFF800000), so bits <= 0xFF800000 and hi + carry <= 0xFF80 (where
//! hi = 0xFF80, lo = 0 and there is no carry). ±inf gives lo = 0, lsb = 0, no carry: BF16
//! ±inf (0x7F80 / 0xFF80). The largest normal numbers round up to it, as in `f32_to_bf16`:
//! 0x7F7FFFFF has lsb = 1 and lo = 0xFFFF, so the carry makes hi + carry = 0x7F80. The
//! other operations (`bf16_add.rs`, `rmsnorm.rs`, the product) convert zeros, subnormal and
//! normal numbers and ±inf, and the product and RMSNorm NaN: the default 0xFFC00000 or (the
//! product) a widened BF16 NaN with its quiet bit set, both with lo = 0, so there is no carry
//! either. (Only
//! patterns from 0xFFFF8000 on, NaNs with every fraction bit of the high half set and
//! lo >= 0x8000, would carry past 0xFFFF; none is converted.)

use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::range::{self, checked_value};

#[repr(C)]
pub struct EpilogueCols<T> {
    /// bits >> 17, one 16-bit limb. **Proof helper**.
    pub h: [T; 1],
    /// (bits >> 16) & 1. **Reference value** (`(u >> 16) & 1` in `f32_to_bf16`).
    pub lsb: T,
    /// bits & 0xFFFF, one 16-bit limb. **Proof helper**.
    pub lo: [T; 1],
    /// 1 iff lo + rounding_bias >= 2^16: the carry into bit 16. **Proof helper**.
    pub carry: T,
    /// (lo + rounding_bias) mod 2^16, one 16-bit limb. **Proof helper**.
    pub rest: [T; 1],
}

/// `fp32_to_bf16_rne(bits)` for an FP32 pattern `bits` < 2^32: returns the BF16
/// pattern.
///
/// No wrap-around: (2h + lsb)·2^16 + lo < 2^34 and lo + rounding_bias < 2^17.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &EpilogueCols<AB::Var>, bits: AB::Expr) -> AB::Expr {
    eval_split::<AB>(builder, c, bits).0
}

/// `eval`, and the halves of the pattern it splits: (the BF16 pattern, bits >> 16, bits & 0xFFFF).
/// For `bits` < 2^32 the halves are the pattern's: lo is one 16-bit limb, so hi = (bits - lo) / 2^16
/// is below 2^16 too. A commitment holds an FP32 value as these two, the low half first.
pub fn eval_split<AB: InteractionBuilder>(builder: &mut AB, c: &EpilogueCols<AB::Var>, bits: AB::Expr) -> (AB::Expr, AB::Expr, AB::Expr) {
    // hi = bits >> 16 = 2h + lsb, lo = bits & 0xFFFF
    builder.assert_bool(c.lsb);
    let h = checked_value::<AB>(builder, &c.h, 16);
    let lo = checked_value::<AB>(builder, &c.lo, 16);
    let hi = h * AB::Expr::TWO + c.lsb;
    builder.assert_eq(bits, hi.clone() * AB::Expr::from_u32(1 << 16) + lo.clone());

    // rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    let rounding_bias = AB::Expr::from_u32(0x7FFF) + c.lsb;

    // (bits + rounding_bias) >> 16 = hi + carry
    builder.assert_bool(c.carry);
    let rest = checked_value::<AB>(builder, &c.rest, 16);
    builder.assert_eq(lo.clone() + rounding_bias, AB::Expr::from_u32(1 << 16) * c.carry + rest);
    (hi.clone() + c.carry, hi, lo)
}

// ---------------------------------------------------------------- witness

/// The PoC's `f32_to_bf16` of one FP32 pattern.
pub fn fp32_to_bf16_rne(bits: u32) -> u16 {
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias) >> 16) & 0xFFFF) as u16
}

/// Fills the columns for an FP32 pattern and returns the BF16 pattern.
pub fn fill<F: Field>(c: &mut EpilogueCols<F>, bits: u32) -> u16 {
    let (lo, lsb) = (bits & 0xFFFF, (bits >> 16) & 1);
    let sum = lo + 0x7FFF + lsb;
    range::fill(&mut c.h, (bits >> 17) as i64);
    c.lsb = F::from_u32(lsb);
    range::fill(&mut c.lo, lo as i64);
    c.carry = F::from_u32(sum >> 16);
    range::fill(&mut c.rest, (sum & 0xFFFF) as i64);
    fp32_to_bf16_rne(bits)
}

#[cfg(test)]
pub(crate) mod tests {
    //! A witness per constraint that holds every other one (`faults.rs`): `over` fills the
    //! conversion as its constraints derive it, from the pattern and from what a prover claims in
    //! place of a derived value. With no claim it is `fill`.

    use super::*;
    use crate::faults::{Broken, Only, bit, breaks, cells, f, int, limbs, probe, trace, verdicts};
    use crate::stark::Val;

    const ZERO: Val = Val::ZERO;
    const ONE: Val = Val::ONE;

    /// (out, hi, lo) = the conversion of bits and its halves.
    #[repr(C)]
    struct Row<T> {
        bits: T,
        out: T,
        hi: T,
        lo: T,
        c: EpilogueCols<T>,
    }

    fn row_eval<AB: InteractionBuilder>(builder: &mut AB, r: &Row<AB::Var>) {
        let (out, hi, lo) = eval_split::<AB>(builder, &r.c, r.bits.into());
        builder.assert_eq(out, r.out);
        builder.assert_eq(hi, r.hi);
        builder.assert_eq(lo, r.lo);
    }

    probe!(Probe, Row, row_eval);

    /// What a prover claims of a conversion in place of a derived value.
    #[derive(Clone, Copy, Default)]
    pub struct Over {
        /// bits >> 16 as (h, lsb); the low half follows.
        pub hi: Option<(Val, Val)>,
        pub lo: Option<Val>,
        pub carry: Option<Val>,
        pub rest: Option<Val>,
    }

    /// Fills the conversion of `bits` as the constraints derive it; returns (the BF16 pattern,
    /// hi, lo).
    pub fn over(c: &mut EpilogueCols<Val>, bits: Val, o: &Over) -> (Val, Val, Val) {
        let whole = u64::try_from(int(bits)).unwrap_or(0);
        let (h, lsb) = o.hi.unwrap_or((f(whole >> 17), f((whole >> 16) & 1)));
        let hi = h.double() + lsb;
        let lo = o.lo.unwrap_or(bits - hi * f(1 << 16));
        let sum = lo + f(0x7FFF) + lsb;
        let carry = o.carry.unwrap_or(bit(int(sum) >= 1 << 16));
        let rest = o.rest.unwrap_or(sum - f(1 << 16) * carry);
        (c.h, c.lsb, c.lo, c.carry, c.rest) = (limbs(h), lsb, limbs(lo), carry, limbs(rest));
        (hi + carry, hi, lo)
    }

    fn cheat(bits: u32, o: Over) -> Broken {
        breaks(
            &Probe,
            &trace(|r: &mut Row<Val>, cheat| {
                let (bits, o) = if cheat { (bits, o) } else { (0, Over::default()) };
                r.bits = f(u64::from(bits));
                (r.out, r.hi, r.lo) = over(&mut r.c, r.bits, &o);
            }),
        )
    }

    #[test]
    fn mirror_is_fill() {
        for bits in [0u32, 0x3F82_8000, 0x3F83_8000, 0x3F82_1234, 0x3F82_9234, 0x7F7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0xFFC0_0000, 0x0000_8001, 0x8000_7FFF, 0x0001_8000] {
            let (mut out, mut out_mirror) = (0, ZERO);
            let honest = cells(|c: &mut EpilogueCols<Val>| out = fill(c, bits));
            let mirror = cells(|c: &mut EpilogueCols<Val>| out_mirror = over(c, f(u64::from(bits)), &Over::default()).0);
            assert_eq!((honest, f(u64::from(out))), (mirror, out_mirror), "{bits:#010x}");
            assert!(cheat(bits, Over::default()).nothing());
        }
    }

    #[test]
    fn every_constraint_is_needed() {
        use Only::*;
        let d = Over::default();
        // ties: lo = 0x8000 under the even hi 0x3F82 and under the odd 0x3F83
        let (even, odd, below, above) = (0x3F82_8000u32, 0x3F83_8000u32, 0x3F82_1234u32, 0x3F82_9234u32);
        // h = (bits - lo) / 2^17 in the field for lo = (bits + 2) mod 2^16: about 2^48
        let wrapped = (f(u64::from(even)) - f(0x8002)) * f(1 << 17).inverse();
        let found = vec![
            // a "bit" of 2 with one less in h: the same hi, and the tie under it rounds up
            ("lsb is a bit", Constraint, cheat(even, Over { hi: Some((f(0x3F82 >> 1) - ONE, Val::TWO)), ..d })),
            ("the range of h", Range(1), cheat(even, Over { hi: Some((wrapped, ZERO)), ..d })),
            // the hi below with 2^16 more in lo: the tie under the odd hi rounds down
            ("the range of lo", Range(1), cheat(odd, Over { hi: Some((f(0x3F82 >> 1), ZERO)), ..d })),
            ("bits = hi · 2^16 + lo", Constraint, cheat(even, Over { lo: Some(f(0x8001)), ..d })),
            ("carry is a bit", Constraint, cheat(even, Over { carry: Some(Val::TWO.inverse()), ..d })),
            // rounded up below half, and down above it
            ("the range of rest, up", Range(1), cheat(below, Over { carry: Some(ONE), ..d })),
            ("the range of rest, down", Range(1), cheat(above, Over { carry: Some(ZERO), ..d })),
            ("the rest", Constraint, cheat(below, Over { rest: Some(f(0x1234 + 0x7FFF + 1)), ..d })),
        ];
        // every constraint of `eval_split`; the probe's own three follow them
        assert_eq!(verdicts(&found, 0), (0..4).collect());
    }

    /// The honest rows of the uniqueness check (`export.rs`).
    #[test]
    fn export() {
        use crate::cols::view;
        use crate::export::{columns, export, fp32_patterns};

        let idx = columns::<Row<usize>>();
        let r: &Row<usize> = view(&idx);
        let lows = [0u32, 1, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFF];
        let patterns = fp32_patterns(300, 3).into_iter().enumerate().map(|(i, p)| if i % 2 == 0 { p } else { p & 0xFFFF_0000 | lows[i % lows.len()] });
        let rows: Vec<Vec<Val>> = patterns
            .filter(|&bits| bits < 0xFFFF_8000)
            .map(|bits| {
                cells(|r: &mut Row<Val>| {
                    r.bits = f(u64::from(bits));
                    (r.out, r.hi, r.lo) = over(&mut r.c, r.bits, &Over::default());
                })
            })
            .collect();
        export("epilogue", &Probe, &[], &[r.bits], &[r.out, r.hi, r.lo], &rows);
    }
}
