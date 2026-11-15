//! `fma32(a, b, c)` of the sampled-replay PoC (`poc/bf16.py`), as FlashAttention's softmax uses
//! it (`fa2_prob`: fma32(s, c, −max·c); `fa2_lane_add`: fma32(l, r, p)): the fused multiply-add,
//! a·b + c rounded once to float32 (to nearest even, gradual underflow, overflow to ±inf), as
//! the H100 computes it. The reference takes the product exactly in float64 and rounds the
//! float64 sum to odd, which keeps what the one rounding to float32 needs; here the sum is
//! exact but for the bits far below its last place, which become one sticky bit.
//!
//! Every triple of patterns but a NaN operand (out of scope): inf · 0 and inf − inf give the
//! default NaN 0xFFC00000 (x86's float64 NaN, cast), any other infinite product ±inf, an
//! infinite addend with a finite product the addend. NaN reaches the softmax's operands from
//! inputs without NaN only through infinities (with s = max = ±inf, fma32(s, c, −max·c) is
//! inf − inf); an fma32 that reads it is out of scope.
//!
//! The steps of `eval`, each with its columns:
//!   1. The specials (`SpecialCols`), from the operands' classes.
//!   2. The terms (`ProductCols`, and `NormalCols` for c): a finite operand's significand with
//!      its leading 1 at bit 23, N = sig · 2^z (`eval_normal`; 0 for ±0, and for ±inf, which
//!      counts as 0 on this path), and the exponent of that bit, e = B − z − 127. The
//!      exact product a·b = P · 2^(e_p − 47): P = Na·Nb in [2^46, 2^48), doubled below 2^47
//!      (`carry` = 0), has its leading 1 at bit 47, e_p = e_a + e_b + carry. The addend is
//!      C · 2^(e_c − 47) with C = Nc · 2^24. Each term is T = hi·2^24 + lo with T in
//!      [2^47, 2^48), or 0.
//!   3. The alignment (`AlignCols`): the big term has the larger exponent (either on a tie),
//!      the other, or a zero term, is the small one. With gap = e_big − e_small, the sum is
//!      S · 2^(e_big − 55) for S = B·2^8 ± T·2^(8 − gap), B the big term and T the small one
//!      (− iff the signs differ). The placement of the small term by the gap:
//!
//!      ```text
//!      placement  gap        k          the small term in S
//!      left       0 ..= 8    8 − gap    T · 2^k, exact
//!      shallow    9 ..= 31   gap − 7    2·(hi·2^(24 − k) + (lo >> k)) + [lo mod 2^k != 0]
//!      deep       32 ..      gap − 30   2·(Y >> k) + [Y mod 2^k != 0],  Y = 2·hi + [lo != 0]
//!      ```
//!
//!      A fold is 2·(T >> u) + [T mod 2^u != 0] for u = gap − 7, T · 2^(8 − gap) with its bits
//!      below bit 0 of S as one sticky bit (`fp32::eval_to_fp32`'s folding); from k = 32 on
//!      the deep one is all sticky (`Pow2`'s `dropped`, Y < 2^25). k is a key of `Pow2`, and
//!      k − 2 (folds) and 24 − k (shallow) are checked in a limb: the placements partition
//!      the gaps, so the prover cannot choose one. A fold leaves the small term below 2^47 in
//!      S, so |S| > 2^54 and the rounding drops at least 31 bits of it: S is the exact sum
//!      rounded to odd at bit 0 (exact, or odd with the exact sum between S − 1 and S + 1),
//!      and rounds as the exact sum does.
//!   4. The sum (`SumCols`): X = |S| (`neg`: the small term outweighs the big one, on a gap of
//!      0 only), and the magnitude that is rounded, M = X, or X · 2^24 for X < 2^24 (`near`,
//!      a cancellation's exact sum; both are exact, so the prover may take either where both
//!      apply), whose last place is 2^(e_big − 55 − 24·near). The sign is the big term's,
//!      flipped by `neg`. The sum is 0 only for an exact cancellation or two zero terms: then
//!      the big term's sign is sign_p · sign_c (+0, or −0 for two negative zeros).
//!   5. The rounding to FP32 (`fp32::eval_to_fp32`, as `fp32::eval_mul` rounds its product):
//!      M < 2^57 (`SUM`: folded at 29 bits, capped at s = 58).
//!
//! No wrap-around: the exponents are integers in (−2^10, 2^10) (e_p >= −300, e_c <= 128,
//! gap <= 425), so the one-limb checks of their bounds hold over the integers; a significand
//! times a power of two below 2^32 is below 2^55, Na·Nb·2 < 2^49, T · 2^k < 2^56 (left), and
//! the fold's quotient is below 2^24 and its remainder below 2^32; S lies in (−2^56, 2^57),
//! and X is non-negative and below 2^57 because the rounding decomposes M in [0, 2^57) (and
//! `near` checks X below 2^24): a negative (1 − 2·neg)·S lies far above that modulo p.

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::InteractionBuilder;

use crate::decode::{self, ClassCols, OperandCols, OutOfScope};
use crate::fp32::{self, DEFAULT_NAN, EXP_DIFF_BITS, INF, Magnitude, ToFp32Cols};
use crate::gadgets::fill::{fe, nonzero};
use crate::gadgets::{is_nonzero, not, signed, xor};
use crate::range::{self, checked_value, range_check};
use crate::table::{DROPPED_FROM, lookup_pow2};

/// The bit of the big term's leading 1 in S.
pub const TOP: i64 = 55;
/// The largest gap of the `left` placement.
pub const LEFT_MAX: i64 = 8;
/// The largest k of a `shallow` fold.
pub const SHALLOW_MAX: i64 = 24;
/// The smallest k of a fold: gap 9 for `shallow`, 32 for `deep`.
pub const FOLD_K_MIN: i64 = 2;
/// The magnitude that is rounded: M < 2^57, folded at 29 bits.
pub const SUM: Magnitude = Magnitude { fold_bits: 29, hi_bits: 28 };

/// The special cases: inf · 0, inf − inf, an infinite product or addend.
#[repr(C)]
pub struct SpecialCols<T> {
    /// The product's sign, sign_a XOR sign_b. **Proof helper**.
    pub product_sign: T,
    /// 1 iff the product's sign differs from c's. **Proof helper**.
    pub sub: T,
    /// 1 iff a and b are finite. **Proof helper**.
    pub product_fin: T,
    /// 1 iff one of a and b is ±inf and the other ±0. **Proof helper**.
    pub inf_zero: T,
    /// 1 iff the result is the default NaN: inf · 0, or an infinite product and an infinite
    /// addend of opposite signs. **Proof helper**.
    pub invalid: T,
    /// 1 iff a, b and c are finite: the result is the rounded sum. **Proof helper**.
    pub fin: T,
}

/// An operand's significand with its leading 1 at bit 23: N = sig · 2^z.
#[repr(C)]
pub struct NormalCols<T> {
    /// z. **Proof helper** (0 for a normal number).
    pub z: T,
    /// 2^z. **Proof helper**.
    pub pow: T,
    /// N − 2^23, or 0 for a zero significand; two limbs (23 bits). **Proof helper**.
    pub n: [T; 2],
}

/// The exact product a·b = P · 2^(e_p − 47).
#[repr(C)]
pub struct ProductCols<T> {
    /// a's significand with its leading 1 at bit 23.
    pub na: NormalCols<T>,
    /// b's significand with its leading 1 at bit 23.
    pub nb: NormalCols<T>,
    /// 1 iff Na·Nb >= 2^47, else P = 2·Na·Nb. **Proof helper**.
    pub carry: T,
    /// 1 iff P != 0. **Proof helper**.
    pub nz: T,
    /// P >> 24, less 2^23 for P != 0; two limbs (23 bits). **Reference value** (with `lo` and
    /// `carry`, the product of `fma32`, exact in float64).
    pub hi: [T; 2],
    /// P mod 2^24, two limbs. **Reference value**.
    pub lo: [T; 2],
}

/// The small term aligned to the big one's leading bit at 55 in S.
#[repr(C)]
pub struct AlignCols<T> {
    /// 1 iff the addend is the big term. **Proof helper**.
    pub c_big: T,
    /// The big term's exponent e_big. **Proof helper**.
    pub big_exp: T,
    /// The big term's sign. **Proof helper**.
    pub big_sign: T,
    /// The big term's hi. **Proof helper**.
    pub big_hi: T,
    /// The big term's lo. **Proof helper**.
    pub big_lo: T,
    /// The small term's hi. **Proof helper**.
    pub small_hi: T,
    /// The small term's lo. **Proof helper**.
    pub small_lo: T,
    /// 1 iff the small term is not 0. **Proof helper**.
    pub small_nz: T,
    /// gap = e_big − e_small if the small term is not 0, else 0; one limb. **Proof helper**:
    /// the big term has the larger exponent.
    pub gap: [T; 1],
    /// 1 iff the small term is placed `left`. **Proof helper**.
    pub left: T,
    /// 1 iff it is folded `shallow`. **Proof helper**.
    pub shallow: T,
    /// 1 iff it is folded `deep`. **Proof helper**.
    pub deep: T,
    /// k: 8 − gap, gap − 7 or gap − 30 by the placement, 0 for a zero small term. **Proof
    /// helper**.
    pub k: T,
    /// 2^k, or 0 for k >= 32. **Proof helper**.
    pub pow: T,
    /// 1 iff k >= 32. **Proof helper**.
    pub dropped: T,
    /// k − 2 for a fold, else 0; one limb. **Proof helper**.
    pub k_min: [T; 1],
    /// 24 − k for a shallow fold, else 0; one limb. **Proof helper**.
    pub k_max: [T; 1],
    /// 1 iff the small term's lo != 0: the sticky bit of the deep fold's Y. **Proof helper**.
    pub lo_nz: T,
    /// 1 / lo, or anything if it is 0. **Proof helper** for `lo_nz`.
    pub lo_nz_inv: T,
    /// The folded value lo (shallow) or Y (deep) is q·2^k + r: q, two limbs (24 bits).
    /// **Proof helper**.
    pub q: [T; 2],
    /// r, two limbs. **Proof helper**.
    pub r: [T; 2],
    /// 2^k − 1 − r below k = 32, else 0; two limbs. **Proof helper**: r < 2^k.
    pub r_slack: [T; 2],
    /// 1 iff r != 0: the fold's sticky bit. **Proof helper**.
    pub sticky: T,
    /// 1 / r, or anything if it is 0. **Proof helper** for `sticky`.
    pub sticky_inv: T,
    /// 2^(24 − k) for a shallow fold, else 0. **Proof helper**.
    pub pow_hi: T,
    /// The small term in S. **Proof helper**.
    pub aligned: T,
}

/// The sum S, its magnitude and its sign.
#[repr(C)]
pub struct SumCols<T> {
    /// 1 iff S < 0. **Proof helper**.
    pub neg: T,
    /// X = |S|. **Proof helper**.
    pub x: T,
    /// 1 iff X != 0. **Proof helper**.
    pub nz: T,
    /// 1 / X, or anything if it is 0. **Proof helper** for `nz`.
    pub nz_inv: T,
    /// 1 iff the rounding takes M = X · 2^24. **Proof helper**.
    pub near: T,
    /// X if near, else 0; two limbs (24 bits). **Proof helper**: X < 2^24.
    pub near_x: [T; 2],
}

/// `fma32(a, b, c)`.
#[repr(C)]
pub struct Fma32Cols<T> {
    /// The operand `a`.
    pub a: OperandCols<T>,
    /// The operand `b`.
    pub b: OperandCols<T>,
    /// The operand `c`.
    pub c: OperandCols<T>,
    /// Step 1.
    pub special: SpecialCols<T>,
    /// Step 2: the exact product.
    pub product: ProductCols<T>,
    /// Step 2: c's significand with its leading 1 at bit 23.
    pub nc: NormalCols<T>,
    /// Step 3.
    pub align: AlignCols<T>,
    /// Step 4.
    pub sum: SumCols<T>,
    /// Step 5: M rounded to FP32 (`SUM`).
    pub round: ToFp32Cols<T>,
    /// The result pattern. **Reference value** (`fma32`).
    pub out: T,
}

/// A term of the sum: T · 2^(exp − 47) with T = hi·2^24 + lo in [2^47, 2^48), or 0 (nz = 0).
pub struct Term<E> {
    pub hi: E,
    pub lo: E,
    pub exp: E,
    pub nz: E,
    pub sign: E,
}

/// Step 1, the special cases of the operands' classes, none NaN. Returns 1 iff the product is
/// infinite.
pub fn eval_specials<AB: InteractionBuilder>(builder: &mut AB, c: &SpecialCols<AB::Var>, classes: [&ClassCols<AB::Var>; 3], signs: [AB::Expr; 3]) -> AB::Expr {
    let [ka, kb, kc] = classes;
    let [sa, sb, sc] = signs;
    // no NaN: an operand that is not finite is ±inf
    for k in classes {
        builder.assert_zero(not::<AB>(k.fin) * k.snz);
    }
    builder.assert_eq(c.product_sign, xor::<AB>(sa, sb));
    builder.assert_eq(c.sub, xor::<AB>(c.product_sign.into(), sc));
    // inf · 0 is NaN, inf · x inf; inf − inf is NaN
    builder.assert_eq(c.product_fin, AB::Expr::from(ka.fin) * kb.fin);
    let zero = |k: &ClassCols<AB::Var>| AB::Expr::from(k.fin) * not::<AB>(k.snz);
    builder.assert_eq(c.inf_zero, not::<AB>(ka.fin) * zero(kb) + zero(ka) * not::<AB>(kb.fin));
    let product_inf = AB::Expr::ONE - c.product_fin - c.inf_zero;
    builder.assert_eq(c.invalid, AB::Expr::from(c.inf_zero) + product_inf.clone() * not::<AB>(kc.fin) * c.sub);
    builder.assert_eq(c.fin, AB::Expr::from(c.product_fin) * kc.fin);
    product_inf
}

/// An operand's significand sig with its leading 1 at bit 23: N = sig · 2^z in [2^23, 2^24),
/// or 0 for sig = 0 (`snz` = 0). Returns N.
///
/// No wrap-around: sig < 2^24 and 2^z <= 2^31, N < 2^24.
pub fn eval_normal<AB: InteractionBuilder>(builder: &mut AB, c: &NormalCols<AB::Var>, sig: AB::Expr, snz: AB::Var) -> AB::Expr {
    lookup_pow2::<AB>(builder, c.z.into(), c.pow.into(), AB::Expr::ZERO);
    let n = checked_value::<AB>(builder, &c.n, 23) + AB::Expr::from_u64(1 << 23) * snz;
    builder.assert_eq(sig * c.pow, n.clone());
    n
}

/// The exponent of an operand's leading bit, biased − z − 127.
fn exponent<AB: InteractionBuilder>(o: &OperandCols<AB::Var>, n: &NormalCols<AB::Var>) -> AB::Expr {
    AB::Expr::from(o.hi.biased) - n.z - AB::Expr::from_u64(127)
}

/// Step 2, the exact product of a and b, decoded as `a` and `b` (their columns, and their
/// values `decode::eval_operand` returns).
pub fn eval_product<AB: InteractionBuilder>(
    builder: &mut AB,
    c: &ProductCols<AB::Var>,
    (oa, a): (&OperandCols<AB::Var>, &decode::Decoded<AB::Expr>),
    (ob, b): (&OperandCols<AB::Var>, &decode::Decoded<AB::Expr>),
    sign: AB::Expr,
) -> Term<AB::Expr> {
    let na = eval_normal::<AB>(builder, &c.na, a.sig.clone(), oa.class.snz);
    let nb = eval_normal::<AB>(builder, &c.nb, b.sig.clone(), ob.class.snz);
    // P = Na·Nb·(2 − carry), its leading 1 at bit 47
    builder.assert_bool(c.carry);
    builder.assert_eq(c.nz, AB::Expr::from(oa.class.snz) * ob.class.snz);
    let hi = checked_value::<AB>(builder, &c.hi, 23) + AB::Expr::from_u64(1 << 23) * c.nz;
    let lo = checked_value::<AB>(builder, &c.lo, 24);
    builder.assert_eq(na * nb * (AB::Expr::TWO - c.carry), hi.clone() * AB::Expr::from_u64(1 << 24) + lo.clone());
    let exp = exponent::<AB>(oa, &c.na) + exponent::<AB>(ob, &c.nb) + c.carry;
    Term { hi, lo, exp, nz: c.nz.into(), sign }
}

/// Step 3, the small term aligned to the big one. Returns S = B·2^8 ± the small term in S.
pub fn eval_align<AB: InteractionBuilder>(builder: &mut AB, c: &AlignCols<AB::Var>, product: Term<AB::Expr>, addend: Term<AB::Expr>, sub: AB::Var) -> AB::Expr {
    // the big term and the small one; a non-zero small term beside a non-zero big one, which
    // has the larger exponent: gap >= 0
    builder.assert_bool(c.c_big);
    let pick = |p: &AB::Expr, q: &AB::Expr| p.clone() + (q.clone() - p.clone()) * c.c_big;
    builder.assert_eq(c.big_exp, pick(&product.exp, &addend.exp));
    builder.assert_eq(c.big_sign, pick(&product.sign, &addend.sign));
    builder.assert_eq(c.big_hi, pick(&product.hi, &addend.hi));
    builder.assert_eq(c.big_lo, pick(&product.lo, &addend.lo));
    builder.assert_eq(c.small_hi, pick(&addend.hi, &product.hi));
    builder.assert_eq(c.small_lo, pick(&addend.lo, &product.lo));
    builder.assert_eq(c.small_nz, pick(&addend.nz, &product.nz));
    builder.assert_zero(AB::Expr::from(c.small_nz) * (AB::Expr::ONE - pick(&product.nz, &addend.nz)));
    let gap = AB::Expr::from(c.big_exp) * AB::Expr::TWO - product.exp - addend.exp;
    range_check::<AB>(builder, AB::Expr::from(c.small_nz) * gap.clone(), &c.gap, EXP_DIFF_BITS);

    // the placement and its k: left (k = 8 − gap >= 0), shallow (2 <= k = gap − 7 <= 24),
    // deep (k = gap − 30 >= 2)
    for m in [c.left, c.shallow, c.deep] {
        builder.assert_bool(m);
    }
    builder.assert_one(AB::Expr::from(c.left) + c.shallow + c.deep);
    let k = AB::Expr::from(c.left) * (AB::Expr::from_i64(LEFT_MAX) - gap.clone())
        + AB::Expr::from(c.shallow) * (gap.clone() - AB::Expr::from_i64(LEFT_MAX - 1))
        + AB::Expr::from(c.deep) * (gap - AB::Expr::from_i64(LEFT_MAX - 1 + SHALLOW_MAX - 1));
    builder.assert_eq(c.k, AB::Expr::from(c.small_nz) * k);
    lookup_pow2::<AB>(builder, c.k.into(), c.pow.into(), c.dropped.into());
    builder.assert_zero((AB::Expr::from(c.left) + c.shallow) * c.dropped);
    let folds = AB::Expr::from(c.shallow) + c.deep;
    range_check::<AB>(builder, (AB::Expr::from(c.k) - AB::Expr::from_i64(FOLD_K_MIN)) * folds.clone(), &c.k_min, EXP_DIFF_BITS);
    range_check::<AB>(builder, (AB::Expr::from_i64(SHALLOW_MAX) - c.k) * c.shallow, &c.k_max, EXP_DIFF_BITS);

    // the fold of lo (shallow) or Y = 2·hi + [lo != 0] (deep) by k: q·2^k + r, all r from k = 32
    is_nonzero::<AB>(builder, c.small_lo.into(), c.lo_nz, c.lo_nz_inv);
    let y = AB::Expr::from(c.shallow) * c.small_lo + AB::Expr::from(c.deep) * (AB::Expr::from(c.small_hi) * AB::Expr::TWO + c.lo_nz);
    let q = checked_value::<AB>(builder, &c.q, 24);
    let r = checked_value::<AB>(builder, &c.r, 32);
    builder.when(not::<AB>(c.dropped)).assert_eq(y.clone(), q.clone() * c.pow + r.clone());
    range_check::<AB>(builder, (AB::Expr::from(c.pow) - AB::Expr::ONE - r.clone()) * not::<AB>(c.dropped), &c.r_slack, 32);
    builder.when(c.dropped).assert_zero(q.clone());
    builder.when(c.dropped).assert_eq(r.clone(), y);
    is_nonzero::<AB>(builder, r, c.sticky, c.sticky_inv);
    builder.assert_zero(AB::Expr::from(c.shallow) * (AB::Expr::from(c.pow_hi) * c.pow - AB::Expr::from_u64(1 << 24)));

    // the small term in S: T·2^k (left), or 2·(T >> u) + sticky (folds)
    let small = AB::Expr::from(c.small_hi) * AB::Expr::from_u64(1 << 24) + c.small_lo;
    let aligned = AB::Expr::from(c.left) * small * c.pow
        + AB::Expr::from(c.shallow) * AB::Expr::from(c.small_hi) * c.pow_hi * AB::Expr::TWO
        + folds * (q * AB::Expr::TWO + c.sticky);
    builder.assert_eq(c.aligned, aligned);
    let big = AB::Expr::from(c.big_hi) * AB::Expr::from_u64(1 << 24) + c.big_lo;
    big * AB::Expr::from_u64(1 << (TOP - 47)) + signed::<AB>(sub.into(), c.aligned.into())
}

/// Step 4, X = |S| and M, X or X · 2^24 (near); `zero_sign` is the sign of a zero sum and
/// `big_sign` the big term's. Returns M and the sum's sign.
pub fn eval_sum<AB: InteractionBuilder>(builder: &mut AB, c: &SumCols<AB::Var>, s: AB::Expr, big_sign: AB::Var, zero_sign: AB::Expr) -> (AB::Expr, AB::Expr) {
    builder.assert_bool(c.neg);
    builder.assert_eq(c.x, signed::<AB>(c.neg.into(), s));
    is_nonzero::<AB>(builder, c.x.into(), c.nz, c.nz_inv);
    // a zero sum: the big term's sign is sign_p · sign_c, not flipped
    builder.assert_zero(not::<AB>(c.nz) * (AB::Expr::from(big_sign) - zero_sign));
    builder.assert_zero(not::<AB>(c.nz) * c.neg);
    builder.assert_bool(c.near);
    range_check::<AB>(builder, AB::Expr::from(c.near) * c.x, &c.near_x, 24);
    let m = AB::Expr::from(c.x) + AB::Expr::from(c.near) * c.x * AB::Expr::from_u64((1 << 24) - 1);
    (m, xor::<AB>(big_sign.into(), c.neg.into()))
}

/// `fma32(a, b, c)`, no operand NaN. Returns the three operand patterns and the result
/// pattern (the column `out`).
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &Fma32Cols<AB::Var>) -> ([AB::Expr; 3], AB::Expr) {
    let (a_bits, a) = decode::eval_operand::<AB>(builder, &c.a);
    let (b_bits, b) = decode::eval_operand::<AB>(builder, &c.b);
    let (c_bits, addend) = decode::eval_operand::<AB>(builder, &c.c);
    let sp = &c.special;

    // 1. the specials
    let classes = [&c.a.class, &c.b.class, &c.c.class];
    let product_inf = eval_specials::<AB>(builder, sp, classes, [a.sign.clone(), b.sign.clone(), addend.sign.clone()]);

    // 2. the terms: a·b = P · 2^(e_p − 47), c = Nc·2^24 · 2^(e_c − 47)
    let product = eval_product::<AB>(builder, &c.product, (&c.a, &a), (&c.b, &b), sp.product_sign.into());
    let nc = eval_normal::<AB>(builder, &c.nc, addend.sig, c.c.class.snz);
    let addend = Term { hi: nc, lo: AB::Expr::ZERO, exp: exponent::<AB>(&c.c, &c.nc), nz: c.c.class.snz.into(), sign: addend.sign };

    // 3. S = B·2^8 ± the small term, the sum in units of 2^(e_big − 55)
    let zero_sign = AB::Expr::from(sp.product_sign) * addend.sign.clone();
    let s = eval_align::<AB>(builder, &c.align, product, addend, sp.sub);

    // 4. M and the sign
    let (m, sign) = eval_sum::<AB>(builder, &c.sum, s, c.align.big_sign, zero_sign);

    // 5. M · 2^(e_big − 55 − 24·near) rounded to FP32
    let below = AB::Expr::from_i64(TOP - 149) - c.align.big_exp + AB::Expr::from(c.sum.near) * AB::Expr::from_u64(24);
    let mag = fp32::eval_to_fp32::<AB>(builder, &c.round, SUM, m, c.sum.nz.into(), below);

    // the result: the rounded sum, the default NaN, ±inf of an infinite product, or the
    // infinite addend
    builder.when(sp.fin).assert_eq(c.out, sign * AB::Expr::from_u64(1 << 31) + mag);
    builder.when(sp.invalid).assert_eq(c.out, AB::Expr::from_u32(DEFAULT_NAN));
    builder.when(product_inf * not::<AB>(sp.invalid)).assert_eq(c.out, AB::Expr::from(sp.product_sign) * AB::Expr::from_u64(1 << 31) + AB::Expr::from_u32(INF));
    builder.when(AB::Expr::from(sp.product_fin) * not::<AB>(c.c.class.fin)).assert_eq(c.out, c_bits.clone());
    ([a_bits, b_bits, c_bits], c.out.into())
}

// ---------------------------------------------------------------- witness

/// Fills the columns of a significand and returns (N, z).
pub fn fill_normal<F: Field>(c: &mut NormalCols<F>, sig: i64) -> (i64, i64) {
    let z = if sig == 0 { 0 } else { i64::from(sig.leading_zeros()) - 40 };
    let n = sig << z;
    c.z = F::from_i64(z);
    c.pow = fe(1 << z);
    range::fill(&mut c.n, if sig == 0 { 0 } else { n - (1 << 23) });
    (n, z)
}

/// Fills the columns of the product of a = (biased, sig) and b and returns it as a term.
pub fn fill_product<F: Field>(c: &mut ProductCols<F>, (ba, ma): (i64, i64), (bb, mb): (i64, i64), sign: i64) -> Term<i64> {
    let (na, za) = fill_normal(&mut c.na, ma);
    let (nb, zb) = fill_normal(&mut c.nb, mb);
    let p = na * nb;
    let carry = p >= 1 << 47;
    let p = if carry { p } else { 2 * p };
    let (hi, lo) = (p >> 24, p & ((1 << 24) - 1));
    c.carry = F::from_bool(carry);
    c.nz = F::from_bool(p != 0);
    range::fill(&mut c.hi, if p != 0 { hi - (1 << 23) } else { 0 });
    range::fill(&mut c.lo, lo);
    Term { hi, lo, exp: (ba - za - 127) + (bb - zb - 127) + i64::from(carry), nz: i64::from(p != 0), sign }
}

/// Fills the columns of the alignment and returns S and the big term's (exponent, sign).
pub fn fill_align<F: Field>(c: &mut AlignCols<F>, product: Term<i64>, addend: Term<i64>, sub: bool) -> (i64, i64, i64) {
    // the big term has the larger exponent; on a tie the positive one (a zero sum's sign), and
    // a zero term is the small one
    let c_big = match (product.nz, addend.nz) {
        (1, 1) => addend.exp > product.exp || (addend.exp == product.exp && product.sign == 1 && addend.sign == 0),
        (0, 0) => product.sign == 1 && addend.sign == 0,
        _ => addend.nz == 1,
    };
    let (big, small) = if c_big { (addend, product) } else { (product, addend) };
    let gap = big.exp - small.exp;
    c.c_big = F::from_bool(c_big);
    c.big_exp = F::from_i64(big.exp);
    c.big_sign = F::from_i64(big.sign);
    (c.big_hi, c.big_lo) = (F::from_i64(big.hi), F::from_i64(big.lo));
    (c.small_hi, c.small_lo) = (F::from_i64(small.hi), F::from_i64(small.lo));
    c.small_nz = F::from_i64(small.nz);
    range::fill(&mut c.gap, if small.nz == 1 { gap } else { 0 });

    // the placement, and the fold of lo or Y by k
    let nz = small.nz == 1;
    let left = !nz || gap <= LEFT_MAX;
    let shallow = !left && gap - (LEFT_MAX - 1) <= SHALLOW_MAX;
    let deep = !left && !shallow;
    let k = if !nz { 0 } else if left { LEFT_MAX - gap } else if shallow { gap - (LEFT_MAX - 1) } else { gap - (LEFT_MAX - 1 + SHALLOW_MAX - 1) };
    let dropped = k >= DROPPED_FROM as i64;
    let y = if shallow { small.lo } else if deep { 2 * small.hi + i64::from(small.lo != 0) } else { 0 };
    let (q, r) = if dropped { (0, y) } else { (y >> k, y & ((1 << k) - 1)) };
    (c.left, c.shallow, c.deep) = (F::from_bool(left), F::from_bool(shallow), F::from_bool(deep));
    c.k = F::from_i64(k);
    (c.pow, c.dropped) = if dropped { (F::ZERO, F::ONE) } else { (fe(1 << k), F::ZERO) };
    range::fill(&mut c.k_min, if shallow || deep { k - FOLD_K_MIN } else { 0 });
    range::fill(&mut c.k_max, if shallow { SHALLOW_MAX - k } else { 0 });
    (c.lo_nz, c.lo_nz_inv) = nonzero(small.lo);
    range::fill(&mut c.q, q);
    range::fill(&mut c.r, r);
    range::fill(&mut c.r_slack, if dropped { 0 } else { (1 << k) - 1 - r });
    (c.sticky, c.sticky_inv) = nonzero(r);
    c.pow_hi = if shallow { fe(1 << (24 - k)) } else { F::ZERO };
    let t = (small.hi << 24) + small.lo;
    let aligned = if left { t << k } else if shallow { 2 * (small.hi << (24 - k)) + 2 * q + i64::from(r != 0) } else { 2 * q + i64::from(r != 0) };
    c.aligned = F::from_i64(aligned);
    let s = (((big.hi << 24) + big.lo) << (TOP - 47)) + if sub { -aligned } else { aligned };
    (s, big.exp, big.sign)
}

/// Fills the columns of the sum and returns M and `near` (M = X · 2^24 for X < 2^24).
pub fn fill_sum<F: Field>(c: &mut SumCols<F>, s: i64) -> (u64, bool) {
    let x = s.unsigned_abs();
    let near = x < 1 << 24;
    c.neg = F::from_bool(s < 0);
    c.x = F::from_u64(x);
    (c.nz, c.nz_inv) = nonzero(x as i64);
    c.near = F::from_bool(near);
    range::fill(&mut c.near_x, if near { x as i64 } else { 0 });
    (if near { x << 24 } else { x }, near)
}

/// Fills the columns and returns `fma32(a, b, c)`; a NaN operand is out of scope.
pub fn fill<F: Field>(c: &mut Fma32Cols<F>, a_bits: u32, b_bits: u32, c_bits: u32) -> Result<u32, OutOfScope> {
    let (sa, ba, ma) = decode::fill_operand(&mut c.a, a_bits);
    let (sb, bb, mb) = decode::fill_operand(&mut c.b, b_bits);
    let (sc, bc, mc) = decode::fill_operand(&mut c.c, c_bits);
    if [(ba, ma), (bb, mb), (bc, mc)].iter().any(|&(b, m)| b == 255 && m != 0) {
        return Err(OutOfScope(format!("NaN operand of fma32: {a_bits:#010x}, {b_bits:#010x}, {c_bits:#010x}")));
    }

    // 1. the specials
    let (fa, fb, fc) = (ba != 255, bb != 255, bc != 255);
    let sp = sa ^ sb;
    let sub = sp != sc;
    let product_fin = fa && fb;
    let inf_zero = (!fa && fb && mb == 0) || (!fb && fa && ma == 0);
    let product_inf = !product_fin && !inf_zero;
    let invalid = inf_zero || (product_inf && !fc && sub);
    let s = &mut c.special;
    s.product_sign = F::from_i64(sp);
    s.sub = F::from_bool(sub);
    s.product_fin = F::from_bool(product_fin);
    s.inf_zero = F::from_bool(inf_zero);
    s.invalid = F::from_bool(invalid);
    s.fin = F::from_bool(product_fin && fc);

    // 2. the terms (inf counts as 0 here)
    let product = fill_product(&mut c.product, (ba, ma), (bb, mb), sp);
    let (nc, zc) = fill_normal(&mut c.nc, mc);
    let addend = Term { hi: nc, lo: 0, exp: bc - zc - 127, nz: i64::from(nc != 0), sign: sc };

    // 3. and 4. S, M and the sign
    let (s, big_exp, big_sign) = fill_align(&mut c.align, product, addend, sub);
    let (m, near) = fill_sum(&mut c.sum, s);
    let sign = (big_sign ^ i64::from(s < 0)) as u32;

    // 5. the rounding
    let below = TOP - 149 - big_exp + 24 * i64::from(near);
    let mag = fp32::fill_to_fp32(&mut c.round, SUM, m, below);
    let out = if invalid {
        DEFAULT_NAN
    } else if product_inf {
        (sp as u32) << 31 | INF
    } else if !fc {
        c_bits
    } else {
        sign << 31 | mag
    };
    c.out = F::from_u32(out);
    Ok(out)
}
