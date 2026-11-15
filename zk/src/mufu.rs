//! The H100's MUFU.RSQ, as RMSNorm uses it: `rsq(v)`, this crate's model of its datapath.
//!
//! The model: the quadratic interpolator of Oberman and Siu (ARITH-17, 2005), with the ROM
//! recovered from the H100's outputs. For a positive normal v:
//!   * v = x0 · 4^k with x0 in [1, 4); the result is rsq(x0) · 2^-k;
//!   * the segment s = 64·(x0 ≥ 2) + the top 6 mantissa bits selects (C0, C1, C2);
//!     xl = the low 17 mantissa bits;
//!   * sq = the partial products of xl^2 of weight ≥ 2^19 (no carries from the others);
//!   * Y = ⌊(C0·2^14 − |C1|·xl + C2·(sq >> 17) − 1) / 2^16⌋, the significand of the result
//!     in [1/2, 1) (2^-24 units), except Y = 2^24 for x0 = 1.
//!
//! This is the emulator's `MUFUEmulator.rsq` (`emulator/mufu_emulator.py`) on the H100's
//! tables: the correctly rounded 1/sqrt(v) (float64, then float32) plus a correction indexed
//! by the mantissa, from `corr_even` for an odd biased exponent and `corr_odd` for an even
//! one. Both depend on the exponent only through 2^-k: scaling v by 4 scales the float64
//! square root and reciprocal by 1/2 exactly, and the result, in (2^-64, 2^63], is a normal
//! float32 for every positive normal v. So every exponent, kk in [1, 127], is covered
//! (`tests/rmsnorm.rs`: `rsq_vectors` on every exponent, `exhaustive_rsq` on every mantissa).
//!
//! RMSNorm's v is a positive normal number or +inf (`rmsnorm.rs`). For v = +inf the emulator
//! returns +0: 1/sqrt(inf) = 0, and biased 255 is odd, so the correction is `corr_even[0]`,
//! which is 0 (the tables of `data/h100_tables.sha256`). Here v = +inf is kk = 128 with
//! odd = 0 and a zero mantissa (`inf`), and the result is +0.
//!
//! Constraints (`eval`):
//!   * v's pattern is (2·kk − 1 + odd)·2^23 + hi·2^17 + Σ x_i·2^i, with kk = k + 64 in
//!     [1, 127 + inf] (two one-limb checks), odd a bit, hi < 2^6 (a limb), and the x_i bits;
//!     inf = 1 forces kk = 128, odd = 0 and a zero mantissa. That is every positive normal
//!     pattern (inf = 0) and +inf (inf = 1, the pattern 255·2^23), each in one way: the two
//!     sets are disjoint, so the prover cannot choose inf.
//!   * (64·odd + hi, C0, |C1|, C2) is looked up `count` times on the bus `ROM_BUS`. Its table
//!     is the ROM, which the RMSNorm AIR holds in preprocessed columns (`eval_rom`). With
//!     `count` = 0 the lookup is off and C0, |C1|, C2, and so Y and the result, are
//!     unconstrained: a caller may read the result only where `count` = 1 (RMSNorm: its
//!     tail row).
//!   * Y and the remainder: C0·2^14 − |C1|·xl + C2·q − 1 = Y·2^16 + rem, with
//!     q = (sq >> 17) a degree-2 sum of bit products, Y − 2^23 < 2^24 (two limbs) and
//!     rem < 2^16 (a limb). This is the floor.
//!   * z = 1 iff x0 = 1 (`is_nonzero` of the mantissa and odd). The result pattern is
//!     (1 − inf)·((189 − kk)·2^23 + Y + z): for Y + z = 2^24 it carries into the exponent;
//!     +0 for +inf. (+inf looks up segment 0 and computes its Y, unused.)
//!
//! No wrap-around: the sum lies in (−2^34, 2^41), Y·2^16 + rem in [0, 2^41); v and the
//! result are below 2^31.
//!
//! MUFU.RCP (`mufu_rcp.rs`) and MUFU.EX2 (`mufu_ex2.rs`) use the same squarer (`square`,
//! `eval_square`, with their own shift), the same floor (`eval_floor`) and a ROM of the same
//! shape (`eval_rom_of`).

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder, LookupBus};

use crate::decode::OutOfScope;
use crate::gadgets::fill::nonzero;
use crate::gadgets::{bits_value, is_nonzero, not};
use crate::range::{self, checked_value, num_limbs, range_check};

pub const ROM_BUS: LookupBus<'static> = LookupBus::new("MUFU.RSQ ROM");

/// The mantissa bits that select the segment, xl's bits, and the squarer's cut (it keeps
/// the partial products of weight ≥ 2^19).
pub const SEGMENT_BITS: usize = 6;
pub const XL_BITS: usize = 17;
pub const SQUARER_CUT: usize = 19;
pub const SEGMENTS: usize = 2 << SEGMENT_BITS;
/// Y − 2^23 is checked below 2^24.
pub const Y_BITS: usize = 24;

/// The ROM: (C0, |C1|, C2) per segment, x0 in [1, 2) (0..64), then [2, 4).
pub const ROM: [(u64, u64, u64); SEGMENTS] = [
    (67108863, 65531, 754), (66590639, 64024, 725), (66084241, 62575, 698), (65589221, 61179, 672),
    (65105162, 59835, 648), (64631663, 58539, 625), (64168347, 57289, 603), (63714855, 56083, 582),
    (63270845, 54919, 562), (62835988, 53794, 543), (62409974, 52708, 526), (61992513, 51657, 508),
    (61583316, 50641, 492), (61182120, 49658, 476), (60788661, 48706, 461), (60402698, 47784, 446),
    (60023992, 46891, 433), (59652325, 46026, 420), (59287474, 45186, 407), (58929239, 44372, 395),
    (58577420, 43582, 383), (58231827, 42815, 372), (57892279, 42071, 362), (57558603, 41348, 352),
    (57230631, 40645, 342), (56908205, 39962, 332), (56591165, 39298, 323), (56279366, 38652, 314),
    (55972664, 38023, 305), (55670922, 37412, 298), (55374006, 36816, 290), (55081794, 36237, 283),
    (54794160, 35672, 275), (54510985, 35122, 268), (54232152, 34586, 262), (53957558, 34063, 255),
    (53687093, 33553, 248), (53420654, 33056, 242), (53158144, 32571, 236), (52899463, 32098, 231),
    (52644526, 31636, 225), (52393236, 31185, 220), (52145513, 30745, 215), (51901271, 30315, 210),
    (51660429, 29895, 205), (51422908, 29485, 201), (51188636, 29084, 196), (50957534, 28691, 191),
    (50729536, 28308, 187), (50504569, 27933, 183), (50282569, 27566, 179), (50063472, 27208, 176),
    (49847215, 26857, 172), (49633735, 26513, 168), (49422975, 26177, 165), (49214876, 25848, 162),
    (49009386, 25525, 158), (48806449, 25209, 154), (48606012, 24900, 151), (48408023, 24597, 148),
    (48212434, 24300, 145), (48019194, 24009, 143), (47828264, 23724, 140), (47639591, 23444, 137),
    (47453131, 46337, 533), (47086692, 45272, 513), (46728616, 44247, 493), (46378583, 43260, 475),
    (46036300, 42310, 459), (45701486, 41393, 442), (45373875, 40510, 427), (45053206, 39657, 412),
    (44739244, 38834, 398), (44431753, 38038, 384), (44130519, 37270, 371), (43835327, 36527, 359),
    (43545983, 35809, 348), (43262292, 35113, 336), (42984073, 34440, 326), (42711159, 33789, 316),
    (42443373, 33157, 306), (42180563, 32545, 297), (41922578, 31952, 288), (41669267, 31376, 279),
    (41420491, 30817, 271), (41176121, 30275, 263), (40936025, 29749, 256), (40700081, 29237, 248),
    (40468169, 28740, 241), (40240176, 28257, 235), (40015995, 27788, 229), (39795522, 27331, 222),
    (39578649, 26887, 217), (39365288, 26454, 210), (39155337, 26033, 205), (38948713, 25623, 199),
    (38745321, 25224, 195), (38545086, 24835, 190), (38347925, 24456, 185), (38153756, 24086, 180),
    (37962508, 23726, 176), (37774107, 23374, 171), (37588484, 23031, 167), (37405572, 22697, 163),
    (37225302, 22370, 159), (37047615, 22051, 155), (36872447, 21740, 152), (36699743, 21436, 148),
    (36529440, 21139, 145), (36361488, 20849, 142), (36195833, 20565, 138), (36032417, 20288, 136),
    (35871197, 20017, 133), (35712123, 19752, 130), (35555148, 19492, 126), (35400223, 19239, 124),
    (35247304, 18991, 122), (35096353, 18748, 119), (34947320, 18510, 117), (34800174, 18277, 114),
    (34654869, 18049, 112), (34511370, 17826, 110), (34369641, 17607, 107), (34229642, 17393, 105),
    (34091340, 17183, 103), (33954699, 16977, 101), (33819689, 16775, 99), (33686281, 16578, 97),
];

/// MUFU.RSQ's sq >> 17.
pub const SQUARER_SHIFT: usize = 17;

/// sq >> shift (shift <= 19): the kept partial products of xl^2 (xl < 2^17), all of weight
/// ≥ 2^19.
pub fn square(xl: u64, shift: usize) -> u64 {
    let mut sq = 0;
    for i in 0..XL_BITS {
        if (xl >> i) & 1 == 0 {
            continue;
        }
        if 2 * i >= SQUARER_CUT {
            sq += 1 << (2 * i);
        }
        for j in (i + 1).max(SQUARER_CUT.saturating_sub(i + 1))..XL_BITS {
            if (xl >> j) & 1 == 1 {
                sq += 1 << (i + j + 1);
            }
        }
    }
    sq >> shift
}

/// `square(xl, shift)` of xl's bits (least significant first): a degree-2 sum of bit products,
/// each of weight 2^(w − shift) >= 1, so no floor is lost.
pub fn eval_square<AB: AirBuilder>(xl: &[AB::Expr; XL_BITS], shift: usize) -> AB::Expr {
    let mut q = AB::Expr::ZERO;
    for i in 0..XL_BITS {
        if 2 * i >= SQUARER_CUT {
            q += xl[i].clone() * AB::Expr::from_u64(1 << (2 * i - shift));
        }
        for j in (i + 1).max(SQUARER_CUT.saturating_sub(i + 1))..XL_BITS {
            q += xl[i].clone() * xl[j].clone() * AB::Expr::from_u64(1 << (i + j + 1 - shift));
        }
    }
    q
}

/// The interpolator's floor: sum = Y·2^16 + rem with Y − 2^23 < 2^24 (two limbs) and
/// rem < 2^16 (a limb). Returns Y.
pub fn eval_floor<AB: InteractionBuilder>(builder: &mut AB, sum: AB::Expr, y: &[AB::Var; num_limbs(Y_BITS)], rem: &[AB::Var; 1]) -> AB::Expr {
    let y = checked_value::<AB>(builder, y, Y_BITS) + AB::Expr::from_u64(1 << 23);
    let rem = checked_value::<AB>(builder, rem, 16);
    builder.assert_eq(sum, y.clone() * AB::Expr::from_u64(1 << 16) + rem);
    y
}

/// The pattern of +inf.
pub const INF: u32 = 0x7F80_0000;

/// The parts of a positive normal pattern v: (kk = k + 64, odd, hi, xl) for v = x0 · 4^k;
/// (128, 0, 0, 0) for +inf.
fn split(v: u32) -> Result<(i64, u64, u64, u64), OutOfScope> {
    let biased = (v >> 23) as i64;
    if v != INF && (v >> 31 != 0 || !(1..=254).contains(&biased)) {
        return Err(OutOfScope(format!("rsqrt of {v:#010x}: not a positive normal value or +inf")));
    }
    let odd = ((biased + 1) & 1) as u64; // the unbiased exponent biased - 127 is odd
    let kk = (biased + 1 - odd as i64) / 2; // 2·kk − 1 + odd = biased
    let mant = (v & 0x7F_FFFF) as u64;
    Ok((kk, odd, mant >> XL_BITS, mant & ((1 << XL_BITS) - 1)))
}

/// Y for (odd, hi, xl), before the special case of x0 = 1.
fn significand(odd: u64, hi: u64, xl: u64) -> u64 {
    let (c0, c1, c2) = ROM[((odd << SEGMENT_BITS) | hi) as usize];
    ((c0 << 14) + c2 * square(xl, SQUARER_SHIFT) - c1 * xl - 1) >> 16
}

/// MUFU.RSQ(v) for a positive normal v; +0 for v = +inf.
pub fn rsq(v: u32) -> Result<u32, OutOfScope> {
    let (kk, odd, hi, xl) = split(v)?;
    if v == INF {
        return Ok(0);
    }
    let z = (odd == 0 && hi == 0 && xl == 0) as u64;
    let y = significand(odd, hi, xl) + z;
    Ok((((189 - kk) as u64) << 23) as u32 + y as u32)
}

/// The MUFU.RSQ of one value.
#[repr(C)]
pub struct RsqCols<T> {
    /// k + 64 for v = x0 · 4^k, x0 in [1, 4). **Reference value** (`kk` in `split`).
    pub kk: T,
    /// kk − 1 and 127 + inf − kk, one limb each. **Proof helper**: 1 ≤ kk ≤ 127, or 128
    /// for +inf.
    pub kk_min: [T; 1],
    pub kk_max: [T; 1],
    /// 1 iff v = +inf. **Proof helper** (the emulator's 1/sqrt(inf) = 0 and `corr_even[0]`).
    pub inf: T,
    /// 1 iff x0 ≥ 2. **Reference value** (`odd` in `split`).
    pub odd: T,
    /// The top 6 mantissa bits, one limb. **Reference value** (`mant >> XL_BITS` in `split`).
    pub hi: [T; 1],
    /// xl's bits, least significant first. **Reference value** (`xl` in `split`).
    pub xl: [T; XL_BITS],
    /// The ROM entry of the segment: C0, |C1|, C2. **Reference value** (`ROM[s]`).
    pub c0: T,
    pub c1: T,
    pub c2: T,
    /// Y − 2^23 in 16-bit limbs (24 bits). **Reference value** (`significand`, before the
    /// special case).
    pub y: [T; num_limbs(Y_BITS)],
    /// The 16 bits below Y, one limb. **Proof helper**.
    pub rem: [T; 1],
    /// 1 iff x0 ≠ 1. **Proof helper** (1 − `z` in `rsq`).
    pub nz: T,
    /// 1 / (mantissa + odd · 2^23), or anything if that is 0. **Proof helper** for `nz`.
    pub nz_inv: T,
}

/// `rsq(v)`, v a positive normal number or +inf. Returns the patterns of v
/// and of the result; the ROM lookup counts `count` (0 or 1), and the result is unconstrained
/// where it is 0.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &RsqCols<AB::Var>, count: AB::Expr) -> (AB::Expr, AB::Expr) {
    // v = x0 · 4^k: biased exponent 2·kk − 1 + odd, mantissa hi·2^17 + xl; +inf: kk = 128
    builder.assert_bool(c.odd);
    builder.assert_bool(c.inf);
    for &b in &c.xl {
        builder.assert_bool(b);
    }
    let kk: AB::Expr = c.kk.into();
    range_check::<AB>(builder, kk.clone() - AB::Expr::ONE, &c.kk_min, 16);
    range_check::<AB>(builder, AB::Expr::from_u64(127) + c.inf - kk.clone(), &c.kk_max, 16);
    let hi = checked_value::<AB>(builder, &c.hi, SEGMENT_BITS);
    let xl = bits_value::<AB>(&c.xl);
    let mant = hi.clone() * AB::Expr::from_u64(1 << XL_BITS) + xl.clone();
    let biased = kk.clone() * AB::Expr::TWO - AB::Expr::ONE + c.odd;
    let v = biased * AB::Expr::from_u64(1 << 23) + mant.clone();
    // +inf: biased 255 (kk = 128, odd = 0) and mantissa 0, both below 2^24
    let low = mant + AB::Expr::from_u64(1 << 23) * c.odd;
    builder.when(c.inf).assert_eq(kk.clone(), AB::Expr::from_u64(128));
    builder.when(c.inf).assert_zero(low.clone());

    // (C0, |C1|, C2) = ROM[64·odd + hi]
    let segment = AB::Expr::from_u64(1 << SEGMENT_BITS) * c.odd + hi;
    ROM_BUS.lookup_key(builder, [segment, c.c0.into(), c.c1.into(), c.c2.into()], Count::bounded(count, 1));

    // y = (C0·2^14 − |C1|·xl + C2·(sq >> 17) − 1) >> 16
    let q = eval_square::<AB>(&c.xl.map(Into::into), SQUARER_SHIFT);
    let sum = AB::Expr::from(c.c0) * AB::Expr::from_u64(1 << 14) - AB::Expr::from(c.c1) * xl + AB::Expr::from(c.c2) * q
        - AB::Expr::ONE;
    let y = eval_floor::<AB>(builder, sum, &c.y, &c.rem);

    // x0 = 1: exactly 1
    is_nonzero::<AB>(builder, low, c.nz, c.nz_inv);
    let z = AB::Expr::ONE - c.nz;
    // y · 2^-24 · 2^-k: biased exponent 126 − k = 190 − kk; +0 for +inf
    let out = (AB::Expr::from_u64(189) - kk) * AB::Expr::from_u64(1 << 23) + y + z;
    (v, not::<AB>(c.inf) * out)
}

/// Preprocessed columns that hold a MUFU ROM in the first rows of a trace, one entry each.
#[repr(C)]
pub struct RomCols<T> {
    /// 1 on the ROM's rows.
    pub rom: T,
    /// Row s's entry (s, C0, C1, C2) of the ROM (`rom_entry`), 0 after the ROM.
    pub entry: [T; 4],
}

impl<F: PrimeCharacteristicRing> RomCols<F> {
    /// Row t's columns of the ROM of `segments` entries `entry(s)`.
    pub fn of(t: usize, segments: usize, entry: fn(usize) -> [u64; 4]) -> Self {
        let rom = t < segments;
        Self { rom: F::from_bool(rom), entry: if rom { entry(t).map(F::from_u64) } else { [F::ZERO; 4] } }
    }
}

/// The ROM as a table: on a row with `rom` = 1, the entry (s, C0, |C1|, C2) of preprocessed
/// columns, looked up `count` times; `count` is 0 elsewhere.
pub fn eval_rom<AB: InteractionBuilder>(builder: &mut AB, rom: &RomCols<AB::Var>, count: AB::Var) {
    eval_rom_of::<AB>(builder, ROM_BUS, rom, count);
}

/// A MUFU ROM on `bus` as a table, as `eval_rom`.
pub fn eval_rom_of<AB: InteractionBuilder>(builder: &mut AB, bus: LookupBus<'static>, rom: &RomCols<AB::Var>, count: AB::Var) {
    builder.assert_zero((AB::Expr::ONE - rom.rom) * count);
    bus.table_entry(builder, rom.entry, count);
}

/// The ROM's entry s: (s, C0, |C1|, C2).
pub fn rom_entry(s: usize) -> [u64; 4] {
    let (c0, c1, c2) = ROM[s];
    [s as u64, c0, c1, c2]
}

// ---------------------------------------------------------------- witness

/// Fills the columns of `eval_floor` for the interpolator's sum.
pub fn fill_floor<F: Field>(y: &mut [F; num_limbs(Y_BITS)], rem: &mut [F; 1], sum: u64) {
    range::fill(y, ((sum >> 16) - (1 << 23)) as i64);
    range::fill(rem, (sum & 0xFFFF) as i64);
}

/// Fills the columns for v and returns (`rsq(v)`, its segment).
pub fn fill<F: Field>(c: &mut RsqCols<F>, v: u32) -> Result<(u32, usize), OutOfScope> {
    let (kk, odd, hi, xl) = split(v)?;
    let s = ((odd << SEGMENT_BITS) | hi) as usize;
    let (c0, c1, c2) = ROM[s];
    let sum = (c0 << 14) + c2 * square(xl, SQUARER_SHIFT) - c1 * xl - 1;
    c.kk = F::from_i64(kk);
    let inf = i64::from(v == INF);
    range::fill(&mut c.kk_min, kk - 1);
    range::fill(&mut c.kk_max, 127 + inf - kk);
    c.inf = F::from_i64(inf);
    c.odd = F::from_u64(odd);
    range::fill(&mut c.hi, hi as i64);
    for (i, b) in c.xl.iter_mut().enumerate() {
        *b = F::from_u64((xl >> i) & 1);
    }
    (c.c0, c.c1, c.c2) = (F::from_u64(c0), F::from_u64(c1), F::from_u64(c2));
    fill_floor(&mut c.y, &mut c.rem, sum);
    (c.nz, c.nz_inv) = nonzero(((odd << 23) | (hi << XL_BITS) | xl) as i64);
    Ok((rsq(v)?, s))
}
