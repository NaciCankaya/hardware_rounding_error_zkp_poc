//! The H100's MUFU.RCP, as FlashAttention's final division uses it (`fa2_norm` of
//! `poc/slices.py`): `rcp(v)`, this crate's model of its datapath.
//!
//! The model (`tests/gen_mufu_rcp_rom.py` recovers the ROM from the H100's outputs and checks
//! the model on every pattern): MUFU.RSQ's quadratic interpolator (`mufu.rs`) with RCP's own
//! segments, coefficient weights and rounding constant. For a normal v = ±x0 · 2^k, x0 in
//! [1, 2):
//!   * the segment s = the top 7 mantissa bits selects (C0, C1, C2); xl = the low 16 bits;
//!   * q = MUFU.RSQ's squarer (`mufu::square`) on xl17 = 2·xl, >> 18;
//!   * Y = ⌊(C0·2^14 + 4047 − C1·xl17 + C2·q) / 2^16⌋, the significand of 1/x0 in (1/2, 1]
//!     (2^-24 units), 2^24 only for x0 = 1;
//!   * the result is ±((252 − biased)·2^23 + Y): for Y = 2^24 it carries into the exponent.
//!
//! ±0 gives ±inf and ±inf gives ±0.
//!
//! This is the emulator's `MUFUEmulator.rcp` (`emulator/mufu_emulator.py`) on the H100's
//! table: the correctly rounded 1/v (float64, then float32) plus the correction of v's
//! mantissa (`mufu_rcp.npy`), ±inf for ±0 and ±0 for ±inf. The correction depends on the
//! mantissa only while the result is a normal number: biased 1..252, and 253 with a zero
//! mantissa (2^-126). The rest is out of scope: a subnormal v (the emulator adds the
//! correction to inf or a huge result), a result below 2^-126 (the H100 flushes it to zero,
//! the emulator adds the correction to a subnormal), and NaN. The softmax sum that
//! `fa2_norm` divides by, at least about 1, is always inside (`tests/mufu.rs`: every
//! mantissa at the extreme and other exponents, `exhaustive_rcp`).
//!
//! Constraints (`eval`):
//!   * v's pattern is sign·2^31 + biased·2^23 + hi·2^16 + Σ x_i·2^i, with sign and the x_i
//!     bits and hi < 2^7 (a limb). Exactly one of `zero` (biased 0, mantissa 0), `inf`
//!     (biased 255, mantissa 0) and normal (1 − zero − inf) holds. A normal v has
//!     biased − 1 >= 0 (a limb) and a normal result, (252 − biased)·2^23 + Y − 2^23 >= 0 (two
//!     limbs): biased <= 252, or 253 with Y = 2^24, i.e. a zero mantissa. The three sets of
//!     patterns are disjoint, so the prover cannot choose the case, and biased is the
//!     pattern's field (0, 255, or in [1, 253]).
//!   * (hi, C0, C1, C2) is looked up `count` times on the bus `ROM_BUS`, whose table is the ROM
//!     (`eval_rom`). With `count` = 0 the lookup is off and C0, C1, C2, and so Y and the
//!     result, are unconstrained: a caller may read the result only where `count` = 1.
//!   * Y: C0·2^14 + 4047 − C1·xl17 + C2·q = Y·2^16 + rem (`mufu::eval_floor`).
//!   * The result is sign·2^31 + normal·((252 − biased)·2^23 + Y) + zero·0x7F800000: ±inf for
//!     ±0, ±0 for ±inf. (±0 and ±inf look up segment 0 and compute its Y, unused.)
//!
//! No wrap-around: the sum lies in (−2^34, 2^41) and Y·2^16 + rem in [0, 2^41) (the ROM's
//! coefficients); for a normal v, biased − 1 is a limb, so the bound of a normal result,
//! (252 − biased)·2^23 + Y − 2^23, lies in (−2^40, 2^32), and passes its check only for
//! biased <= 253; v and the result then lie below 2^32.

use p3_air::AirBuilder;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder, LookupBus};

use crate::decode::OutOfScope;
use crate::gadgets::bits_value;
use crate::mufu::{self, RomCols, XL_BITS, Y_BITS};
use crate::range::{self, checked_value, num_limbs, range_check};

pub const ROM_BUS: LookupBus<'static> = LookupBus::new("MUFU.RCP ROM");

/// The mantissa bits that select the segment, xl's bits, the rounding constant, and the
/// squarer's shift (on xl17 = 2·xl).
pub const SEGMENT_BITS: usize = 7;
pub const LOW_BITS: usize = 16;
pub const ROUNDING: u64 = 4047;
pub const SQUARER_SHIFT: usize = 18;
pub const SEGMENTS: usize = 1 << SEGMENT_BITS;

/// The pattern of +inf.
pub const INF: u32 = 0x7F80_0000;

/// The ROM: (C0, C1, C2) per segment.
pub const ROM: [(u64, u64, u64); SEGMENTS] = [
    (67108864, 65534, 1013), (66588642, 64522, 989), (66076422, 63533, 966), (65572021, 62567, 945),
    (65075262, 61622, 923), (64585976, 60699, 902), (64103992, 59797, 883), (63629146, 58914, 863),
    (63161284, 58051, 845), (62700254, 57207, 827), (62245905, 56381, 809), (61798091, 55572, 791),
    (61356677, 54781, 774), (60921524, 54007, 758), (60492499, 53249, 742), (60069474, 52507, 727),
    (59652325, 51780, 711), (59240930, 51068, 696), (58835170, 50371, 682), (58434930, 49688, 669),
    (58040099, 49019, 656), (57650569, 48363, 642), (57266231, 47721, 631), (56886986, 47091, 618),
    (56512729, 46473, 605), (56143366, 45868, 594), (55778798, 45274, 582), (55418934, 44692, 572),
    (55063686, 44121, 561), (54712961, 43560, 549), (54366677, 43011, 540), (54024747, 42471, 529),
    (53687093, 41942, 519), (53353633, 41423, 510), (53024288, 40913, 501), (52698987, 40412, 490),
    (52377651, 39921, 482), (52060212, 39439, 474), (51746596, 38965, 465), (51436737, 38500, 457),
    (51130565, 38043, 449), (50828017, 37594, 441), (50529029, 37153, 433), (50233538, 36720, 426),
    (49941482, 36294, 418), (49652803, 35876, 412), (49367442, 35464, 403), (49085342, 35060, 397),
    (48806449, 34663, 390), (48530705, 34272, 383), (48258060, 33888, 377), (47988464, 33511, 371),
    (47721861, 33140, 366), (47458204, 32774, 358), (47197444, 32415, 353), (46939534, 32062, 348),
    (46684429, 31714, 341), (46432082, 31373, 337), (46182446, 31036, 331), (45935480, 30705, 326),
    (45691143, 30379, 320), (45449392, 30059, 316), (45210185, 29743, 310), (44973481, 29432, 305),
    (44739244, 29127, 302), (44507436, 28826, 297), (44278016, 28529, 291), (44050948, 28237, 287),
    (43826199, 27950, 283), (43603730, 27667, 279), (43383510, 27388, 274), (43165503, 27114, 271),
    (42949675, 26843, 266), (42735995, 26577, 263), (42524430, 26314, 258), (42314950, 26056, 256),
    (42107525, 25801, 251), (41902122, 25550, 248), (41698714, 25302, 243), (41497270, 25058, 240),
    (41297764, 24818, 237), (41100168, 24581, 233), (40904453, 24348, 231), (40710593, 24117, 226),
    (40518561, 23890, 223), (40328333, 23667, 222), (40139883, 23446, 218), (39953186, 23228, 214),
    (39768218, 23014, 212), (39584955, 22802, 208), (39403371, 22593, 205), (39223448, 22388, 204),
    (39045159, 22184, 199), (38868484, 21984, 197), (38693401, 21787, 196), (38519888, 21592, 193),
    (38347924, 21399, 189), (38177489, 21209, 186), (38008563, 21022, 184), (37841123, 20837, 182),
    (37675154, 20655, 180), (37510633, 20475, 178), (37347543, 20297, 175), (37185866, 20122, 173),
    (37025582, 19949, 171), (36866673, 19778, 169), (36709124, 19609, 166), (36552915, 19443, 165),
    (36398030, 19278, 161), (36244452, 19116, 160), (36092164, 18956, 159), (35941151, 18797, 155),
    (35791396, 18641, 154), (35642884, 18487, 153), (35495599, 18334, 150), (35349528, 18184, 149),
    (35204652, 18035, 147), (35060959, 17888, 145), (34918436, 17743, 143), (34777064, 17600, 143),
    (34636835, 17458, 140), (34497732, 17318, 138), (34359741, 17180, 137), (34222849, 17043, 135),
    (34087044, 16908, 133), (33952313, 16775, 132), (33818641, 16643, 131), (33686019, 16513, 130),
];

/// The parts of a pattern in scope: (sign, biased, hi, xl); ±0, ±inf, or normal with a normal
/// result.
fn split(v: u32) -> Result<(u32, i64, u64, u64), OutOfScope> {
    let (biased, mant) = (i64::from((v >> 23) & 0xFF), u64::from(v & 0x7F_FFFF));
    let inside = (1..=252).contains(&biased) || (mant == 0 && [0, 253, 255].contains(&biased));
    if !inside {
        return Err(OutOfScope(format!("rcp of {v:#010x}: subnormal, NaN, or a result below 2^-126")));
    }
    Ok((v >> 31, biased, mant >> LOW_BITS, mant & ((1 << LOW_BITS) - 1)))
}

/// The interpolator's sum for (hi, xl), whose floor >> 16 is Y.
fn sum(hi: u64, xl: u64) -> u64 {
    let (c0, c1, c2) = ROM[hi as usize];
    (c0 << 14) + ROUNDING + c2 * mufu::square(2 * xl, SQUARER_SHIFT) - c1 * 2 * xl
}

/// MUFU.RCP(v) for ±0, ±inf and a normal v whose result is normal.
pub fn rcp(v: u32) -> Result<u32, OutOfScope> {
    let (sign, biased, hi, xl) = split(v)?;
    let mag = match biased {
        0 => INF,
        255 => 0,
        _ => (((252 - biased) << 23) + (sum(hi, xl) >> 16) as i64) as u32,
    };
    Ok(sign << 31 | mag)
}

/// The MUFU.RCP of one value.
#[repr(C)]
pub struct RcpCols<T> {
    /// Bit 31 of v. **Reference value** (`sign` in `split`).
    pub sign: T,
    /// Bits 23..31 of v. **Reference value** (`biased` in `split`).
    pub biased: T,
    /// 1 iff v = ±0. **Proof helper**.
    pub zero: T,
    /// 1 iff v = ±inf. **Proof helper**.
    pub inf: T,
    /// biased − 1 for a normal v, else 0; one limb. **Proof helper**: biased >= 1.
    pub biased_min: [T; 1],
    /// The top 7 mantissa bits, one limb. **Reference value** (`hi` in `split`).
    pub hi: [T; 1],
    /// xl's bits, least significant first. **Reference value** (`xl` in `split`).
    pub xl: [T; LOW_BITS],
    /// The ROM entry of the segment: C0, C1, C2. **Reference value** (`ROM[s]`).
    pub c0: T,
    pub c1: T,
    pub c2: T,
    /// Y − 2^23 in 16-bit limbs (24 bits). **Reference value** (`sum >> 16`).
    pub y: [T; num_limbs(Y_BITS)],
    /// The 16 bits below Y, one limb. **Proof helper**.
    pub rem: [T; 1],
    /// (252 − biased)·2^23 + Y − 2^23 for a normal v, else 0; two limbs. **Proof helper**: the
    /// result is a normal number.
    pub out_min: [T; 2],
}

/// `rcp(v)`, v ±0, ±inf or normal with a normal result. Returns the patterns of v and of
/// the result; the ROM lookup counts `count` (0 or 1), and the result is unconstrained where
/// it is 0.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &RcpCols<AB::Var>, count: AB::Expr) -> (AB::Expr, AB::Expr) {
    // v = sign·2^31 + biased·2^23 + hi·2^16 + xl: ±0, ±inf, or normal
    builder.assert_bool(c.sign);
    builder.assert_bool(c.zero);
    builder.assert_bool(c.inf);
    for &b in &c.xl {
        builder.assert_bool(b);
    }
    let normal = AB::Expr::ONE - c.zero - c.inf;
    builder.assert_bool(normal.clone());
    let hi = checked_value::<AB>(builder, &c.hi, SEGMENT_BITS);
    let xl = bits_value::<AB>(&c.xl);
    let mant = hi.clone() * AB::Expr::from_u64(1 << LOW_BITS) + xl.clone();
    let biased: AB::Expr = c.biased.into();
    let v = AB::Expr::from_u64(1 << 31) * c.sign + biased.clone() * AB::Expr::from_u64(1 << 23) + mant.clone();
    builder.when(c.zero).assert_zero(biased.clone());
    builder.when(c.inf).assert_eq(biased.clone(), AB::Expr::from_u64(255));
    builder.when(AB::Expr::from(c.zero) + c.inf).assert_zero(mant);
    range_check::<AB>(builder, (biased.clone() - AB::Expr::ONE) * normal.clone(), &c.biased_min, 16);

    // (C0, C1, C2) = ROM[hi]
    ROM_BUS.lookup_key(builder, [hi, c.c0.into(), c.c1.into(), c.c2.into()], Count::bounded(count, 1));

    // y = (C0·2^14 + 4047 − C1·xl17 + C2·(sq >> 18)) >> 16 on xl17 = 2·xl
    let xl17: [AB::Expr; XL_BITS] = std::array::from_fn(|i| if i == 0 { AB::Expr::ZERO } else { c.xl[i - 1].into() });
    let q = mufu::eval_square::<AB>(&xl17, SQUARER_SHIFT);
    let sum = AB::Expr::from(c.c0) * AB::Expr::from_u64(1 << 14) + AB::Expr::from_u64(ROUNDING) - AB::Expr::from(c.c1) * xl * AB::Expr::TWO
        + AB::Expr::from(c.c2) * q;
    let y = mufu::eval_floor::<AB>(builder, sum, &c.y, &c.rem);

    // (252 − biased)·2^23 + y, at least 2^23 for a normal v; ±inf for ±0, ±0 for ±inf
    let mag = (AB::Expr::from_u64(252) - biased) * AB::Expr::from_u64(1 << 23) + y;
    range_check::<AB>(builder, (mag.clone() - AB::Expr::from_u64(1 << 23)) * normal.clone(), &c.out_min, 32);
    let out = AB::Expr::from_u64(1 << 31) * c.sign + normal * mag + AB::Expr::from(c.zero) * AB::Expr::from_u32(INF);
    (v, out)
}

/// The ROM as a table, as `mufu::eval_rom`: the entry (s, C0, C1, C2) of preprocessed
/// columns on a row with `rom` = 1, looked up `count` times.
pub fn eval_rom<AB: InteractionBuilder>(builder: &mut AB, rom: &RomCols<AB::Var>, count: AB::Var) {
    mufu::eval_rom_of::<AB>(builder, ROM_BUS, rom, count);
}

/// The ROM's entry s: (s, C0, C1, C2).
pub fn rom_entry(s: usize) -> [u64; 4] {
    let (c0, c1, c2) = ROM[s];
    [s as u64, c0, c1, c2]
}

// ---------------------------------------------------------------- witness

/// Fills the columns for v and returns (`rcp(v)`, its segment).
pub fn fill<F: Field>(c: &mut RcpCols<F>, v: u32) -> Result<(u32, usize), OutOfScope> {
    let (sign, biased, hi, xl) = split(v)?;
    let (zero, inf) = (biased == 0, biased == 255);
    let normal = !zero && !inf;
    let s = sum(hi, xl);
    c.sign = F::from_u32(sign);
    c.biased = F::from_i64(biased);
    c.zero = F::from_bool(zero);
    c.inf = F::from_bool(inf);
    range::fill(&mut c.biased_min, if normal { biased - 1 } else { 0 });
    range::fill(&mut c.hi, hi as i64);
    for (i, b) in c.xl.iter_mut().enumerate() {
        *b = F::from_u64((xl >> i) & 1);
    }
    let (c0, c1, c2) = ROM[hi as usize];
    (c.c0, c.c1, c.c2) = (F::from_u64(c0), F::from_u64(c1), F::from_u64(c2));
    mufu::fill_floor(&mut c.y, &mut c.rem, s);
    range::fill(&mut c.out_min, if normal { ((251 - biased) << 23) + (s >> 16) as i64 } else { 0 });
    Ok((rcp(v)?, hi as usize))
}
