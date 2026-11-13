//! MUFU.RCP on the H100, 1/v in FP32: `MUFUEmulator.rcp` of the emulator
//! (`emulator/mufu_emulator.py`) as a closed form, `research/rcp_datapath.py`, which checks
//! it against the emulator's measured table on every positive normal input with a normal
//! result.
//!
//! The quadratic interpolator of `mufu.rs` and `ex2.rs` with its own ROM, for
//! v = x0 · 2^e, x0 = 1 + m / 2^23 in [1, 2):
//!   * the segment s = m >> 16 (7 bits) selects (C0, C1, C2), xl = m mod 2^16;
//!   * sq = the partial products of xl^2 of weight ≥ 2^17 (the squarer of MUFU.RSQ on 2·xl);
//!   * Y = ⌊(C0·2^13 - C1·xl + C2·(sq >> 17) + 2023) / 2^15⌋, the significand of 1/x0 in
//!     (1/2, 1] (2^-24 units); Y = 2^24 for x0 = 1: the reciprocal of a power of two is exact;
//!   * the result is Y · 2^(-e-24).
//!
//! Scope: a positive normal v below 2^126 (biased exponent 1..252), whose result is a normal
//! number. Zero, subnormal, negative, infinite and NaN values are rejected, and the largest
//! ones, whose results the hardware flushes to zero where the emulator does not.
//!
//! Constraints (`eval`): the pattern is biased·2^23 + seg·2^16 + xl, with biased in [1, 252]
//! (two one-limb checks), seg a 7-bit limb and xl 16 bits; (seg, C0, C1, C2) is an entry of
//! the ROM (`table::Table::RcpRom`); the division with remainder
//! C0·2^13 - C1·xl + C2·q + 2023 = (2^23 + y)·2^15 + y_rem gives Y = 2^23 + y; the result's
//! pattern is (253 - biased)·2^23 + y, where y = 2^23 (x0 = 1) carries into the exponent.
//!
//! No wrap-around: the sum lies in (0, 2^40): C0·2^13 ≥ 2^38 exceeds C1·xl < 2^32.

use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};

use crate::decode::OutOfScope;
use crate::gadgets::bits_value;
use crate::range::{self, checked_value, range_check};
use crate::table::RCP_ROM;

pub const SEGMENT_BITS: usize = 7;
pub const XL_BITS: usize = 16;
pub const SQUARER_CUT: usize = 17;
pub const BIAS: u64 = 2023;

/// (C0, C1, C2) per segment of the mantissa (27, 16 and 10 bits).
pub const ROM: [(u64, u64, u64); 1 << SEGMENT_BITS] = [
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

/// The kept partial products of xl^2 (weight ≥ 2^17), >> 17.
pub fn square(xl: u64) -> u64 {
    crate::mufu::square(2 * xl) >> 2
}

/// Y for a mantissa m.
pub fn significand(m: u64) -> u64 {
    let (c0, c1, c2) = ROM[(m >> XL_BITS) as usize];
    let xl = m & ((1 << XL_BITS) - 1);
    ((c0 << 13) + c2 * square(xl) + BIAS - c1 * xl) >> 15
}

/// The emulator's MUFU.RCP of a positive normal FP32 pattern below 2^126.
pub fn rcp(bits: u32) -> Result<u32, OutOfScope> {
    let biased = bits >> 23;
    if !(1..=252).contains(&biased) {
        return Err(OutOfScope(format!("reciprocal of {bits:#010x}: not a positive normal value below 2^126")));
    }
    Ok(((253 - biased) << 23) + (significand(u64::from(bits & 0x7F_FFFF)) - (1 << 23)) as u32)
}

/// The MUFU.RCP of one value.
#[repr(C)]
pub struct RcpCols<T> {
    /// The biased exponent, one limb, with biased - 1 and 252 - biased, one limb each.
    pub biased: [T; 1],
    pub lo_slack: [T; 1],
    pub hi_slack: [T; 1],
    /// The mantissa's top 7 bits (the segment), one limb, and the bits of its low 16.
    pub seg: [T; 1],
    pub xl: [T; XL_BITS],
    /// The ROM entry of the segment.
    pub c0: T,
    pub c1: T,
    pub c2: T,
    /// Y - 2^23, two limbs (24 bits), and the 15 bits below it, one limb.
    pub y: [T; 2],
    pub y_rem: [T; 1],
}

/// MUFU.RCP of a positive normal value below 2^126. Returns the patterns of the value and of
/// the result.
pub fn eval<AB: InteractionBuilder>(builder: &mut AB, c: &RcpCols<AB::Var>) -> (AB::Expr, AB::Expr) {
    let k = |v: u64| AB::Expr::from_u64(v);
    for &b in &c.xl {
        builder.assert_bool(b);
    }
    let biased = checked_value::<AB>(builder, &c.biased, 8);
    range_check::<AB>(builder, biased.clone() - AB::Expr::ONE, &c.lo_slack, 16);
    range_check::<AB>(builder, k(252) - biased.clone(), &c.hi_slack, 16);
    let seg = checked_value::<AB>(builder, &c.seg, SEGMENT_BITS);
    let xl = bits_value::<AB>(&c.xl);
    let v = biased.clone() * k(1 << 23) + seg.clone() * k(1 << XL_BITS) + xl.clone();

    RCP_ROM.lookup_key(builder, [seg, c.c0.into(), c.c1.into(), c.c2.into()], Count::bounded(AB::Expr::ONE, 1));
    let mut q = AB::Expr::ZERO;
    for i in 0..XL_BITS {
        if 2 * i >= SQUARER_CUT {
            q += AB::Expr::from(c.xl[i]) * k(1 << (2 * i - SQUARER_CUT));
        }
        for j in (i + 1).max(SQUARER_CUT.saturating_sub(i + 1))..XL_BITS {
            q += AB::Expr::from(c.xl[i]) * c.xl[j] * k(1 << (i + j + 1 - SQUARER_CUT));
        }
    }
    let sum = AB::Expr::from(c.c0) * k(1 << 13) - AB::Expr::from(c.c1) * xl + AB::Expr::from(c.c2) * q + k(BIAS);
    let y = checked_value::<AB>(builder, &c.y, 24);
    let y_rem = checked_value::<AB>(builder, &c.y_rem, 15);
    builder.assert_eq(sum, (y.clone() + k(1 << 23)) * k(1 << 15) + y_rem);
    (v, (k(253) - biased) * k(1 << 23) + y)
}

// ---------------------------------------------------------------- witness

/// Fills the columns for the value `bits` and returns `rcp(bits)`.
pub fn fill<F: Field>(c: &mut RcpCols<F>, bits: u32) -> Result<u32, OutOfScope> {
    let out = rcp(bits)?;
    let (biased, m) = (i64::from(bits >> 23), u64::from(bits & 0x7F_FFFF));
    range::fill(&mut c.biased, biased);
    range::fill(&mut c.lo_slack, biased - 1);
    range::fill(&mut c.hi_slack, 252 - biased);
    let (seg, xl) = (m >> XL_BITS, m & ((1 << XL_BITS) - 1));
    range::fill(&mut c.seg, seg as i64);
    for (i, b) in c.xl.iter_mut().enumerate() {
        *b = F::from_u64((xl >> i) & 1);
    }
    let (c0, c1, c2) = ROM[seg as usize];
    (c.c0, c.c1, c.c2) = (F::from_u64(c0), F::from_u64(c1), F::from_u64(c2));
    let sum = (c0 << 13) + c2 * square(xl) + BIAS - c1 * xl;
    range::fill(&mut c.y, ((sum >> 15) - (1 << 23)) as i64);
    range::fill(&mut c.y_rem, (sum & 0x7FFF) as i64);
    Ok(out)
}
