"""MUFU.RCP on the H100 as a closed form: a 128-entry ROM and one quadratic interpolation, checked
against the emulator's measured table (emulator/mufu_emulator.py, mufu_rcp.npy) on every positive
normal FP32 input with a normal result, and against outputs read directly from the hardware.

    python research/rcp_datapath.py TABLES_DIR/H100 [--direct rcp_direct_1to2.npy]

The datapath (the quadratic interpolator of Oberman and Siu, ARITH-17 2005; the ROM is recovered from
the H100's outputs), for x = x0 * 2^e, x0 = 1 + m / 2^23 in [1, 2):

  rcp(x) = Y(m) * 2^(-e - 24),   Y in (2^23, 2^24], the significand of 1/x0 in (1/2, 1], 2^-24 units
      s = m >> 16 (segment, 7 bits), xl = m mod 2^16
      (C0, C1, C2) = ROM[s]                                       27, 16 and 10 bits
      sq = the partial products of xl^2 of weight >= 2^17         (the squarer of MUFU.RSQ and MUFU.EX2 on 2 * xl)
      Y = floor((C0 * 2^13 - C1 * xl + C2 * (sq >> 17) + BIAS) / 2^15)

Y(0) = 2^24: rcp of a power of two is exact.  Not modelled, and not compared: zero, subnormal, infinite and
NaN inputs, and results below 2^-126 (the hardware flushes them to +0; the emulator does not).
"""
import argparse
import os

import numpy as np

SEGMENT_BITS, XL_BITS, SQUARER_CUT, BIAS = 7, 16, 17, 2023
ROM = [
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
]


def significand_table():
    """Y(m) for every mantissa m."""
    m = np.arange(1 << 23, dtype=np.int64)
    rom = np.array(ROM, dtype=np.int64)[m >> XL_BITS]
    xl = m & ((1 << XL_BITS) - 1)
    sq = np.zeros_like(xl)
    bits = [(xl >> i) & 1 for i in range(XL_BITS)]
    for i in range(XL_BITS):
        if 2 * i >= SQUARER_CUT:
            sq += bits[i] << (2 * i)
        for j in range(i + 1, XL_BITS):
            if i + j + 1 >= SQUARER_CUT:
                sq += (bits[i] & bits[j]) << (i + j + 1)
    y = (rom[:, 0] * (1 << 13) - rom[:, 1] * xl + rom[:, 2] * (sq >> SQUARER_CUT) + BIAS) >> 15
    assert y[0] == 1 << 24 and y[1:].max() < 1 << 24 and y.min() > 1 << 23
    return y


def rcp(bits, Y):
    """The model on positive normal FP32 bit patterns (int64 array); -1 where the result is below 2^-126."""
    e, y = (bits >> 23) - 127, Y[bits & 0x7FFFFF]
    whole = y == 1 << 24
    be = np.where(whole, 127 - e, 126 - e)
    return np.where(be < 1, -1, (be << 23) | np.where(whole, 0, y - (1 << 23)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", help="directory with mufu_rcp.npy")
    ap.add_argument("--direct", help="uint32[2^23]: the hardware's outputs for the inputs in [1, 2)")
    a = ap.parse_args()
    Y = significand_table()
    corr = np.load(os.path.join(a.tables, "mufu_rcp.npy")).astype(np.int32)
    m = np.arange(1 << 23, dtype=np.int64)
    n = bad = 0
    for E in range(1, 255):                                                    # every positive normal input
        bits = (E << 23) | m
        x = bits.astype(np.uint32).view(np.float32)
        emu = ((1.0 / x.astype(np.float64)).astype(np.float32).view(np.int32) + corr).astype(np.int64)   # MUFUEmulator.rcp
        got = rcp(bits, Y)
        cmp_ = got >= 0
        n, bad = n + int(cmp_.sum()), bad + int((cmp_ & (got != emu)).sum())
    print(f"emulator table: {n} positive normal inputs with a normal result compared, {bad} differ")
    if a.direct:
        d = np.load(a.direct).view(np.uint32).astype(np.int64)
        print(f"hardware, inputs in [1, 2): {d.size} compared, {int((rcp((127 << 23) | m, Y) != d).sum())} differ")


if __name__ == "__main__":
    main()
