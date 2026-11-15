"""Edge-case vectors for FlashAttention's softmax elements (tests/fa2_softmax.rs): fa2_state's running
max and rescale factor, fa2_soft's probability and lane sum, and fa2_norm's final division, over the
whole FP32 range, as the PoC's reference computes them; whole query rows; and the lane helpers.

    POC_TABLES=build/vectors/zk_poc_vectors_Qwen3-4B_H100/tables \\
        uv run --no-project --with numpy==2.3.5 python zk/tests/gen_fa2_softmax_vectors.py [OUT]   # from the repository root

Writes OUT (default zk/tests/fa2_softmax_vectors.json). The reference is poc/slices.py: every element's
output is Token.compute's, on its inputs as Token.inputs reads them (fa2_state; fa2_prob and
fa2_lane_add; fa2_norm), with poc/emu.py's Emulator for the H100: MUFUEmulator.ex2 and .rcp on the
H100's tables (POC_TABLES, the EX2 table memory-mapped as poc/emu.py loads it) and the tensor-core
emulator (../../emulator, unmodified), which compiles its C into /tmp on construction. Needs numpy;
about 2 minutes.

`c`: Dims.scale_log2 for D = 128.

`lanes`: for every m in 1 .. 4096, the 64-bit FNV-1a hash of FlashAttention's order of a query row
of m keys, word by word: lane_prev_key(n, m) for n < m, lane_final_key(lane, m) for the 4 lanes,
prev_block(b, m) for every block, final_block(m), each as value + 1 (0 for None), and each key's
lane case (`lane_case`: 1 first, 2 rescale, 3 add).

`states`, `softs`, `norms`: elements on chosen inputs: (m, the tile j or key n), the inputs and the
output. Labels name what a case exercises, and the properties named are checked here. `rows`: query
rows of m keys replayed by fa2_row on random query, key and value rows: every score, soft record and
state, the final block's accumulators and the output, each element of the row checked against
Token.compute. `out_of_scope`: inputs outside the circuits (NaN operands, the inf − inf of an
overflowed score, a zero maximum of both signs, RCP's subnormal and huge totals, a product whose BF16
conversion wraps), each with its reason.

Patterns are hex strings, 4 digits per BF16 value and 8 per FP32 value; null for a lane or input
that the element does not read.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from poc import config  # noqa: E402
from poc import slices as S  # noqa: E402
from poc.bf16 import F32, fma32  # noqa: E402
from poc.emu import Emulator  # noqa: E402

D, SEED, LANE_M = 128, 20261115, 4096
DIMS = S.Dims(layers=1, hidden=128, ffn=128, heads=1, kv_heads=1, head_dim=D, vocab=128)
rng = np.random.default_rng(SEED)
np.seterr(all="ignore")

INF, NINF, NAN = 0x7F800000, 0xFF800000, 0x7FC00000
F32_MAX, NEG0 = 0x7F7FFFFF, 0x80000000


def bits(x):
    return int(np.asarray(x, np.float32).view(np.uint32))


def fl(b):
    return np.array([b], np.uint32).view(np.float32)[0]


def hex32(xs):
    return "".join(f"{int(x):08x}" for x in xs)


def hex16(xs):
    return "".join(f"{int(x):04x}" for x in xs)


def opt(x):
    return None if x is None else f"{int(x):08x}"


# ---------------------------------------------------------------- the reference, as Token.compute calls it

def token(m):
    return S.Token(DIMS, m, m - 1, np.zeros(D, np.uint16), np.zeros(D, np.uint16))


def leaves(dtype, values, size=1):
    """Values as the leaves of a group: FP32 patterns, or soft records (p, l)."""
    if dtype is S.SOFT:
        a = np.zeros(len(values), S.SOFT)
        a["p"], a["l"] = [v[0] for v in values], [fl(v[1]) for v in values]
        return a
    return np.array(values, np.uint32).view(np.float32).reshape(-1, size)


def compute(m, spec, group_values):
    """Token.compute of the element on the groups' values (head 0, layer 0): `group_values` maps
    score, state (pairs), soft (records) and acc (rows of D) to their leaves, which Token.inputs reads."""
    tok = token(m)
    v = []
    for tree, group, start, count in tok.inputs(spec):
        name = group.split("/")[-1]
        rows = group_values[name][start:min(start + count, tok.groups[tree][group][0])]
        v.append(leaves(S.SOFT if name == "soft" else np.float32, rows, {"state": 2, "acc": D}.get(name, 1)))
    return tok.compute(E, spec, v)


def fnv(words):
    h = 0xCBF29CE484222325
    for w in words:
        h = ((h ^ w) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def lanes():
    def w(x):
        return 0 if x is None else x + 1
    out = []
    for m in range(1, LANE_M + 1):
        words = [w(S.lane_prev_key(n, m)) for n in range(m)] + [w(S.lane_final_key(ln, m)) for ln in range(4)]
        words += [w(S.prev_block(b, m)) for b in range(S.n_blocks(m))] + [S.final_block(m) + 1]
        words += [("first", "rescale", "add").index(lane_case(n, m)) + 1 for n in range(m)]
        out.append(f"{fnv(words):016x}")
    return out


# ---------------------------------------------------------------- fa2_state

def lane_case(n, m):
    if S.lane_prev_key(n, m) is None:
        return "first"
    return "rescale" if S.lane_cols(S.lane_of(n)).index(n % S.TILE) == 0 else "add"


def state(name, m, j, scores, prev=None):
    """Tile j of m keys with these score patterns (k of them) and prev_max (tiles after the first)."""
    k, later = min(S.TILE, m - S.TILE * j), j < S.n_tiles(m) - 1
    assert len(scores) == k and (prev is not None) == later, name
    score = [0] * (S.TILE * j) + list(scores)
    st = [(0, 0)] * (j + 1) + ([(prev, 0)] if later else [])
    mx, r = (bits(x) for x in compute(m, ("fa2_state", 0, 0, j), {"score": score, "state": st}))
    return {"name": name, "m": m, "j": j, "scores": hex32(scores), "prev": opt(prev), "mx": f"{mx:08x}", "r": f"{r:08x}"}


def normal(n, scale=4.0):
    return [bits(x) for x in (rng.standard_normal(n) * scale).astype(np.float32)]


def states():
    c = S.Dims().scale_log2
    out = []
    add = lambda *a: out.append(state(*a)) or out[-1]  # noqa: E731
    first = add("first tile, partial: 34 keys", 98, 1, normal(34))
    assert int(first["r"], 16) == 0
    add("first tile, full", 64, 0, normal(64))
    add("first tile, one key", 65, 1, normal(1))
    add("the only key", 1, 0, normal(1))
    s = normal(64)
    top = max(s, key=lambda b: fl(b))
    x = add("later tile, its max above prev_max", 98, 0, s, bits(fl(top) - F32(1.5)))
    assert int(x["mx"], 16) == top
    x = add("later tile, prev_max above its max: r = 1", 98, 0, s, bits(fl(top) + F32(2)))
    assert int(x["r"], 16) == 0x3F800000
    add("later tile, its max equal to prev_max: r = 1", 98, 0, s, top)
    add("equal scores", 98, 0, [bits(1.25)] * 64, bits(0.5))
    add("the max attained twice, apart", 200, 1, [bits(-3)] * 10 + [bits(7)] + [bits(-1)] * 40 + [bits(7)] + [bits(2)] * 12, bits(6))
    add("tile of the last 8 keys of 200, first", 200, 3, normal(8))
    add("later tile of 200 keys", 200, 2, normal(64), bits(3.5))
    add("+inf score, prev_max finite: r = EX2(-inf) = +0", 98, 0, normal(10) + [INF] + normal(53), bits(5))
    add("+inf score in the first tile", 98, 1, normal(20) + [INF] + normal(13))
    add("-inf scores, prev_max finite: mx = prev_max, r = 1", 98, 0, [NINF] * 64, bits(-2))
    add("-inf scores and a finite one", 98, 0, [NINF] * 30 + [bits(-7)] + [NINF] * 33, bits(-9))
    add("-inf scores in the first tile", 98, 1, [NINF] * 34)
    add("prev_max = -inf: r = EX2(-inf) = +0", 98, 0, normal(64), NINF)
    x = add("rescale underflows: EX2 flushes 2^-130 to +0", 98, 0, [bits(130 / c)] + normal(63, 1), bits(0))
    assert int(x["r"], 16) == 0
    x = add("rescale underflows: EX2 flushes 2^-126.5 to +0", 98, 0, [bits(126.5 / c)] + normal(63, 1), bits(0))
    assert int(x["r"], 16) == 0
    x = add("rescale just above the smallest normal", 98, 0, [bits(125.75 / c)] + normal(63, 1), bits(0))
    assert int(x["r"], 16) >> 23 == 1
    add("rescale far below: prev_max - mx overflows to -inf", 98, 0, [F32_MAX] + normal(63), F32_MAX | NEG0)
    add("rescale by one ulp", 98, 0, [bits(3.0)] + normal(63, 0.5), bits(np.nextafter(F32(3.0), F32(0))))
    x = add("-0 max, +0 prev_max: max keeps -0 (operand order), r = 1", 98, 0, [NEG0] + [bits(-x) for x in range(1, 64)], 0)
    assert x["mx"] == f"{NEG0:08x}" and x["r"] == "3f800000"
    x = add("+0 max, -0 prev_max: mx = +0, r = EX2(-0) = 1", 98, 0, [0] + [bits(-x) for x in range(1, 64)], NEG0)
    assert x["mx"] == "00000000" and x["r"] == "3f800000"
    add("zeros of one sign and negative scores", 98, 0, [0, bits(-1), 0] + [bits(-2)] * 61, bits(-0.5))
    add("subnormal scores", 98, 0, [1, 5, 0x7FFFFF, NEG0 | 3] + [bits(-1)] * 60, 2)
    add("negative scores, prev_max positive", 98, 0, [bits(-x - 1) for x in range(64)], bits(1))
    add("the largest scores", 98, 0, [F32_MAX, F32_MAX - 1] + normal(62), F32_MAX)
    return out


def states_out_of_scope():
    return [
        dict(state_inputs("NaN score", 98, 0, [NAN] + normal(63), bits(1)), reason="NaN"),
        dict(state_inputs("a zero maximum of both signs", 98, 0, [0, NEG0] + [bits(-1)] * 62, bits(1)), reason="both signs"),
        dict(state_inputs("NaN prev_max", 98, 0, normal(64), NAN), reason="NaN"),
        dict(state_inputs("prev_max = +inf: inf - inf", 98, 0, normal(64), INF), reason="NaN"),
        dict(state_inputs("prev_max = max = -inf: inf - inf", 98, 0, [NINF] * 64, NINF), reason="NaN"),
    ]


def state_inputs(name, m, j, scores, prev):
    return {"name": name, "m": m, "j": j, "scores": hex32(scores), "prev": opt(prev)}


# ---------------------------------------------------------------- fa2_soft

def soft(name, m, n, s, mx, r=0, l_prev=None, lane=None):
    """Key n of m keys: its score s, its tile's state (mx, r), and l_prev (but for the first)."""
    case, prev = lane_case(n, m), S.lane_prev_key(n, m)
    assert lane in (None, case) and (prev is None) == (l_prev is None), name
    score = [0] * n + [s]
    st = [(0, 0)] * (n // S.TILE) + [(mx, r)]
    sf = [(0, 0)] * m
    if prev is not None:
        sf[prev] = (0, l_prev)
    out = compute(m, ("fa2_soft", 0, 0, n), {"score": score, "state": st, "soft": sf})
    p, l = int(out["p"][0]), bits(out["l"][0])
    return {"name": name, "m": m, "n": n, "lane": case, "s": f"{s:08x}", "mx": f"{mx:08x}", "r": f"{r:08x}",
            "l_prev": opt(l_prev), "p": f"{p:04x}", "l": f"{l:08x}"}


def one_rounding():
    """l_prev and r near 1 whose fma32 with p = 1 is not the rounded product plus 1."""
    while True:
        a, r = (F32(1) + F32(int(rng.integers(1, 1 << 23))) * F32(2.0 ** -23) for _ in range(2))
        if bits(fma32(a, r, F32(1))) != bits(F32(a * r) + F32(1)):
            return bits(a), bits(r)


def softs():
    out = []
    add = lambda *a, **k: out.append(soft(*a, **k)) or out[-1]  # noqa: E731
    one = bits(1.0)
    x = add("first: s = mx, p = 1", 98, 64, bits(2.5), bits(2.5), lane="first")
    assert x["p"] == "3f80" and x["l"] == "3f800000"
    add("first: s below mx", 98, 66, bits(-1.75), bits(3.0), lane="first")
    add("first, a lane's first key of a later tile (the last tile has no key of its lane)", 129, 66, bits(0.5), bits(4.0), one, lane="first")
    add("first, the only key", 1, 0, bits(-3.0), bits(-3.0), lane="first")
    add("add: lane 0's second key", 98, 65, bits(1.0), bits(2.0), l_prev=bits(1.25), lane="add")
    add("add: a later key of tile 0", 98, 41, bits(-0.25), bits(1.5), l_prev=bits(7.75), lane="add")
    add("rescale: lane 0's first key of tile 0", 98, 0, bits(0.75), bits(2.0), bits(0.6), bits(3.5), lane="rescale")
    add("rescale: lane 1, l_prev = key 91", 98, 2, bits(-0.5), bits(2.0), bits(0.95), bits(9.0), lane="rescale")
    add("rescale: lane 0 after the single key 128", 129, 64, bits(1.0), bits(1.5), bits(0.25), bits(1.0), lane="rescale")
    x = add("s far below mx: EX2 flushes p to +0", 98, 64, bits(-2000.0), bits(0.0), lane="first")
    assert x["l"] == "00000000"
    add("s = -inf: p = +0", 98, 65, NINF, bits(1.0), l_prev=bits(2.0))
    add("mx = +inf, s finite: p = +0", 98, 65, bits(30.0), INF, l_prev=bits(2.0))
    add("mx = -inf, s finite: p = +inf", 98, 64, bits(-30.0), NINF)
    add("s above mx (a smaller committed mx): p > 1", 98, 64, bits(10.0), bits(0.0))
    add("s far above mx: p overflows to +inf", 98, 65, bits(2000.0), bits(0.0), l_prev=bits(1.0))
    add("subnormal s and -0 mx", 98, 64, 3, NEG0)
    add("-0 s, +0 mx", 98, 64, NEG0, 0)
    add("rescale with r = +0: l = p", 98, 0, bits(0.5), bits(0.5), 0, bits(123.0))
    add("rescale with r = 1", 98, 0, bits(0.5), bits(1.0), one, bits(5.0))
    add("rescale with a subnormal r", 98, 0, bits(0.5), bits(1.0), 0x1234, bits(5.0))
    add("rescale of l_prev = +inf by r = +0: inf · 0, the default NaN", 98, 0, bits(0.5), bits(1.0), 0, INF)
    add("rescale of a negative l_prev", 98, 0, bits(0.5), bits(1.0), bits(0.5), bits(-3.0))
    add("rescale of a subnormal l_prev", 98, 0, bits(-100.0), bits(0.0), one, 0x00012345)
    add("rescale of a huge l_prev: overflow to +inf", 98, 0, bits(1.0), bits(1.0), bits(1.5), F32_MAX)
    a, r = one_rounding()
    x = add("rescale, one rounding (fma32, not a product and an add): p = 1", 98, 0, 0, 0, r, a)
    assert x["p"] == "3f80" and int(x["l"], 16) == bits(fma32(fl(a), fl(r), F32(1))) != bits(F32(fl(a) * fl(r)) + F32(1))
    x = add("add: overflow to +inf", 98, 65, bits(110 / S.Dims().scale_log2), bits(0.0), l_prev=F32_MAX)
    assert x["p"] != "7f80" and x["l"] == f"{INF:08x}"
    add("add: -inf + inf, the default NaN", 98, 65, bits(2000.0), bits(0.0), l_prev=NINF)
    add("add: cancellation to +0", 98, 65, bits(0.0), bits(0.0), l_prev=bits(-1.0))
    add("add: a subnormal l_prev", 98, 65, bits(-200.0), bits(0.0), l_prev=0x00000007)
    add("add with a NaN r, unread", 98, 65, bits(0.25), bits(0.5), NAN, bits(4.0))
    return out


def softs_out_of_scope():
    def inputs(name, m, n, s, mx, r=0, l_prev=None):
        return {"name": name, "m": m, "n": n, "lane": lane_case(n, m), "s": f"{s:08x}", "mx": f"{mx:08x}", "r": f"{r:08x}",
                "l_prev": opt(l_prev), "reason": "NaN"}
    return [
        inputs("NaN s", 98, 64, NAN, bits(1.0)),
        inputs("NaN mx", 98, 64, bits(1.0), NAN),
        inputs("s = mx = +inf: inf - inf", 98, 64, INF, INF),
        inputs("s = mx = -inf: inf - inf", 98, 64, NINF, NINF),
        inputs("NaN l_prev, add", 98, 65, bits(1.0), bits(1.0), l_prev=NAN),
        inputs("NaN l_prev, rescale", 98, 0, bits(1.0), bits(1.0), bits(0.5), NAN),
        inputs("NaN r, rescale", 98, 0, bits(1.0), bits(1.0), NAN, bits(2.0)),
    ]


# ---------------------------------------------------------------- fa2_norm

def norm(name, m, o, lanes_l):
    """The final division of m keys: O (D patterns) and the lane sums (None for a lane without a key)."""
    present = [S.lane_final_key(ln, m) is not None for ln in range(4)]
    assert [x is not None for x in lanes_l] == present, name
    sf = [(0, 0)] * m
    for ln, l in enumerate(lanes_l):
        if l is not None:
            sf[S.lane_final_key(ln, m)] = (0, l)
    out = compute(m, ("fa2_norm", 0, 0), {"acc": [list(o)] * S.n_blocks(m), "soft": sf})
    return {"name": name, "m": m, "o": hex32(o), "lanes": [opt(x) for x in lanes_l], "out": hex16(out)}


def hex_to(h):
    return [int(h[i:i + 8], 16) for i in range(0, len(h), 8)]


def acc_row(scale=8.0):
    return [bits(x) for x in (rng.standard_normal(D) * scale).astype(np.float32)]


def norms():
    out = []
    add = lambda *a: out.append(norm(*a)) or out[-1]  # noqa: E731
    l4 = [bits(x) for x in (1.5, 2.25, 0.75, 4.0)]
    add("all lanes", 98, acc_row(), l4)
    add("m = 1: lane 0 only", 1, acc_row(), [bits(1.0), None, None, None])
    add("m = 3: lanes 2 and 3 without a key", 3, acc_row(), [bits(1.5), bits(1.0), None, None])
    add("m = 5: lane 3 without a key", 5, acc_row(), [bits(1.5), bits(1.0), bits(0.5), None])
    add("m = 7: every lane", 7, acc_row(), [bits(1.5), bits(1.0), bits(0.5), bits(0.25)])
    add("m = 64", 64, acc_row(), l4)
    o = acc_row()
    for what, ls in [("all +0", [0, 0, 0, 0]), ("all -0: total -0", [NEG0] * 4), ("cancelling lanes: +0", [bits(3.0), bits(1.0), bits(-3.0), bits(-1.0)])]:
        x = add(f"total {what}: inv = 1.0", 98, o, ls)
        assert x["out"] == hex16((np.array(o, np.uint32) + 0x7FFF + ((np.array(o, np.uint32) >> 16) & 1)) >> 16), what
    add("total NaN, +inf - inf: inv = 1.0", 98, o, [INF, NINF, bits(1.0), bits(-2.0)])
    add("total +inf: inv = +0", 98, acc_row()[:126] + [INF, NINF], [INF, bits(1.0), bits(1.0), bits(1.0)])
    add("total -inf: inv = -0", 98, acc_row(), [NINF, bits(1.0), bits(1.0), bits(1.0)])
    add("total 2^126: inv = 2^-126", 98, acc_row(2.0 ** 100), [bits(2.0 ** 125), bits(2.0 ** 124), bits(2.0 ** 124), 0])
    add("total just below 2^126", 98, acc_row(2.0 ** 100), [bits(np.nextafter(F32(2.0 ** 126), F32(0))), 0, 0, 0])
    add("total 2^-126: inv = 2^126", 98, acc_row(2.0 ** -100), [0x00800000, 0, 0, 0])
    add("a small total", 98, acc_row(), [bits(2.0 ** -60), bits(3.0 * 2.0 ** -61), 0, 0])
    add("a negative total", 98, acc_row(), [bits(-1.5), bits(-2.0), bits(0.25), bits(-0.5)])
    x = add("the adds' order matters: (1 + 2^-30) + (-1 + 0) = +0", 98, acc_row(), [bits(1.0), bits(-1.0), bits(2.0 ** -30), 0])
    assert x["out"] == norm("", 98, hex_to(x["o"]), [0, 0, 0, 0])["out"]
    add("O of every class", 98, [0, NEG0, 1, NEG0 | 0x7FFFFF, INF, NINF, NAN, 0x7F800001, 0xFFBF7FFF, F32_MAX, F32_MAX | NEG0]
        + acc_row()[11:], l4)
    add("O · inv overflows: inv = 4", 98, [F32_MAX, F32_MAX | NEG0, bits(2.0 ** 126)] + acc_row()[3:], [bits(0.25), 0, 0, 0])
    add("O · inv underflows: inv = 1/4", 98, [0x00800000, 1, 3, NEG0 | 0x00800001] + acc_row()[4:], [bits(4.0), 0, 0, 0])
    return out


def norms_out_of_scope():
    def inputs(name, m, o, lanes_l, reason):
        return {"name": name, "m": m, "o": hex32(o), "lanes": [opt(x) for x in lanes_l], "reason": reason}
    l4 = [bits(x) for x in (1.5, 2.25, 0.75, 4.0)]
    return [
        inputs("a NaN lane sum", 98, acc_row(), [NAN, bits(1.0), bits(1.0), bits(1.0)], "NaN"),
        inputs("a NaN partial sum, +inf - inf in l_0 + l_2", 98, acc_row(), [INF, bits(1.0), NINF, bits(1.0)], "NaN"),
        inputs("a subnormal total", 98, acc_row(), [0x00000100, 0, 0, 0], "rcp"),
        inputs("a total above 2^126", 98, acc_row(), [0x7E800001, 0, 0, 0], "rcp"),
        inputs("O[d] · inv wraps in f32_to_bf16", 98, [0xFFBF8000] + acc_row()[1:], l4, "wraps"),
    ]


# ---------------------------------------------------------------- whole rows

def rows():
    """fa2_row on random rows of a layer's range; every element checked against Token.compute."""
    out = []
    for m in (1, 5, 37, 64, 65, 98, 129, 200):
        q = (rng.standard_normal(D) * 2).astype(np.float32)
        k = (rng.standard_normal((m, D)) * 2).astype(np.float32)
        v = rng.standard_normal((m, D)).astype(np.float32)
        b = lambda x: (x.view(np.uint32) >> 16).astype(np.uint16)  # noqa: E731
        row = S.fa2_row(E, b(q), b(k), b(v), S.Dims().scale_log2)
        score, soft_, st, acc = (row[g] for g in ("score", "soft", "state", "acc"))
        groups = {"score": [bits(x) for x in score], "state": [(bits(a), bits(r)) for a, r in st],
                  "soft": [(int(x["p"]), bits(x["l"])) for x in soft_], "acc": [[bits(x) for x in r] for r in acc]}
        for j in range(S.n_tiles(m)):
            assert [bits(x) for x in compute(m, ("fa2_state", 0, 0, j), groups)] == list(groups["state"][j]), (m, j)
        for n in range(m):
            rec = compute(m, ("fa2_soft", 0, 0, n), groups)
            assert (int(rec["p"][0]), bits(rec["l"][0])) == groups["soft"][n], (m, n)
        assert (compute(m, ("fa2_norm", 0, 0), groups) == row["out"]).all(), m
        out.append({"m": m, "score": hex32(groups["score"]), "state": hex32([x for s in groups["state"] for x in s]),
                    "p": hex16(soft_["p"]), "l": hex32(x[1] for x in groups["soft"]),
                    "acc": hex32(acc[S.final_block(m)].view(np.uint32)), "out": hex16(row["out"])})
    return out


def main(path):
    global E
    E = Emulator(cache_dir=config.TABLES)
    c = bits(S.Dims().scale_log2)
    doc = {"generator": "zk/tests/gen_fa2_softmax_vectors.py",
           "reference": "poc/slices.py Token.compute (fa2_state, fa2_prob, fa2_lane_add, fa2_norm) and fa2_row, on poc/emu.py's "
                        "Emulator (MUFUEmulator.ex2 and .rcp on the H100's tables)",
           "d": D, "c": f"{c:08x}", "lanes": lanes(), "states": states(), "softs": softs(), "norms": norms(), "rows": rows(),
           "out_of_scope": {"states": states_out_of_scope(), "softs": softs_out_of_scope(), "norms": norms_out_of_scope()}}
    with open(path, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
        fh.write("\n")
    n = {k: len(doc[k]) for k in ("states", "softs", "norms", "rows")}
    print(f"{path}: {os.path.getsize(path)} bytes; {n}, lanes for m up to {LANE_M}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "fa2_softmax_vectors.json"))
