"""Edge-case vectors for FlashAttention's scores and value blocks (tests/fa2.rs): fa2_score's dot
products and fa2_value's block FMAs on the live accumulator over the whole BF16 and FP32 range,
with their results, as the PoC's reference computes them.

    uv run --no-project --with numpy==2.3.5 python zk/tests/gen_fa2_vectors.py [OUT]   # from the repository root

Writes OUT (default zk/tests/fa2_vectors.json). The references: poc/emu.py's Emulator.dot for a score
(fa2_score of poc/slices.py) and poc/slices.py's fa2_value, both on the emulator's TensorCoreEmulator
for the H100 (bf16 -> fp32; ../../emulator, unmodified), which compiles its C into /tmp on
construction. Needs numpy.

`scores`: groups of one query row and several key rows (D = 128), each with the FP32 accumulator
after every block FMA (the K-walk of each prefix of 16t values) and the score.

`values`: blocks b of a query row of m keys in FlashAttention's order (`slices.prev_block`): the
first it processes (from +0), blocks that continue the previous one's accumulators, and the first of
a tile after the first, which rescales them by r (numpy's float32 multiply); full blocks and the
partial last one. Each with its inputs as fa2_value takes them (O_in and r FP32, p and v BF16) and
acc[b]. Labels name the cases a block takes, and every required case must be taken: accumulators
that are ±0, subnormal, ±inf or NaN (committed, or from O_in · r: subnormal products, underflow,
inf · 0), r of every class, ±0, subnormal, ±inf and NaN operands, results that overflow.

`out_of_scope`: rescaling blocks with O_in[d] and r both NaN, whose product numpy takes from either
one by its code path, for the Rust test to see them rejected.

Patterns are hex strings, 4 digits per BF16 value and 8 per FP32 value.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from poc.bf16 import F32, bf16_to_f32  # noqa: E402
from poc.emu import Emulator  # noqa: E402  (puts ../emulator on the path)
from poc.slices import BLOCK, TILE, fa2_value, prev_block  # noqa: E402
from tc_emulator import TensorCoreEmulator  # noqa: E402
from tc_profiles import get_profile  # noqa: E402

D = 128
SEED = 20261115
rng = np.random.default_rng(SEED)
np.seterr(all="ignore")

ONE, POS_INF, NEG_INF = 0x3F80, 0x7F80, 0xFF80
INF32, DEFAULT_NAN32 = 0x7F800000, 0xFFC00000


def emulator():
    """poc/emu.py's Emulator with the tensor-core emulator only (dot and block_fma_batch)."""
    E = Emulator.__new__(Emulator)
    E.tc = TensorCoreEmulator(get_profile("H100", "bf16", "fp32"))
    p = E.tc.profile
    assert (p.nfma, p.neab, p.window_bits, p.round_mode, p.products_per_mma) == (16, 2, 27, "trunc", 16), p.describe()
    E.gpu = "H100"
    return E


# ---------------------------------------------------------------- patterns

def bf(sign, biased, mant=0):
    return (sign << 15) | (biased << 7) | mant


def f32(sign, biased, frac=0):
    return (sign << 31) | (biased << 23) | frac


def rand_bf16(n, lo=0, hi=255, sign=None):
    """n BF16 patterns with biased exponents in [lo, hi], random mantissas (NaN where biased is 255)."""
    e = rng.integers(lo, hi + 1, n)
    m = rng.integers(0, 128, n)
    s = rng.integers(0, 2, n) if sign is None else np.full(n, sign)
    return [int(x) for x in (s << 15) | (e << 7) | m]


def rand_f32(n, lo=0, hi=255, sign=None):
    e = rng.integers(lo, hi + 1, n)
    m = rng.integers(0, 1 << 23, n)
    s = rng.integers(0, 2, n) if sign is None else np.full(n, sign)
    return [int(x) for x in (s << 31) | (e << 23) | m]


def classes32(x):
    """The class of each FP32 pattern: zero, subnormal, normal, inf or nan."""
    x = np.asarray(x, np.int64)
    b, f = (x >> 23) & 0xFF, x & 0x7FFFFF
    return np.where(b == 0, np.where(f == 0, "zero", "subnormal"), np.where(b == 255, np.where(f == 0, "inf", "nan"), "normal"))


def classes16(x):
    x = np.asarray(x, np.int64)
    b, m = (x >> 7) & 0xFF, x & 0x7F
    return np.where(b == 0, np.where(m == 0, "zero", "subnormal"), np.where(b == 255, np.where(m == 0, "inf", "nan"), "normal"))


def widen(bits):
    return bf16_to_f32(np.asarray(bits, np.uint16))


def as_f32(bits):
    return np.asarray(bits, np.uint32).view(np.float32)


def bits32(x):
    return np.asarray(x, np.float32).view(np.uint32).astype(np.int64)


# ---------------------------------------------------------------- scores

def score_states(E, q, ks):
    """The accumulator after each block FMA of q against every key row, as Emulator.dot computes the
    K-walk of each prefix; the last is E.dot's score."""
    A, B = widen(q), np.stack([widen(k) for k in ks], axis=1)
    out = []
    for t in range(1, D // BLOCK + 1):
        k = BLOCK * t
        out.append(bits32(E.tc.matmul(np.ascontiguousarray(A[None, :k]), np.ascontiguousarray(B[:k]))[0]).tolist())
    states = [list(s) for s in zip(*out)]
    for k, s in zip(ks, states):
        assert int(bits32(E.dot(widen(q), widen(k)))) == s[-1], "the K-walk of the prefixes is not Emulator.dot"
    return states


def blocks(*parts):
    """A row of D values from eight 16-value blocks (a scalar fills its block)."""
    out = []
    for p in parts:
        out.extend([p] * BLOCK if isinstance(p, int) else list(p))
    assert len(out) == D, len(out)
    return out


def score_groups():
    z = [0] * BLOCK
    small = [bf(0, 127 - i % 4) for i in range(BLOCK)]
    max_n = bf(0, 254, 0x7F)
    specials = [0x0000, 0x8000, POS_INF, NEG_INF, 0x7F81, 0x7FC0, 0xFFFF, 0xFF81,
                0x0001, 0x807F, 0x0080, 0x8080, 0x7F7F, 0xFF7F, ONE, 0xBF80]
    one = {
        "max normals overflow to +inf mid-walk": blocks([max_n] * 16, small, small, z, z, z, z, small),
        "-inf mid-walk, then a zero block (+0), then normal": blocks(small, [max_n ^ 0x8000] * 16, z, small, z, z, z, z),
        "overflow in the last block": blocks(small, z, z, z, z, z, z, [max_n] * 16),
        "subnormals underflow to +0": blocks(z, z, z, z, z, z, z, [bf(0, 0, m) for m in range(1, 16)] + [0]),
        "exact cancellation with the accumulator": blocks(z, z, z, z, z, z, [ONE] + [0] * 15, [ONE ^ 0x8000] + [0] * 15),
        "-0 everywhere: +0": blocks(*([0x8000] * 8)),
        "+-inf count as zero": blocks([POS_INF, NEG_INF] * 8, small, z, z, z, z, z, [NEG_INF] * 16),
        "NaN times 1: exponent 128": blocks([0x7FC0] + [0] * 15, z, z, z, z, z, [0x7F81] + [0] * 15, small),
    }
    groups = [("q = 1.0", [ONE] * D, one)]
    groups.append(("q of special patterns", specials * 8, {
        "q squared": specials * 8,
        "times 1": [ONE] * D,
        "times subnormals": rand_bf16(D, 0, 0),
        "times NaN: 128 + 128 = 256": [0x7FC0] * D,
        "random full range": rand_bf16(D),
    }))
    groups.append(("q around 2^-110", rand_bf16(D, 15, 19), {
        "every product below 2^-200: the floor, +0": rand_bf16(D, 20, 30),
        "products around 2^-200": rand_bf16(D, 30, 45),
        "mixed full range": rand_bf16(D),
    }))
    q = rand_bf16(D, 118, 131)
    groups.append(("q and keys of a layer's range", q, {f"key {i}": rand_bf16(D, 116, 132) for i in range(8)}))
    groups.append(("random full range", rand_bf16(D), {f"random {i}": rand_bf16(D) for i in range(8)}))
    return groups


# ---------------------------------------------------------------- value blocks

def role(m, b):
    """(first, rescale, keys) of block b for m keys, as fa2_row processes it."""
    pb = prev_block(b, m)
    return pb is None, b % (TILE // BLOCK) == 0 and pb is not None, min(BLOCK * b + BLOCK, m) - BLOCK * b


def rand_v(keys, lo=116, hi=132):
    return [rand_bf16(D, lo, hi) for _ in range(keys)]


def rand_p(keys):
    """Probabilities as softmax gives them: in [0, 1], some 1.0 and some +0."""
    p = rand_bf16(keys, 100, 126, 0)
    for i in rng.choice(keys, min(keys, 2), replace=False):
        p[i] = [ONE, 0][i % 2]
    return p


def rand_acc(lo=120, hi=140):
    return rand_f32(D, lo, hi)


def value_cases():
    """(name, m, b, O_in, r, p, v); O_in only for a block with a previous one, r only for one that rescales."""
    out = []

    def case(name, m, b, o_in=None, r=None, p=None, v=None):
        first, rescale, keys = role(m, b)
        o_in = None if first else (o_in if o_in is not None else rand_acc())
        r = (r if r is not None else int(bits32(F32(rng.uniform(0.01, 1.0))))) if rescale else None
        assert not (rescale and classes32([r])[0] == "nan" and "nan" in classes32(o_in)), f"{name}: two NaN operands"
        out.append((name, m, b, o_in, r, p if p is not None else rand_p(keys), v if v is not None else rand_v(keys)))

    tiny = rand_f32(D, 1, 10)
    # roles: m = 98 is tiles 1 (blocks 4, 5, 6: 2 keys) then 0 (blocks 0 .. 3); m = 201 tiles 3
    # (block 12: 9 keys), 2, 1, 0; m = 208 tile 3 is block 12 of 16 keys
    case("first block, partial: 9 keys", 201, 12)
    case("first block, full", 208, 12)
    case("first block, every p ±0: +0", 98, 4, p=[0x0000, 0x8000] * 8)
    case("continues", 98, 5)
    case("continues, partial: 2 keys", 98, 6)
    case("rescales", 98, 0)
    case("rescales, after the partial first block", 201, 8)
    case("rescales: O_in · r subnormal", 201, 4, o_in=tiny, r=int(bits32(F32(2.0 ** -12))), p=rand_bf16(16, 0, 60, 0))
    case("rescales: O_in · r underflows to ±0", 201, 0, o_in=rand_f32(D, 1, 3), r=int(bits32(F32(2.0 ** -40))), p=rand_bf16(16, 0, 40, 0))
    o_in = rand_acc()
    o_in[::3] = [INF32, INF32 | 1 << 31] * (len(o_in[::3]) // 2) + [INF32] * (len(o_in[::3]) % 2)
    case("rescales: r = +0, inf · 0 is the default NaN", 208, 0, o_in=o_in, r=0)
    case("rescales: r a quiet NaN", 98, 0, r=0x7FC00000)
    case("rescales: r a signalling NaN, quieted", 201, 8, r=0xFF800001)
    case("rescales: r = +inf", 208, 4, o_in=o_in[:D // 2] + [0, 1 << 31] * (D // 4), r=INF32)
    case("rescales: r subnormal", 201, 4, r=0x00000123, p=rand_bf16(16, 0, 30, 0))
    case("rescales: r = 1", 201, 0, r=int(bits32(F32(1.0))))
    case("continues: O_in subnormal", 98, 1, o_in=rand_f32(D, 0, 0), p=rand_bf16(16, 0, 20, 0), v=rand_v(16, 0, 30))
    case("continues: O_in ±0 and subnormal, products below it", 98, 2, o_in=[0, 1 << 31] * 32 + rand_f32(D // 2, 0, 0), p=rand_bf16(16, 0, 10, 0), v=rand_v(16, 0, 10))
    nans = [0x7F800001, 0x7FC00000, 0xFFC00000, 0xFFFFFFFF, 0x7FBFFFFF, 0xFF800001, 0x7FC00001, 0x7FFFFFFF]
    case("continues: O_in NaN", 98, 3, o_in=nans * (D // len(nans)))
    case("continues: O_in ±inf", 98, 1, o_in=[INF32, INF32 | 1 << 31] * (D // 2))
    case("continues: exact cancellation to +0", 98, 2, o_in=[int(bits32(F32(1.0)))] * D, p=[ONE] + [0] * 15, v=[[ONE ^ 0x8000] * D] + rand_v(15))
    case("continues: O_in near the FP32 maximum, overflow", 208, 1, o_in=rand_f32(D, 252, 254), p=[ONE] * 16, v=rand_v(16, 250, 254))
    specials = [0x0000, 0x8000, POS_INF, NEG_INF, 0x7F81, 0x7FC0, 0xFFFF, 0xFF81, 0x0001, 0x807F, 0x0080, 0x8080, 0x7F7F, 0xFF7F, ONE, 0xBF80]
    case("operands of every class", 98, 5, p=specials, v=[[specials[(i + d) % 16] for d in range(D)] for i in range(16)])
    case("operands of every class, partial", 201, 12, p=specials[:9], v=[[specials[(i * 3 + d) % 16] for d in range(D)] for i in range(9)])
    for i, (m, b) in enumerate([(98, 1), (98, 2), (201, 9), (201, 10), (208, 2), (208, 0)]):
        case(f"random full range {i}", m, b, o_in=rand_f32(D), r=rand_f32(1)[0], p=rand_bf16(16), v=[rand_bf16(D) for _ in range(16)])
    return out


def nan_cases():
    """Rescaling blocks with a NaN O_in[d] and a NaN r: out of scope."""
    return [("O_in and r both NaN", 98, 0, [0x7FC00001] + rand_acc()[1:], 0x7F800003, rand_p(16), rand_v(16))]


def labels(m, b, o_in, r, p, v, acc_in, out):
    first, rescale, keys = role(m, b)
    lab = {"first block" if first else "rescales" if rescale else "continues", "partial block" if keys < BLOCK else "full block"}
    add = lambda name, cond: lab.add(name) if np.any(cond) else None
    cls = classes32(bits32(acc_in))
    for c in ("zero", "subnormal", "inf", "nan"):
        add(f"accumulator {c}", cls == c)
    if rescale:
        oc = classes32(o_in)
        lab.add(f"r {classes32([r])[0]}")
        add("O_in · r subnormal", cls == "subnormal")
        add("O_in · r underflows to ±0", (cls == "zero") & ((oc == "normal") | (oc == "subnormal")))
        add("O_in · r: inf · 0", (oc == "inf") & (bits32(acc_in) == DEFAULT_NAN32))
        add("accumulator -0", bits32(acc_in) == 1 << 31)
    ops = np.concatenate([np.asarray(p, np.int64), np.asarray(v, np.int64).ravel()])
    for c in ("zero", "subnormal", "inf", "nan"):
        add(f"operand {c}", classes16(ops) == c)
    add("operand -0", ops == 0x8000)
    oc = classes32(out)
    add("result ±inf", oc == "inf")
    add("result +0", (oc == "zero") & (cls != "zero"))
    return lab


REQUIRED = [
    "first block", "continues", "rescales", "partial block", "full block",
    "accumulator zero", "accumulator subnormal", "accumulator inf", "accumulator nan", "accumulator -0",
    "r zero", "r subnormal", "r normal", "r inf", "r nan",
    "O_in · r subnormal", "O_in · r underflows to ±0", "O_in · r: inf · 0",
    "operand zero", "operand subnormal", "operand inf", "operand nan", "operand -0", "result ±inf", "result +0",
]


def value_block(E, m, b, o_in, r, p, v):
    """fa2_value as slices.Token.compute calls it, and the accumulator its block FMA starts from."""
    first, rescale, keys = role(m, b)
    O_in = None if o_in is None else as_f32(o_in)
    rr = None if r is None else as_f32([r])[0]
    out = fa2_value(E, O_in, np.array(p, np.uint16), np.array(v, np.uint16).reshape(keys, D), rr)
    acc_in = np.zeros(D, F32) if first else ((O_in * rr).astype(F32) if rescale else O_in)
    return bits32(out), acc_in


# ---------------------------------------------------------------- output

def hexes(values, digits):
    return "".join(f"{int(x):0{digits}x}" for x in values)


def value_doc(name, m, b, o_in, r, p, v, out, lab=()):
    return {"name": name, "labels": sorted(lab), "m": m, "b": b, "o_in": None if o_in is None else hexes(o_in, 8),
            "r": r, "p": hexes(p, 4), "v": [hexes(row, 4) for row in v], "acc": hexes(out, 8)}


def main(out_path):
    E = emulator()
    doc = {
        "generator": "zk/tests/gen_fa2_vectors.py",
        "reference": "poc/emu.py Emulator.dot (fa2_score) and poc/slices.py fa2_value on emulator/tc_emulator.py "
                     "TensorCoreEmulator(H100, bf16, fp32)",
        "d": D, "scores": [], "values": [], "out_of_scope": [],
    }
    for name, q, cases in score_groups():
        ks = list(cases.values())
        states = score_states(E, q, ks)
        doc["scores"].append({"name": name, "q": hexes(q, 4),
                              "cases": [{"name": c, "k": hexes(k, 4), "states": hexes(s, 8)} for (c, k), s in zip(cases.items(), states)]})
    seen = {}
    for name, m, b, o_in, r, p, v in value_cases():
        out, acc_in = value_block(E, m, b, o_in, r, p, v)
        lab = labels(m, b, o_in, r, p, v, acc_in, out)
        for x in lab:
            seen[x] = seen.get(x, 0) + 1
        doc["values"].append(value_doc(name, m, b, o_in, r, p, v, out, lab))
        print(f"{name} (m {m}, block {b}): {len(lab)} cases")
    missing = [x for x in REQUIRED if x not in seen]
    assert not missing, f"no block with {missing}"
    for name, m, b, o_in, r, p, v in nan_cases():
        out, _ = value_block(E, m, b, o_in, r, p, v)
        doc["out_of_scope"].append(value_doc(name, m, b, o_in, r, p, v, out))
    with open(out_path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    print(f"{out_path}: {os.path.getsize(out_path)} bytes; {sum(len(g['cases']) for g in doc['scores'])} scores in "
          f"{len(doc['scores'])} groups, {len(doc['values'])} value blocks; cases {dict(sorted(seen.items()))}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "zk", "tests", "fa2_vectors.json"))
