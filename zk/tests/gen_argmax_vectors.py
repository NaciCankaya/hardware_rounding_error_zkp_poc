"""Test vectors for the next token of greedy decoding (tests/argmax.rs): rows of BF16 logits with the token that
generate(do_sample=False) picks, the first index of the maximum of the logits widened to FP32, NaN above everything.

    POC_DECODE_DEMO=/data/naci/decode_survey/demo_2026-12-11_v2 \\
        python zk/tests/gen_argmax_vectors.py                 # writes zk/tests/argmax_vectors.json, argmax_real_rows.bin
    python zk/tests/gen_argmax_vectors.py --dump OUT          # every real row of the demo, for the ignored test

Real rows: the LM head's logits of HF's batched greedy generate on the H100 (research/decode/decode_demo.py, batch 4
and 64, decode steps 1, 12 and 23, two sequences each), `cap[(step, seq)]["logits"]` of POC_DECODE_DEMO/B*/gpu.pkl,
with the token generate chose, `sequences[seq][P + step]`. Two of the twelve are committed (argmax_real_rows.bin,
151,936 values each); --dump writes all twelve in the same format. The twelve have no tie, NaN or inf.

Synthetic rows: small rows (ties at the maximum, at both ends, ±0, subnormals, ±inf, NaN of both signs and several
payloads), rows planted into the first committed real row (a value set at a few indices), and every BF16 pattern in a
permuted order, with and without the NaNs (`perm`: value i is (a·i + b) mod 2^16, a odd).

Every row's token is checked three ways, which must agree: torch.argmax of the widened row (CPU), numpy.argmax of it
(numpy's NaN is the maximum, its first occurrence wins), and the order key of zk/src/argmax.rs. The GPU's own rule
(GreaterOrNan of ArgMaxOps) was checked on the H100 against numpy on real logits and planted ties
(/data/naci/decode_survey/checks_2026-12-11/summary.md, task 3); the real rows' tokens are the H100's.

Format of the .bin files: per row, u32 vocabulary V, u32 token, then V u16 patterns, little-endian.
Needs numpy and torch (the pickles hold torch objects).
"""
import json
import os
import pickle
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.environ.get("POC_DECODE_DEMO", "/data/naci/decode_survey/demo_2026-12-11_v2")
COMMITTED = [("B4", 1, 0), ("B64", 12, 44)]
SEED = 20261212
rng = np.random.default_rng(SEED)

NAN_KEY = 0xFF81


def widen(bits):
    return (np.asarray(bits, np.uint32) << 16).view(np.float32)


def order_key(bits):
    """zk/src/argmax.rs's order_key."""
    b = np.asarray(bits, np.int64)
    m = b & 0x7FFF
    return np.where(m > 0x7F80, NAN_KEY, np.where(b >> 15 == 0, 0x8000 + m, 0x8000 - m))


def token(bits, name):
    """The token three ways; they must agree."""
    import torch
    bits = np.asarray(bits, np.uint16)
    f = widen(bits)
    t = int(torch.argmax(torch.from_numpy(f.copy())))
    with np.errstate(invalid="ignore"):
        n = int(np.argmax(f))
    k = int(np.argmax(order_key(bits)))
    assert t == n == k, f"{name}: torch {t}, numpy {n}, key {k}"
    return t


def real_rows():
    """(name, logits, token) of every captured row, the H100's token checked against the rule."""
    out = []
    for b in ("B4", "B64"):
        d = pickle.load(open(os.path.join(DEMO, b, "gpu.pkl"), "rb"))
        for (step, seq), c in sorted(d["cap"].items()):
            name = f"{b} step {step} seq {seq}"
            logits = np.asarray(c["logits"], np.uint16)
            chosen = int(d["sequences"][seq][d["P"] + step])
            assert token(logits, name) == chosen, name
            out.append((name, logits, chosen))
    return out


def write_bin(path, rows):
    with open(path, "wb") as f:
        for _, logits, t in rows:
            f.write(struct.pack("<II", len(logits), t))
            f.write(np.asarray(logits, "<u2").tobytes())


# ---------------------------------------------------------------- synthetic rows

def normal(n, lo=118, hi=131):
    """n BF16 patterns of random sign with biased exponents in [lo, hi)."""
    e = rng.integers(lo, hi, n)
    return ((rng.integers(0, 2, n) << 15) | (e << 7) | rng.integers(0, 128, n)).astype(np.uint16)


def full_range(n, nan):
    p = rng.integers(0, 1 << 16, 3 * n)
    if not nan:
        p = p[(p & 0x7FFF) <= 0x7F80]
    return p[:n].astype(np.uint16)


NANS = [p for p in range(1 << 16) if p & 0x7FFF > 0x7F80]


def small_rows():
    rows = []
    add = lambda name, bits: rows.append((name, np.asarray(bits, np.uint16)))
    add("one value", [0x3F80])
    add("one value: a NaN", [0xFFC1])
    add("one value: -inf", [0xFF80])
    add("+0, -0", [0x0000, 0x8000])
    add("-0, +0", [0x8000, 0x0000])
    add("-0 and +0, then -0", [0x8000, 0x8000, 0x0000, 0x8000])
    add("zeros, then the smallest subnormal", [0x0000, 0x8000, 0x0000, 0x0001])
    add("negative subnormals around -0", [0x8001, 0x807F, 0x8000, 0x8001, 0x8000])
    add("the largest subnormal and the smallest normal", [0x007F, 0x0080, 0x007F, 0x0080])
    add("every value equal", [0x4000] * 37)
    add("-inf everywhere", [0xFF80] * 9)
    add("-inf and the most negative finite", [0xFF80, 0xFF7F, 0xFF80, 0xFF7F])
    add("+inf twice", [0x3F80, 0x7F80, 0x4000, 0x7F80])
    add("+inf and the largest finite", [0x7F7F, 0x7F80, 0x7F7F])
    add("every NaN pattern", NANS)
    x = normal(1000)
    x[[0, 999]] = 0x4400
    add("a tie at both ends", x)
    x = normal(1000)
    x[999] = 0x4400
    add("the maximum at the last index", x)
    x = normal(1000)
    x[0] = 0x4400
    add("the maximum at the first index", x)
    x = normal(1000)
    x[[17, 18, 500, 998]] = 0x4380
    add("a tie at four indices", x)
    x = normal(1000)
    x[[10, 600]] = [0x7F80, 0x7FC0]
    add("NaN beats +inf", x)
    x = normal(1000)
    x[[200, 300, 400]] = [0xFFC0, 0x7FC1, 0x7F80]
    add("two NaNs: the first, negative, wins", x)
    x = normal(1000)
    x[999] = 0xFFFF
    add("a NaN at the last index", x)
    x = normal(1000)
    x[[0, 999]] = [0x7F81, 0xFF81]
    add("NaNs at both ends", x)
    x = normal(1000, 1, 255)
    x[x & 0x7FFF > 0x7F80] = 0
    x[x & 0x7FFF == 0x7F80] = 0
    add("every exponent, no inf or NaN", x)
    add("full range, no NaN", full_range(2048, False))
    add("full range, with NaN", full_range(2048, True))
    x = normal(300, 0, 2) | 0x8000
    x[150] = 0x8000
    add("negative subnormals and -0", x)
    return rows


def planted_rows(base):
    """Rows of a real row with values set at a few indices: (name, [[index, pattern], ...])."""
    t = int(np.argmax(order_key(base)))
    v, top = len(base), int(base[t])
    above = top + 1                                   # positive: the next pattern is the next value up
    return [
        ("its maximum again at the last index", [[v - 1, top]]),
        ("its maximum again at index 0", [[0, top]]),
        ("a larger value at both ends", [[0, above], [v - 1, above]]),
        ("a larger value at the last index only", [[v - 1, above]]),
        ("+inf, then a NaN", [[1000, 0x7F80], [150000, 0x7FC0]]),
        ("a NaN at the last index", [[v - 1, 0xFFC0]]),
        ("two NaNs, -NaN first", [[70000, 0xFF81], [90000, 0x7FFF]]),
        ("+inf at both ends", [[0, 0x7F80], [v - 1, 0x7F80]]),
    ]


PERMS = [(40503, 12345, True), (40503, 12345, False), (1, 0, True), (65535, 7, False)]


def perm(a, b, nan):
    p = (a * np.arange(1 << 16, dtype=np.int64) + b) & 0xFFFF
    if not nan:
        p = p[(p & 0x7FFF) <= 0x7F80]
    return p.astype(np.uint16)


def hexes(bits):
    return "".join(f"{int(v):04x}" for v in bits)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--dump":
        rows = real_rows()
        write_bin(sys.argv[2], rows)
        print(f"{sys.argv[2]}: {len(rows)} rows")
        return
    real = real_rows()
    committed = [r for r in real if any(r[0] == f"{b} step {s} seq {q}" for b, s, q in COMMITTED)]
    assert len(committed) == len(COMMITTED)
    write_bin(os.path.join(HERE, "argmax_real_rows.bin"), committed)
    doc = {"generator": "zk/tests/gen_argmax_vectors.py",
           "reference": "torch.argmax (CPU) = numpy.argmax = the order key, of the BF16 logits widened to FP32; real rows: the H100's token",
           "real": [{"name": n, "token": t, "vocab": len(x)} for n, x, t in committed], "rows": []}
    for name, x in small_rows():
        doc["rows"].append({"name": name, "logits": hexes(x), "token": token(x, name)})
    base = committed[0][1]
    for name, sets in planted_rows(base):
        x = base.copy()
        for i, p in sets:
            x[i] = p
        doc["rows"].append({"name": "real row, " + name, "base": 0, "set": sets, "token": token(x, name)})
    for a, b, nan in PERMS:
        name = f"every pattern{'' if nan else ' but NaN'}, value i = ({a} i + {b}) mod 2^16"
        doc["rows"].append({"name": name, "perm": [a, b, nan], "token": token(perm(a, b, nan), name)})
    path = os.path.join(HERE, "argmax_vectors.json")
    with open(path, "w") as f:
        json.dump(doc, f, indent=0)
        f.write("\n")
    for r in doc["rows"]:
        print(f"{r['name']}: token {r['token']}")
    print(f"{path}: {os.path.getsize(path)} bytes, {len(doc['rows'])} rows; real rows: {[(n, t) for n, _, t in real]}")


if __name__ == "__main__":
    main()
