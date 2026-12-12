"""Vectors for FlashAttention 2.8.3's split-KV decode path (zk/src/splitkv.rs, zk/src/combine.rs; tests/splitkv.rs).

    PYTHONPATH=TREE POC_TABLES=TABLES_DIR python zk/tests/gen_splitkv_vectors.py [OUT]

TREE is a checkout whose poc/ has decode.py (the decode emulator, verified bit for bit on the H100: every output row,
the per-split LSEs, batch sizes 1-16, contexts 512-32,000, unequal lengths). Writes OUT (default
zk/tests/splitkv_vectors.json). Needs numpy and the emulator's tables (MUFU.EX2, RCP, LG2).

`rows`: one query row of one head through decode.split_row (split_tiles, split_end, combine), for a batch size and
context lengths T (this sequence) and T_max (the batch's longest), with NS = fa2_num_splits(batch, 8 KV heads, T_max):
the scores (q . k, the tensor core's FP32), per split its range of 128-key tiles, the running max of its last tile,
its lane total, its (o, lse), and the combine's max, logsum, weights and BF16 output. q and k are N(0, 1) in BF16
("normal"), or that times 2^u per element, u in -2..2 ("wide"). The value rows come from `values` (SplitMix64, which
tests/splitkv.rs computes too), so the file need not hold them.

`combines`: decode.combine on given LSEs (FP32, -inf for an empty split) and outputs from `outputs` (SplitMix64):
ties, zeros of both signs, kMaxSplits from 2 to 128 (four splits per lane), weights flushed to zero, and inputs on which
a wrong combine order or rounding count changes a committed value (found by search).
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import ctypes

import numpy as np

from poc import decode, emu  # noqa: E402  (PYTHONPATH: a tree with poc/decode.py)
from poc.bf16 import F32, bf16_to_f32, f32_to_bf16, fma32  # noqa: E402
from poc.lg2 import Lg2  # noqa: E402
import tc_emulator  # noqa: E402  (put on sys.path by poc.emu)

MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
D, KV_HEADS = 128, 8


def splitmix(seed, n):
    """SplitMix64's outputs 1..n from `seed` (counter form: mix(seed + i * GAMMA))."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * np.uint64(GAMMA)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def values(seed, keys, wide):
    """BF16 value rows [keys, D]: a random sign and 7 fraction bits, the exponent 2^e with e in -4..1 (wide: -12..9)."""
    r = splitmix(seed, keys * D)
    span, low = (22, 12) if wide else (6, 4)
    e = (r >> np.uint64(8)) % np.uint64(span)
    bits = ((r & np.uint64(1)) << np.uint64(15)) | ((np.uint64(127 - low) + e) << np.uint64(7)) | ((r >> np.uint64(1)) & np.uint64(0x7F))
    return bits.astype(np.uint16).reshape(keys, D)


def outputs(seed, splits):
    """FP32 split outputs [splits, D]: a random sign and fraction, the exponent 2^e with e in -8..4."""
    r = splitmix(seed, splits * D)
    e = (r >> np.uint64(24)) % np.uint64(13)
    bits = ((r & np.uint64(1)) << np.uint64(31)) | ((np.uint64(119) + e) << np.uint64(23)) | ((r >> np.uint64(1)) & np.uint64(0x7FFFFF))
    return bits.astype(np.uint32).view(np.float32).reshape(splits, D)


def emulator():
    """poc.emu.Emulator's primitives, with the tensor-core emulator compiled under TMPDIR rather than /tmp."""
    tmp = os.environ.get("TMPDIR") or tempfile.gettempdir()

    def compile_here(self):
        src = tc_emulator._generate_c_source(self.profile)
        stem = os.path.join(tmp, f"_tc_emu_{self.profile.gpu.lower()}_{self.profile.input_fmt.lower()}_{os.getpid()}")
        with open(stem + ".c", "w") as f:
            f.write(src)
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-ffp-contract=off", "-fno-fast-math", "-fopenmp", "-lm",
                        "-o", stem + ".so", stem + ".c"], check=True, capture_output=True)
        self._lib = ctypes.CDLL(stem + ".so")
        for name, fn, res, args in [("_fn_slow", "tc_matmul", None, [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3),
                                    ("_fn_opt", "tc_matmul_opt", None, [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3),
                                    ("_fn_extract", "extract_parts", None, [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 3),
                                    ("_fn_bfma", "tc_block_fma_batch", None, [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3)]:
            f = getattr(self._lib, fn)
            f.restype, f.argtypes = res, args
            setattr(self, name, f)
        os.remove(stem + ".c")
        os.remove(stem + ".so")                           # loaded: the mapping stays

    tc_emulator.TensorCoreEmulator._compile = compile_here
    E = emu.Emulator.__new__(emu.Emulator)
    E.tc = tc_emulator.TensorCoreEmulator(emu.get_profile("H100", "bf16", "fp32"))
    d = os.path.join(emu.DEFAULT_CACHE, "H100")
    m = emu.MUFUEmulator.__new__(emu.MUFUEmulator)
    m.gpu_name = "H100"
    m.corr_even = np.load(os.path.join(d, "mufu_rsq_even.npy"))
    m.corr_odd = np.load(os.path.join(d, "mufu_rsq_odd.npy"))
    m.corr_rcp = np.load(os.path.join(d, "mufu_rcp.npy"))
    m.ex2_full_table = np.load(os.path.join(d, "mufu_ex2_full.npy"), mmap_mode="r")
    E.mufu, E.gpu = m, "H100"
    return E


def hx(x):
    return f"{int(np.asarray(x, np.float32).view(np.uint32)):08x}"


def hxs(a):
    return "".join(f"{int(v):08x}" for v in np.asarray(a, np.float32).view(np.uint32))


def combine_parts(E, lses, outs, lg2):
    """decode.combine's max, logsum and weights, line by line, with its output (checked against decode.combine)."""
    ns = len(lses)
    kmax = max(2, 1 << math.ceil(math.log2(ns)))
    lse = [F32(lses[s]) if s < ns else F32(-np.inf) for s in range(kmax)]
    mx = max(lse)
    mx = F32(0.0) if mx == -np.inf else mx
    e = [decode._ex2(E, F32(F32(v - mx) * decode.LOG2E)) for v in lse]
    R, per_lane = min(32, kmax), -(-kmax * 4 // 128)
    lanes = []
    for t in range(R):
        acc = None
        for l in range(per_lane):
            acc = e[l * R + t] if acc is None else F32(acc + e[l * R + t])
        lanes.append(acc)
    k = R // 2
    while k >= 1:
        lanes = [F32(lanes[t] + lanes[t ^ k]) for t in range(R)]
        k //= 2
    logsum = F32(fma32(F32(lg2(lanes[0])), decode.LN2, mx))
    w = [decode._ex2(E, F32(F32(F32(lses[s]) - logsum) * decode.LOG2E)) for s in range(ns)]
    out = decode.combine(E, lses, outs, lg2, D)
    chain = np.zeros(D, F32)
    for s in range(ns):
        chain = fma32(np.full(D, w[s], F32), np.zeros(D, F32) if outs[s] is None else outs[s], chain).astype(F32)
    assert (f32_to_bf16(chain) == out).all()
    return mx, lanes[0], logsum, w, out


ROWS = [  # name, batch, T, T_max, kind
    ("ns2", 12, 300, 300, "normal"),
    ("ns3", 1, 300, 300, "wide"),
    ("ns5", 1, 600, 600, "normal"),
    ("ns6_multi_tile", 3, 1500, 1500, "wide"),
    ("ns6_cut_split", 3, 1100, 1500, "wide"),            # split 4 nominally [8, 10), cut to tile 8 (76 keys); 5 empty
    ("ns8_unequal", 1, 700, 1000, "normal"),               # splits 6, 7 empty
    ("ns10_long", 3, 8192, 8192, "normal"),                # 7 tiles per split
    ("ns16", 1, 2000, 2000, "wide"),
    ("ns32", 1, 4096, 4096, "normal"),
    ("ns33", 1, 4200, 4200, "normal"),                     # kMaxSplits 64: two splits per lane
    ("ns33_one_key_split", 2, 4097, 4097, "wide"),         # the last split: one key, lanes 1..3 without keys
    ("ns33_unequal", 2, 1000, 4200, "normal"),             # splits 8..32 empty
    ("ns3_single_split", 1, 100, 300, "normal"),           # only split 0 has keys: its weight is 1, LG2(1.0) = +0
    ("ns3_one_key", 1, 1, 300, "wide"),
]

# name, NS, splits with keys, LSEs (a list, FP32 patterns, or (seed, spread[, mean]) for random ones)[, seed of the outputs]
COMBINES = [
    ("tie2", 2, 2, [3.25, 3.25]),
    ("zeros4", 4, 4, [-0.0, 0.0, -0.0, -1.5]),
    ("one_of_two", 2, 1, [7.0]),
    ("equal33", 33, 33, [1.0] * 33),
    ("random64", 64, 64, (101, 6.0)),
    ("random65", 65, 65, (102, 6.0)),                      # kMaxSplits 128: four splits per lane
    ("random128_100", 128, 100, (103, 4.0)),
    ("flushed33", 33, 33, (104, 200.0)),                   # weights far below the max flush to +0
    ("large33", 33, 20, (105, 3.0, 85.0)),                 # LSEs near 85
    # found by search (tests/splitkv.rs needs them): the FMA chain in reverse split order gives another BF16 output
    ("order33", 33, 33, [1.0] * 33, 9060),
    # logsum in two roundings, FADD(FMUL(lg, ln 2), max), gives other weights than the FFMA (LSEs as FP32 patterns)
    ("logsum29", 29, 29, "3fb70a3e 400258bf 3fcda741 3f9851ec 40506d3a 40299999 4050369d 403a3d70 402eb852 3fef5c29 "
                         "3fc44445 404d3a06 40358bf2 40162fc9 403369d0 40017e4b 4055c28f 3f9f92c6 40055555 40670a3d "
                         "404dddde 402d0369 401f258c 3f162fca 400b4e82 3f47ae14 4005f92c 3f3851ec 40688888"),
    ("logsum9", 9, 9, "c16c28f5 c157f258 c182da74 c182b851 c166b851 c174bf25 c1791110 c15e6666 c171c28e"),
]


def main(out_path):
    E, L = emulator(), Lg2()
    lg2 = lambda x: L.lg2(np.array([x], np.float32))[0]
    scale = F32(1.0 / math.sqrt(D))
    c = decode.scale_log2(scale)
    rows = []
    for i, (name, batch, T, T_max, kind) in enumerate(ROWS):
        rng = np.random.default_rng(1000 + i)
        q = rng.standard_normal(D).astype(np.float32)
        k = rng.standard_normal((T, D)).astype(np.float32)
        if kind == "wide":
            q *= np.exp2(rng.integers(-2, 3, q.shape)).astype(np.float32)
            k *= np.exp2(rng.integers(-2, 3, k.shape)).astype(np.float32)
        qb, kb = f32_to_bf16(q), f32_to_bf16(k)
        seed = 7000 + i
        vb = values(seed, T, kind == "wide")
        ns = decode.fa2_num_splits(batch, KV_HEADS, T_max)
        assert ns > 1
        score = E.tc.matmul(bf16_to_f32(qb)[None, :], np.ascontiguousarray(bf16_to_f32(kb).T))[0].astype(F32)
        splits, lses, outs = [], [], []
        for lo, hi in decode.split_blocks(T, ns, T_max):
            O, lanes, mx = decode.split_tiles(E, score, vb, c, lo, hi, T)
            o, lse = decode.split_end(E, O, lanes, mx, scale, lg2)
            lses.append(lse)
            outs.append(o)
            if O is None:
                splits.append({"tiles": [lo, max(lo, hi)]})
                continue
            splits.append({"tiles": [lo, hi], "max": hx(mx), "total": hx(decode._lane_total(lanes)), "o": hxs(o), "lse": hx(lse)})
        mx, total, logsum, w, out = combine_parts(E, lses, outs, lg2)
        assert (out == decode.split_row(E, qb, kb, vb, scale, ns, lg2, T_max)).all()
        filled = sum(1 for s in splits if "o" in s)
        assert all("o" in s for s in splits[:filled])
        rows.append({"name": name, "batch": batch, "keys": T, "max_keys": T_max, "splits": ns, "wide": kind == "wide",
                     "seed": seed, "scale": hx(scale), "scale_log2": hx(c), "scores": hxs(score), "split": splits,
                     "max": hx(mx), "total": hx(total), "logsum": hx(logsum), "weights": hxs(w[:filled]),
                     "out": "".join(f"{int(v):04x}" for v in out)})
        print(f"{name}: T={T} T_max={T_max} NS={ns}, {filled} with keys")
    combines = []
    for i, (name, ns, filled, spec, *out_seed) in enumerate(COMBINES):
        if isinstance(spec, str):
            lse = np.array([int(x, 16) for x in spec.split()], np.uint32).view(np.float32)
        elif isinstance(spec, list):
            lse = np.array(spec, np.float32)
        else:
            rng = np.random.default_rng(spec[0])
            lse = (rng.standard_normal(filled) * spec[1] + (spec[2] if len(spec) > 2 else 0.0)).astype(np.float32)
        seed = out_seed[0] if out_seed else 9000 + i
        o = outputs(seed, filled)
        lses = [F32(x) for x in lse] + [F32(-np.inf)] * (ns - filled)
        outs = [o[s] for s in range(filled)] + [None] * (ns - filled)
        mx, total, logsum, w, out = combine_parts(E, lses, outs, lg2)
        combines.append({"name": name, "splits": ns, "seed": seed, "lse": hxs(lse), "max": hx(mx), "total": hx(total),
                         "logsum": hx(logsum), "weights": hxs(w[:filled]), "out": "".join(f"{int(v):04x}" for v in out)})
        print(f"{name}: NS={ns}, {filled} with keys, {sum(1 for x in w if x == 0)} weights 0")
    doc = {"reference": "decode.split_row / split_tiles / split_end / combine (poc/decode.py), H100 tables",
           "dim": D, "rows": rows, "combines": combines}
    with open(out_path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "splitkv_vectors.json"))
