"""Vectors for RMSNorm with fewer than 16 rows (tests/rmsnorm_tree.rs): rows of BF16 inputs and weights with the
reference's sum of squares, var, v, r and outputs, for every block width a decode step gives PyTorch's reduce_kernel.

    POC_TABLES=/data/naci/hardware_rounding_error_zkp_poc/tables HF_HOME=/data/naci/hf \\
        python zk/tests/gen_rmsnorm_tree_vectors.py              # writes zk/tests/rmsnorm_tree_vectors.json
    python zk/tests/gen_rmsnorm_tree_vectors.py --dump-gpu OUT   # every RMSNorm row of the batch-4 capture

The reference is poc/slices.py's rmsnorm called with n_outputs = the tensor's rows, as poc/decode.py calls it, with
poc/emu.py's Emulator.tree_sum (the emulator's compute_block_shape and reduce_row) and MUFUEmulator.rsq on the H100's
tables (gen_rmsnorm_vectors.py's emulator(), which checks them against data/h100_tables.sha256).

H = 2560, rows 1, 2, 4 and 8 (512, 256, 128 and 64 threads per row): the edge cases of gen_rmsnorm_vectors.py
(normal and wide-range x, subnormal x and squares, squares at 2^-149, zeros, squares and sums that overflow, ±inf
x, weights that are ±0, subnormal, huge or ±inf, uniform patterns) on every tree; per tree, a row whose sum is just
below the largest finite number for that tree, and a row whose output differs from the 16-row tree's (500 rows, 32
threads: rmsnorm.rs's), for the negative tests. H = 128 (QK-norm): rows 8 (k_norm at batch 1, 64 threads) and 1
(128 threads), whose tree is the 32 threads' (asserted here for every row count 1 .. 16).

GPU rows: the H100's input norm of layer 0 and final norm of one token in a batch of 4 (research/decode/decode_demo.py,
POC_DECODE_DEMO/B4/gpu.pkl, step 1, sequence 0: embed -> in_norm[0], res2[35] -> final_norm), with the checkpoint's
weights (HF_HOME, Qwen/Qwen3-4B), checked against the reference. --dump-gpu writes every norm of the capture's six
tokens (input and post-attention norms of 36 layers, the final norm) for the ignored test: per row u32 H, u32 rows,
then x, w, y (H u16 each), little-endian.

`block_widths`: compute_block_shape's block width for H = 2560 and 128 and rows 1 .. 256 (rows - 1 indexes the list).
Rows: x (hex, 4 digits per value), the weight by index, y of the first tree, and per tree (`trees`) its rows,
threads, total, var, v, r, the outputs that differ from the first tree's ([index, pattern]), and whether y differs
from the 32 threads' y. Needs numpy (and torch for the capture).
"""
import json
import os
import pickle
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import gen_rmsnorm_vectors as base  # noqa: E402  (its emulator, patterns and rows; puts the repository on the path)

from poc.bf16 import F32, bf16_to_f32  # noqa: E402
from poc.slices import rmsnorm  # noqa: E402
from emulate_pytorch_reduce import compute_block_shape  # noqa: E402

H = base.H
EPS = base.EPS
ROWS = [1, 2, 4, 8]                       # 512, 256, 128, 64 threads
WIDE = 500                                # the 32 threads of rmsnorm.rs
DEMO = os.environ.get("POC_DECODE_DEMO", "/data/naci/decode_survey/demo_2026-12-11_v2")
rng = base.rng
np.seterr(all="ignore")


def bits32(x):
    return int(np.asarray(x, np.float32).view(np.uint32))


def reference(E, x, w, rows):
    """rmsnorm(E, x, w, eps, rows) and its sum of squares, var, v and r."""
    xf = bf16_to_f32(x)
    total = E.tree_sum((xf * xf).astype(F32), rows)
    var = F32(total * F32(1.0 / xf.size))
    v = F32(var + F32(EPS))
    r = E.mufu.rsq(np.array([v], F32))[0]
    y = rmsnorm(E, x, w, EPS, rows)
    return {"total": bits32(total), "var": bits32(var), "v": bits32(v), "r": bits32(r)}, y.astype(np.uint16)


def hexes(values):
    return "".join(f"{int(v):04x}" for v in values)


def entry(E, name, x, wi, weights, trees):
    """A row on the trees of `trees` (row counts)."""
    w = weights[wi]
    assert not base.is_nan16(x).any() and not base.is_nan16(w).any(), name
    _, y32 = reference(E, x, w, WIDE if len(x) == H else 16)
    first, out = None, []
    for m in trees:
        s, y = reference(E, x, w, m)
        if first is None:
            first = y
        diff = np.flatnonzero(y != first)
        out.append({"rows": m, "threads": compute_block_shape(len(x), m)[0], **s,
                    "diff": [[int(j), int(y[j])] for j in diff], "differs_from_32": bool((y != y32).any())})
    print(f"{name}: " + ", ".join(f"{t['threads']} threads: total {t['total']:#010x}, r {t['r']:#010x}, "
                                   f"{len(t['diff'])} diff, 32 differs {t['differs_from_32']}" for t in out))
    return {"name": name, "x": hexes(x), "w": wi, "y": hexes(first), "trees": out}


def differing_row(E, weights, m):
    """A row whose output on the tree of m rows differs from the 32 threads': x_0 large, 19 values at 128 k whose
    squares lie below half an ulp of x_0^2 (the 32 threads add them to x_0^2 one by one in its chain and lose them,
    wider trees add them to one another first), the others tiny (their squares change no sum), and one tiny value c
    whose BF16(c · r) lies on either side of a rounding midpoint for the two trees' r."""
    f32 = lambda b: np.uint32(b).view(np.float32)
    cands = np.array([(85 << 7) | mant for mant in range(128)], np.uint16)
    for big in range(0x4580, 0x4600):
        for small in range(0x3F7F, 0x3F40, -1):
            x = base.rand_bf16(H, range(80, 91))
            x[0], x[128 * np.arange(1, 20)] = big, small
            ra, rb = f32(reference(E, x, weights[0], m)[0]["r"]), f32(reference(E, x, weights[0], WIDE)[0]["r"])
            if ra == rb:
                continue
            nb = lambda r: base.f32_to_bf16((bf16_to_f32(cands) * r).astype(F32))
            hit = cands[nb(ra) != nb(rb)]
            if hit.size:
                x[5] = hit[0]
                if (reference(E, x, weights[0], m)[1] != reference(E, x, weights[0], WIDE)[1]).any():
                    return x
    raise AssertionError(f"no row with another output for {m} rows")


def distinct_row(E):
    """A row whose sum of squares is another on each of the five trees: x_0 = 2^12 (its square 2^24, an ulp of 2)
    and, at the indices 128 k, values whose squares are 0, 0.8, 1 (half an ulp: a tie), 1.2, 2 or 3. Index 128 k is
    on x_0's chain for 32 threads, 256 k for 64, ..., 2048 for 512, and in another order the ties round otherwise."""
    squares_of = np.array([0x0000, 0x3F65, 0x3F80, 0x3F8C, 0x3FB5, 0x3FDE], np.uint16)
    for _ in range(100000):
        x = np.zeros(H, np.uint16)
        x[0], x[128 * np.arange(1, 20)] = 0x4580, rng.choice(squares_of, 19)
        squares = (bf16_to_f32(x) * bf16_to_f32(x)).astype(F32)
        if len({bits32(E.tree_sum(squares, m)) for m in ROWS + [WIDE]}) == len(ROWS) + 1:
            return x
    raise AssertionError("no row with five sums")


def gpu_rows(E, everything):
    """(name, x, w, y, rows) of the batch-4 capture's norms: the H100's outputs, checked against the reference."""
    from poc.weights import Checkpoint
    ck = Checkpoint("Qwen/Qwen3-4B")
    d = pickle.load(open(os.path.join(DEMO, "B4", "gpu.pkl"), "rb"))
    B = d["B"]
    out = []
    for (step, seq), c in sorted(d["cap"].items()):
        if not everything and (step, seq) != (1, 0):
            continue
        norms = [(f"in_norm[{l}]", c["embed"] if l == 0 else c["res2"][l - 1], ck.tensor(f"model.layers.{l}.input_layernorm.weight"), c["in_norm"][l]) for l in range(36)]
        norms += [(f"post_norm[{l}]", c["res1"][l], ck.tensor(f"model.layers.{l}.post_attention_layernorm.weight"), c["post_norm"][l]) for l in range(36)]
        norms.append(("final_norm", c["res2"][35], ck.tensor("model.norm.weight"), c["final_norm"]))
        if not everything:
            norms = [norms[0], norms[-1]]
        for name, x, w, y in norms:
            x, w, y = (np.asarray(a, np.uint16) for a in (x, w, y))
            got = rmsnorm(E, x, w, EPS, B)
            assert (got == y).all(), f"step {step} seq {seq} {name}: {int((got != y).sum())} values differ from the H100's"
            out.append((f"H100, batch {B}, step {step}, sequence {seq}: {name}", x, w, y, B))
    return out


def main():
    E = base.emulator()
    if len(sys.argv) > 2 and sys.argv[1] == "--dump-gpu":
        rows = gpu_rows(E, True)
        with open(sys.argv[2], "wb") as f:
            for _, x, w, y, m in rows:
                f.write(struct.pack("<II", len(x), m))
                for a in (x, w, y):
                    f.write(np.asarray(a, "<u2").tobytes())
        print(f"{sys.argv[2]}: {len(rows)} rows, each equal to the reference")
        return

    weights = [base.rand_bf16(H, range(120, 130)), base.special_weights(), base.rand_full(H)]
    doc = {"generator": "zk/tests/gen_rmsnorm_tree_vectors.py",
           "reference": "poc/slices.py rmsnorm (eps = Dims.eps, n_outputs = the rows) with poc/emu.py's Emulator.tree_sum and MUFUEmulator.rsq on the H100 tables",
           "eps": bits32(F32(EPS)),
           "block_widths": {str(h): [compute_block_shape(h, m)[0] for m in range(1, 257)] for h in (2560, 128)},
           "weights": [hexes(w) for w in weights], "rows": []}
    rows = doc["rows"]

    # H = 2560, every tree
    x = base.rand_bf16(H, range(100, 141))
    x[rng.random(H) < 0.05] = 0x8000
    sub = base.normal_x()
    half = rng.random(H) < 0.5
    sub[half] = base.rand_bf16(int(half.sum()), [0])
    only_sub = base.rand_bf16(H, [0])
    only_sub[3] = 0x1B00
    around = base.rand_bf16(H, [51, 52, 53, 54])
    around[:6] = [0x1A00, 0x9A00, 0x1AC0, 0x1B20, 0x1B60, 0x1980]
    overflow = base.normal_x()
    overflow[rng.choice(H, 40, replace=False)] = base.rand_bf16(40, range(191, 255))
    inf = base.normal_x()
    inf[777] = 0x7F80
    minus_inf = base.normal_x()
    minus_inf[1234] = 0xFF80
    ends = [0, 1, 2, 3, 51, 52, 53, 63, 64, 65, 126, 127, 128, 180, 185, 186, 187, 188, 189, 190, 191, 192, 253, 254, 255]
    every = [
        ("normal", base.normal_x(), 0),
        ("wide range, special weights", x, 1),
        ("subnormal x among normal ones", sub, 1),
        ("subnormal x only: v = eps", only_sub, 1),
        ("subnormal squares", base.rand_bf16(H, range(52, 65)), 0),
        ("squares around 2^-149", around, 1),
        ("zeros: v = eps", (rng.integers(0, 2, H) << 15).astype(np.uint16), 1),
        ("squares overflow: v = +inf", overflow, 1),
        ("finite squares whose sum overflows", base.rand_bf16(H, range(188, 191)), 1),
        ("one +inf x", inf, 1),
        ("one -inf x", minus_inf, 2),
        ("random", base.rand_full(H), 2),
        ("random near the boundaries, with overflow", base.rand_bf16(H, ends), 2),
    ]
    for name, x, wi in every:
        rows.append(entry(E, name, x, wi, weights, ROWS))
    rows.append(entry(E, "wide range: another sum on each tree", distinct_row(E), 2, weights, ROWS))
    assert len({t["total"] for t in rows[-1]["trees"]}) == len(ROWS)

    # per tree: the largest finite sum, and an output that differs from the 32 threads'
    for m in ROWS:
        base.TOKENS = m
        threads = compute_block_shape(H, m)[0]
        rows.append(entry(E, f"sum just below the largest finite number, {threads} threads", base.largest_finite_sum(E, base.normal_x()), 0, weights, [m]))
        rows.append(entry(E, f"another output than the 32 threads', {threads} threads", differing_row(E, weights, m), 0, weights, [m]))
    base.TOKENS = WIDE
    for t in rows:
        for tree in t["trees"]:
            if tree["total"] == 0x7F800000:
                assert tree["r"] == 0
    for m in ROWS:
        threads = compute_block_shape(H, m)[0]
        assert any(t["differs_from_32"] for r in rows for t in r["trees"] if t["threads"] == threads), threads
        assert any(t["total"] == 0x7F800000 for r in rows for t in r["trees"] if t["threads"] == threads)
        assert any(0 < t["total"] < 0x800000 for r in rows for t in r["trees"] if t["threads"] == threads)

    # H = 128: the 32 threads' tree for every row count
    qw = [weights[0][:128].copy(), weights[1][:128].copy()]
    doc["qk_weights"] = [hexes(w) for w in qw]
    qk = []
    qsub = base.rand_bf16(128, [0])
    qinf = base.rand_bf16(128, range(118, 131))
    qinf[5] = 0xFF80
    qover = base.rand_bf16(128, range(118, 131))
    qover[[1, 64, 100]] = base.rand_bf16(3, range(200, 255))
    for name, x, wi in [("normal", base.rand_bf16(128, range(118, 131)), 0), ("wide range", base.rand_bf16(128, range(90, 160)), 1),
                        ("zeros: v = eps", (rng.integers(0, 2, 128) << 15).astype(np.uint16), 1), ("subnormal x only", qsub, 0),
                        ("one -inf x", qinf, 1), ("squares overflow", qover, 1), ("random", base.rand_full(128), 1),
                        ("random near the boundaries", base.rand_bf16(128, ends), 1)]:
        totals = {bits32(E.tree_sum((bf16_to_f32(x) ** 2).astype(F32), m)) for m in range(1, 17)}
        assert len(totals) == 1, f"H = 128, {name}: the trees differ"
        qk.append(entry(E, "QK-norm: " + name, x, wi, qw, [8, 1]))
        assert all(not t["diff"] and not t["differs_from_32"] for t in qk[-1]["trees"])
    doc["qk_rows"] = qk

    # the H100's rows
    doc["gpu_weights"] = []
    doc["gpu_rows"] = []
    for name, x, w, y, m in gpu_rows(E, False):
        doc["gpu_rows"].append({"name": name, "rows": m, "x": hexes(x), "w": len(doc["gpu_weights"]), "y": hexes(y)})
        doc["gpu_weights"].append(hexes(w))
        print(f"{name}: {compute_block_shape(H, m)[0]} threads, equal to the reference")

    path = os.path.join(HERE, "rmsnorm_tree_vectors.json")
    with open(path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    print(f"{path}: {os.path.getsize(path)} bytes; {len(rows)} rows of 2560, {len(qk)} of 128, {len(doc['gpu_rows'])} of the H100")


if __name__ == "__main__":
    main()
