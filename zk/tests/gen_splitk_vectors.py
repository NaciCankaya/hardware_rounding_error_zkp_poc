"""Split-K GEMM vectors from real H100 outputs (tests/splitk.rs): `o_proj` (K = 4096) and `down_proj`
(K = 9728) of Qwen3-4B, layer 18, at decode batch sizes where cuBLAS runs split-K.

    PYTHONPATH=. HF_HOME=... python zk/tests/gen_splitk_vectors.py GEMM_CHECK_DIR PROBE_JSON [OUT]

GEMM_CHECK_DIR is a GEMM check's output (gemm_check.py: gpu.pkl, a sample of the BF16 outputs of every
projection at M = 1 .. 256, on the H100), PROBE_JSON the split-K probe's (splitk_probe.py: the chunks of
every split-K run). The inputs and weights are regenerated as gemm_check.py does (`inputs`, `weight`,
copied below); the weights need Qwen3-4B in the Hugging Face cache.

The model (splitk_check.py, 0 of 1,622,458 outputs differ on the H100): s chunks of ceil(K / s) rounded
up to a multiple of 64, the last with the rest; each chunk's tensor-core chain from +0; the FP32 partials
added serially in chunk order, IEEE binary32 round to nearest even; one rounding to BF16. The chains are
the emulator's (../../emulator, unmodified, compiled under TMPDIR instead of /tmp); the adds numpy's
float32. Every sampled output of the records below is checked against the GPU's.

Per record (projection, input variant, M), one input row and a few outputs of it: where the single chain
over all of K gives another BF16 value than the GPU, and where the models a wrong prover could use
(another s, chunk bounds one 64-wide K-tile early, the partials added in reverse order, the partials
rounded to BF16 before the adds) do; and the outputs 0 and N - 1, which every record samples, so that
their weight rows are shared. For each output: the GPU's value, the FP32 partials, their sum, and what
each wrong model gives.

Writes OUT (default zk/tests/splitk_vectors.json): BF16 rows as hex, little-endian 16-bit patterns.
"""
import ctypes
import json
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "emulator"))

import tc_emulator  # noqa: E402
from tc_profiles import get_profile  # noqa: E402

from poc.bf16 import bf16_to_f32, f32_to_bf16  # noqa: E402

# gemm_check.py's order of the projections (the inputs' seeds use the index), and its layer
SHAPES = {"q_proj": (2560, 4096), "k_proj": (2560, 1024), "v_proj": (2560, 1024), "o_proj": (4096, 2560),
          "gate_proj": (2560, 9728), "up_proj": (2560, 9728), "down_proj": (9728, 2560), "lm_head": (2560, 151936)}
KEYS = {"o_proj": "self_attn.o_proj", "down_proj": "mlp.down_proj"}
VARIANTS = ("normal", "wide")
LAYER = 18

# (projection, inputs, M): both projections, both input variants, s = 2 and 3, small and large batches
RECORDS = [
    ("o_proj", "normal", 1), ("o_proj", "normal", 24), ("o_proj", "wide", 3), ("o_proj", "wide", 40),
    ("down_proj", "normal", 1), ("down_proj", "normal", 128), ("down_proj", "wide", 7), ("down_proj", "wide", 208),
    ("down_proj", "normal", 217), ("down_proj", "normal", 256), ("down_proj", "wide", 220), ("down_proj", "wide", 256),
]
# the wrong models a vector may tell from the split-K one, in the order outputs are picked for them
WRONG = ("single", "wrong_s", "wrong_bounds", "reversed", "bf16_partials")
# outputs per record besides 0 and N - 1
PICKS = 2


def weight(op):
    """[N, K] BF16 weight as torch (CPU), from the model's safetensors (gemm_check.py)."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    name = f"model.layers.{LAYER}.{KEYS[op]}.weight"
    d = snapshot_download("Qwen/Qwen3-4B", local_files_only=True)
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(d, idx[name]), framework="pt") as f:
        w = f.get_tensor(name)
    assert w.dtype == torch.bfloat16 and tuple(w.shape) == (SHAPES[op][1], SHAPES[op][0]), (name, w.shape)
    return w


def inputs(variant, oi, M, K):
    """The [M, K] BF16 inputs (gemm_check.py): N(0, 1), "wide" times 2^u, u uniform in -10 .. 10."""
    import torch
    g = torch.Generator().manual_seed(1_000_003 * (VARIANTS.index(variant) + 1) + 1009 * oi + M)
    x = torch.randn(M, K, generator=g)
    if variant == "wide":
        x = x * torch.pow(2.0, torch.randint(-10, 11, (M, K), generator=g).float())
    return x.to(torch.bfloat16)


def bits(t):
    import torch
    return t.view(torch.int16).numpy().view(np.uint16)


class Emulator(tc_emulator.TensorCoreEmulator):
    """The vendored emulator, its C compiled into a directory of TMPDIR (the original writes /tmp)."""

    def _compile(self):
        d = tempfile.mkdtemp(prefix="tc_emu_")
        src, lib = os.path.join(d, "emu.c"), os.path.join(d, "emu.so")
        with open(src, "w") as f:
            f.write(tc_emulator._generate_c_source(self.profile))
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-ffp-contract=off", "-fno-fast-math", "-fopenmp", "-lm", "-o", lib, src],
                       check=True, capture_output=True)
        self._lib = ctypes.CDLL(lib)
        self._fn_slow = self._lib.tc_matmul
        self._fn_slow.restype = None
        self._fn_slow.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
        self._fn_opt = self._lib.tc_matmul_opt
        self._fn_opt.restype = None
        self._fn_opt.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3
        self._fn_extract = self._lib.extract_parts
        self._fn_extract.restype = None
        self._fn_extract.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 3
        self._fn_bfma = self._lib.tc_block_fma_batch
        self._fn_bfma.restype = None
        self._fn_bfma.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3


def chunks(K, s):
    """splitk_check.py's chunks: ceil(K / s) rounded up to a multiple of 64, the last the rest."""
    c = -(-(-(-K // s)) // 64) * 64
    b = list(range(0, K, c)) + [K]
    assert len(b) == s + 1, (K, s, b)
    return list(zip(b, b[1:]))


def early(K, s):
    """The chunks with every inner bound one 64-wide K-tile early: a wrong prover's."""
    b = [lo - 64 if lo else 0 for lo, _ in chunks(K, s)] + [K]
    return list(zip(b, b[1:]))


def partials(E, x, wT, bounds):
    """[s, M, N] FP32: each chunk's chain from +0."""
    return np.stack([E.matmul(np.ascontiguousarray(x[:, lo:hi]), np.ascontiguousarray(wT[lo:hi])).astype(np.float32) for lo, hi in bounds])


def serial(p):
    """((p0 + p1) + p2) ..., float32 adds."""
    acc = p[0]
    for q in p[1:]:
        acc = (acc + q).astype(np.float32)
    return acc


def hexrow(values):
    return np.ascontiguousarray(values, dtype="<u2").tobytes().hex()


def main(check_dir, probe_path, out_path):
    E = Emulator(get_profile("H100", "bf16", "fp32"))
    probe = {(r["op"], r["M"]): [tuple(c) for c in r["chunks"]] for r in json.load(open(probe_path))["runs"]}
    data = pickle.load(open(os.path.join(check_dir, "gpu.pkl"), "rb"))
    recs = {(r["op"], r["variant"], r["M"]): r for r in data["recs"]}
    ops = list(SHAPES)
    weights = {op: bits(weight(op)) for op in KEYS}
    used = {op: set() for op in KEYS}
    out, told = [], {}
    for op, variant, M in RECORDS:
        r = recs[(op, variant, M)]
        K, N, cols, gpu = r["K"], r["N"], np.asarray(r["cols"]), r["gpu"]
        assert any("splitK" in k for k in r["kernels"]), (op, variant, M, r["kernels"])
        s = len(probe[(op, M)])
        assert probe[(op, M)] == chunks(K, s), (op, M, probe[(op, M)])
        x16 = bits(inputs(variant, ops.index(op), M, K))
        x, wT = bf16_to_f32(x16), np.ascontiguousarray(bf16_to_f32(weights[op][cols]).T)

        p = partials(E, x, wT, chunks(K, s))
        model = f32_to_bf16(serial(p))
        assert (model == gpu).all(), f"{op} {variant} M={M}: the split-K model differs from the GPU"
        other = 3 if s == 2 else 2
        wrong = {
            "single": f32_to_bf16(E.matmul(x, wT).astype(np.float32)),
            "wrong_s": f32_to_bf16(serial(partials(E, x, wT, chunks(K, other)))),
            "wrong_bounds": f32_to_bf16(serial(partials(E, x, wT, early(K, s)))),
            "reversed": f32_to_bf16(serial(p[::-1])),
            "bf16_partials": f32_to_bf16(serial(bf16_to_f32(f32_to_bf16(p)))),
        }
        differ = {k: v != gpu for k, v in wrong.items()}                      # [M, ncols] each

        # the row that tells the most wrong models apart, then the outputs that do
        kinds = np.stack([differ[k].any(axis=1) for k in WRONG[:4]], axis=1).sum(axis=1)
        i = int(np.argmax(kinds))
        picked = []
        for k in WRONG:
            if len(picked) == PICKS:
                break
            if any(differ[k][i, j] for j in picked):
                continue
            hits = [j for j in np.flatnonzero(differ[k][i]) if cols[j] not in (0, N - 1)]
            if hits:
                picked.append(int(hits[0]))
        shared = [int(np.flatnonzero(cols == n)[0]) for n in (0, N - 1)]
        outputs = []
        for j in picked + shared:
            n = int(cols[j])
            used[op].add(n)
            o = {"n": n, "gpu": int(gpu[i, j]), "partials": [int(v) for v in p[:, i, j].view(np.uint32)],
                 "sum": int(serial(p[:, i:i + 1, j:j + 1]).view(np.uint32)[0, 0])}
            o.update({k: int(wrong[k][i, j]) for k in WRONG})
            outputs.append(o)
            for k in WRONG:
                told[(op, s, k)] = told.get((op, s, k), 0) + int(o[k] != o["gpu"])
        out.append({"op": op, "variant": variant, "M": M, "row": i, "k": K, "n": N, "splits": s, "chunks": chunks(K, s),
                    "wrong_s": other, "wrong_chunks": early(K, s), "x": hexrow(x16[i]), "outputs": outputs})
        print(f"{op} {variant} M={M} s={s}: {gpu.size} outputs as on the GPU, single chain wrong on {int(differ['single'].sum())}; "
              f"row {i}, outputs {[o['n'] for o in outputs]}", flush=True)

    # every wrong model is told apart by some output of each projection and s (reversed order: s = 3 only)
    for op, s in sorted({(r["op"], r["splits"]) for r in out}):
        for k in WRONG:
            if k == "reversed" and s == 2:
                continue
            assert told.get((op, s, k), 0) > 0, f"no {op} s={s} output tells {k} apart"
    doc = {
        "generator": "zk/tests/gen_splitk_vectors.py",
        "source": {"gpu": data["meta"], "layer": LAYER, "check": os.path.basename(os.path.normpath(check_dir)),
                   "probe": os.path.join(os.path.basename(os.path.dirname(os.path.abspath(probe_path))), os.path.basename(probe_path))},
        "reference": "emulator/tc_emulator.py TensorCoreEmulator(H100, bf16, fp32).matmul per chunk; numpy float32 adds; "
                     "poc/bf16.py f32_to_bf16",
        "weights": {op: {"k": SHAPES[op][0], "n": SHAPES[op][1], "rows": {str(n): hexrow(weights[op][n]) for n in sorted(used[op])}} for op in KEYS},
        "records": out,
        "told": {f"{op} s={s} {k}": v for (op, s, k), v in sorted(told.items())},
    }
    with open(out_path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    print(f"{out_path}: {len(out)} records, {sum(len(r['outputs']) for r in out)} outputs, "
          f"{sum(len(v) for v in used.values())} weight rows; outputs telling each wrong model apart: {doc['told']}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, "zk", "tests", "splitk_vectors.json"))
