"""The split-K model from splitk_probe.py against the GEMM check's saved GPU outputs (CPU only):

    chunks of ceil(K / s) rounded up to 64 (the last holds the rest); each chunk's chain from +0 (the emulator's
    tensor-core block FMA, ascending k); FP32 partials added serially in chunk order (IEEE FP32, round to nearest
    even); the sum rounded once to BF16.

s per (projection, M) is the one splitk_probe.py measured.

    python splitk_check.py GEMM_CHECK_DIR PROBE_JSON
"""
import json
import os
import pickle
import sys
import time

import numpy as np

CHECK_DIR, PROBE = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], "emu", CHECK_DIR]            # gemm_check reads its phase and directory at import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gemm_check as G                                 # noqa: E402
import torch                                           # noqa: E402
from poc.bf16 import bf16_to_f32, f32_to_bf16          # noqa: E402
from poc.emu import Emulator                           # noqa: E402


def chunks(K, s):
    c = -(-(-(-K // s)) // 64) * 64
    b = list(range(0, K, c)) + [K]
    assert len(b) == s + 1, (K, s, b)
    return list(zip(b, b[1:]))


def splitk(E, x, wT, s):
    acc = None
    for lo, hi in chunks(x.shape[1], s):
        p = E.tc.matmul(np.ascontiguousarray(x[:, lo:hi]), np.ascontiguousarray(wT[lo:hi])).astype(np.float32)
        acc = p if acc is None else (acc + p).astype(np.float32)
    return acc


def main():
    E = Emulator()
    probe = {(r["op"], r["M"]): len(r["chunks"]) for r in json.load(open(PROBE))["runs"]}
    data = pickle.load(open(os.path.join(CHECK_DIR, "gpu.pkl"), "rb"))
    ops = list(G.SHAPES)
    out, t0 = [], time.time()
    for op in ("o_proj", "down_proj"):
        oi = ops.index(op)
        w = G.weight(op).view(torch.int16).numpy().view(np.uint16)
        for r in data["recs"]:
            if r["op"] != op or not any("splitK" in k for k in r["kernels"]):
                continue
            s = probe[(op, r["M"])]
            x = bf16_to_f32(G.inputs(r["variant"], oi, r["M"], r["K"]).view(torch.int16).numpy().view(np.uint16))
            wT = np.ascontiguousarray(bf16_to_f32(w[r["cols"]]).T)
            em = f32_to_bf16(splitk(E, x, wT, s)).reshape(r["gpu"].shape)
            plain = f32_to_bf16(E.tc.matmul(x, wT).astype(np.float32)).reshape(r["gpu"].shape)
            out.append({"op": op, "variant": r["variant"], "M": r["M"], "splits": s, "compared": int(em.size),
                        "mismatches": int((em != r["gpu"]).sum()), "single_chain_mismatches": int((plain != r["gpu"]).sum())})
        print(f"{op}: done, {time.time() - t0:.0f} s", flush=True)
    json.dump(out, open(os.path.join(CHECK_DIR, "splitk_results.json"), "w"), indent=0)
    for op in ("o_proj", "down_proj"):
        for v in ("normal", "wide"):
            rs = [r for r in out if r["op"] == op and r["variant"] == v]
            print(f"{op} {v}: {len(rs)} (M) pairs, splits {sorted({r['splits'] for r in rs})}, "
                  f"{sum(r['compared'] for r in rs):,} outputs, split-K model mismatches {sum(r['mismatches'] for r in rs):,}, "
                  f"single-chain model mismatches {sum(r['single_chain_mismatches'] for r in rs):,}")


if __name__ == "__main__":
    main()
