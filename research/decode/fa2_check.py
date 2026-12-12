"""Does the PoC's FA2 emulator (poc/slices.fa2_row) reproduce FlashAttention 2.8.3's standard kernel in a
decode step, bit for bit?

    python fa2_check.py OUT_DIR [VARIANT ...]

GPU: flash_attn_func(q [B, 1, 32, 128], k, v [B, C + 1, 8, 128], causal=True), as HF/the PoC pass it, for
B in {32, 64, 128, 256} and C in {512, 2048, 8192, 32000}.  First a profiler trace of the call (which kernel, its full
template name, grid), then the output (two calls, which must agree).  CPU: slices.fa2_row(E, q[b, h], k[b, :, h // 4],
v[b, :, h // 4], c) for EVERY (sequence, head) of every (B, C) (the emulator is fast enough), compared bit for bit with
the 128 BF16 outputs.

Inputs, regenerated from seeds on both sides (numpy PCG64, float32 rounded to BF16 with round-to-nearest-even):
  normal   q, k, v ~ N(0, 1)
  wide     q, k, v ~ N(0, 1) * 2^u, u uniform integer in [-6, 6] per element: scores up to ~2^20, a peaked softmax
  wide_v   q, k ~ N(0, 1);  v ~ N(0, 1) * 2^u, u in [-16, 16]: smooth softmax, accumulation order shows in the output
B = 256, C = 32000 needs 33.6 GB for k and v (limit 30 GB): run with ONE sequence's k and v broadcast over the batch
(expand, batch stride 0; q differs per sequence) and marked "kv_broadcast".
"""
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bits, env_info, gpu_guard, make_emulator, short, traced  # noqa: E402

OUT = sys.argv[1]
VARIANTS = tuple(sys.argv[2:]) or ("normal", "wide", "wide_v")
ALLV = ("normal", "wide", "wide_v")
BS, CS = (32, 64, 128, 256), (512, 2048, 8192, 32000)
if os.environ.get("FA2_QUICK"):
    BS, CS = (32,), (512, 2048)
H, HK, D = 32, 8, 128
GB_LIMIT = 30e9

E = None


def to_bf16(x):
    from poc.bf16 import f32_to_bf16
    return f32_to_bf16(x)


def scale(rng, x, lo, hi):
    return (x * np.exp2(rng.integers(lo, hi + 1, x.shape)).astype(np.float32)).astype(np.float32)


def gen_q(variant, B, C, b):
    rng = np.random.default_rng([ALLV.index(variant), B, C, b, 1])
    q = rng.standard_normal((H, D), dtype=np.float32)
    if variant == "wide":
        q = scale(rng, q, -6, 6)
    return to_bf16(q)


def gen_kv(variant, B, C, b):
    rng = np.random.default_rng([ALLV.index(variant), B, C, b, 2])
    k = rng.standard_normal((C + 1, HK, D), dtype=np.float32)
    v = rng.standard_normal((C + 1, HK, D), dtype=np.float32)
    if variant == "wide":
        k, v = scale(rng, k, -6, 6), scale(rng, v, -6, 6)
    elif variant == "wide_v":
        v = scale(rng, v, -16, 16)
    return to_bf16(k), to_bf16(v)


def c_log2():
    """FA2's scale_softmax_log2 for head_dim 128 (poc/slices.Dims.scale_log2)."""
    return np.float32(np.float64(np.float32(1.0 / math.sqrt(D))) * math.log2(math.e))


def emu_seq(task):
    """Worker: every head of one sequence through slices.fa2_row; compare with the GPU's [32, 128] output bits."""
    from poc import slices
    variant, B, C, b, b_kv, gpu_out = task
    q = gen_q(variant, B, C, b)
    k, v = gen_kv(variant, B, C, b_kv)
    c = c_log2()
    bad, nvals, ex, nz = 0, 0, [], []
    for h in range(H):
        r = slices.fa2_row(E, q[h], np.ascontiguousarray(k[:, h // 4]), np.ascontiguousarray(v[:, h // 4]), c)
        d = np.flatnonzero(r["out"] != gpu_out[h])
        bad += int(d.size > 0)
        nvals += int(d.size)
        if d.size and len(ex) < 3:
            ex.append({"head": h, "n_diff": int(d.size), "dims": d[:4].tolist(), "gpu": gpu_out[h][d[:4]].tolist(),
                       "emu": r["out"][d[:4]].tolist()})
        nz.append(int(np.count_nonzero(r["soft"]["p"] & 0x7FFF)))
    return {"b": b, "rows": H, "rows_bad": bad, "values_bad": nvals, "examples": ex,
            "p_nonzero_min": min(nz), "p_nonzero_median": int(np.median(nz)), "keys": C + 1}


def gen_task(a):
    variant, B, C, b, what = a
    return gen_q(variant, B, C, b) if what == "q" else gen_kv(variant, B, C, b)


def main():
    global E
    os.makedirs(OUT, exist_ok=True)
    E = make_emulator()                           # before the fork: workers inherit the loaded emulator
    pool = Pool(60)
    import torch
    from flash_attn import flash_attn_func
    import flash_attn
    print(json.dumps({**env_info(), "flash_attn": flash_attn.__file__, "guard": gpu_guard()}), flush=True)
    dev = torch.device("cuda")
    pending, runs = [], []
    for variant in VARIANTS:
        for C in CS:
            for B in BS:
                kv_bytes = 2 * B * (C + 1) * HK * D * 2
                broadcast = kv_bytes > GB_LIMIT
                t0 = time.time()
                q = torch.empty(B, 1, H, D, dtype=torch.bfloat16, device=dev)
                qs = pool.map(gen_task, [(variant, B, C, b, "q") for b in range(B)])
                q.copy_(torch.from_numpy(np.stack(qs).view(np.int16)).view(torch.bfloat16).view(B, 1, H, D))
                nkv = 1 if broadcast else B
                k = torch.empty(nkv, C + 1, HK, D, dtype=torch.bfloat16, device=dev)
                v = torch.empty_like(k)
                for b, (kb, vb) in enumerate(pool.imap(gen_task, [(variant, B, C, b, "kv") for b in range(nkv)])):
                    k[b].copy_(torch.from_numpy(kb.view(np.int16)).view(torch.bfloat16))
                    v[b].copy_(torch.from_numpy(vb.view(np.int16)).view(torch.bfloat16))
                if broadcast:
                    k, v = k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)
                t_gen = time.time() - t0
                flash_attn_func(q, k, v, causal=True)              # warm-up
                torch.cuda.synchronize()
                ks, out1 = traced(lambda: flash_attn_func(q, k, v, causal=True))
                out2 = flash_attn_func(q, k, v, causal=True)
                torch.cuda.synchronize()
                o1, o2 = bits(out1), bits(out2)
                assert o1.shape == (B, 1, H, D)
                run = {"variant": variant, "B": B, "C": C, "kv_broadcast": broadcast,
                       "kernels": [short(x[0]) for x in ks], "kernel_full": [x[0] for x in ks],
                       "grid": [x[1] for x in ks], "block": [x[2] for x in ks],
                       "repeat_identical": bool((o1 == o2).all()), "gen_s": round(t_gen, 1),
                       "gpu_mem_peak_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
                runs.append(run)
                np.save(os.path.join(OUT, f"out_{variant}_B{B}_C{C}.npy"), o1[:, 0])
                for b in range(B):
                    pending.append((run, pool.apply_async(emu_seq, ((variant, B, C, b, 0 if broadcast else b, o1[b, 0]),))))
                print(f"{variant} B={B} C={C}: {run['kernels']} grid {run['grid']} broadcast={broadcast} "
                      f"repeat_identical={run['repeat_identical']} gen {t_gen:.0f}s", flush=True)
                del q, k, v, out1, out2
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                gpu_guard()
    print("gpu done; waiting for the emulator", flush=True)
    for run in runs:
        run["seqs"] = []
    for run, a in pending:
        run["seqs"].append(a.get())
    for run in runs:
        s = run.pop("seqs")
        run["rows_compared"] = sum(x["rows"] for x in s)
        run["rows_mismatching"] = sum(x["rows_bad"] for x in s)
        run["values_mismatching"] = sum(x["values_bad"] for x in s)
        run["bits_compared"] = run["rows_compared"] * D * 16
        run["examples"] = [dict(e, b=x["b"]) for x in s for e in x["examples"]][:5]
        run["p_nonzero_min"] = min(x["p_nonzero_min"] for x in s)
        run["p_nonzero_median_of_medians"] = int(np.median([x["p_nonzero_median"] for x in s]))
        print(f"{run['variant']:7s} B={run['B']:3d} C={run['C']:5d}: {run['rows_mismatching']} of "
              f"{run['rows_compared']} rows differ; keys with p>0: min {run['p_nonzero_min']}, "
              f"median {run['p_nonzero_median_of_medians']} of {run['C'] + 1}", flush=True)
    json.dump({"env": env_info(), "runs": runs}, open(os.path.join(OUT, f"results_{'_'.join(VARIANTS)}.json"), "w"),
              indent=1)
    pool.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
