"""FA2's standard kernel on unequal-length decode rows (flash_attn_varlen_func, as HF calls it
with left padding: q [B, 32, 128] with cu_seqlens_q = 0..B, max_seqlen_q = 1; keys and values unpadded,
[total, 8, 128] with cu_seqlens_k) against poc/slices.fa2_row over each sequence's own keys.

    python fa2_varlen_check.py OUT_DIR GEN_TRACE_DIR

1. captured: the varlen calls gen_trace.py copied out of a real greedy generate (Qwen3-4B, second decode step, layers
   0, 18, 35; B = 32 and 64; every (sequence, head) row);
2. synthetic: the same call on seeded inputs, B in {32, 64, 128}, lengths 1 .. 9000 with edge cases (1, 63, 64, 65,
   127, 128, 129 keys), variants normal / wide / wide_v as in fa2_check.py; profiler trace first; every row.
"""
import glob
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bits, env_info, gpu_guard, make_emulator, short, traced  # noqa: E402
from fa2_check import H, HK, D, c_log2, scale, to_bf16  # noqa: E402

OUT, GT = sys.argv[1], sys.argv[2]
ALLV = ("normal", "wide", "wide_v")
E = None


def lengths(B, seed):
    rng = np.random.default_rng(seed)
    edge = [1, 63, 64, 65, 127, 128, 129, 2]
    n = rng.integers(1, 9001, B)
    n[:len(edge)] = edge
    rng.shuffle(n)
    return n


def gen(variant, B, b, n):
    rng = np.random.default_rng([ALLV.index(variant), B, int(n), b, 7])
    q = rng.standard_normal((H, D), dtype=np.float32)
    k = rng.standard_normal((n, HK, D), dtype=np.float32)
    v = rng.standard_normal((n, HK, D), dtype=np.float32)
    if variant == "wide":
        q, k, v = scale(rng, q, -6, 6), scale(rng, k, -6, 6), scale(rng, v, -6, 6)
    elif variant == "wide_v":
        v = scale(rng, v, -16, 16)
    return to_bf16(q), to_bf16(k), to_bf16(v)


def emu_rows(task):
    from poc import slices
    kind, key, b, q, k, v, gpu = task
    if q is None:                                   # synthetic: regenerate
        variant, B, n = key
        q, k, v = gen(variant, B, b, n)
    c = c_log2()
    bad, nv, ex = 0, 0, []
    for h in range(H):
        r = slices.fa2_row(E, q[h], np.ascontiguousarray(k[:, h // 4]), np.ascontiguousarray(v[:, h // 4]), c)
        d = np.flatnonzero(r["out"] != gpu[h])
        bad += int(d.size > 0)
        nv += int(d.size)
        if d.size and len(ex) < 2:
            ex.append({"b": b, "head": h, "n": int(d.size), "gpu": gpu[h][d[:3]].tolist(), "emu": r["out"][d[:3]].tolist()})
    return {"kind": kind, "key": key, "rows": H, "bad": bad, "bad_vals": nv, "ex": ex, "keys": int(k.shape[0])}


def main():
    global E
    os.makedirs(OUT, exist_ok=True)
    E = make_emulator()
    pool = Pool(60)
    pend, meta = [], {}
    # 1. captured from generate
    for f in sorted(glob.glob(os.path.join(GT, "varlen_B*.pkl"))):
        d = pickle.load(open(f, "rb"))
        for l, c in d["layers"].items():
            B = d["B"]
            assert c["q"].shape == (B, H, D) and (c["cu_q"] == np.arange(B + 1)).all() and c["max_q"] == 1, c["q"].shape
            key = ("captured", B, l)
            meta[key] = {"kind": "captured", "B": B, "layer": l, "max_seqlen_k": c["max_k"], "kw": c["kw"],
                         "lens": np.diff(c["cu_k"]).tolist()}
            for b in range(B):
                a, z = c["cu_k"][b], c["cu_k"][b + 1]
                pend.append(pool.apply_async(emu_rows, (("captured", key, b, c["q"][b], c["k"][a:z], c["v"][a:z],
                                                         c["out"][b]),)))
    # 2. synthetic, on the GPU
    import torch
    from flash_attn import flash_attn_varlen_func
    print(json.dumps({**env_info(), "guard": gpu_guard()}), flush=True)
    for variant in ALLV:
        for B in (32, 64, 128):
            n = lengths(B, 1000 + B)
            cu = np.concatenate([[0], np.cumsum(n)]).astype(np.int32)
            qs, ks, vs = zip(*pool.starmap(gen, [(variant, B, b, int(n[b])) for b in range(B)]))
            t = lambda a: torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16).cuda()
            q, k, v = t(np.stack(qs)), t(np.concatenate(ks)), t(np.concatenate(vs))
            cq = torch.arange(B + 1, dtype=torch.int32, device="cuda")
            ck = torch.from_numpy(cu).cuda()
            call = lambda: flash_attn_varlen_func(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck, max_seqlen_q=1,
                                                  max_seqlen_k=int(n.max()), dropout_p=0.0,
                                                  softmax_scale=D ** -0.5, causal=True)
            call()
            torch.cuda.synchronize()
            kk, o = traced(call)
            o2 = call()
            ob = bits(o)
            key = ("synthetic", variant, B)
            meta[key] = {"kind": "synthetic", "variant": variant, "B": B, "lens": n.tolist(),
                         "kernels": [short(x[0]) for x in kk], "kernel_full": [x[0] for x in kk],
                         "grid": [x[1] for x in kk], "repeat_identical": bool((ob == bits(o2)).all())}
            print(f"synthetic {variant} B={B}: {meta[key]['kernels']} grid {meta[key]['grid']}", flush=True)
            for b in range(B):
                pend.append(pool.apply_async(emu_rows, (("synthetic", (variant, B, int(n[b])), b, None, None, None,
                                                         ob[b]),)))
            del q, k, v, o, o2
            torch.cuda.empty_cache()
            gpu_guard()
    for m in meta.values():
        m.update(rows=0, rows_bad=0, values_bad=0, examples=[])
    for a in pend:
        r = a.get()
        key = r["key"] if r["kind"] == "captured" else ("synthetic", r["key"][0], r["key"][1])
        m = meta[key]
        m["rows"] += r["rows"]
        m["rows_bad"] += r["bad"]
        m["values_bad"] += r["bad_vals"]
        m["examples"] += r["ex"][: max(0, 3 - len(m["examples"]))]
    res = [dict(m, key=list(k)) for k, m in meta.items()]
    for m in res:
        print(f"{m['key']}: {m['rows_bad']} of {m['rows']} rows differ ({m['values_bad']} values); "
              f"keys {min(m['lens'])}..{max(m['lens'])}", flush=True)
    json.dump({"env": env_info(), "results": res}, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=str)
    pool.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
