"""FlashAttention 2.8.3 decode (batch <= 16, split-KV kernel) against poc/decode.py, bit for bit.

    python fa2_split_check.py gpu OUT     one GPU: per (B, C, input kind), q [B,1,32,128], k/v [B,C+1,8,128]:
                                          (a) flash_attn_with_kvcache(cache_batch_idx = identity, num_splits=1): the split kernel, Split = false
                                              (no combine, no LG2 in the output), its softmax LSE too;
                                          (b) flash_attn_func(causal=True), as HF calls it: the heuristic's splits + combine;
                                          kernels and grids traced; outputs of sampled (sequence, head) rows kept
    python fa2_split_check.py emu OUT     CPU: emulates (a)'s outputs and LSE (the split's end: FFMA(max, scale,
                                          FMUL(lg2(sum), ln 2))) and (b)'s outputs (each split's end, the combine)

Inputs are regenerated from seeds, one per sequence: "normal" N(0, 1) in BF16; "wide" q and k times 2^u (u in -2..2) and
v times 2^u (u in -8..8), per element.
"""
import json
import os
import pickle
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BS = (1, 2, 4, 8, 16)
CS = (512, 1024, 2048, 4096, 8192, 16384, 32000)
KINDS = ("normal", "wide")
H, HK, D = 32, 8, 128
ROWS_PER_CONFIG = 4


def seq_inputs(kind, ki, B, C, b):
    import torch
    g = torch.Generator().manual_seed(7_000_003 * (ki + 1) + 10_007 * B + 101 * C + b)
    q = torch.randn(1, 1, H, D, generator=g)
    k = torch.randn(1, C + 1, HK, D, generator=g)
    v = torch.randn(1, C + 1, HK, D, generator=g)
    if kind == "wide":
        q = q * torch.pow(2.0, torch.randint(-2, 3, q.shape, generator=g).float())
        k = k * torch.pow(2.0, torch.randint(-2, 3, k.shape, generator=g).float())
        v = v * torch.pow(2.0, torch.randint(-8, 9, v.shape, generator=g).float())
    return q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)


def sample_rows(ki, B, C):
    rng = np.random.default_rng(31 * ki + 7 * B + C)
    rows = {(0, 0), (B - 1, H - 1)}
    while len(rows) < ROWS_PER_CONFIG:
        rows.add((int(rng.integers(B)), int(rng.integers(H))))
    return sorted(rows)


def traced(fn, out_dir):
    import torch
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    fd, path = tempfile.mkstemp(suffix=".json", dir=out_dir)
    os.close(fd)
    prof.export_chrome_trace(path)
    ev = json.load(open(path))
    os.remove(path)
    ks = sorted((e for e in ev.get("traceEvents", []) if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    return [(e["name"].replace("void ", "").split("<")[0].split("(")[0], e.get("args", {}).get("grid")) for e in ks]


def bits(t):
    import torch
    return t.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def gpu(OUT):
    import torch
    from flash_attn import flash_attn_func, flash_attn_with_kvcache
    p = torch.cuda.get_device_properties(0)
    recs = []
    for ki, kind in enumerate(KINDS):
        for B in BS:
            for C in CS:
                seqs = [seq_inputs(kind, ki, B, C, b) for b in range(B)]
                q = torch.cat([s[0] for s in seqs]).cuda()
                k = torch.cat([s[1] for s in seqs]).cuda()
                v = torch.cat([s[2] for s in seqs]).cuda()
                del seqs
                idx = torch.arange(B, dtype=torch.int32, device="cuda")         # identity: forces the split kernel (flash_api.cpp:1451)
                a = lambda: flash_attn_with_kvcache(q, k, v, cache_batch_idx=idx, causal=True, num_splits=1,
                                                    return_softmax_lse=True)
                f = lambda: flash_attn_func(q, k, v, causal=True)
                a(); f(); torch.cuda.synchronize()
                ka, kf = traced(a, OUT), traced(f, OUT)
                oa, lse_a = a()
                of = f()
                rows = sample_rows(ki, B, C)
                rec = {"kind": kind, "B": B, "C": C, "rows": rows, "kernels_a": ka, "kernels_f": kf,
                       "out_a": np.stack([bits(oa[b, 0, h]) for b, h in rows]),
                       "lse_a": np.array([lse_a[b, h].item() for b, h in rows], np.float32),
                       "out_f": np.stack([bits(of[b, 0, h]) for b, h in rows])}
                recs.append(rec)
                del q, k, v, oa, of, lse_a
                torch.cuda.empty_cache()
                print(f"gpu {kind} B={B} C={C}: a {[x for x, _ in ka]} f {[(x, g) for x, g in kf]}", flush=True)
    pickle.dump({"gpu": p.name, "pci_bus": f"{p.pci_bus_id:02x}", "torch": torch.__version__, "recs": recs},
                open(os.path.join(OUT, "gpu.pkl"), "wb"))


def emu(OUT):
    import torch
    from poc import decode, slices
    from poc.bf16 import F32, bf16_to_f32
    from poc.emu import Emulator
    from poc.lg2 import Lg2
    E, L = Emulator(), Lg2()
    lg2 = lambda x: L.lg2(np.array([x], np.float32))[0]
    data = pickle.load(open(os.path.join(OUT, "gpu.pkl"), "rb"))
    scale = np.float32(1.0 / np.sqrt(D))                       # FA2's default softmax_scale, as float
    c = np.float32(float(scale) * 1.4426950408889634)          # params.scale_softmax_log2 = scale * M_LOG2E
    res, t0 = [], time.time()
    for r in data["recs"]:
        ki = KINDS.index(r["kind"])
        nsplit = next((g[1] for n, g in r["kernels_f"] if n.endswith("flash_fwd_splitkv_kernel")), None)
        for i, (b, h) in enumerate(r["rows"]):
            q, k, v = seq_inputs(r["kind"], ki, r["B"], r["C"], b)
            qb = q[0, 0, h].view(torch.int16).numpy().view(np.uint16)
            kb = k[0, :, h // 4].contiguous().view(torch.int16).numpy().view(np.uint16)
            vb = v[0, :, h // 4].contiguous().view(torch.int16).numpy().view(np.uint16)
            T = kb.shape[0]
            score = E.tc.matmul(bf16_to_f32(qb)[None, :], np.ascontiguousarray(bf16_to_f32(kb).T))[0].astype(F32)
            O, lanes, mx = decode.split_tiles(E, score, vb, c, 0, -(-T // decode.TILE_SPLIT), T)   # (a): one split, all tiles
            ea = slices.fa2_norm(E, O, lanes)
            lse = decode.split_end(E, O, lanes, mx, scale, lg2)[1]
            row = {"kind": r["kind"], "B": r["B"], "C": r["C"], "b": b, "h": h, "splits_f": nsplit,
                   "a_mismatch": int((ea != r["out_a"][i]).sum()),
                   "a_lse_match": bool(F32(lse).view(np.uint32) == np.float32(r["lse_a"][i]).view(np.uint32))}
            if nsplit:
                ef = decode.split_row(E, qb, kb, vb, scale, nsplit, lg2)
                row["f_mismatch"] = int((ef != r["out_f"][i]).sum())
            res.append(row)
        print(f"emu {r['kind']} B={r['B']} C={r['C']}: a mismatches {sum(x['a_mismatch'] for x in res[-len(r['rows']):])}"
              f" ({time.time() - t0:.0f} s)", flush=True)
    json.dump(res, open(os.path.join(OUT, "emu.json"), "w"), indent=0)
    print("rows", len(res), "| (a) outputs", len(res) * D, "mismatching", sum(x["a_mismatch"] for x in res),
          "| (a) LSE matching", sum(x["a_lse_match"] for x in res),
          "| (b) outputs", D * sum("f_mismatch" in x for x in res), "mismatching", sum(x.get("f_mismatch", 0) for x in res),
          "| splits seen", sorted({x["splits_f"] for x in res if x["splits_f"]}))


if __name__ == "__main__":
    phase, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    {"gpu": gpu, "emu": emu}[phase](out)
