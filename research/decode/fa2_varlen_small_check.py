"""Unequal lengths at batch <= 16: flash_attn_varlen_func as HF calls it for a left-padded batch (q [B, 32, 128], cu_seqlens_q
= 0..B, max_seqlen_q = 1, keys and values unpadded [total, 8, 128] with cu_seqlens_k), which runs the split-KV kernel and
the combine, against poc/decode.split_row with the splits sized from the batch's longest sequence (T_max).

    python fa2_varlen_small_check.py OUT      (one GPU, then the CPU in the same process)
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fa2_split_check as K                                   # noqa: E402  (its path setup puts the repo first)
from poc import decode                                        # noqa: E402
from poc.emu import Emulator                                  # noqa: E402
from poc.lg2 import Lg2                                       # noqa: E402
from poc.slices import fa2_row                                # noqa: E402

H, HK, D = 32, 8, 128
CONFIGS = [(B, cmax) for B in (2, 4, 8, 16) for cmax in (1024, 8192, 32000)]
ROWS = 8


def lengths(B, cmax, seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, cmax + 1, B)
    n[0], n[-1] = cmax, int(rng.integers(1, 130))             # the longest, and one shorter than a tile
    return n


def seq(kind, ki, seed, T):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, H, D, generator=g)
    k = torch.randn(T, HK, D, generator=g)
    v = torch.randn(T, HK, D, generator=g)
    if kind == "wide":
        q = q * torch.pow(2.0, torch.randint(-2, 3, q.shape, generator=g).float())
        k = k * torch.pow(2.0, torch.randint(-2, 3, k.shape, generator=g).float())
        v = v * torch.pow(2.0, torch.randint(-8, 9, v.shape, generator=g).float())
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def main(OUT):
    from flash_attn import flash_attn_varlen_func
    E, L = Emulator(), Lg2()
    lg2 = lambda x: L.lg2(np.array([x], np.float32))[0]
    scale = np.float32(1.0 / np.sqrt(D))
    c = np.float32(float(scale) * 1.4426950408889634)
    res, t0 = [], time.time()
    for ki, kind in enumerate(("normal", "wide")):
        for B, cmax in CONFIGS:
            n = lengths(B, cmax, 97 * B + cmax + ki)
            seeds = [1_000_033 * (ki + 1) + 1009 * B + 17 * cmax + b for b in range(B)]
            seqs = [seq(kind, ki, seeds[b], int(n[b])) for b in range(B)]
            q = torch.cat([s[0] for s in seqs]).cuda()
            k = torch.cat([s[1] for s in seqs]).cuda()
            v = torch.cat([s[2] for s in seqs]).cuda()
            cq = torch.arange(B + 1, dtype=torch.int32, device="cuda")
            ck = torch.tensor(np.concatenate([[0], np.cumsum(n)]), dtype=torch.int32, device="cuda")
            call = lambda: flash_attn_varlen_func(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck, max_seqlen_q=1,
                                                  max_seqlen_k=int(n.max()), dropout_p=0.0, causal=True)
            call(); torch.cuda.synchronize()
            kern = K.traced(call, OUT)
            out = call().view(torch.int16).cpu().numpy().view(np.uint16)          # [B, 32, 128]
            split = next((g for nm, g in kern if nm.endswith("flash_fwd_splitkv_kernel")), None)
            ns = split[1] if split else 1
            rng = np.random.default_rng(B * cmax + ki)
            rows = {(0, 0), (B - 1, H - 1)} | {(int(rng.integers(B)), int(rng.integers(H))) for _ in range(ROWS)}
            bad = 0
            for b, h in sorted(rows):
                qs, ks, vs = seqs[b]
                qb = qs[0, h].view(torch.int16).numpy().view(np.uint16)
                kb = ks[:, h // 4].contiguous().view(torch.int16).numpy().view(np.uint16)
                vb = vs[:, h // 4].contiguous().view(torch.int16).numpy().view(np.uint16)
                em = decode.split_row(E, qb, kb, vb, scale, ns, lg2, T_max=int(n.max())) if ns > 1 \
                    else fa2_row(E, qb, kb, vb, c)["out"]
                bad += int((em != out[b, h]).sum())
                res.append({"kind": kind, "B": B, "cmax": cmax, "b": b, "h": h, "T": int(n[b]), "splits": ns,
                            "mismatch": int((em != out[b, h]).sum())})
            print(f"{kind} B={B} max={cmax} lengths {sorted(n.tolist())[:3]}..{int(n.max())} kernels "
                  f"{[(nm, g) for nm, g in kern]} rows {len(rows)} mismatches {bad} ({time.time() - t0:.0f} s)", flush=True)
            del q, k, v
            torch.cuda.empty_cache()
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=0)
    print("rows", len(res), "outputs", len(res) * D, "mismatching", sum(r["mismatch"] for r in res),
          "| splits seen", sorted({r["splits"] for r in res}),
          "| rows with empty splits", sum(1 for r in res if r["splits"] > 1 and
                                        any(lo >= hi for lo, hi in decode.split_blocks(r["T"], r["splits"], T_max=r["cmax"]))))


if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True)
    main(sys.argv[1])
