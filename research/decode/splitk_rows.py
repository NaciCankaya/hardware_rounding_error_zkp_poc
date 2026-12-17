"""Does cuBLAS split K for Qwen3-4B's projections between the split-K table's last row count (256) and prefill's first
(385)?  A batch's prompt forward has B x P rows, which can fall there.  Profiles F.linear with the model's shapes
(BF16, weights [out, in] as nn.Linear holds them) at each row count and records the kernels.

    python splitk_rows.py OUT.json [LO HI]      (one GPU; default rows 257..512)
"""
import json
import sys

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

PROJ = {"q_proj": (4096, 2560), "k_proj": (1024, 2560), "v_proj": (1024, 2560), "o_proj": (2560, 4096),
        "gate_proj": (9728, 2560), "up_proj": (9728, 2560), "down_proj": (2560, 9728)}      # (out, in)


def main():
    out = sys.argv[1]
    lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (257, 512)
    torch.manual_seed(0)
    w = {p: torch.randn(o, i, device="cuda", dtype=torch.bfloat16) * 0.02 for p, (o, i) in PROJ.items()}
    x = {i: torch.randn(1, hi, i, device="cuda", dtype=torch.bfloat16) for i in {i for _, i in PROJ.values()}}
    for p in PROJ:                                         # warm up every shape once
        F.linear(x[PROJ[p][1]][:, :lo].contiguous(), w[p])
    torch.cuda.synchronize()
    rows = []
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for M in range(lo, hi + 1):
            for p, (o, i) in PROJ.items():
                a = x[i][:, :M].contiguous()               # [1, M, in], as HF's [B, P, in] of the prompt forward
                with record_function(f"{p}#{M}"):
                    F.linear(a, w[p])
        torch.cuda.synchronize()
    found = {}
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CPU and "#" in e.name:
            names = []
            stack = [e]
            while stack:
                c = stack.pop()
                names += [k.name for k in c.kernels]
                stack += c.cpu_children
            found[e.name] = sorted({n.replace("void ", "").split("<")[0].split("(")[0] for n in names})
    for M in range(lo, hi + 1):
        for p in PROJ:
            ks = found.get(f"{p}#{M}", [])
            rows.append({"proj": p, "M": M, "kernels": ks, "split_k": any("splitK" in k for k in ks)})
    split = [(r["proj"], r["M"]) for r in rows if r["split_k"]]
    json.dump({"rows": rows, "split_k": split, "gpu": torch.cuda.get_device_name(0)}, open(out, "w"), indent=1)
    print(f"{len(rows)} GEMMs, rows {lo}..{hi}: split-K in {len(split)}", split[:20])


if __name__ == "__main__":
    main()
