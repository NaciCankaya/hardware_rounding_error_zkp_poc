"""Do decode's GEMM kernels compute what the PoC's emulator computes?  Bit-exact check of every projection of Qwen3-4B
at every M = 1 .. 256 (a decode step's batch size), with real weights (layer 18; the LM head: the tied embedding).

    python gemm_check.py gpu OUT_DIR     on one GPU: F.linear([M, 1, K] x [N, K]^T) as the model calls it, the kernel
                                         that ran (profiler trace), and a sample of the BF16 outputs
    python gemm_check.py emu OUT_DIR     CPU only: the emulator (poc/emu.py: tensor-core block FMAs, one sequential
                                         K-walk from +0, then BF16) on the same inputs, compared bit for bit

Inputs, regenerated from seeds in both phases: "normal" N(0, 1) rounded to BF16; "wide" the same times 2^u, u uniform
in -10 .. 10 per element, so that the order of the additions shows in the rounded result.  Sample: every row, and
max(26, 4096 // M) output columns (at least columns 0 and N - 1).  Split-K pairs are run as a control.
"""
import json
import os
import pickle
import sys
import tempfile
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
PHASE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LAYER = 18
SHAPES = {"q_proj": (2560, 4096), "k_proj": (2560, 1024), "v_proj": (2560, 1024), "o_proj": (4096, 2560),
          "gate_proj": (2560, 9728), "up_proj": (2560, 9728), "down_proj": (9728, 2560), "lm_head": (2560, 151936)}
KEYS = {"q_proj": "self_attn.q_proj", "k_proj": "self_attn.k_proj", "v_proj": "self_attn.v_proj",
        "o_proj": "self_attn.o_proj", "gate_proj": "mlp.gate_proj", "up_proj": "mlp.up_proj", "down_proj": "mlp.down_proj"}
VARIANTS = ("normal", "wide")


def weight(op):
    """[N, K] BF16 weight as torch (CPU), from the model's safetensors."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    name = "model.embed_tokens.weight" if op == "lm_head" else f"model.layers.{LAYER}.{KEYS[op]}.weight"
    d = snapshot_download("Qwen/Qwen3-4B", local_files_only=True)
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(d, idx[name]), framework="pt") as f:
        w = f.get_tensor(name)
    assert w.dtype == torch.bfloat16 and tuple(w.shape) == (SHAPES[op][1], SHAPES[op][0]), (name, w.shape)
    return w


def inputs(variant, oi, M, K):
    import torch
    g = torch.Generator().manual_seed(1_000_003 * (VARIANTS.index(variant) + 1) + 1009 * oi + M)
    x = torch.randn(M, K, generator=g)
    if variant == "wide":
        x = x * torch.pow(2.0, torch.randint(-10, 11, (M, K), generator=g).float())
    return x.to(torch.bfloat16)


def columns(oi, M, N):
    n = min(N, max(26, 4096 // M))
    rng = np.random.default_rng(7919 * oi + M)
    return np.unique(np.concatenate([[0, N - 1], rng.choice(N, n - 2, replace=False)]))


def traced_kernels(fn):
    import torch
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    fd, path = tempfile.mkstemp(suffix=".json", dir=OUT)
    os.close(fd)
    prof.export_chrome_trace(path)
    ev = json.load(open(path))
    os.remove(path)
    ks = sorted((e for e in ev.get("traceEvents", []) if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    return [e["name"].replace("void ", "").split("<")[0].split("(")[0] for e in ks]


def gpu():
    import torch
    import torch.nn.functional as F
    p = torch.cuda.get_device_properties(0)
    meta = {"gpu": p.name, "pci_bus": f"{p.pci_bus_id:02x}", "torch": torch.__version__, "utc": time.strftime("%H:%M:%S", time.gmtime())}
    recs = []
    for oi, (op, (K, N)) in enumerate(SHAPES.items()):
        w = weight(op).cuda()
        for variant in VARIANTS:
            for M in range(1, 257):
                x = inputs(variant, oi, M, K).cuda()
                F.linear(x.view(M, 1, K), w)
                torch.cuda.synchronize()
                ks = traced_kernels(lambda: F.linear(x.view(M, 1, K), w))
                y = F.linear(x.view(M, 1, K), w).view(M, N)
                cols = columns(oi, M, N)
                yb = y[:, torch.from_numpy(cols).cuda()].contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
                recs.append({"op": op, "variant": variant, "M": M, "K": K, "N": N, "kernels": ks, "cols": cols, "gpu": yb})
        del w
        torch.cuda.empty_cache()
        print(f"gpu {op}: done", flush=True)
    pickle.dump({"meta": meta, "recs": recs}, open(os.path.join(OUT, "gpu.pkl"), "wb"))


def emu():
    import torch
    from poc.bf16 import bf16_to_f32, f32_to_bf16
    from poc.emu import Emulator
    E = Emulator()
    data = pickle.load(open(os.path.join(OUT, "gpu.pkl"), "rb"))
    res = []
    t0 = time.time()
    for oi, op in enumerate(SHAPES):
        w = weight(op).view(torch.int16).numpy().view(np.uint16)       # [N, K] BF16 bits
        for r in (r for r in data["recs"] if r["op"] == op):
            x = inputs(r["variant"], oi, r["M"], r["K"]).view(torch.int16).numpy().view(np.uint16)
            acc = E.tc.matmul(bf16_to_f32(x), np.ascontiguousarray(bf16_to_f32(w[r["cols"]]).T))
            em = f32_to_bf16(acc.astype(np.float32)).reshape(r["gpu"].shape)
            bad = np.argwhere(em != r["gpu"])
            res.append({"op": op, "variant": r["variant"], "M": r["M"], "kernels": r["kernels"],
                        "split_k": any("splitK" in k for k in r["kernels"]), "compared": int(em.size),
                        "mismatches": int(len(bad)),
                        "examples": [(int(i), int(r["cols"][j]), int(r["gpu"][i, j]), int(em[i, j])) for i, j in bad[:3]]})
        print(f"emu {op}: done, {time.time() - t0:.0f} s", flush=True)
    json.dump({"meta": data["meta"], "results": res}, open(os.path.join(OUT, "results.json"), "w"), indent=0)


if __name__ == "__main__":
    {"gpu": gpu, "emu": emu}[PHASE]()
