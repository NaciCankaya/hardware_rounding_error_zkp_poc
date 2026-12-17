"""Decode kernel survey: which CUDA kernels Qwen3-4B's decode steps launch on this GPU, with HF transformers and
FlashAttention 2.8.3 as the PoC runs them (poc/gpu.py: its attention function, its model loading).

    python survey.py OUT_DIR [gemm] [fa2] [model]

A. gemm:  every projection's GEMM (F.linear, BF16, input [M, 1, K] as in a decode step) for M = 1 .. 256.
B. fa2:   flash_attn_func(q [B, 1, 32, 128], k, v [B, C + 1, 8, 128], causal) for B = 1 .. 256 (powers of 2), C = 512 ..
          32,000; the launch grid gives FA2's number of splits.
C. model: real decode steps (one new token per sequence, B sequences with C cached tokens each), every kernel of the step
          and per projection kind.
Kernels and their launch grids come from the profiler's trace (torch.profiler, kineto).
"""
import json
import os
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.profiler import ProfilerActivity, profile, record_function  # noqa: E402

OUT = sys.argv[1]
PARTS = set(sys.argv[2:]) or {"gemm", "fa2", "model"}
os.makedirs(OUT, exist_ok=True)
DEV = torch.device("cuda")
SHAPES = {"q_proj": (2560, 4096), "k_proj": (2560, 1024), "v_proj": (2560, 1024), "o_proj": (4096, 2560),
          "gate_proj": (2560, 9728), "up_proj": (2560, 9728), "down_proj": (9728, 2560), "lm_head": (2560, 151936)}


def short(n):
    n = n.replace("void ", "").replace("cublasLt::", "").replace("(anonymous namespace)::", "")
    return n.split("<")[0].split("(")[0]


def traced(fn, label="x"):
    """Run fn once under the profiler; returns [(kernel name, grid, block)] in launch order."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with record_function(label):
            fn()
        torch.cuda.synchronize()
    fd, path = tempfile.mkstemp(suffix=".json", dir=OUT)
    os.close(fd)
    prof.export_chrome_trace(path)
    ev = json.load(open(path))
    os.remove(path)
    ks = [e for e in ev.get("traceEvents", []) if e.get("cat") == "kernel"]
    ks.sort(key=lambda e: e["ts"])
    return [(e["name"], e.get("args", {}).get("grid"), e.get("args", {}).get("block")) for e in ks]


def env():
    p = torch.cuda.get_device_properties(0)
    return {"gpu": p.name, "sms": p.multi_processor_count, "pci_bus": f"{p.pci_bus_id:02x}", "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "cublas_lt": torch._C._cuda_getCompiledVersion(),
            "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32, "utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}


def part_gemm():
    rows = []
    for op, (K, N) in SHAPES.items():
        w = torch.randn(N, K, device=DEV, dtype=torch.bfloat16)
        for M in range(1, 257):
            x = torch.randn(M, 1, K, device=DEV, dtype=torch.bfloat16)
            F.linear(x, w)                                   # warm-up: cuBLAS handles, heuristics
            torch.cuda.synchronize()
            ks = traced(lambda: F.linear(x, w))
            rows.append({"op": op, "M": M, "K": K, "N": N, "kernels": [short(k[0]) for k in ks],
                         "full": [k[0] for k in ks], "grid": [k[1] for k in ks], "block": [k[2] for k in ks]})
        del w
        print(f"gemm {op}: done", flush=True)
    json.dump({"env": env(), "rows": rows}, open(os.path.join(OUT, "gemm.json"), "w"), indent=0)
    return rows


def part_fa2():
    from flash_attn import flash_attn_func
    import flash_attn
    rows = []
    for C in (512, 1024, 2048, 4096, 8192, 16384, 32000):
        for B in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            q = torch.randn(B, 1, 32, 128, device=DEV, dtype=torch.bfloat16)
            k = torch.randn(B, C + 1, 8, 128, device=DEV, dtype=torch.bfloat16)
            v = torch.randn_like(k)
            flash_attn_func(q, k, v, causal=True)
            torch.cuda.synchronize()
            ks = traced(lambda: flash_attn_func(q, k, v, causal=True))
            rows.append({"B": B, "C": C, "kernels": [short(x[0]) for x in ks], "full": [x[0] for x in ks],
                         "grid": [x[1] for x in ks], "block": [x[2] for x in ks]})
            del q, k, v
            torch.cuda.empty_cache()
        print(f"fa2 C={C}: done", flush=True)
    json.dump({"env": env(), "flash_attn": flash_attn.__file__, "rows": rows}, open(os.path.join(OUT, "fa2.json"), "w"),
              indent=0)
    return rows


def part_model():
    from poc import gpu
    from transformers import DynamicCache
    tok, model = gpu.load("Qwen/Qwen3-4B")
    rows = []
    for B, C in ((1, 512), (1, 8192), (1, 32000), (8, 2048), (8, 32000), (32, 2048), (64, 4096), (256, 1024)):
        g = torch.Generator(device="cpu").manual_seed(B * 100003 + C)
        ids = torch.randint(1000, 100000, (B, C), generator=g).to(DEV)
        cache = DynamicCache(config=model.config)
        with torch.no_grad():
            for i in range(0, B, 8):                         # prefill in groups of sequences: bounded activations
                sub = DynamicCache(config=model.config)
                model.model(ids[i:i + 8], past_key_values=sub, use_cache=True)
                if i == 0:
                    cache = sub
                else:
                    for l in range(len(cache.layers)):
                        cache.layers[l].keys = torch.cat([cache.layers[l].keys, sub.layers[l].keys])
                        cache.layers[l].values = torch.cat([cache.layers[l].values, sub.layers[l].values])
                del sub
        nxt = torch.randint(1000, 100000, (B, 1), generator=g).to(DEV)
        assert cache.get_seq_length() == C and cache.layers[0].keys.shape[0] == B
        gpu.forward(model, nxt, cache)                       # warm-up decode step (cache cropped back to C)
        per_kind = gpu.kernels(model, nxt, cache)
        ks = traced(lambda: gpu.forward(model, nxt, cache))
        rows.append({"B": B, "C": C, "per_kind": per_kind, "all_kernels": [short(x[0]) for x in ks],
                     "grid": [x[1] for x in ks]})
        print(f"model B={B} C={C}: {len(ks)} kernels; fa2 {per_kind.get('fa2')}", flush=True)
        del cache, ids
        torch.cuda.empty_cache()
    json.dump({"env": env(), "rows": rows}, open(os.path.join(OUT, "model.json"), "w"), indent=0)
    return rows


if __name__ == "__main__":
    print(json.dumps(env()), flush=True)
    if "gemm" in PARTS:
        part_gemm()
    if "fa2" in PARTS:
        part_fa2()
    if "model" in PARTS:
        part_model()
    print("done", flush=True)
