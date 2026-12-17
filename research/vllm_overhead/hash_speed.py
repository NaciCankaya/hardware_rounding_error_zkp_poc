"""Round one's hash kernels alone (Qwen3-4B's decode hashing, b3gpu.DecodeStream), on random Qwen3-4B-shaped
batches: the rate over the prompt's hidden rows and over the final pass (token ids, keys and values), and the small
kernel per generated token, launched back to back so its time is the GPU's alone.  CUDA events; medians of 5.
Runs in the PoC's environment, one GPU.

    python research/vllm_overhead/hash_speed.py
"""
import os
import sys
from types import SimpleNamespace
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from poc import b3gpu

p = torch.cuda.get_device_properties(0)
print(p.name, p.multi_processor_count, "SMs", flush=True)

def bench(B, L, new, reps=5):
    T = L + new - 1
    keys = [bytes([b % 256]) * 32 for b in range(B)]
    ids = torch.randint(0, 151936, (B, L + new), device="cuda")
    h0 = torch.randn(B, L, 2560, dtype=torch.bfloat16, device="cuda")
    h1 = torch.randn(B, 1, 2560, dtype=torch.bfloat16, device="cuda")
    kv = [torch.randn(B, 8, T, 128, dtype=torch.bfloat16, device="cuda") for _ in range(72)]
    cache = SimpleNamespace(layers=[SimpleNamespace(keys=kv[2 * i], values=kv[2 * i + 1]) for i in range(36)])
    kv_bytes = 72 * B * 8 * T * 128 * 2
    out = []
    for _ in range(reps):
        st = b3gpu.DecodeStream([L] * B, new, keys, ids.device, timing=True)
        st.add(h0)                                   # prompt rows
        for _ in range(new - 1):
            st.add(h1)                               # back to back: the GPU's queue is full, so this is kernel time
        torch.cuda.synchronize()
        st.digest(ids, cache)
        torch.cuda.synchronize()
        ev = [a.elapsed_time(b) / 1e3 for a, b in st.events]
        out.append((ev[0], sum(ev[1:-1]) / (new - 1), ev[-1]))
    out.sort(key=lambda r: r[2])
    pr, step, fin = out[len(out) // 2]
    print(f"B {B:3d} prompt {L:5d}: prompt rows {B * L * 5120 / pr / 1e12:.2f} TB/s ({1e3 * pr:.2f} ms); "
          f"per generated token {1e6 * step:.1f} us; final pass {kv_bytes / 1e9:.1f} GB of keys/values in {1e3 * fin:.2f} ms "
          f"= {kv_bytes / fin / 1e12:.2f} TB/s", flush=True)
    del kv, cache, h0
    torch.cuda.empty_cache()

for B, L in ((4, 1851), (64, 2000), (256, 500)):
    bench(B, L, 9)
