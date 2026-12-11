"""GPU (one H100): Qwen3-32B prefill with the PoC's own capture hooks (poc/gpu.py).  Run on 2026-11-20.

For each context M of the plan: the CUDA kernels each projection and attention launch (gpu.kernels; the
emulator models single-K-walk GEMMs and FA2's standard kernel, no split-K / split-KV), then one prefill
(gpu.run) that keeps every layer's key/value rows, the last hidden state, the RoPE tables, and every interior
row of the chosen tokens.  Stock HuggingFace + FlashAttention 2.8.3 only: no custom kernel.

    python capture.py OUT_DIR '{"500": [0, 1, ...], "16000": [...]}'

(HF_HOME must hold Qwen/Qwen3-32B; 200 GB of host memory for loading; about 2 min on one H100.)

Writes OUT_DIR/M<M>/{r1,rows,rope}.npz and capture.json (kernels, peak GPU memory, times)."""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # the repository
sys.path.insert(0, ROOT)
from poc import config, gpu, protocol as P  # noqa: E402

MODEL = "Qwen/Qwen3-32B"
OUT, PLAN = sys.argv[1], json.loads(sys.argv[2])
T0 = time.time()


def say(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC, {time.time() - T0:6.0f} s] {msg}", flush=True)


import torch  # noqa: E402

tok, model = gpu.load(MODEL)
say(f"{MODEL} loaded on {torch.cuda.get_device_name(0)}: {torch.cuda.memory_allocated() / 1e9:.1f} GB allocated, "
    f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB total")
cfg = P.DEFAULTS
for M, tokens in PLAN.items():
    M = int(M)
    d = os.path.join(OUT, f"M{M}")
    os.makedirs(d, exist_ok=True)
    ids = gpu.tokenize(tok, config.path(cfg["text_file"]), cfg["text_offset"], M)
    torch.cuda.reset_peak_memory_stats()
    kern = gpu.kernels(model, ids)
    say(f"M={M}: kernels {json.dumps(kern)}")
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    r1, rope, rows = gpu.run(model, ids, rows=tokens)
    run_s, peak = time.time() - t, torch.cuda.max_memory_allocated()
    np.savez(f"{d}/r1.npz", **r1)
    np.savez(f"{d}/rows.npz", **rows)
    np.savez(f"{d}/rope.npz", **rope)
    info = {"model": MODEL, "M": M, "tokens": tokens, "text_offset": cfg["text_offset"], "kernels": kern,
            "capture_peak_gpu_bytes": peak, "capture_seconds": run_s, "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "first_tokens": tok.decode(ids[0, :16])}
    json.dump(info, open(f"{d}/capture.json", "w"), indent=1)
    say(f"M={M}: captured {len(tokens)} tokens in {run_s:.1f} s, peak {peak / 1e9:.1f} GB")
    del r1, rows, rope
say("done")
