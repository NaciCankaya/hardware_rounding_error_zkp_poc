"""Does poc/slices.rmsnorm reproduce Qwen3-4B's RMSNorm modules at decode shapes, bit for bit?

    python rms_check.py OUT_DIR

GPU: the model's own modules (transformers Qwen3RMSNorm, bf16, real weights from the HF cache), called on tensors of
the shapes a decode step gives them:
  input_layernorm, post_attention_layernorm (layer (B - 1) % 36), final norm:  x [B, 1, 2560], every B = 1 .. 256
  q_norm, k_norm (layer B % 36):  q_proj-shaped [B, 1, 4096].view(B, 1, 32, 128), k [B, 1, 1024].view(B, 1, 8, 128),
                                  B in a spread of 1 .. 256 (rows = 32 B and 8 B)
plus a profiler trace of each call: the reduce_kernel's launch block is (block_width, block_height), which the
emulator's compute_block_shape must reproduce.
CPU: slices.rmsnorm(E, row, weight, eps, n_outputs = number of rows of the tensor) on EVERY row, compared bit for bit.

Inputs (numpy PCG64 from seeds, float32 rounded to BF16 RNE): normal N(0, 1); wide N(0, 1) * 2^u, u uniform integer in
[-12, 12] per element.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bits, env_info, gpu_guard, make_emulator, short, traced  # noqa: E402

OUT = sys.argv[1]
VARIANTS = ("normal", "wide")
HID_BS = list(range(1, 257))
QK_BS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 160, 192, 224,
         255, 256]
E = None


def gen(variant, kind, B, n):
    from poc.bf16 import f32_to_bf16
    rng = np.random.default_rng([VARIANTS.index(variant), ["in", "post", "final", "q", "k"].index(kind), B])
    x = rng.standard_normal(n, dtype=np.float32)
    if variant == "wide":
        x = (x * np.exp2(rng.integers(-12, 13, n)).astype(np.float32)).astype(np.float32)
    return f32_to_bf16(x)


def emu_task(t):
    """Worker: rows [r0, r1) of one tensor; returns mismatching rows and values."""
    from poc import slices
    variant, kind, B, width, n_rows, r0, r1, w, eps, gpu = t
    x = gen(variant, kind, B, n_rows * width).reshape(n_rows, width)
    bad_rows, bad_vals, ex = 0, 0, []
    for i, r in enumerate(range(r0, r1)):
        y = slices.rmsnorm(E, x[r], w, eps, n_rows)
        d = np.flatnonzero(y != gpu[i])
        if d.size:
            bad_rows += 1
            bad_vals += int(d.size)
            if len(ex) < 2:
                ex.append({"row": r, "n": int(d.size), "idx": d[:3].tolist(), "gpu": gpu[i][d[:3]].tolist(),
                           "emu": y[d[:3]].tolist()})
    return {"key": (variant, kind, B), "rows": r1 - r0, "bad_rows": bad_rows, "bad_vals": bad_vals, "ex": ex}


def main():
    global E
    os.makedirs(OUT, exist_ok=True)
    E = make_emulator()
    pool = Pool(60)
    import torch
    from transformers import AutoModelForCausalLM
    from emulate_pytorch_reduce import compute_block_shape
    print(json.dumps({**env_info(), "guard": gpu_guard()}), flush=True)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=torch.bfloat16).cuda().eval()
    L = model.model.layers
    eps = model.config.rms_norm_eps
    print("RMSNorm class:", type(L[0].input_layernorm), "eps", eps, flush=True)
    shapes = []
    for B in HID_BS:
        l = (B - 1) % 36
        shapes += [("in", B, L[l].input_layernorm, (B, 1, 2560), None, l),
                   ("post", B, L[l].post_attention_layernorm, (B, 1, 2560), None, l),
                   ("final", B, model.model.norm, (B, 1, 2560), None, None)]
    for B in QK_BS:
        l = B % 36
        shapes += [("q", B, L[l].self_attn.q_norm, (B, 1, 4096), (B, 1, 32, 128), l),
                   ("k", B, L[l].self_attn.k_norm, (B, 1, 1024), (B, 1, 8, 128), l)]
    pending, recs = [], {}
    with torch.no_grad():
        for variant in VARIANTS:
            for kind, B, mod, shp, view, l in shapes:
                width = mod.weight.shape[0]
                n = int(np.prod(shp))
                n_rows = n // width
                xb = gen(variant, kind, B, n)
                x = torch.from_numpy(xb.view(np.int16)).view(torch.bfloat16).cuda().view(shp)
                if view is not None:
                    x = x.view(view)
                mod(x)
                torch.cuda.synchronize()
                ks, y = traced(lambda: mod(x))
                yb = bits(y).reshape(n_rows, width)
                red = [k for k in ks if "reduce_kernel" in k[0]]
                bw, bh = compute_block_shape(width, n_rows)
                rec = {"variant": variant, "kind": kind, "B": B, "layer": l, "rows": n_rows, "width": width,
                       "kernels": [short(k[0]) for k in ks], "reduce_block": red[0][2] if red else None,
                       "reduce_grid": red[0][1] if red else None, "emu_block_shape": [bw, bh],
                       "dtype_out": str(y.dtype)}
                rec["block_match"] = bool(red and red[0][2][:2] == [bw, bh])
                recs[(variant, kind, B)] = rec
                w = bits(mod.weight)
                step = max(1, 2048 // (width // 128))          # rows per task
                for r0 in range(0, n_rows, step):
                    r1 = min(n_rows, r0 + step)
                    pending.append(pool.apply_async(emu_task, ((variant, kind, B, width, n_rows, r0, r1, w, eps,
                                                                yb[r0:r1]),)))
            print(f"gpu {variant}: done", flush=True)
            gpu_guard()
    del model
    torch.cuda.empty_cache()
    t0 = time.time()
    for rec in recs.values():
        rec.update(rows_compared=0, rows_bad=0, values_bad=0, examples=[])
    for a in pending:
        r = a.get()
        rec = recs[r["key"]]
        rec["rows_compared"] += r["rows"]
        rec["rows_bad"] += r["bad_rows"]
        rec["values_bad"] += r["bad_vals"]
        rec["examples"] += r["ex"][: max(0, 3 - len(rec["examples"]))]
    print(f"emulator done in {time.time() - t0:.0f} s", flush=True)
    out = list(recs.values())
    json.dump({"env": env_info(), "eps": eps, "results": out}, open(os.path.join(OUT, "results.json"), "w"), indent=0)
    for variant in VARIANTS:
        for kind in ("in", "post", "final", "q", "k"):
            rs = [r for r in out if r["variant"] == variant and r["kind"] == kind]
            print(f"{variant:6s} {kind:5s}: {len(rs)} shapes, rows {sum(r['rows_compared'] for r in rs)}, "
                  f"values {sum(r['rows_compared'] * r['width'] for r in rs)}, rows differing "
                  f"{sum(r['rows_bad'] for r in rs)}, values differing {sum(r['values_bad'] for r in rs)}; "
                  f"shapes differing: {[r['B'] for r in rs if r['rows_bad']]}; block shape differs from the "
                  f"emulator's at B = {[r['B'] for r in rs if not r['block_match']]}", flush=True)
    pool.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
