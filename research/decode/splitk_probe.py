"""How do cuBLAS's split-K kernels (o_proj, down_proj of Qwen3-4B decode) cut K, store the partials and add them?
Crafted inputs, one experiment per output column (x = ones, the pattern in W's row n), on the shapes and batch sizes
where the survey saw split-K.

1. Boundaries. Column n tests position q: W[n, q] = 1, W[n, q+1] = +B, W[n, q+2] = -B, B = 2^40 (far past the adder's
   window). In one chain the 1 is absorbed by B and the result is 0; it survives (result 1) exactly when a chunk starts at
   q + 1, since the chunk holding q then sums to 1 and the one holding the pair to 0.
2. Partials' precision, with the boundaries from 1: chunk 0 sums to 257 (256 + 1), chunk 1 to -256. FP32 partials give 1;
   BF16 partials (257 rounds to 256) give 0.
3. Order of the reduction (3 chunks or more): each permutation of (B, 1, -B) over chunks 0..2, the rest 0; the outputs
   tell serial ascending, descending and pairwise orders apart.

    python splitk_probe.py OUT_DIR GEMM_CHECK_DIR      (one GPU; GEMM_CHECK_DIR: gemm_check.py's, for the M where
                                                    split-K ran; writes OUT_DIR/splitk_probe.json)
"""
import itertools
import json
import os
import sys
import tempfile

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

OUT, GEMM_CHECK_DIR = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SHAPES = {"o_proj": (4096, 2560), "down_proj": (9728, 2560)}
B = 2.0 ** 40


def split_k_ms():
    res = json.load(open(os.path.join(GEMM_CHECK_DIR, "results.json")))["results"]
    out = {op: sorted({r["M"] for r in res if r["op"] == op and r["split_k"]}) for op in SHAPES}
    return out


def traced(fn):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    fd, path = tempfile.mkstemp(suffix=".json", dir=OUT)
    os.close(fd)
    prof.export_chrome_trace(path)
    ev = json.load(open(path))
    os.remove(path)
    ks = sorted((e for e in ev.get("traceEvents", []) if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    return [(e["name"].replace("void ", "").split("<")[0].split("(")[0], e.get("args", {}).get("grid")) for e in ks]


def run(M, K, N, w):
    x = torch.ones(M, 1, K, dtype=torch.bfloat16, device="cuda")
    y = F.linear(x, w)
    torch.cuda.synchronize()
    return y.view(M, N).float().cpu()


def main():
    dev = torch.cuda.get_device_properties(0)
    rec = {"gpu": dev.name, "pci_bus": f"{dev.pci_bus_id:02x}", "torch": torch.__version__,
           "cublas": torch.backends.cuda.preferred_blas_library().name if hasattr(torch.backends.cuda, "preferred_blas_library") else None,
           "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
           "runs": []}
    for op, Ms in split_k_ms().items():
        K, N = SHAPES[op]
        for M in Ms:
            # 1. boundaries
            starts, other_values, kernels = [], set(), None
            for q0 in range(0, K - 2, N):
                w = torch.zeros(N, K, dtype=torch.bfloat16, device="cuda")
                qs = torch.arange(q0, min(q0 + N, K - 2), device="cuda")
                n = torch.arange(len(qs), device="cuda")
                w[n, qs] = 1.0
                w[n, qs + 1] = B
                w[n, qs + 2] = -B
                if kernels is None:
                    x = torch.ones(M, 1, K, dtype=torch.bfloat16, device="cuda")
                    run(M, K, N, w)
                    kernels = traced(lambda: F.linear(x, w))
                y = run(M, K, N, w)[:, : len(qs)]
                assert bool((y == y[0]).all()), "rows differ"
                for j, v in enumerate(y[0].tolist()):
                    if v == 1.0:
                        starts.append(q0 + j + 1)
                    elif v != 0.0:
                        other_values.add((q0 + j, v))
            bounds = [0] + starts + [K]
            chunks = list(zip(bounds, bounds[1:]))
            r = {"op": op, "M": M, "K": K, "kernels": kernels, "chunk_starts": starts, "chunks": chunks,
                 "unexpected": sorted(other_values)[:20]}
            # 2. precision of the partials, 3. order of the reduction
            if len(chunks) >= 2:
                tests = [("precision", {0: [256.0, 1.0], 1: [-256.0]})]
                if len(chunks) >= 3:
                    for perm in itertools.permutations([B, 1.0, -B]):
                        tests.append((f"order {tuple('B' if v == B else '-B' if v == -B else '1' for v in perm)}",
                                      {i: [v] for i, v in enumerate(perm)}))
                w = torch.zeros(N, K, dtype=torch.bfloat16, device="cuda")
                for col, (_, spec) in enumerate(tests):
                    for c, vals in spec.items():
                        for i, v in enumerate(vals):
                            w[col, chunks[c][0] + i] = v
                y = run(M, K, N, w)[0]
                r["tests"] = {name: y[col].item() for col, (name, _) in enumerate(tests)}
            rec["runs"].append(r)
            print(op, M, [k for k, _ in kernels], "grid", [g for _, g in kernels], "chunks", chunks,
                  r.get("tests"), "unexpected" if other_values else "", flush=True)
    json.dump(rec, open(os.path.join(OUT, "splitk_probe.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
