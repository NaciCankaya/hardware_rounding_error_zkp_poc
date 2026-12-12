"""Summarise gemm_check.py's results.json: per projection, non-split-K and split-K pairs, outputs compared, mismatches; per
kernel (non-split-K) whether any output differed.

    python gemm_check_summary.py OUT_DIR
"""
import collections
import json
import os
import sys

R = json.load(open(os.path.join(sys.argv[1], "results.json")))
res = R["results"]
print(f"GPU {R['meta']['gpu']} (bus {R['meta']['pci_bus']}), torch {R['meta']['torch']}\n")
print("| projection | input | non-split-K: (M) pairs | outputs | mismatching | split-K: (M) pairs | outputs | mismatching | pairs with any mismatch |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
for op in dict.fromkeys(r["op"] for r in res):
    for v in ("normal", "wide"):
        rs = [r for r in res if r["op"] == op and r["variant"] == v]
        ns, sk = [r for r in rs if not r["split_k"]], [r for r in rs if r["split_k"]]
        f = lambda xs, k: sum(x[k] for x in xs)
        print(f"| {op} | {v} | {len(ns)} | {f(ns, 'compared'):,} | {f(ns, 'mismatches'):,} | {len(sk)} | {f(sk, 'compared'):,} | "
              f"{f(sk, 'mismatches'):,} | {sum(1 for r in rs if r['mismatches'])} |")
by_kernel = collections.defaultdict(lambda: [0, 0, 0])
for r in res:
    if not r["split_k"]:
        k = "+".join(r["kernels"])
        by_kernel[k][0] += 1
        by_kernel[k][1] += r["compared"]
        by_kernel[k][2] += r["mismatches"]
bad = {k: v for k, v in by_kernel.items() if v[2]}
print(f"\nNon-split-K kernels: {len(by_kernel)}; with any mismatching output: {len(bad)}")
for k, (n, c, m) in sorted(bad.items(), key=lambda kv: -kv[1][2]):
    print(f"  {k}: {n} pairs, {m:,} of {c:,} outputs differ")
ex = [r for r in res if r["mismatches"]][:6]
for r in ex:
    print(f"  example {r['op']} {r['variant']} M={r['M']} {'+'.join(r['kernels'])}: {r['mismatches']} of {r['compared']}; "
          f"(row, col, gpu, emu) {r['examples']}")
