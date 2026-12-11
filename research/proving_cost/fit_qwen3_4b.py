"""Fit compressions per batch = A[op] + B[op] x elements, per operation, on the prover's own count for one challenged
Qwen3-4B token with every element kind (data/fit_input_qwen3_4b.json: `poc-zk plan` with one bundle per batch, so
each batch's compressions are known).  Writes data/fit_qwen3_4b.json, which costs.py reads.

    python research/proving_cost/fit_qwen3_4b.py
"""
import collections
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(HERE, "data", "fit_input_qwen3_4b.json")))["batches"]
by_op = collections.defaultdict(list)
for r in rows:
    by_op[r["op"]].append((r["elements"], r["compressions"]))
A, B = {}, {}
print("  op          batches elements        A        B   compressions")
for op, v in sorted(by_op.items(), key=lambda kv: -sum(c for _, c in kv[1])):
    n, c = np.array(v, float).T
    if len(set(n)) > 1:
        B[op], A[op] = np.polyfit(n, c, 1)
        if A[op] < 0 or B[op] < 0:                     # a fit with a negative part: no fixed part
            A[op], B[op] = 0.0, c.sum() / n.sum()
    else:
        A[op], B[op] = 0.0, c.sum() / n.sum()
    print(f"  {op:10s} {len(v):7d} {int(n.sum()):8d} {A[op]:8.0f} {B[op]:8.0f} {int(c.sum()):14d}")
json.dump({"A": {k: float(v) for k, v in A.items()}, "B": {k: float(v) for k, v in B.items()},
           "source": "fit_qwen3_4b.py on data/fit_input_qwen3_4b.json"},
          open(os.path.join(HERE, "data", "fit_qwen3_4b.json"), "w"), indent=1)
