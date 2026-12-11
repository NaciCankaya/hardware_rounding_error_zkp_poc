"""The checker's negative control: a copy of a capture with 5 output bits flipped (one BF16 value each: q_proj of layer
10, down_proj of layer 63, one FlashAttention output of layer 30 head 7, SiLU of layer 5, the last hidden state), for
token 499.  check.py must then report exactly those elements and the elements that read them, and one attention row.

    python tamper.py CAPTURE_DIR/M500 CAPTURE_DIR/M500_tamper
"""
import json
import os
import shutil
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
shutil.copy(os.path.join(src, "rope.npz"), dst)
info = json.load(open(os.path.join(src, "capture.json")))
rows, r1 = dict(np.load(os.path.join(src, "rows.npz"))), dict(np.load(os.path.join(src, "r1.npz")))
i = info["tokens"].index(499)
flips = [("rows", "q_proj", (i, 10, 0)), ("rows", "down", (i, 63, 5119)), ("rows", "fa2_out", (i, 30, 7, 0)),
         ("rows", "silu", (i, 5, 0)), ("r1", "hidden", (499, 0))]
for where, name, ix in flips:
    (rows if where == "rows" else r1)[name][ix] ^= 1                 # lowest mantissa bit of one BF16 value
np.savez(os.path.join(dst, "rows.npz"), **rows)
np.savez(os.path.join(dst, "r1.npz"), **r1)
info["tampered"] = [[w, n, list(map(int, ix))] for w, n, ix in flips]
json.dump(info, open(os.path.join(dst, "capture.json"), "w"), indent=1)
