"""CPU: does the emulator predict Qwen3-32B's H100 outputs?  Run on 2026-11-20.

Reads a capture of capture.py (OUT_DIR/M<M>) and, for every captured token, checks with the PoC's own code
(poc/slices.py Token, poc/protocol.py fa2_interiors / r2_getter, poc/emu.py) and Qwen3-32B's dimensions:
  - FlashAttention: every (layer, head) output row of the token, replayed with the emulator, against the
    hardware's (64 x 64 = 4,096 rows per token for Qwen3-32B);
  - every other element kind (embedding, RMSNorm, the seven GEMMs, q/k norm, RoPE, residual adds, SiLU, product,
    final norm, LM head, and FA2's interior steps): a sample of each family's elements, recomputed from their
    inputs with the emulator and compared bit for bit with the hardware's output.
The LM head reads lm_head.weight: Qwen3-32B does not tie it to the embedding (the PoC's W tree assumes Qwen3-4B's
tying, slices.w_groups).  Hardware values only; no commitments, no proofs.

    python check.py CAPTURE_DIR/M<M> [workers]
Writes CAPTURE_DIR/M<M>/check.json."""
import collections
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # the repository
sys.path.insert(0, ROOT)
from poc import protocol as P, slices as S  # noqa: E402
from poc.emu import Emulator  # noqa: E402
from poc.weights import Checkpoint  # noqa: E402

DIMS = {"Qwen/Qwen3-32B": S.Dims(layers=64, hidden=5120, ffn=25600, heads=64, kv_heads=8, head_dim=128, vocab=151936),
        "Qwen/Qwen3-4B": S.Dims()}                  # Qwen3-4B: to test this checker on a run whose elements were proven
DIR = sys.argv[1]
INFO = json.load(open(f"{DIR}/capture.json"))
SAMPLE = {"gemm": 32, "lm_head": 64, "res": 32, "silu": 32, "mul": 32, "rope": 32,
          "fa2_score": 4, "fa2_state": 2, "fa2_soft": 4, "fa2_value": 2}   # random elements per family, plus first and last


def check_token(i):
    t0 = time.time()
    t, M = INFO["tokens"][i], INFO["M"]
    d, E, ck = DIMS[INFO["model"]], Emulator("H100"), Checkpoint(INFO["model"])
    r1 = dict(np.load(f"{DIR}/r1.npz"))
    rows = {k: v[i] for k, v in np.load(f"{DIR}/rows.npz").items()}
    rope = dict(np.load(f"{DIR}/rope.npz"))
    tok = S.Token(d, M, t, rope["cos"][t], rope["sin"][t])
    fa2, fa2_bad = P.fa2_interiors(E, d, t, rows, r1)            # every (layer, head) against the hardware
    t_fa2 = time.time() - t0
    r2 = P.r2_getter(rows, fa2, d, r1, t)
    lm_w = ck.tensor("lm_head.weight" if "lm_head.weight" in ck.map else "model.embed_tokens.weight")   # tied in Qwen3-4B

    def r1get(group):
        if group == "tokens":
            return np.asarray(r1["tokens"]).reshape(-1, 1)
        if group == "hidden":
            return r1["hidden"]
        kind, l, g = group.split("/")
        return r1[kind][int(l), :, int(g)]

    trees = {"W": ck.group, "R1": r1get, "R2": r2}
    aux = {"token_id": int(r1["tokens"][t])}
    rng = np.random.default_rng(1000 + t)
    stats = collections.defaultdict(lambda: [0, 0])                 # kind -> [checked, mismatches]
    bad = []
    for prefix, count, _, _ in tok.families():
        kind = prefix[0]
        k = SAMPLE.get(kind, 10 ** 9)                               # rms, qk_norm, fa2_norm, embed, final_norm: all
        idx = range(count) if count <= k + 2 else sorted(set(rng.integers(0, count, k).tolist() + [0, count - 1]))
        for j in idx:
            s = tok.spec(prefix, j, count)
            v = []
            for tree, group, start, n in tok.inputs(s, aux):
                if kind == "lm_head" and tree == "W":
                    arr = lm_w                                       # untied LM head
                else:
                    arr = trees[tree](group)
                v.append(np.asarray(arr[start:min(start + n, tok.groups[tree][group][0])]))
            got = tok.compute(E, s, v, aux)
            tree, group, leaf, off, n = tok.output(s)
            want = np.asarray(trees[tree](group)[leaf]).reshape(-1)[off:off + n]
            stats[kind][0] += 1
            if got.tobytes() != np.ascontiguousarray(want).tobytes():
                stats[kind][1] += 1
                if len(bad) < 20:
                    bad.append({"spec": [str(x) for x in s], "got": got.view(np.uint8).tolist()[:16],
                                "want": np.ascontiguousarray(want).view(np.uint8).tolist()[:16]})
    out = {"token": t, "fa2_rows": d.layers * d.heads, "fa2_rows_differing": fa2_bad, "fa2_seconds": t_fa2,
           "elements": {k: {"checked": c, "mismatches": b} for k, (c, b) in sorted(stats.items())},
           "first_mismatches": bad, "seconds": time.time() - t0}
    print(json.dumps({k: out[k] for k in ("token", "fa2_rows_differing", "seconds")}),
          "mismatches:", sum(b for _, b in stats.values()), "of", sum(c for c, _ in stats.values()), flush=True)
    return out


if __name__ == "__main__":
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else len(INFO["tokens"])
    t0 = time.time()
    with mp.get_context("fork").Pool(min(workers, len(INFO["tokens"]))) as pool:
        res = pool.map(check_token, range(len(INFO["tokens"])), chunksize=1)
    tot = collections.defaultdict(lambda: [0, 0])
    for r in res:
        for k, e in r["elements"].items():
            tot[k][0] += e["checked"]
            tot[k][1] += e["mismatches"]
    summary = {"M": INFO["M"], "tokens": INFO["tokens"], "kernels": INFO["kernels"],
               "fa2_rows": sum(r["fa2_rows"] for r in res), "fa2_rows_differing": sum(r["fa2_rows_differing"] for r in res),
               "elements": {k: {"checked": c, "mismatches": b} for k, (c, b) in sorted(tot.items())},
               "per_token": res, "seconds": time.time() - t0}
    json.dump(summary, open(f"{DIR}/check.json", "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("M", "fa2_rows", "fa2_rows_differing", "elements", "seconds")}, indent=1))
