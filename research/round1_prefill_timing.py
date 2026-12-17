"""Round one's time on the prefill, the table in docs/commitments.md (R1): a plain prefill against the prefill with round
one hashed two ways, every key and value row kept and hashed after the forward (the earlier path), and hashed as the
prefill produces them (gpu.commit_round1, the serving path).  Random prompts of 500, 4,096 and 16,000 tokens of
Qwen3-4B; medians of rounds in rotating order (gpu.interleaved), after one warm-up call each.  The protocol's own
`benchmark` phase times the serving path the same way on a run's request (poc.ipynb).

    python research/round1_prefill_timing.py [--rounds 15] [--out FILE]

Run it on an otherwise idle GPU and CPU socket: the 500-token prefill takes milliseconds, and CPU load shows.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from poc import b3gpu, gpu as G  # noqa: E402


class Keep(G.R1Stream):
    """The earlier path's capture: references to the key and value rows FlashAttention read, hashed after the forward."""

    def __init__(self):
        self.k, self.v, self.layer = [], [], 0

    def kv_rows(self, k, v):
        self.k.append(k)
        self.v.append(v)
        self.layer += 1


def keep_then_hash(model, ids, key):
    cap, out = Keep(), {}
    h = model.model.layers[-1].register_forward_hook(lambda m, a, o: out.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0]))
    token = G._CAP.set(cap)
    try:
        G.forward(model, ids)
    finally:
        h.remove()
        G._CAP.reset(token)
    t = torch.zeros(-(-ids.shape[1] // 256) * 256, dtype=torch.int32, device="cuda")
    b3gpu.Hasher([t, out["h"]] + [x[0] for p in zip(cap.k, cap.v) for x in p], key, check=False).digest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--out")
    a = ap.parse_args()
    tok, model = G.load("Qwen/Qwen3-4B")
    key, res = bytes(range(32)), {"gpu": torch.cuda.get_device_name(0), "rounds": {}, "medians_seconds": {}}
    gen = torch.Generator().manual_seed(0)
    for M in (500, 4096, 16000):
        ids = torch.randint(1000, 100000, (1, M), generator=gen).cuda()
        n = a.rounds if M < 16000 else max(7, a.rounds // 2)
        fns = {"plain": lambda: G.forward(model, ids), "keep, then hash": lambda: keep_then_hash(model, ids, key),
               "hashed as produced": lambda: G.commit_round1(model, ids, key)}
        t = G.interleaved(fns, n)
        med = {k: sorted(v)[len(v) // 2] for k, v in t.items()}
        res["rounds"][M], res["medians_seconds"][M] = n, med
        print(f"{M} tokens, {n} rounds: " + "; ".join(f"{k} {1e3 * v:.2f} ms ({100 * (v / med['plain'] - 1):+.1f}%)"
                                                     for k, v in med.items()), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
