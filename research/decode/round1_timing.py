"""Round one's cost in serving a generated batch: plain generate against generate + round one (each sequence's
token ids, hidden states and key/value rows gathered from HF's cache into R1's layout and hashed on the GPU),
interleaved, medians (poc/decode_gpu.time_round1).  One GPU.

    python research/decode/round1_timing.py OUT.json B:N [B:N ...]      e.g. 4:24 4:256 64:24

Prompts: consecutive passages of data/moby_dick.txt, of 500 + (1500 b mod 3100) tokens for sequence b (520..3600).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from poc import b3commit as BC  # noqa: E402
from poc import config  # noqa: E402
from poc import decode_gpu as G  # noqa: E402


def main(out, cases):
    tok, model = G.load("Qwen/Qwen3-4B")
    res = []
    for B, N in cases:
        lens = [500 + (1500 * b) % 3100 for b in range(B)]
        ids, mask = G.batch(tok, G.prompts(tok, config.path("data/moby_dick.txt"), 20000, lens))
        keys = [BC.key(b"timing", f"R1/{b}") for b in range(B)]
        r = G.time_round1(model, ids, mask, N, keys, tok.pad_token_id)
        r.update(B=B, new_tokens=N, prompt_tokens=sum(lens))
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "timings_seconds"}), flush=True)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], [tuple(int(x) for x in c.split(":")) for c in sys.argv[2:]])
