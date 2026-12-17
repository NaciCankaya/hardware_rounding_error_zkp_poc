"""Round one's cost in the decode steps alone, without the prompts' prefill.

research/decode/round1_timing.py times whole generate calls: the prompts' prefill, then the decode steps. Here each
batch is generated with N new tokens and with 2 (the prefill, the token it yields and one decode step), plain and
with round one (poc/decode_gpu.serve, no CUDA events), all four in rotating order. In each round, the decode steps
take plain(N) - plain(2) plain and served(N) - served(2) with round one; their difference is round one's cost in
those N - 2 steps: the hidden rows hashed at each step, the argmax check, and the final pass's share for the
generated positions' rows. Medians over the rounds of these paired differences. The served roots at both lengths
are checked against the reference path (poc/decode_gpu._round1: hidden states gathered, then hashed per sequence).

    python research/decode/decode_only_timing.py OUT.json ROUNDS B:N [B:N ...]      e.g. 11 4:24 4:256 64:24 64:256

Prompts as in round1_timing.py: consecutive passages of data/moby_dick.txt, 500 + (1500 b mod 3100) tokens for
sequence b.
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402
from poc import b3commit as BC  # noqa: E402
from poc import config  # noqa: E402
from poc import decode_gpu as G  # noqa: E402
from poc.gpu import interleaved  # noqa: E402

BASE = 2
med = lambda v: sorted(v)[len(v) // 2]


def case(model, tok, B, N, rounds):
    lens = [500 + (1500 * b) % 3100 for b in range(B)]
    ids, mask = G.batch(tok, G.prompts(tok, config.path("data/moby_dick.txt"), 20000, lens))
    keys = [BC.key(b"timing", f"R1/{b}") for b in range(B)]
    pad = tok.pad_token_id
    roots, nbytes = {N: [], BASE: []}, {}

    def served(n):
        def run():
            r = G.serve(model, ids, mask, n, keys, pad, timing=False)
            if any(s["kernel_error_flag"] for s in r["sequences"]) or not r["every_token_is_its_logits_argmax"]:
                raise RuntimeError(f"served batch {B}x{n}: kernel error flag or a token that is not its argmax")
            roots[n].append([s["root"] for s in r["sequences"]])
            nbytes[n] = r["data_bytes"]
        return run

    t = interleaved({"plain": lambda: G._generate(model, ids, mask, N, pad), "served": served(N),
                     "plain_2": lambda: G._generate(model, ids, mask, BASE, pad), "served_2": served(BASE)}, rounds)
    plain = [a - b for a, b in zip(t["plain"], t["plain_2"])]
    added = [(s - p) - (s2 - p2) for s, p, s2, p2 in zip(t["served"], t["plain"], t["served_2"], t["plain_2"])]
    reference = {n: G._round1(model, ids, mask, n, keys, pad) for n in (N, BASE)}
    torch.cuda.empty_cache()
    steps = N - BASE
    return {"B": B, "new_tokens": N, "prompt_tokens": sum(lens), "base_new_tokens": BASE, "decode_steps": steps,
            "timing_rounds": rounds, "medians_seconds": {k: med(v) for k, v in t.items()},
            "decode_plain_seconds": med(plain), "decode_added_seconds": med(added),
            "decode_added_fraction": med([a / p for a, p in zip(added, plain)]),
            "plain_seconds_per_step": med(plain) / steps, "added_seconds_per_step": med(added) / steps,
            "whole_generate_added_fraction": med(t["served"]) / med(t["plain"]) - 1,
            "data_bytes": nbytes[N], "data_bytes_at_2": nbytes[BASE],
            "repeat_roots_identical": all(r == roots[n][0] for n in roots for r in roots[n]),
            "roots_match_reference": all(roots[n][0] == reference[n] for n in roots),
            "timings_seconds": t}


def main(out, rounds, cases):
    tok, model = G.load("Qwen/Qwen3-4B")
    res = {"gpu": torch.cuda.get_device_name(), "cases": []}
    for B, N in cases:
        r = case(model, tok, B, N, rounds)
        res["cases"].append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "timings_seconds"}), flush=True)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), [tuple(int(x) for x in c.split(":")) for c in sys.argv[3:]])
