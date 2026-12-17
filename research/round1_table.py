"""Round one's cost on the serving path, per request: a plain prefill against the prefill with round one end to end
(gpu.time_round1, the timing of the protocol's `benchmark` phase: medians of rounds in rotating order after a warm-up
call each), the round-one data, the hash kernels alone (CUDA events around each launch), and T, the client's
commitment of the token ids (poc/tokens.py, on the CPU).  Qwen3-4B, random prompts of 500, 8,000 and 16,000 tokens,
and a 2,000-token request reading the KV cache of an earlier 20,000-token request (that request with its own round
one, R0, and keeping its cache).  research/decode/round1_timing.py does the same for generated batches.

    python research/round1_table.py [--rounds 15] [--out FILE]

Run it on an otherwise idle GPU and CPU socket: the 500-token prefill takes milliseconds, and CPU load shows.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from poc import gpu as G, tokens as TK  # noqa: E402


def t_seconds(ids, n=15):
    """T's time for these ids on the CPU: the median of n after a warm-up."""
    ids, key = ids.reshape(-1).tolist(), TK.fresh_key()
    TK.commit(ids, key)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        TK.commit(ids, key)
        ts.append(time.perf_counter() - t0)
    return sorted(ts)[n // 2]


def row(name, r, ids):
    r = {k: v for k, v in r.items() if k != "timings_seconds"} | {"request": name, "T_seconds": t_seconds(ids)}
    p, s = r["forward_seconds"], r["serve_seconds"]
    print(f"{name}: plain {1e3 * p:.2f} ms; with round one {1e3 * s:.2f} ms ({1e3 * (s - p):+.2f} ms, {100 * (s / p - 1):+.2f}%); "
          f"{r['data_bytes'] / 1e6:,.0f} MB; hash kernels {1e3 * r['hash_gpu_seconds_median']:.2f} ms; T {1e3 * r['T_seconds']:.2f} ms; "
          f"same roots {r['repeat_roots_identical'] and r['bounds_checked_kernel_same_root']}, error flag {r['kernel_error_flag']}", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--out")
    a = ap.parse_args()
    tok, model = G.load("Qwen/Qwen3-4B")
    key, gen = bytes(range(32)), torch.Generator().manual_seed(0)
    res = {"gpu": torch.cuda.get_device_name(0), "rows": []}
    prompt = lambda n: torch.randint(1000, 100000, (1, n), generator=gen).cuda()
    for M in (500, 8000, 16000):
        ids = prompt(M)
        res["rows"].append(row(f"{M:,} tokens", G.time_round1(model, ids, key, n=a.rounds), ids))
    C, N = 20000, 2000
    ctx, ids = prompt(C), prompt(N)
    res["rows"].append(row(f"the earlier {C:,}-token request", G.time_round1(model, ctx, bytes(range(1, 33)), n=a.rounds, keep_cache=True), ctx))
    past = G.prefill_cache(model, ctx)
    res["rows"].append(row(f"{N:,} new tokens on a {C:,}-token cache", G.time_round1(model, ids, key, n=a.rounds, past=past, kv_from=C), ids))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
