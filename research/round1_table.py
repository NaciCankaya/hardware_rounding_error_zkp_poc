"""Round one's cost on the serving path, per request: a plain prefill against the prefill with round one end to end
(gpu.time_round1, the timing of the protocol's `benchmark` phase: medians of rounds in rotating order after a warm-up
call each), the round-one data, the hash kernels alone (CUDA events around each launch), and T, the client's
commitment of the token ids (poc/tokens.py, on the CPU).  Qwen3-4B, random prompts of 500, 8,000 and 16,000 tokens,
and a 2,000-token request reading the KV cache of an earlier 20,000-token request (that request with its own round
one, R0, and keeping its cache).  --chunked: a 32,000-token request prefilled in one forward, and in chunks of 8,000
and of 4,000 tokens as serving engines do, each chunk reading the cache of those before it and committing its own
positions (as the 2,000 new tokens do), timed whole.  research/decode/round1_timing.py does the same for generated
batches.

    python research/round1_table.py [--rounds 15] [--chunked] [--out FILE]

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


def chunked(model, ids, size, rounds):
    """The request prefilled in chunks of `size` tokens, each reading the cache of those before (plain), and each
    also committing its own positions' round one (served; one root per chunk): medians of the whole request, the
    hash kernels summed over the chunks from separate runs with CUDA events."""
    M = ids.shape[1]
    keys = [bytes([k]) * 32 for k in range(1, M // size + 2)]

    def run(commit, stats=None, check=False):
        past, roots, err, nbytes, gpu = None, [], 0, 0, 0.0
        for c, s in enumerate(range(0, M, size)):
            part, kept, st = ids[:, s:s + size], ({} if past is None else None), ({} if stats else None)
            if commit:
                root, e, n = G.commit_round1(model, part, keys[c], past=past, kv_from=s, keep_cache=kept, grow=True, stats=st,
                                             check=check)
                roots.append(root)
                err, nbytes, gpu = err | e, nbytes + n, gpu + (st["hash_gpu_seconds"] if st is not None else 0)
            else:
                k = G.forward(model, part, past, keep_cache=past is None, grow=True)
                kept = {"past": k} if past is None else None
            if past is None:
                past = kept["past"]
        return roots, err, nbytes, gpu

    timed = G.interleaved({"plain": lambda: run(False), "serve": lambda: run(True)}, rounds)
    med = {k: sorted(v)[len(v) // 2] for k, v in timed.items()}
    runs = [run(True, stats=True) for _ in range(3)]
    checked = run(True, check=True)
    gpu = sorted(r[3] for r in runs)[1]
    return {"chunk_tokens": size, "chunks": -(-M // size), "forward_seconds": med["plain"], "serve_seconds": med["serve"],
            "timing_rounds": rounds, "data_bytes": runs[0][2], "hash_gpu_seconds_median": gpu,
            "kernel_error_flag": max(r[1] for r in runs + [checked]), "repeat_roots_identical": all(r[0] == runs[0][0] for r in runs),
            "bounds_checked_kernel_same_root": checked[0] == runs[0][0], "chunk_roots_distinct": len(set(runs[0][0])) == len(runs[0][0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--chunked", action="store_true", help="only the 32,000-token request, whole and in chunks")
    ap.add_argument("--out")
    a = ap.parse_args()
    tok, model = G.load("Qwen/Qwen3-4B")
    key, gen = bytes(range(32)), torch.Generator().manual_seed(0)
    res = {"gpu": torch.cuda.get_device_name(0), "rows": []}
    prompt = lambda n: torch.randint(1000, 100000, (1, n), generator=gen).cuda()
    if a.chunked:
        ids = prompt(32000)
        res["rows"].append(row("32,000 tokens in one forward", G.time_round1(model, ids, key, n=a.rounds), ids))
        for size in (8000, 4000):
            res["rows"].append(row(f"32,000 tokens in chunks of {size:,}", chunked(model, ids, size, a.rounds), ids))
        if a.out:
            with open(a.out, "w") as f:
                json.dump(res, f, indent=1)
        return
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
