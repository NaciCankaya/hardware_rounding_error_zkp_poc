"""Round one's estimated relative cost in vLLM: the hash kernels' GPU time (a cost model from measured numbers) over
vLLM's measured time for the same batch (research/vllm_overhead/vllm_speed.py).

The hash side, per batch of B prompts of L tokens generating N tokens each (positions per sequence m = L + N - 1),
round one laid out as now (token ids, last-layer hidden states, every layer's keys and values; poc/r1.py) and hashed
as Qwen3-4B's decode does it (b3gpu.DecodeStream):
    the prompt's hidden rows when its forward ends, one small kernel per generated token for that token's hidden
    row, and a final pass over the token ids and every layer's keys and values when generation ends.
    time = 2 launches x FIXED + bulk bytes / RATE + (N - 1) x PER_TOKEN
With the model split over two GPUs (tensor parallelism), each holds half of each layer's key/value heads and hashes
them; one of them also hashes the hidden rows: that one's time is counted.

Constants: the slowest of each measured on an H100 NVL with research/vllm_overhead/hash_speed.py (13 Dec 2026;
batches of 4 x 1,851, 64 x 2,000 and 256 x 500 prompt tokens): the final pass ran at 1.29, 1.42 and 1.40 TB/s and the
per-token kernel took 16.4, 16.8 and 18.6 us.  FIXED: a launch's own cost (docs/commitments.md, R1: about 30 us).
Assumed, not measured: Qwen3-32B's layout hashes at the same rate per byte (BLAKE3's work is per byte; the decode
kernel is written for Qwen3-4B only), and its per-token kernel (10 KiB per sequence instead of 5) takes the same
time (it is bound by latency, not size).  The kernels run in line on the serving GPU and add no CPU work (as inside
vLLM's CUDA graphs); the estimate leaves out any CPU cost of a real integration.

    python research/vllm_overhead/estimate.py OUT.json RUN.json [RUN.json ...]
"""
import json
import sys

RATE = 1.29e12            # bytes/s, final pass, slowest measured
PER_TOKEN = 18.6e-6       # s, the small kernel per generated token, slowest measured
FIXED = 30e-6             # s per launch
SHAPE = {"Qwen/Qwen3-4B": dict(layers=36, hidden=2560), "Qwen/Qwen3-32B": dict(layers=64, hidden=5120)}
KV_HEADS, HEAD_DIM = 8, 128


def hash_seconds(model, tp, B, L, N):
    d = SHAPE[model]
    m = L + N - 1
    kv = d["layers"] * 2 * KV_HEADS * HEAD_DIM * 2 // tp            # bytes per position on one GPU
    bulk = B * L * 2 * d["hidden"] + B * m * kv + B * 4 * (m + 1)    # prompt hidden rows, keys/values, token ids
    return 2 * FIXED + bulk / RATE + (N - 1) * PER_TOKEN


def main(out, runs):
    rows = []
    for path in runs:
        r = json.load(open(path))
        meta, t = r["meta"], {(x["B"], x["L"], x["N"]): x.get("seconds") for x in r["runs"]}
        model, tp = meta["model"], meta["tensor_parallel"]
        for (B, L, N), sec in sorted(t.items()):
            if N == 1 or sec is None or t.get((B, L, 1)) is None:
                continue
            T1, Tn = t[(B, L, 1)], sec
            step = (Tn - T1) / (N - 1)
            h1, hn = hash_seconds(model, tp, B, L, 1), hash_seconds(model, tp, B, L, N)
            rows.append({"model": model, "gpus": tp, "B": B, "L": L, "N": N, "prefill_seconds": T1,
                         "decode_step_seconds": step, "request_seconds": Tn, "hash_seconds": hn,
                         "prefill_only_fraction": h1 / T1, "decode_step_fraction": PER_TOKEN / step,
                         "request_fraction": hn / Tn})
    with open(out, "w") as f:
        json.dump({"constants": {"rate_bytes_per_second": RATE, "per_token_seconds": PER_TOKEN,
                                 "fixed_seconds_per_launch": FIXED}, "rows": rows}, f, indent=1)
    print("| Model | GPUs | Batch | Prompt tokens | Prefill | Decode step | Whole batch, 256 new tokens | Hash (est.) "
          "| Share of prefill | Share of a decode step | Share of the whole batch |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for x in rows:
        print(f"| {x['model'].split('/')[1]} | {x['gpus']} | {x['B']} | {x['L']:,} | {1e3 * x['prefill_seconds']:,.0f} ms "
              f"| {1e3 * x['decode_step_seconds']:.1f} ms | {x['request_seconds']:.2f} s | {1e3 * x['hash_seconds']:.1f} ms "
              f"| {100 * x['prefill_only_fraction']:.2f}% | {100 * x['decode_step_fraction']:.2f}% "
              f"| {100 * x['request_fraction']:.2f}% |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
