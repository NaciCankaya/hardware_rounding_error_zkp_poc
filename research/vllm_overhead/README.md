# Round one's cost in a production serving engine (vLLM), estimated

The PoC measures round one's cost against HuggingFace transformers' `generate`, which is slow. Qwen3-4B's decode
step takes about 43 ms there at batch 4, against about 4 ms in vLLM. The same hashing is a larger share of a faster
engine's time. This folder estimates that share for vLLM, for Qwen3-4B and Qwen3-32B, on an H100 NVL.

## Method

- **Measured: vLLM's time** (`vllm_speed.py`) for batches of B prompts of L tokens, generating 1 or 256 tokens
  each. vLLM 0.28.1 runs its offline engine with CUDA graphs on (its default), chunked prefill and 16,384 tokens per
  forward. Prefix caching is off and every run gets new random prompts, so no run reuses earlier work. Decoding is
  greedy, with no end-of-sequence stop and no detokenization. Each figure is the median of 3 runs after a warm-up.
  - A run with 1 new token gives the prefill time. Its difference to 256 new tokens, divided by 255, gives one
    decode step.
  - A batch whose keys and values don't all fit in vLLM's cache at once is skipped: it would measure queueing.
- **Measured: the hash kernels' speed** (`hash_speed.py`, Qwen3-4B's decode hashing in `poc/decode_hash.cu`):
  - the final pass over token ids, keys and values ran at 1.29 to 1.42 TB/s;
  - the small kernel per generated token took 16.4 to 18.6 µs;
  - a launch costs about 30 µs ([`docs/commitments.md`](../../docs/commitments.md), R1).
- **Estimated: the hash time for each batch** (`estimate.py`), from the slowest of those numbers. Round one keeps
  its current layout and is hashed as Qwen3-4B's decode does it: the prompt's hidden rows when its forward ends,
  one small kernel per generated token, and a final pass over the token ids and every layer's keys and values.
  With the model split over two GPUs, each GPU hashes its half of the key/value heads, and one of them also hashes
  the hidden rows. The table counts that GPU's time.

Committed per position: 149 KiB for Qwen3-4B (5 KiB hidden state, 144 KiB keys and values over 36 layers); 266 KiB
for Qwen3-32B (10 KiB, 256 KiB over 64 layers).

## Results

| Model | GPUs | Batch | Prompt tokens | Prefill | Decode step | Whole batch, 256 new tokens | Hash (est.) | Share of prefill | Share of a decode step | Share of the whole batch |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 1 | 1 | 512 | 13 ms | 4.0 ms | 1.04 s | 4.9 ms | 0.93% | 0.46% | 0.47% |
| Qwen3-4B | 1 | 1 | 2,048 | 43 ms | 4.1 ms | 1.09 s | 5.1 ms | 0.70% | 0.45% | 0.46% |
| Qwen3-4B | 1 | 8 | 512 | 85 ms | 4.3 ms | 1.17 s | 5.5 ms | 0.64% | 0.44% | 0.47% |
| Qwen3-4B | 1 | 8 | 2,048 | 325 ms | 4.8 ms | 1.54 s | 7.0 ms | 0.61% | 0.39% | 0.45% |
| Qwen3-4B | 1 | 64 | 512 | 642 ms | 6.7 ms | 2.35 s | 10.5 ms | 0.61% | 0.28% | 0.45% |
| Qwen3-4B | 1 | 64 | 2,048 | 2,692 ms | 12.4 ms | 5.84 s | 22.2 ms | 0.58% | 0.15% | 0.38% |
| Qwen3-4B | 1 | 256 | 512 | 2,597 ms | 17.7 ms | 7.12 s | 27.8 ms | 0.60% | 0.10% | 0.39% |
| Qwen3-32B | 1 | 1 | 512 | 86 ms | 21.7 ms | 5.62 s | 5.0 ms | 0.20% | 0.09% | 0.09% |
| Qwen3-32B | 1 | 1 | 2,048 | 320 ms | 21.9 ms | 5.91 s | 5.3 ms | 0.15% | 0.08% | 0.09% |
| Qwen3-32B | 1 | 8 | 512 | 630 ms | 22.5 ms | 6.36 s | 6.1 ms | 0.15% | 0.08% | 0.10% |
| Qwen3-32B | 1 | 8 | 2,048 | 2,529 ms | 23.5 ms | 8.52 s | 8.7 ms | 0.14% | 0.08% | 0.10% |
| Qwen3-32B | 1 | 64 | 512 | 4,961 ms | 29.9 ms | 12.58 s | 15.0 ms | 0.14% | 0.06% | 0.12% |
| Qwen3-32B | 2 | 1 | 512 | 49 ms | 12.5 ms | 3.25 s | 4.9 ms | 0.24% | 0.15% | 0.15% |
| Qwen3-32B | 2 | 1 | 2,048 | 181 ms | 12.7 ms | 3.42 s | 5.1 ms | 0.16% | 0.15% | 0.15% |
| Qwen3-32B | 2 | 8 | 512 | 363 ms | 13.1 ms | 3.70 s | 5.5 ms | 0.14% | 0.14% | 0.15% |
| Qwen3-32B | 2 | 8 | 2,048 | 1,458 ms | 13.5 ms | 4.90 s | 6.8 ms | 0.13% | 0.14% | 0.14% |
| Qwen3-32B | 2 | 64 | 512 | 2,794 ms | 17.3 ms | 7.20 s | 10.1 ms | 0.13% | 0.11% | 0.14% |
| Qwen3-32B | 2 | 64 | 2,048 | 11,381 ms | 22.8 ms | 17.19 s | 20.8 ms | 0.13% | 0.08% | 0.12% |
| Qwen3-32B | 2 | 256 | 512 | 11,052 ms | 40.1 ms | 21.28 s | 25.8 ms | 0.13% | 0.05% | 0.12% |

Round one's estimated share of a whole batch:

| Model | GPUs | Share |
|---|---|---|
| Qwen3-4B | 1 | 0.4–0.5% |
| Qwen3-32B | 1 | 0.1% |
| Qwen3-32B | 2 | 0.12–0.15% |

The larger model computes about 8 times as much per position (about 65 against 8 GFLOP) but commits only 1.8 times
as many bytes.

**Small batches.** The per-token kernel takes most of the hash time: 4.7 of 5.0 ms for one Qwen3-32B sequence. Its
time is set by latency, not by how much it hashes. Running it beside the forward on a second CUDA stream could hide
most of it. This was not tried.

**Skipped batches.** Their keys and values don't fit in vLLM's cache at once. Qwen3-32B on one GPU has room for
76,624 positions next to its 65.5 GB of weights. On two GPUs it has room for 422,960.

## Measured inside a vLLM worker

A separate vLLM serving worker, not part of this repository, commits every token while it serves: per token, keyed
BLAKE3 over its FP8 keys and values (128 KiB for Qwen3-32B) and its hidden output, written as the token's record,
then one hash over all records (12 MiB) per step. Its runs on 17 December 2026 used one H100 NVL at 400 W, Qwen3-32B FP8 with an FP8 cache, vLLM
`0.28.1rc1.dev472+gd9105ea80`, chunked prefill at 8,192 tokens per step, 64 requests in prefill and 48 in decode, two
runs each. CUDA events around the commitment calls, read after the worker's own stream synchronization, give their
GPU time; a host timer gives the CPU work that chains each step's commitment. `measured/` keeps only these timing
fields and each run's setup; `in_engine.py` computes the shares below.

| Share of serving time | Prefill (60 steps, 488,159 tokens) | Decode (2,811 steps, 50,801 tokens) |
|---|---|---|
| Records of the tokens computed, GPU | 0.175–0.176% | 0.124–0.127% |
| Hash over all records each step, GPU | 0.006% | 0.136–0.138% |
| CPU chain per step | 0.025–0.027% | 0.155–0.200% |
| **Computed tokens, all of the above** | **0.21%** | **0.42–0.46%** |
| Records of imported tokens, GPU | 0.221–0.222% (561,152 tokens) | 0.109–0.111% (638,976 tokens) |

The imported tokens' keys and values arrive from another worker and are committed on arrival; round one here has
no such tokens. The hash over all records each step is that worker's design: round one has one tree per request,
finished when the request's forward ends. Prefill's share for the computed tokens, 0.18% on the GPU, lands in the
estimate's range for Qwen3-32B on one GPU (0.14–0.20% of prefill); decode's records, 0.12–0.13%, are above the
estimate's 0.06–0.09% of a decode step. The CPU work stays at 0.25 ms per prefill step of 8,192 tokens and 0.07 ms
per decode step, against about 1 ms per 500-token prefill in the PoC's HuggingFace path.

These are the time spent in the calls over the serving time, not a run without commitment against one with it;
leaving the calls out could change scheduling. The worker also answered its own protocol's checks, four per second,
and that time is in the serving time.

## What the estimate assumes

- **The hash kernels run in line on the serving GPU and add no CPU work**, as they would inside vLLM's CUDA graphs.
  In the PoC's HuggingFace measurements, most of round one's added time was CPU work on each step
  ([`docs/results.md`](../../docs/results.md#round-ones-cost-per-request)).
- **Qwen3-32B hashes at Qwen3-4B's rate per byte**, and its per-token kernel takes the same time. BLAKE3's work is
  per byte, and that kernel is bound by latency. The decode kernel itself is written for Qwen3-4B only.
- **Not built:** reading vLLM's paged key/value cache, hash state per request as requests join and leave the batch,
  and a message layout for generation that stops at an end-of-sequence token. The current layout fixes every
  part's position from the final length. Keeping hidden rows until a request ends would cost about 3.5% more memory:
  5 KiB per position next to 144 KiB of keys and values, so fewer requests at once.
- **Static batches** in vLLM's offline engine, not an online server with arriving requests.
- **FlashInfer's top-k/top-p sampling kernel is switched off** (`VLLM_USE_FLASHINFER_SAMPLER=0`). Greedy decoding
  never calls it; it would need compiling on first use.

## Reproducing

vLLM `0.28.1rc1.dev472+gd9105ea80` (the cu129 wheel from wheels.vllm.ai) with torch 2.13.0+cu129, in its own
environment:

    uv venv VENV --python 3.12
    VIRTUAL_ENV=VENV uv pip install --extra-index-url https://download.pytorch.org/whl/cu129 \
        --index-strategy unsafe-best-match vllm-0.28.1rc1.dev472+gd9105ea80.cu129-cp38-abi3-manylinux_2_28_x86_64.whl

Turn off vLLM's usage reporting and FlashInfer's sampler, then run per model:

    export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0
    R=research/vllm_overhead
    python $R/vllm_speed.py $R/results/qwen3_4b_tp1.json Qwen/Qwen3-4B
    python $R/vllm_speed.py $R/results/qwen3_32b_tp1.json Qwen/Qwen3-32B
    python $R/vllm_speed.py $R/results/qwen3_32b_tp2.json Qwen/Qwen3-32B --tp 2    # two GPUs

In the PoC's environment, on one GPU:

    python $R/hash_speed.py
    python $R/estimate.py $R/results/estimate.json $R/results/qwen3_*_tp*.json

The model revisions are in each result file: Qwen3-4B `1cfa9a72`, Qwen3-32B `9216db57`.
