# Results (measured)

Round one's cost while serving, the prefill runs with honest and cheating provers, long contexts, and Qwen3-32B.
Decode's runs are in [Decode](decode.md), the proofs' own costs in [Zero-knowledge proofs](zero-knowledge-proofs.md).

## Round one's cost per request

The serving path as served against the plain prefill or generate,
on one H100 NVL (17 December 2026), Qwen3-4B with HF transformers and FlashAttention, one request or
batch at a time. Medians of 15 rounds (prefill) and 9 (decode) in rotating order; prefill on random
prompts, decode on passages of `data/moby_dick.txt` of 520 to 3,600 tokens per prompt
(`research/round1_table.py`, with `--chunked` for the 32,000-token request;
`research/decode/round1_timing.py`; results in `research/round1_results/`).

| Request | Plain | With round one | Round-one data | Hash kernels alone |
|---|---|---|---|---|
| 500 tokens | 26.60 ms | 27.71 ms (+1.1 ms, +4.2%) | 76 MB | 0.22 ms |
| 8,000 tokens | 295.3 ms | 297.7 ms (+2.4 ms, +0.8%) | 1.22 GB | 1.73 ms |
| 16,000 tokens | 718.8 ms | 722.2 ms (+3.4 ms, +0.5%) | 2.44 GB | 3.42 ms |
| 20,000 tokens, keeping its cache for a later request | 998.3 ms | 1,001.1 ms (+2.8 ms, +0.3%) | 3.05 GB | 4.04 ms |
| 2,000 new tokens on that 20,000-token cache | 166.2 ms | 166.9 ms (+0.7 ms, +0.4%) | 305 MB | 1.24 ms |
| 32,000 tokens in one forward | 1,985 ms | 1,990 ms (+4.5 ms, +0.23%) | 4.88 GB | 5.62 ms |
| 32,000 tokens in 4 chunks of 8,000 | 2,095 ms | 2,102 ms (+7.2 ms, +0.35%) | 4.88 GB | 7.71 ms |
| 32,000 tokens in 8 chunks of 4,000 | 2,192 ms | 2,204 ms (+11.2 ms, +0.51%) | 4.88 GB | 10.43 ms |
| Generate: 4 prompts (7,900 tokens), 24 new tokens each | 1.34 s | 1.35 s (+0.48%) | 1.2 GB | 2.4 ms |
| Generate: 4 prompts, 256 new tokens each | 11.01 s | 11.07 s (+0.48%) | 1.4 GB | 15.9 ms |
| Generate: 64 prompts (126,500 tokens), 24 new tokens each | 9.30 s | 9.31 s (+0.13%) | 19.5 GB | 15.6 ms |
| Generate: 64 prompts, 256 new tokens each |

The generate rows include the prompts' prefill. **Decode steps alone**
(`research/decode/decode_only_timing.py`): each batch generated with all its new tokens and with 2,
plain and with round one, in rotating order; in each round the difference between the two lengths
is the decode steps alone, plain and with round one. Medians of 21 rounds (11 for the last row), the
served roots checked against the reference path at both lengths. The data are the generated
positions' rows.

| Decode steps | Plain | With round one | Round-one data | Per step: plain, added |
|---|---|---|---|---|
| 22 steps of 4 sequences after 7,900 prompt tokens | 907.4 ms | 911.3 ms (+3.8 ms, +0.42%) | 13.4 MB | 41.2 ms, 0.17 ms |
| 254 steps of 4 sequences | 10.51 s | 10.54 s (+31 ms, +0.29%) | 155 MB | 41.4 ms, 0.12 ms |
| 22 steps of 64 sequences after 126,500 prompt tokens | 2.570 s | 2.590 s (+20 ms, +0.78%) | 215 MB | 116.8 ms, 0.92 ms |
| 254 steps of 64 sequences | 30.76 s | 30.85 s (+84 ms, +0.27%) | 2.48 GB | 121.1 ms, 0.33 ms |

The 4-sequence rows ran on a second H100 NVL of the same node. The 22 steps of 64 sequences gave
+20, +21 and +28 ms in three runs on two GPUs; the table has the run on the GPU of the other
64-sequence row. Their added time per step is higher than over 254 steps; why was not examined. 37.56 s | 37.65 s (+0.24%) | 21.8 GB | 22.2 ms |

Beyond its kernels, round one costs CPU time per request and per launch, about 1 ms at 500 tokens,
which is why short requests show the largest share. Serving engines prefill a long request in chunks
of a few thousand tokens; each chunk here reads the cache of those before it and commits its own
positions as its forward produces them, one root per chunk, as the 2,000 new tokens on a cache do. A
chunk adds about 1.4 ms, so 4,000-token chunks cost +0.5% where the request in one forward costs
+0.23%. At 8,000 tokens the added time moved between 1.3
and 2.4 ms (+0.45% to +0.8%) across runs that day. Serving also computes T on the CPU, 0.07 ms at 500
tokens to 1.1 ms at 20,000, outside these times. The November figures in
[Prefill runs](#prefill-runs-h100-sxm-november) come from an H100 SXM, whose prefill is about a quarter faster at
8,000 and 16,000 tokens, and from the earlier path.

Concurrent requests' prefill chunks in one forward are not measured: the PoC captures round one in a
batched forward for decode only. `research/vllm_overhead/` estimates round one in vLLM 0.28.1, which
prefills in chunks of up to 16,384 tokens per forward alongside up to 256 concurrent requests: from
vLLM's measured times and the hash kernels' measured speed, round one would take 0.4–0.5% of a whole
batch's time for Qwen3-4B, 0.1% for Qwen3-32B on one GPU and 0.12–0.15% on two. The estimate counts
GPU time only, about 30 µs per launch. On HF, round one also costs about 0.9 ms of CPU time per 500-token
prefill beyond its kernels; vLLM prefills 512 tokens of Qwen3-4B in 13 ms, so an integration that paid
that time on the critical path would add about 7% there. A separate vLLM worker that commits every
token's keys, values and hidden output at each step measured it in serving: Qwen3-32B FP8 on one
H100 NVL, chunked prefill at 8,192 tokens per step, 64 and 48 concurrent requests. Committing the tokens
it computed took 0.21% of prefill's serving time and 0.42–0.46% of decode's, its CPU work included
(0.25 ms per prefill step, 0.07 ms per decode step); [`research/vllm_overhead/`](../research/vllm_overhead/README.md#measured-inside-a-vllm-worker)
has the figures.

Until these measurements the `benchmark` phase and decode's timing ran the serving path with CUDA
events around every hash launch inside the timed rounds. The events cost 0.2 ms at 500 tokens and
0.8 ms at 8,000, and 0.2 percentage points of decode's generate; the notebook's +5.3% includes them.
Both now time the path as served and take the kernels' time from separate runs.

## Prefill runs (H100 SXM, November)

The runs in this section and in [Scaling up](#scaling-up) were made in November on an H100 80GB HBM3
(SXM), before every element had a zero-knowledge proof and before round one was hashed as the prefill produces it.
Their verdicts and the emulator's matches stand; their proving and verifying times are the plaintext reference's,
and their round-one costs are the earlier path's. Current figures: `poc.ipynb` on an H100 NVL (all 2,061 sampled
elements of the honest run proven in zero knowledge) and, for round one,
[Round one's cost per request](#round-ones-cost-per-request) (+4.2% of a 500-token prefill).

Runs `runs/b3_smoke500`, `runs/b3_smoke500_cheat` and `runs/b3_smoke8000`. Serving-path times are
medians of 15 rounds, interleaved in rotating order; the hash alone is timed with CUDA events. The
CPU times (round two, prove, verify) are from one job at a time on the node. These runs predate the
`benchmark` phase: their serve job ran the timing rounds itself. Serving is now one committed
prefill and nothing else, and the timing is its own phase (`python -m poc.cli benchmark RUN`).

Runs served before round one recorded the W root (most runs in `runs/` before the notebooks') are
verified against the W root in `runs/weights_qwen3_4b/root.json`; the verdict says so
(`weights_root_recorded_at_round_one: false`). That root was made anew on 2026-12-12 (a new key, on
another machine), so those runs, proven against the earlier one (`c02b…`), verify only against it.

| | 500 tokens | 8,000 tokens |
|---|---|---|
| Kernels inside the emulator's domain | yes | yes |
| Replay reproduces the round-one root (CPU rebuild = GPU hash) | yes | yes |
| Emulator FA2 replay vs hardware, challenged tokens | 0 of 2,304 heads differ | 0 of 2,304 heads differ |
| Proofs checked / failed, honest prover | 1,898 / 0 | 2,802 / 0 |
| Plain prefill | 25.97 ms | 230.4 ms |
| Prefill + round-one commitment, end to end | 26.57 ms (+0.60 ms, +2.3%) | 231.0 ms (within noise) |
| Round-one data, hashed in place on the GPU | 76 MB | 1.22 GB |
| Keyed BLAKE3 alone (GPU) | 0.20 ms (0.38 TB/s) | 0.78 ms (1.57 TB/s) |
| R1 tree rebuilt on the CPU (prover, after the challenge) | 0.67 s | 3.7 s |
| Round two per challenged token: data / BLAKE3 chunks | 14–19 MB / 16–22k | 134–207 MB / 133–205k |
| Round two per challenged token: FA2 replay / hashing (CPU) | 1.4–1.6 s / 0.2–0.3 s | 14–20 s / 0.5–0.6 s |
| Proving, placeholder (CPU) | 1.3 s | 9.8 s (501 FA2 rows recomputed) |
| Verification of all proofs (CPU) | 4.3 s | 5.8 s |

Dishonest prover (one flipped bit, consistent downstream, element forced into the sample): rejected,
with exactly that element failing out of 1,961.

Hidden-prefix prover (`cheat_prefix`: 46 tokens of hidden instructions replace positions 0–45 of the
declared 500; round one commits the declared token ids; the last-layer state differs from the honest
run at all 500 positions):

| Run | Verdict |
|---|---|
| `runs/prefix_current`: current protocol, replaced token 20 forced into the challenge | **accepted**, 1,952 proofs, 0 failed (token 20's lookup sampled with probability 2.3·10⁻⁷, not drawn) |
| `runs/prefix_layer0`: 30 layer-0 spot checks, nothing forced | **rejected**: the one check that fell in the prefix (token 6) fails, 1,023 of 1,024 key and 1,024 of 1,024 value entries differ; every element proof passes |
| `runs/honest_layer0`: honest prover, same 30 spot checks | **accepted**, 30 of 30 checks pass |

**Without the KV commitment** (`r1_kv: false`): round one commits only the token ids and last-layer
states (2.6 MB instead of 76 MB at 500 tokens), and a challenged token's key/value history is
committed in round two, after the token challenge. A prefix prover can then show each challenged token
its own history (`cheat_prefix` mode `per_challenge`): the declared text's run to a token inside the
prefix, the hidden-prompt run to the others. Both columns are honest computations of real sequences
and contain no false element. Same 46-token prefix, combined weighting, and the same forced checks in
all three runs: tokens 20 (inside the prefix) and 259 challenged, their embedding lookups forced.

| Run | Round one | Verdict |
|---|---|---|
| `runs/kv_prefix_shared`: one shared history | with KV rows | **rejected**: token 20's embedding lookup fails (1 of 3,696) |
| `runs/nokv_prefix_shared`: one shared history | without | **rejected**: the same lookup fails |
| `runs/nokv_prefix_perchallenge`: a history per challenged token | without | **accepted**: 3,696 proofs, 0 failed |
| `runs/nokv_honest`: honest | without | **accepted**: 4,241 proofs |

In the per-challenge run, all 756 key rows and 756 value rows that both challenged tokens read
(36 layers × positions 0–20) differ between the two histories; nothing in that protocol compares
them. The KV commitment is what makes the history one object: a lie in it is then a false element
at a fixed place, found at the sampling rate.

**Round one costs under 1 ms** (measured on the earlier path, which kept the key and value rows and
hashed them after the forward; the current one, hashing as the forward produces them, is compared in
[Commitments](commitments.md)). At 500 tokens the 0.60 ms is: 0.26 ms for keeping references to
the tensors (Python work per layer, visible because a 500-token prefill in eager HF is bound by
kernel launches), 0.20 ms for the hash, and the rest for the hasher's setup and reading back the
root. At 8,000 tokens the difference is below the run-to-run spread of the prefill (±3 ms); the
hash alone is 0.34% of it. The kernel hands each thread 16 chunks (tuned for 50 GB), so a 76 MB
message keeps only about 4,700 threads busy, which is why it reaches 0.38 TB/s at 500 tokens and
1.57 TB/s at 8,000. For comparison, SHA-256 over the same data on one CPU core,
after synchronous copies off the GPU: 101 ms and 1.19 s.

## Scaling up

`runs/scale_16k`: one 16,000-token request. `runs/scale_ctx20k_2k`: a 2,000-token request whose
prefill reads the KV cache of an earlier 20,000-token request (`context_len: 20000`). The earlier
request committed its own round one (R0); the new request commits only its own 2,000 positions (R1),
and a challenged token's attention opens the cached positions' key/value rows from R0.

| | 16,000 tokens | 20,000 cached + 2,000 new |
|---|---|---|
| Kernels inside the emulator's domain | yes | yes, both requests |
| Replay reproduces the round-one roots | yes | yes, R1 and R0; the KV cache equals R0's committed rows bit for bit |
| Emulator FA2 replay vs hardware, challenged tokens | 0 of 2,304 heads differ (contexts 5,310 and 8,301) | 0 of 2,304 (contexts 20,664 and 21,038) |
| Proofs checked / failed, honest prover | 3,809 / 0 | 8,883 / 0 (5,188 openings from R0, 218 from R1) |
| Plain prefill | 552.7 ms | 126.9 ms (the earlier 20,000-token request: 738.6 ms) |
| Prefill + round-one commitment, end to end | 555.6 ms (+0.5%) | 128.0 ms (+0.9%); earlier request 742.4 ms (+0.5%) |
| Round-one data / keyed BLAKE3 alone | 2.44 GB / 1.54 ms (1.58 TB/s) | 305 MB / 0.33 ms (0.92 TB/s); earlier request 3.1 GB / 2.12 ms |
| Sampled elements per challenged token (`phi` 0.1%, work) | 1,722–2,087 | 4,363–4,520 |
| Round two per challenged token: data / BLAKE3 chunks | 263–408 MB / 259–402k | 1.0 GB / 987k–1.0M |
| FA2 replay per challenged token (CPU emulator) | 28–43 s | 111–127 s |
| R2 hashing per challenged token (CPU) | 0.7–0.9 s | 1.7–2.3 s |
| Prove / verify, placeholder on the CPU | 35 s / 7.3 s (1,001 FA2 rows recomputed) | 218 s / 13.8 s (2,103 of 2,304 rows recomputed) |
| Prover's disk after a challenge | 2.47 GB, of which 2.44 GB is the rerun's KV cache | 6.4 GB, of which 6.3 GB is the rerun's KV cache |

The prover's trees for the two challenged tokens take 9 MB (16k) and 21 MB (20k + 2k) of R2, plus
19 MB and 26 MB for R1 and R0; FA2 interiors are not stored; the price is recomputing the touched FA2
rows while proving (at 21k context, almost all of them). What remains is the KV cache of the rerun, written to disk only because the
PoC's phases run as separate jobs (and the 20k context is stored twice, in `r0.npz` and `r1.npz`).

The round-one commitment stays below 1% of the prefill. For the 2,000-token request the hash
alone is 0.26%; the kernel runs at 0.92 TB/s on 305 MB (latency-bound below about 1 GB), and the
prefill time includes HF's DynamicCache concatenating the 20,000 cached rows in every layer. What
grows with the context is the prover's work after a challenge: the FA2 replay (Python emulator, one
query row per head and layer) and round two scale linearly with the challenged token's context.

## A larger model: Qwen3-32B

A run's model is a setting (`init(..., model=...)`): its shapes come from the model's `config.json`
(`weights.model_dims`, stored in the run's config as `dims`), and a model whose LM head is not tied to
the embedding commits it as one more weight tensor, `lm_head.w`, which the LM head's elements open
(`Dims.tied`, in `poc/slices.py` and `zk/src/poc.rs`). Qwen3-4B's runs are unchanged.

- **The emulator holds for Qwen3-32B** (64 layers, hidden 5,120, MLP 25,600, 64 query heads): every
  element kind recomputed from the H100's own inputs, 0 mismatches in 1,531,351 elements and 61,440
  FlashAttention rows at 500 and 16,000 tokens (cuBLAS nvjet GEMMs, no split-K). A control with 5
  flipped bits is caught exactly where expected.
- **Real proofs, verified**: 8 runs at 500, 4,000 and 16,000 tokens (bound 1%, 0.1% and 0.01% at 90%
  confidence, 0.1% at 70%), 2 challenged tokens each. At 0.1% and 90%: 2.0–2.6 core-hours per
  challenged token (0.035–0.046 hours of a 56-core Xeon Platinum 8480CL), 0.015–0.017 CPU-s per BLAKE3
  compression.
- **The cost model, fitted on Qwen3-4B alone**, predicted each run's compressions before proving
  within 0.6–3.0% (9% at 1%). Details, the measured CPU costs of both models and the figures:
  [`research/proving_cost/`](../research/proving_cost/README.md).
- **Memory**: the weights take 65.5 GB of the H100's 80; the serving step ran at 16,000 tokens, when it
  still kept every layer's key and value rows on the GPU until a hash at the end. It now hashes them
  layer by layer ([R1](commitments.md)), so they cost no memory beyond the forward's own.
