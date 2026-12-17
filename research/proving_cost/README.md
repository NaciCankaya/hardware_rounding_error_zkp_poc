# Proving cost: measured, modelled, and extrapolated

What it costs to prove a challenged token's sampled elements, measured on real proofs of Qwen3-4B and
Qwen3-32B, and a cost model fitted on Qwen3-4B alone that predicts Qwen3-32B's proving work before it
is proven. The figures of the write-up come from here (`plots/`).

## The cost model

A proof's work is dominated by the BLAKE3 compressions of the commitment openings it proves (the
BLAKE3 AIR's quotient and the commitments of its trace), so

    compressions of a batch = A[op] + B[op] × elements          CPU time = K × compressions

- **A, B** per operation: fitted on the prover's own count (`poc-zk plan`, one bundle per batch) for one
  Qwen3-4B token with every element kind (`fit_qwen3_4b.py`, `data/fit_input_qwen3_4b.json`). A
  matrix-multiply row costs about 31 + K/31 compressions for row length K: hashing the opened weights
  (2 bytes per weight, 64 bytes per compression) plus Merkle paths and the input and output openings.
- **Other models** (`costs.py`): the same per-element rules, with each GEMM element's cost rescaled to
  its row length, RMSNorm rows to the hidden size, and log2(weight bytes / Qwen3-4B's) more Merkle-path
  compressions per weight opening. Attention elements are those of the PoC (head dimension 128).
- **Elements per operation**: the PoC's own sampling (`poc/sampling.py`: work-weighted, p = min(1,
  λ × work)) and batching (`poc/zk.py`). The expected number of batches of an operation, whose sampled
  count N is random, is approximated by max(P(N > 0), E[N] / cap). That is a lower bound on the exact
  E[⌈N / cap⌉] = Σⱼ P(N > j × cap). The coefficients were fitted with the approximation. With them held
  fixed, the exact count raises a Qwen3-4B token's predicted compressions by 1.0% at 500 positions,
  1.3% at 8,000 and 0.4% at 32,000 (work weighting, `phi` = 0.1%; computed in an independent review).
- **K**: measured (`measure_prove.py`): CPU time of the prove phase (the proof processes and the Python
  prover, from getrusage, equal to Slurm's TotalCPU) per compression.

## Measured runs

64 Slurm CPUs = 32 cores of a Xeon Platinum 8480CL (two hardware threads each), 16 proofs at a time
on 4 threads each; AVX-512 build, the patched p3-fri (no hangs), the Python prover's thread pools at
1 (`poc/jobs.py`). Two challenged tokens per run. Compressions are the run's (both tokens); samples,
core-hours and CPU-hours are per challenged token. Threshold: the share of a token's computation whose
faking is caught with the stated confidence once that token is challenged. Predicted: compressions the
model predicted from the sampled elements, before proving (`data/predictions/`). Every run verified
and accepted.

| model | context | confidence | threshold | samples per token | compressions, both tokens | predicted | CPU-s per compression | core-h per token | CPU-h per token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-32B | 500 | 90% | 1% | 234 | 300,982 | +9.0% | 0.0139 | 0.29 | 0.0052 |
| Qwen3-32B | 500 | 70% | 0.1% | 1,194 | 1,187,214 | +3.0% | 0.0146 | 1.20 | 0.0214 |
| Qwen3-32B | 500 | 90% | 0.1% | 2,378 | 2,189,952 | +1.6% | 0.0169 | 2.57 | 0.0458 |
| Qwen3-32B | 4,000 | 70% | 0.1% | 1,212 | 1,172,148 | +2.9% | 0.0149 | 1.22 | 0.0217 |
| Qwen3-32B | 4,000 | 90% | 0.1% | 2,306 | 2,055,761 | +1.5% | 0.0152 | 2.17 | 0.0388 |
| Qwen3-32B | 16,000 | 70% | 0.1% | 1,178 | 1,066,396 | +2.3% | 0.0142 | 1.05 | 0.0188 |
| Qwen3-32B | 16,000 | 90% | 0.1% | 2,330 | 1,911,047 | +0.6% | 0.0149 | 1.97 | 0.0352 |
| Qwen3-32B | 500 | 90% | 0.01% | 23,206 | 19,541,624 | +2.7% | 0.0231¹ | 31.29 | 0.5587 |
| Qwen3-4B | 500 | 90% | 0.233% | 1,030 | 433,637 | | 0.0135 | 0.41 | 0.0073 |
| Qwen3-4B | 8,000 | 90% | 0.165% | 1,401 | 628,542 | | 0.0129 | 0.56 | 0.0101 |
| Qwen3-4B | 32,000 | 90% | 0.044% | 5,138 | 2,303,582 | | 0.0120 | 1.92 | 0.0344 |

Core-hours: CPU-hours / 2 (both hardware threads of a core busy). CPU-h: hours of one whole 56-core
Xeon Platinum 8480CL. ¹ On 176 CPUs (44 proofs at a time, both sockets): 50% more CPU time per
compression than on 64, from contention. The Qwen3-4B runs sampled with phi = 0.1% (a share of the
work), so their thresholds differ; the Qwen3-32B runs sampled by threshold and confidence.

- **The extrapolation holds**: fitted on Qwen3-4B only, the model predicted Qwen3-32B's compressions
  within 0.6–3.0% at thresholds 0.1% and 0.01%. At 1% it is 9% high: with ~230 samples most batches
  hold one element, and the fitted fixed cost per batch is too large there.
- **K**: 0.0156 CPU-s per compression (7.8 ms of one core), pooled over the context-500 runs on 64
  CPUs; 0.0120–0.0169 across models, contexts and node load (repeat runs vary by about ±15%).
- **Context**: at a fixed threshold the cost per token falls slightly with context: more of the
  sampled work is attention, whose elements are cheap to prove (about 30–380 compressions against
  110–870 for a matrix-multiply row).
- **Model size**: Qwen3-32B does 7.8× the work per token of Qwen3-4B but costs about 2.3× as much to
  prove at the same threshold (0.041 against 0.018 CPU-hours at 0.1%, 90%, context 500, model): the
  number of samples a threshold needs does not depend on the model, only each sample's cost does.

## Qwen3-32B: the emulator first

Before any proof, the PoC's capture hooks recorded Qwen3-32B's H100 prefill (stock HuggingFace,
FlashAttention 2.8.3) and `emulator_check/check.py` recomputed every element kind from its hardware
inputs with the PoC's own relations (`poc/slices.py`, the separate LM-head weight read from
`lm_head.weight`): every (layer, head) attention row of each captured token, and a sample of every
other family's elements.

| context | tokens | elements checked | attention rows | mismatches |
|---:|---:|---:|---:|---:|
| 500 | 12 (block and tile boundaries) | 1,175,008 | 49,152 | 0 |
| 16,000 | 3 (8,191, 8,192, 15,999) | 356,343 | 12,288 | 0 |

Controls: 5 flipped output bits (`emulator_check/tamper.py`) are reported exactly where they should be
(the element and those reading it, one attention row); the proven Qwen3-4B run checks clean (81,010
elements, 2,304 attention rows). Kernels: cuBLAS nvjet_sm90 GEMMs (no split-K), FlashAttention's
standard kernel (`emulator_check/results/`).

## Figures (`plot_costs.py` → `plots/`)

- `within_token`: CPU-hours per challenged token against the detection threshold within the token,
  model lines at context 500 and the measured runs.
- `across_tokens`: total CPU-hours against the share of deviating tokens, 1,000 samples per challenged
  token at context 32,000, with the attention replay before proving.
- `serving_ratio`: serving H100s per proving CPU against the number of deviating tokens caught with
  90% probability, for Qwen3-32B and Qwen3-4B prefill. A deviating token deviates in more than 0.1% of
  its computation, which its 2,302 samples catch with probability 0.9 when it is challenged. Each
  served token is challenged with probability r, so D deviating tokens are caught at 90% for
  D = ln 10 / (−ln(1 − 0.9 r)), **in total**, however long the service runs; the right axis shows r
  for Qwen3-32B. Serving: 10,000 prefill tokens/s per H100 for Qwen3-32B, 85,000 for Qwen3-4B (the
  same FLOP rate). Proving: the cost model at context 500, 146.5 s of a whole CPU per challenged token
  for Qwen3-32B; 60 s for Qwen3-4B (the model gives 64 s).
- `deepseek_v3_model.py` (not plotted): the same cost model for DeepSeek-V3 decode (MoE, FP8, absorbed
  MLA; the PoC has none of these circuits).

## Reproduce

From the repository root:

    python research/proving_cost/fit_qwen3_4b.py          # data/fit_qwen3_4b.json
    python research/proving_cost/plot_costs.py            # plots/ (also prints every number above)
    python research/proving_cost/deepseek_v3_model.py     # DeepSeek-V3 per-token costs

The Qwen3-32B runs are the PoC's own phases (`poc.cli`) with `model: "Qwen/Qwen3-32B"`, `weights_dir:
"runs/weights_qwen3_32b"` (the weights commitment, `commit-weights`, once), and `bound`/`confidence` in
the config instead of `phi`; their public results are in `runs/q32_*/public`. `predict.py RUN
drawn|sampled` writes the model's prediction after challenge 1 or 2; `measure_prove.py RUN` runs a
prove phase and records its CPU time. `emulator_check/capture.py` (one H100) and `check.py` (CPU)
repeat the emulator check.
