# Sampled replay of GPU inference, with zero-knowledge proofs of its elements

Floating-point rounding errors produced by ML hardware are understandable and predictable, with
full-software emulation. The emulator and its validation are in
[hardware_rounding_error_predictor](https://github.com/NaciCankaya/hardware_rounding_error_predictor),
documented in [arXiv:2606.00279](https://arxiv.org/abs/2606.00279). This repository builds a
verification protocol on it.

A proof of concept for verifying GPU inference bit for bit by sampling: the prover commits to its
computation, the verifier samples small pieces of it, and each sampled piece is proven in zero
knowledge to be exactly what the hardware and software stack computes. Every element kind and the
layer-0 spot checks have real zero-knowledge proofs (`zk/`, Plonky3 STARKs).

**Scenario:** prefill inference, Qwen3-4B, one H100, stock HuggingFace transformers with cuBLAS and
FlashAttention-2 2.8.3, batch 1. Generated tokens and padded batches have their own protocol,
with zero-knowledge proofs too ([Decode](docs/decode.md)).

Start with `poc.ipynb`. It runs the whole protocol and is checked in with its outputs. `decode.ipynb` does the same
for a batch of generated tokens.

This is a joint collaboration between [Lucid Computing](https://lucidcomputing.ai) and [SASH](https://aisafety.sg).
<!-- TODO: link the Lucid Computing and SASH blog posts once they are out. -->

## Protocol

| | Who | Where | What |
|---|---|---|---|
| 0 | prover | CPU, once per model, before any request | Commit the weights (**W**: one commitment per weight row, per tensor, and for the model). The root is public from then on; round one records which W root was in force. |
| 1 | prover | GPU | Prefill. Commit, for every token, the last-layer hidden state and its FlashAttention key and value rows in every layer (**R1**: one keyed BLAKE3 hash, computed on the GPU as the prefill produces these tensors). Commit the token ids once more under a fresh key that only the client gets (**T**). |
| 2 | verifier | | Challenge tokens (uniformly). |
| 3 | prover | GPU, then CPU | Rerun the prefill, keep the challenged tokens' rows, and rebuild R1's BLAKE3 tree on the CPU (it must reproduce the root). Recompute FlashAttention's interior with the emulator. Commit every interior value of each challenged token (tree **R2**, one per token). |
| 4 | verifier | | Challenge elements, each with probability proportional to its work; and, optionally, layer-0 spot checks on tokens drawn from the whole sequence. |
| 5 | prover | CPU | Zero-knowledge proofs of the sampled elements, of the elements of each layer-0 spot check, and that R1's token ids are T's (`zk/`). |
| 6 | verifier | CPU | Check every proof against the roots of W, R1, R2 and T (W: the root recorded at round one), and the RoPE tables against its own. |

Each challenge comes from 128 bits of fresh randomness that the verifier draws once the commitment it answers
exists, and the challenge file records them (`protocol.challenge_randomness`). A run can pin `verifier_seed` to make
its challenges reproducible, as the notebooks do; the prover can then compute them before committing, so the
challenge files and the verdict mark such a run as a demonstration. The client checks T against the tokens it sent
and received, with the key it got (`poc client`; [T](docs/commitments.md#t-the-clients-commitment-of-the-token-ids)).

Why R1 holds keys and values: a token's forward pass reads the keys and values of every earlier
token in every layer. If they were committed only after the challenge, the prover could choose them
then.

## Results in brief

- **The emulator reproduces the H100 bit for bit.** No emulated FlashAttention head row of a challenged token
  differed from the GPU's in any of the runs reported. For Qwen3-32B, 0 mismatches in 1,531,351 elements and 61,440
  FlashAttention rows; for decode, all 34.2M values of 12 generated tokens at batch 4 and 64, and the next token,
  12 of 12.
- **Verdicts.** In `poc.ipynb`'s honest run all 2,061 sampled elements are proven in zero knowledge. A flipped bit is
  rejected at exactly that element, a wrong generated token at its argmax (both forced into the sample for the
  test). A hidden prompt prefix of 46 of 500 tokens is rejected by 30 layer-0 spot checks, nothing forced (caught
  with probability 95%), and accepted without them. Without the key and value rows in round one, a prover that
  shows each challenged token its own history is accepted: that is why R1 commits them.
- **Round one is cheap.** On one H100 NVL with HF transformers: +4.2% at 500 tokens, +0.5% at 16,000, +0.13% to
  +0.48% of a batched `generate`, and +0.27% to +0.78% of its decode steps alone. Estimated for vLLM, GPU time only
  and with no integration built: 0.1% to 0.5% of a batch's time. A separate vLLM worker that commits every token
  measured 0.21% of prefill's and 0.42–0.46% of decode's serving time (Qwen3-32B FP8, 48–64 concurrent requests).
- **Proving cost.** Qwen3-32B: 2.0–2.6 core-hours per challenged token for a bound of 0.1% of its work at 90%
  confidence. Proofs have 128 bits proven security.

Details, and what each figure does and does not show: [Results](docs/results.md).

## Documentation

| | |
|---|---|
| [Commitments](docs/commitments.md) | W, R1, R2 and T: what is hashed, where, at what cost, and what the prover keeps |
| [Elements and sampling](docs/elements-and-sampling.md) | the units that get a proof, how they are sampled, what sampling bounds, the layer-0 spot checks |
| [Zero-knowledge proofs](docs/zero-knowledge-proofs.md) | the plaintext reference, the circuits of every element kind and their scope, bundles, proving costs |
| [Testing the circuits' constraints](docs/constraint-tests.md) | a witness per constraint, mutation testing, and the check that the constraints fix every output |
| [Decode and batched requests](docs/decode.md) | the emulator on decode and padded batches, and the decode protocol |
| [Results](docs/results.md) | round one's cost per request, the prefill runs, long contexts, Qwen3-32B |
| [`research/`](research/) | the checks and measurements behind them: [proving cost](research/proving_cost/README.md), [decode](research/decode/README.md), [vLLM estimate](research/vllm_overhead/README.md) |

```
poc/         the protocol in Python: commitments, sampling, the GPU hashing, prover and verifier (python -m poc.cli)
zk/          the zero-knowledge circuits and their tests (Rust, Plonky3; the poc-zk binary)
emulator/    an unmodified copy of the bit-exact emulator
tests/       the Python tests
scripts/     the hardware tables, the GPU hasher's bring-up, the test-vector package, the notebooks
research/    the checks and measurements behind the figures
runs/        the public outputs of every run cited (configs, roots, challenges, verdicts)
data/        the hardware tables' checksums, decode's split-K table, the prompt text, BLAKE3's test vectors
```

## Setup

One NVIDIA H100, CUDA 13, Python 3.12. The November prefill runs
([Results](docs/results.md#prefill-runs-h100-sxm-november)) and the Qwen3-32B runs were made on an H100 80GB HBM3
(SXM); the notebooks, the decode work and the round-one streaming figures on an H100 NVL. The hardware tables measured on the two are identical (`data/h100_tables.sha256`).

```
pip install -r requirements.txt          # pinned versions; FlashAttention 2.8.3: see requirements.txt
python scripts/make_h100_tables.py       # on the H100: measure the hardware tables (4.3 GB, ~2 min) and check them
python -m pytest tests                   # CPU: BLAKE3 test vectors, commitment openings and tampering
```

- **Hardware tables.** The emulator reproduces MUFU.RSQ, RCP and EX2 and the SiLU kernel from
  tables measured on the GPU, every input once. `scripts/make_h100_tables.py` runs the measurement
  (the code is in `emulator/mufu_emulator.py`) and compares the result with the checksums of the
  tables every result here was computed with (`data/h100_tables.sha256`).
- **FlashAttention 2.8.3**, built from source (tag `v2.8.3`). The results used a build with nvcc
  13.4.92 whose `setup.py` leaves out the backward kernels; the forward kernels are unchanged.
  Install it into the environment, or point `POC_FA2_PATH` at the build.
- **Model:** `Qwen/Qwen3-4B` from Hugging Face, in the local cache (`HF_HOME`); `Qwen/Qwen3-32B` for
  the larger-model runs.
- **GPU BLAKE3 kernel** (`poc/b3gpu.py`): compiled on first use (nvcc and ninja, `CUDA_HOME`),
  cached in `build/b3gpu/`. `scripts/bringup_b3gpu.sh` runs its self-tests (the hasher, the prefill
  stream, decode's batched trees) under compute-sanitizer's memory, race, barrier and initialisation
  checks first, then at full speed.
- **Machine settings** (where the tables are, the Python and paths for jobs, Slurm partition and
  node) are environment variables, or lines in a `local.env` file in the repository root; see
  `poc/config.py`.

## Running

```
python -m poc.cli all runs/NAME [--set seq_len=500 ...]   # everything in one GPU process
```
For an existing prefill run, `all` merges `--set` values into the saved configuration and prints it before
inference. Only `init` and `all` accept `--set`.

You can also run phase by phase (`init`, `commit-weights`, `serve`, `challenge1`, `replay`, `commit2`,
`challenge2`, `prove`, `verify`); `poc/jobs.py` runs a phase as a Slurm job or, without Slurm, as a
local process. Settings and their defaults are in `poc/protocol.py` (`DEFAULTS`). `runs/NAME/public`
is what the verifier sees, `runs/NAME/private` is the prover's. The repository keeps the `public/`
outputs of every run cited here (configs, roots, challenges, verdicts) and the public weights
commitment (`runs/weights_qwen3_4b/root.json`); the prover's data and keys are not in it, so a run
is reproduced by running it again. That includes the weights commitment: its tree and key stay on
the machine that made them, so on another machine run `commit-weights` first (a new key, so a new
root; `serve` and `prove` stop with this advice when the tree is missing, and the notebooks commit
when it is). The root in the repository is the one `poc.ipynb`'s runs were made with; every run
records the root in force when it ran (`round1.json`, `weights`).

```
python tests/test_relations_on_bundle.py [BUNDLE_DIR]   # every relation against an independent H100 capture
```
checks the element relations against Qwen3-4B layer 20 on 500 tokens, every op's inputs and outputs
as written by the H100 kernels, captured with the predictor repository's tools rather than this
repository's GPU code (`zk_testdata_L20_S500_H100`, 5 GB, `POC_BUNDLE`): 5,855 elements of every
kind, 0 mismatches; 0 of 352 FlashAttention rows differ.

`emulator/` is an unmodified copy of the bit-exact emulator (`emulator/VENDORED.txt`);
`zk/vendor/p3-fri/` is Plonky3's p3-fri 0.8.0 with one fix (`zk/vendor/p3-fri/VENDORED.txt`).
`data/moby_dick.txt` is the prompt text (public domain); `data/blake3_test_vectors.json` are the
official BLAKE3 test vectors. Licence: Apache-2.0 (`LICENSE`); third-party code and data, with
their licences, are listed in `THIRD_PARTY_NOTICES.md`.

## Limits

- Prefill, batch 1, one sequence, optionally continuing an earlier request's KV cache
  (`context_len`, a multiple of 16; honest prover only). Generated tokens and padded batches: the
  decode protocol ([Decode](docs/decode.md#the-decode-protocol)), greedy only; no sampler
  (temperature, top-p, random draw).
- H100 only. Prefill needs `seq_len >= 385`: below that FlashAttention-2 uses kernels the emulator
  does not model; and cuBLAS must not pick a split-K kernel there (the decode protocol models
  split-K). The replay checks the kernels it ran.
- RoPE's cos/sin tables are produced on the GPU and checked against the verifier's own
  ([Sampling](docs/elements-and-sampling.md#sampling)); at about 1e-4 of the entries either BF16
  neighbour is accepted.
- Layer-0 spot checks are off by default (`layer0_checks: 0`), in both protocols; each one is 3,082
  elements in 65 proofs ([Zero-knowledge proofs](docs/zero-knowledge-proofs.md#layer-0-spot-checks-in-zero-knowledge);
  about 3.5 minutes on 96 cores), and needs the key and value rows in round one.
- Challenges come from fresh verifier randomness unless a run pins `verifier_seed`. The notebooks pin
  it so that they reproduce; their challenges are predictable, and their verdicts say so.
- Decode's round one, as built here: a sequence's root exists only once `generate` has returned, so a
  server that streams tokens would send them before committing to anything; it would have to finish
  each sequence's tree as the sequence ends, or commit as it streams. The keys and values are read
  from HF's final cache, not at the step that used them. The cache keeps each row as written: the
  replay's emulated attention, from those rows, gives the GPU's output of the step at every challenged
  head row.
- FlashAttention's interior values are emulator values, validated through the output match.
