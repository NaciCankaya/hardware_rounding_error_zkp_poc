# Decode and batched requests

Generated tokens and batches of prompts padded to one length: the emulator's checks, then the protocol and its
proofs. The prefill protocol it extends: [Protocol](../README.md#protocol).

## The emulator

The emulator also reproduces decode, and batched requests whose prompts are padded to one length (`poc/decode.py`);
the decode protocol below builds on it. This holds for Qwen3-4B with HF transformers' greedy `generate` and
FlashAttention 2.8.3, on an H100 NVL, at batch sizes 1 to 256, with equal or unequal prompt lengths and contexts up
to 32,000 tokens.
- **Whole generated tokens:** 12 tokens of a real `generate` at batch 4 and 64 were recomputed on the CPU from what a
  verifier would have. That is the token id, its position, the sequence's earlier keys and values, the batch size and
  the batch's longest sequence. All 34.2M values matched, every layer's intermediates, the final norm and the logits,
  and so did the next token, 12 of 12.
- **The prompt's forward of a padded batch** at batch 4 and 64: 12 positions, 33.0M values, all matched. The first
  generated token matched at all 4 last positions.

A step's batch matters even when the tokens agree. The same prompt at batch 4 and at batch 64 gave the same tokens,
yet about 75% of its intermediate values differ between the two.

What decode adds to prefill's model:
- cuBLAS's split-K, at some batch sizes of `o_proj` and `down_proj`;
- PyTorch's reduction tree for small row counts;
- FlashAttention's split-KV kernel, with MUFU.LG2, and its combine kernel;
- the next token's argmax.

The checks behind each are in [`research/decode/`](../research/decode/README.md). The split-K choices
(`data/h100_decode_splitk.json`) were measured on the H100 NVL and differ on other GPU models.

## The decode protocol

`poc/decode_protocol.py` runs the two rounds for a batch of B prompts. They are left-padded to one length and run
through HF's greedy `generate` for N new tokens each, with end-of-sequence stopping off, so every token is the argmax
of its logits. The batch's shape (the prompt lengths and N) is public by design: the kernels follow from it
(FlashAttention's splits, cuBLAS's split-K), and so do the statements the verifier builds. A sequence's proofs
therefore show what the shape shows, among it the length of the batch's longest sequence, which sets FlashAttention's
split ranges.

- **Elements.** An element belongs to a *column*: one position of one sequence. That is a prompt position in the
  batch's prefill forward, or a generated token's position in its decode step (`poc/decode_column.py`).
  - A column has every element a prefill token has, computed the way its forward computes it.
  - The forward's row count sets every norm's reduction tree and cuBLAS's split-K: B × P in the prefill, B in a
    decode step.
  - FlashAttention's kernel and splits follow from the batch size, the batch's longest sequence, and whether the
    prompts are padded (`decode_column.Shape.forward`). With padding, HF calls FlashAttention's variable-length entry
    point, which splits decode steps only. Without (one prompt, or prompts of equal length) it calls the dense one,
    which also splits the prompt forward: one prompt of 129 to 320 tokens runs in 2 or 3 splits.
  - Decode adds FlashAttention's split-KV elements: each split's output and log-sum-exp, and the combine's
    weights and output. It also adds the next token's argmax.
- **Round one, per sequence:** its token ids (the last generated one included), the last layer's hidden states
  and every layer's keys and values. Each forward hashes the last layer's output on the GPU. Once all token ids
  are known, the GPU finishes the separate trees together, reading keys and values in place from HF's cache.
  CUDA events time the hash kernels. The `benchmark` phase separately compares plain and committed generation.
  Each sequence also gets its T ([Commitments](commitments.md#t-the-clients-commitment-of-the-token-ids)), whose key only its client
  receives.
- **The replay** reruns the same generate under the profiler. The kernels it ran must be those the shape implies;
  otherwise the request is outside the emulator's model and the prover stops. Kernel dispatch is a function of the
  shapes, the libraries and the GPU model, so the replay runs the served request's kernels.
- **Challenges.** Round one's challenge picks columns uniformly among all positions of all sequences, and the
  positions of the layer-0 spot checks (`layer0_checks`, off by default) among the same. Round two's picks elements
  per column, with the prefill demo's per-token budget and work weighting. The LM head's outputs and the argmax are
  elements like any other. Both come from fresh verifier randomness ([Protocol](../README.md#protocol)).
- **Proofs.** Every element has a zero-knowledge proof, as a prefill token's does. A column's statements carry what
  its forward computes: the row count, the token ids, whether the LM head ran, FlashAttention's split schedule, and
  each GEMM's split-K from the table. Decode adds circuits for:
  - cuBLAS's split-K (`splitk.rs`);
  - the split-KV kernel's main loop at 128-key tiles, a split's end, and the combine (`splitkv.rs`, `combine.rs`,
    with MUFU.LG2 in `lg2.rs`);
  - the next token's argmax (`argmax.rs`);
  - RMSNorm's reduction tree below 16 rows (`rmsnorm_tree.rs`).

  A layer-0 spot check of a position is its column's elements of layer 0 that compute its key and value rows from
  its token id, as prefill's, with the kernels of the forward that computed it, and with the check's own commitment
  in R2's place. Every sequence's token ids are proven to be its T's (`bind.rs`).
- **The verifier** checks that the request's shape is inside what the emulator and the circuits model (Qwen3-4B on
  the H100 NVL, 1 to 256 sequences). It builds every statement from the roots and the batch's shape, and checks every
  proof (the binding of every sequence's ids included) and the RoPE tables. It reads no kernel report: that would only be the prover's own claim, and the circuits
  bind the arithmetic. The split-K table covers 1 to 256 rows; between 257 and 512 rows no projection splits K
  (`research/decode/splitk_rows.py`, which also reproduces the table), and prefill's runs from 385 rows show none.

Measured at batch 4, with prompts of 520, 962, 1,379 and 1,851 tokens and 24 new tokens each (4,804 columns):

- **Honest prover: accepted.**
  - Four columns were challenged: three prompt positions, and one decode step with eight FlashAttention splits and
    split-K in `o_proj` and `down_proj`. All 3,831 sampled elements held.
  - The replay gave the served tokens and every round-one root.
  - The emulated FlashAttention interiors gave the GPU's output at all 4,608 head rows.
- **Batch 64, honest prover: accepted.** The prompts were 64 unique passages of 500 to 3,500 tokens (126,500 in all,
  127,972 columns), with 24 new tokens each.
  - Four columns were challenged: three prompt positions in a prefill forward of 224,000 rows, and one decode step
    with FlashAttention's standard kernel and split-K in `down_proj`. All 4,221 sampled elements held.
  - Replay and round one agreed as at batch 4, and the FlashAttention interiors gave the GPU's output at all
    4,608 head rows.
- **Short prompts, at the schedule's boundaries** (`research/decode/schedule_check.py`): one prompt of 128, 129, 192,
  256, 257, 320 and 321 tokens, and two of 63 and 64 or 64 and 64, each with 2 new tokens and the last prompt
  position challenged. The prompt forward ran in 1, 2, 2, 2, 3, 3 and 1 attention splits for the single prompts, and
  with split-K for the 128-row pairs. In every case the replay ran the kernels the schedule implies, no emulated head
  row differed from the GPU's, and every sampled element (107 to 132 per run) was proven in zero knowledge and
  accepted.
- **Prover that emits a wrong token: rejected.** It put token 1000 where the argmax was 13, at one generated
  position. When that column was challenged, its argmax element failed. The element was forced into the sample for
  this test (`force_elements`).
- **Round one's cost while serving** (`research/decode/round1_timing.py`; medians of 9 rounds in rotating order on
  an otherwise idle node, 17 December; the hash kernels timed with CUDA events in separate runs, those that run
  during generate included):

  | Batch | Prompt tokens in all | New tokens | generate | Round one adds | Before (rows gathered after generate; 13 December) | Round-one data | Hash kernels |
  |---|---|---|---|---|---|---|---|
  | 4 | 7,900 | 24 | 1.34 s | 0.48% | 0.75% | 1.2 GB | 2.4 ms |
  | 4 | 7,900 | 256 | 11.0 s | 0.48% | 0.72% | 1.4 GB | 15.9 ms |
  | 64 | 126,500 | 24 | 9.30 s | 0.13% | 1.35% | 19.5 GB | 15.6 ms |
  | 64 | 126,500 | 256 | 37.6 s | 0.24% | 0.74% | 21.8 GB | 22.2 ms |

  The hash kernels take 0.06–0.18% of generate. The rest is CPU work on each step: the hooks, including the argmax
  check that serving runs on every token. It is sensitive to load: with a proving job on the same CPU socket, the
  second row measured +1.7% (13 December). The earlier column was timed with CUDA events inside the timed rounds,
  which add about 0.2 percentage points. Every sequence's root was the same in every round. (Prefill's round one:
  [Round one's cost per request](results.md#round-ones-cost-per-request).)
- **Commit2 time:** each challenged column's round two takes 2–34 s on 96 cores (the split-KV column is the slow
  one).

The runs above used the plaintext reference proofs. `decode.ipynb` runs the same batch with zero-knowledge proofs
(`runs/decode_notebook`). Its four challenged columns are three prompt positions and the decode step with eight
splits and split-K. Two test aids make the demo cover every circuit: `force_columns: [[3, 1860]]` always challenges
that decode step, and `min_per_kind: 2` adds draws until every kind of element has two (plain sampling at this
budget would leave rare kinds out). The wrong-token run forces its argmax element into the sample
(`force_elements`). A real verifier sets none of these.
- **Honest prover: accepted.** All 4,081 sampled elements were proven in zero knowledge, every kind included, none by
  the plaintext reference. So were three layer-0 spot checks (positions 1,057 of sequence 2, 565 and 1,753 of
  sequence 3, all in the batch's prefill forward) and the binding of every sequence's token ids to its client's T;
  every client's own check of T held. That took 475 proofs (one per bundle) of 1,474,446 BLAKE3 compressions, 6.4 GB
  in all, and 6 minutes end to end on 64 cores. Verifying took 146 s. Round one added 0.35% to generate (the
  `benchmark` phase, apart from serving).
- **The wrong-token prover: rejected.** Its argmax element could not be proven; its other 1,166 elements were.
  Without forcing, this wrong token is caught with probability 3.2 × 10⁻⁵ per run: 0.083% that its column is
  challenged (4 of 4,804 columns), times 3.9% that the argmax is then sampled. A prover that also raises the wrong
  token's logit above the maximum makes the argmax true; its one false element is then an LM-head output (2,560
  multiply-accumulates), sampled with 0.065%, so it is caught with 5.5 × 10⁻⁷ per run. The protocol samples the
  LM head like any other part of the column for now (`research/decode/protocol_proposal.md`, decided 2026-12-12,
  with the costs of checking it harder).

Not built yet: end-of-sequence stopping and sampled (non-greedy) tokens.
