# Decode in the sampled-replay protocol: a proposal

Status: draft for Naci, 2026-12-11. Nothing here is implemented.

## What carries over unchanged

A generated token is a column, like a prompt token. It reads the keys and values of every earlier position in
every layer, and round one commits those (R1), so one column is still a self-contained check. The two levels of
sampling are unchanged: challenge columns uniformly, then challenge elements of each challenged column by work. W, R1,
R2, the openings and the verifier stay as they are. Prompt and generated tokens of a request are columns of one
population.

## What changes

1. **Round one, per decode step.** Commit, as prefill does, each new token's K and V rows in every layer and its
   last-layer hidden state. Add two things:
   - its **token id**;
   - the step's **batch record**: which sequences ran together, the batch size B, and each sequence's position.
     Lengths are needed because FlashAttention sizes its splits from the batch's *longest* sequence
     (`params.seqlen_k`, flash_fwd_kernel.h:528). A short sequence's split boundaries therefore depend on its batch
     (decode-checks agent, task 4).
   
   The batch size matters only through kernel choice: the split-K count of o_proj and down_proj, and FlashAttention's
   kernel and split count.
2. **Kernel configuration is public, not claimed.**
   - FlashAttention's split count is a deterministic function of B, the KV heads, the longest context and the SM count
     (`num_splits_heuristic`), so the verifier recomputes it.
   - cuBLAS's split-K counts come from a table per (GPU, cuBLAS version, projection, B), measured and published before
     serving, like the H100 tables.
   - If the prover could name a split count per call, it would get a choice between numerically different "honest"
     outputs.
3. **The replay reruns the batch.** To rebuild R1 and get a challenged column's interior, the prover reruns the
   generation of that column's batch up to the challenged step, with the same batching, as prefill reruns the prefill.
   Cost: the GPU time of serving that batch up to that step.
4. **The token link.** The embedding element of column t + 1 opens its token id from R1, as prefill opens the prompt's.
   One new element per challenged column t, `argmax`, proves that column t + 1's token id is the argmax of column t's
   logits, which R2 commits: all 151,936 comparisons.
   - What HF's greedy `generate` does, established: an exact FP32 widening of the BF16 logits, then `torch.argmax`
     with an empty logits-processor list.
   - The rule is the first index of the maximum, with NaN above everything. That is a total order, so the result
     does not depend on the reduction order.
   - 2.8% of real steps (B=64 × 64 steps) had a tie at the BF16 maximum, so the gadget must implement the
     lowest-index rule.
   
   The comparisons are cheap next to the LM head itself.

## How hard to check the chosen token (decided 2026-12-12: as is)

Naci's decision: the same per-token budget and work-weighted sampling as the prefill demo. The LM head's outputs and
the argmax are elements like any other. The analysis that led to it:

The argmax proof is dense, but it only binds the token to the committed logits. A prover that wants to emit another
token corrupts one LM-head output: it either raises the wanted logit or lowers the true maximum. That is "one wrong
output in the column". With work-weighted sampling, each LM-head element is drawn with probability
≈ 2,302 · 2,560 / (MACs per token) ≈ 0.15% for Qwen3-4B at short context. The table in `docs/elements-and-sampling.md` already has this case
("one wrong BF16 output in every token").

| Option | Catches a changed token, per challenged column | Extra proving per challenged column |
|---|---|---|
| a. As is: the logits sampled like any element | ≈ 0.15% | none |
| b. A separate budget of LM-head elements, e.g. 1,000 more | ≈ 1,000 / 151,936 ≈ 0.7% | ≈ 1,000 GEMM elements (K = 2,560) |
| c. The whole LM head on a fraction f of challenged columns | f | 151,936 elements on those columns (≈ 66× a sampled token's 2,302) |
| d. The prover commits its top-k logits with indices; prove those k and the argmax among them | Doesn't bind: lowering the true maximum hides it from the top-k | small |

Across N challenged columns with a fraction q of tokens changed, detection is ≈ 1 − e^(−N·q·s).
- A changed token in *every* response (a steganographic channel) has q ≈ 1, so (a) needs N ≈ 1,500 challenged
  columns for 90%.
- A few targeted tokens (small q) are found by no option at random.

I'd start with (a), report the number, and keep (b) as a knob. Decide this before the argmax and LM-head bookkeeping
is built.

## Scope order (as agreed)

1. Batch ≥ 32: no split-KV, no LG2. The emulator is verified for every part:
   - GEMMs incl. split-K;
   - FlashAttention's standard kernel, 0 of 184,320 rows;
   - RMSNorm and QK-norm, 0 of 359,936 rows;
   - the varlen path, 0 of 30,720 rows.
   
   The ZK side needs the split-K and argmax gadgets. The RMSNorm gadget handles ≥ 16 rows as it is.
2. Batch ≤ 16: split-KV and combine, with LG2. The main loop is verified (0 of 35,840); the split end and the combine
   wait on the LG2 table. The ZK RMSNorm gadget needs the tree PyTorch uses below 16 rows (`docs/zero-knowledge-proofs.md`, "Rejected" 3);
   the emulator already has it (`compute_block_shape`).
3. Unequal lengths (padding, the varlen path), after the decode-checks agent's survey.
