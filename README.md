# Sampled replay of GPU inference, with zero-knowledge proofs of its elements

Floating-point rounding errors produced by ML hardware are understandable and predictable, with
full-software emulation. The emulator and its validation are in
[hardware_rounding_error_predictor](https://github.com/NaciCankaya/hardware_rounding_error_predictor),
documented in [arXiv:2606.00279](https://arxiv.org/abs/2606.00279). This repository builds a
verification protocol on it.

A proof of concept for verifying GPU inference bit for bit by sampling: the prover commits to its
computation, the verifier samples small pieces of it, and each sampled piece is proven to be
exactly what the hardware and software stack computes. Every element kind and the layer-0 spot
checks have real zero-knowledge proofs (`zk/`, [below](#zero-knowledge-proofs)). The
**placeholder** (`poc/placeholder.py`), which hands the witness over in plaintext, is left as the
plaintext reference the proofs are tested against; no verdict depends on it. Everything around the
proofs is real.

**Scenario:** prefill inference, Qwen3-4B, one H100, stock HuggingFace transformers with cuBLAS and
FlashAttention-2 2.8.3, batch 1. Decode is out of scope.

Start with `poc.ipynb`. It runs the whole protocol and is checked in with its outputs.

## Protocol

| | Who | Where | What |
|---|---|---|---|
| 0 | prover | CPU, once per model, before any request | Commit the weights (**W**: one commitment per weight row, per tensor, and for the model). The root is public from then on; round one records which W root was in force. |
| 1 | prover | GPU | Prefill. Commit, for every token, the last-layer hidden state and its FlashAttention key and value rows in every layer (**R1**: one keyed BLAKE3 hash, computed on the GPU over these tensors in place). |
| 2 | verifier | | Challenge tokens (uniformly). |
| 3 | prover | GPU, then CPU | Rerun the prefill, keep the challenged tokens' rows, and rebuild R1's BLAKE3 tree on the CPU (it must reproduce the root). Recompute FlashAttention's interior with the emulator. Commit every interior value of each challenged token (tree **R2**, one per token). |
| 4 | verifier | | Challenge elements, each with probability proportional to its work; and, optionally, layer-0 spot checks on tokens drawn from the whole sequence. |
| 5 | prover | CPU | A zero-knowledge proof per batch of sampled elements of one operation (`zk/`), and of the elements of each layer-0 spot check. |
| 6 | verifier | CPU | Check every proof against the roots of W, R1 and R2 (W: the root recorded at round one), and the RoPE tables against its own. |

Why R1 holds keys and values: a token's forward pass reads the keys and values of every earlier
token in every layer. If they were committed only after the challenge, the prover could choose them
then.

## Commitments

**Every hash is standard keyed BLAKE3** (`poc/b3commit.py`, `poc/blake3.py`). BLAKE3 is itself a
Merkle tree over 1024-byte chunks, so an opening of a hashed message is the chunk(s) holding the
requested values plus their BLAKE3 path (sibling chaining values). Each commitment (W, R1, R2, and
an earlier request's R0) has its own 32-byte key, `SHAKE-256(secret ‖ tag)` with tags `W`, `R1`,
`R0`, `R2/<token>`, used at every level of that commitment; the key hides the committed values, and
its unkeyed BLAKE3 hash (the key commitment) is published next to the root. A proof shows that its
openings hash to the root under a key that hashes to the key commitment. BF16 values are stored as
their 16-bit patterns, FP32 as IEEE bits. The circuit needs one hash function: the BLAKE3
compression. Opening one chunk costs its compressions (16 for a full chunk) plus one parent
compression per level of its tree.

**R1 (round one, on the serving path)** (`poc/r1.py`), computed on the GPU by a bulk keyed-BLAKE3
kernel (`poc/b3gpu.py`; its BLAKE3 rounds follow Pearl Research Labs' CUDA implementation, see
`THIRD_PARTY_NOTICES.md`). The message is

    token ids (uint32, zero-padded to whole 1024-byte chunks) ‖ last-layer hidden states [M, 2560]
    ‖ K₀ ‖ V₀ ‖ K₁ ‖ V₁ ‖ … ‖ K₃₅ ‖ V₃₅          (each [M, 8 KV heads, 128], BF16, token-major)

where K_l and V_l are exactly the tensors FlashAttention reads (post-RoPE keys, `v_proj` values).
They are hashed where they are: nothing is copied off the GPU, and only the 32-byte root leaves
it. A key row is a quarter of a chunk, a hidden-state row exactly 5 chunks.

**W: three levels, built once per model before any request** (`poc/weights.py`, `b3commit.HierTree`):

    row digest     = BLAKE3_K(one weight row)                  every row of every matrix
    tensor digest  = BLAKE3_K(its row digests, in row order)   a norm vector: BLAKE3_K(the vector)
    model root     = BLAKE3_K(the 398 tensor digests, in slices.w_groups order)

A row is what a `gemm` or `lm_head` element reads (one output's dot product; `embed` reads one
embedding row), so every weight read is a whole row commitment. Opening a row hands over the row
itself (5, 8 or 19 chunks, hashed whole), the chunk of the tensor's digest list that holds its
digest (32 digests per chunk; path of 7 levels for `q_proj`, 13 for the embedding) and the chunk of
the model's list that holds the tensor's digest (path of 4 levels). The prover keeps the 1.26M row
digests (40 MB) and the trees above them. Round one records the W root and key commitment it was
committed under (`round1.json`, `weights`); the verifier rejects proofs against any other.

**R2: two levels, per challenged token**: tensor digest = BLAKE3_K(the tensor's values), root =
BLAKE3_K(the 5,186 tensor digests in `slices.r2_groups` order). Opening values hands over the chunks
of that tensor's message that hold them, with paths, plus the chunk of the token's digest list that
holds the tensor's digest. A chunk never mixes two tensors. Each R2 tree is built on the CPU only for
a challenged token.

**What the prover keeps.** Between serving and a challenge: the roots, its key and the token ids.
Every BLAKE3 tree over data the prover stores keeps only the levels from 8 chunks up (`KEEP_FROM` in
`poc/b3commit.py`: one chaining value per 8 KiB of message and above); opening a chunk rehashes its
8-chunk block from the data and checks it against the stored node (`blake3.Tree`; the self-test
checks that truncated trees give the same roots and paths as full ones). FlashAttention's
interior values are not stored: the prover recomputes a (layer, head) row with the emulator when an
opened element needs it (`FA2Rows`). Roots, openings and the challenge granularity are unchanged by either.

## Elements

An element is the smallest unit that gets its own proof: committed inputs, one committed output, and
a relation (`poc/slices.py`). For one challenged token at context m (keys 0..m-1), per layer:

| Kind | Elements | Reads | Writes | Work* |
|---|---|---|---|---|
| `rms` | 2 | previous residual row, weight | normalized row (2,560 BF16) | 10,240 |
| `gemm` q, k, v, o, gate, up, down | 30,720 | activation row, one weight row | one BF16 value | 2,560 – 9,728 |
| `qk_norm` | 40 | one head's 128 values, weight | 128 BF16 | 512 |
| `rope` | 5,120 | one head row (cos/sin are public) | one BF16 value | 3 |
| `fa2_score` | 32·m | query head row, one key row | one FP32 score | 128 |
| `fa2_state` | 32·m/64 | a tile's 64 scores, previous state | running max, rescale factor | 66 |
| `fa2_soft` | 32·m | score, tile state, lane's previous sum | BF16 probability, FP32 lane sum | 4 |
| `fa2_value` | 32·m/16 | 16 probabilities, 16 value rows, previous accumulator | 128 FP32 accumulators | 2,176 |
| `fa2_norm` | 32 | last accumulator, 4 lane sums | one head's 128 BF16 outputs | 260 |
| `res` | 5,120 | two BF16 values | one BF16 value | 1 |
| `silu`, `mul` | 19,456 | one or two BF16 values | one BF16 value | 1 |

plus `embed` (token id → embedding row), `final_norm`, and `lm_head` (151,936 logits) once per token.
*Work in multiply-accumulates; it sets the sampling probability.

FlashAttention keeps its interior in GPU registers, so those values come from the emulator: one
query row per head, replayed from the committed query, key and value rows. Every replay is checked
against the hardware's FlashAttention output.

## Sampling

**Two levels.** The verifier samples twice: which token columns get checked (round one's token
challenge; in deployment, across requests or a day's pool), and which elements of a checked column
get proven (round two; `phi` and the weighting). The KV commitment is what lets these multiply: it
fixes every value one column reads from another before the challenge, so a request is correct exactly
when every column is correct against the commitments, and one column is a self-contained check.
With N columns checked, a fraction q of all positions whose column holds a lie, and s the chance that
a checked column's lie is sampled, detection is about 1 − e^(−N·q·s).

| | Across columns | Within a column |
|---|---|---|
| Sets | q: how small a *fraction of positions* can be ruled out | s: how small a lie *inside* a checked column can be |
| Dense equivalent | prove every position of a request | s = 1 for that column |
| Bottleneck for | lies concentrated in a few positions (hidden prompts, targeted requests) | lies spread thinly (one wrong output per token, a kernel that rounds a few outputs differently) |
| Needs the KV commitment | yes; without it a column is not a self-contained statement | no, but it only matters if the first level works |

For a fixed proving budget B (in whole tokens), sparse checks cover N = B/φ columns with s < 1 and
dense checks N = B columns with s = 1, so sparse finds a lie s/φ times as often; per-column fixed
costs (the rerun, the round-two commitment) pull toward dense. Examples with combined weighting:

| Lie | q | s, sparse | Better |
|---|---|---|---|
| Hidden prompt in every request (embedding replaced or residual swapped) | P/M | 0.35–0.44 | sparse: q is the bottleneck, and sparse checks about 1,000× more columns |
| Hidden prompt in a few targeted requests | tiny | 0.35–0.44 | neither at random; only checks aimed at those requests |
| One wrong BF16 output in every token | ≈ 1 | 1.7·10⁻⁴ | dense per column, but 30,000 sparse columns already give N·s ≈ 5 |
| Skipped compute | large | ≈ 1 | sparse, by far |
| A history chosen per challenged token (no KV commitment) | — | 0, sparse or dense | only proving the whole request |

Without the KV commitment, even a dense proof of a challenged token's whole column finds nothing in
the last case (the per-challenge demo below): every challenged column is honest arithmetic over the
history it was shown. Only proving the positions it read from, i.e. the whole request up to that
token, would.

**Within a column.** Each element is sampled with probability `min(1, λ · work)`, with λ chosen so that a fraction `phi`
of a challenged token's work is proven (`poc/sampling.py`). A cheater then gains the same skipped
work per unit of risk wherever they cheat, and can skip at most `ln(1/evasion) / (λ · token rate)`
multiply-accumulates in the whole sequence while staying undetected with probability `evasion`.
Sampling bounds how much can be wrong, not whether one element is wrong: the single flipped bit in
the notebook's cheater demo is sampled with probability about 2·10⁻⁶ unless forced.

**Combined weighting** (`weighting: "combined"`, `phi_bits`): p = min(1, max(λ_w·work, λ_b·bits)),
with λ_w set so the work rule alone proves `phi` of the work and λ_b so the bits rule alone samples
`phi_bits` of the token's output bits. Both bounds hold at once: skipped work at most
ln(1/evasion)/λ_w, falsified output bits at most ln(1/evasion)/λ_b. Work and output bits are fixed by
the model's shapes and dtypes, so the probabilities reveal nothing about values. Per challenged token
(500-token sequence, `phi` = 0.1%):

| Weighting | Elements | Work proven | Output bits sampled | One BF16 output | `q_proj` output | Embedding lookup | Residual swap (2,560 adds) |
|---|---|---|---|---|---|---|---|
| work | 992 | 0.10% | 0.04% | 2.4·10⁻⁷ | 6.1·10⁻⁴ | 2.4·10⁻⁷ | 0.06% |
| bits | 2,349 | 0.10% | 3.3% | 1.7·10⁻⁴ | 1.7·10⁻⁴ | 0.44 | 0.36 |
| combined, `phi_bits` 3.3% (default) | 3,062 | 0.18% | 3.3% | 1.7·10⁻⁴ | 6.1·10⁻⁴ | 0.43 | 0.35 |
| combined, `phi_bits` 10% | 7,650 | 0.36% | 10% | 5.4·10⁻⁴ | 6.1·10⁻⁴ | 1.00 | 0.75 |

The default `weighting` is still `work`; the runs below that name `combined` set it explicitly.

**Work weighting misses cheap elements that carry meaning.** The embedding lookup (token id →
embedding row) has work 1, so even in a challenged token it is sampled with probability about
2·10⁻⁷. A prover that computes with the first P tokens replaced by hidden text, but commits the
declared token ids, has exactly P false elements in the whole computation: those lookups. Every
other element, including all of FlashAttention over the committed keys and values, is honest
arithmetic. The KV commitment pins the lie to one place; work-weighted sampling just never looks
there.

**Layer-0 spot checks** (`poc/layer0.py`, setting `layer0_checks`) close this variant. The verifier draws
tokens from the whole sequence, not only challenged ones, and the prover proves that each one's
committed layer-0 key and value rows follow from its committed token id and its position: embedding
lookup, RMSNorm, `k_proj`/`v_proj`, QK-norm, RoPE. One check is about 5.2M multiply-accumulates
(0.13% of a token's work; in zero knowledge about 7 minutes of proving, below), so a verifier can
afford many: with c checks, a replaced or shifted prefix of P tokens out of M is caught with
probability 1 − (1 − P/M)^c (about 94% for 46 of 500 with 30 checks). The RoPE tables come from the
verifier: `poc/rope.py` computes them from the positions (float64 cos/sin) and accepts either BF16
neighbour only where the value lies within 4 FP32 ulps of a rounding midpoint, where CUDA's
cosf/sinf may land on the other side (6 of 128,000 entries at 500 tokens, 8 of 2 million differ in
practice at 8,000).

A check of token j is proven as the elements of j that compute those rows (`layer0.specs`): the
embedding lookup, `rms1`, all 1,024 outputs of `k_proj` and of `v_proj`, QK-norm of the 8 key heads
and RoPE of the 1,024 key values, 3,082 elements, each in zero knowledge as a sampled element is
([below](#zero-knowledge-proofs)), the RoPE tables of position j as for a challenged token. What
they pass to one another, which nothing committed before the challenge holds for an unchallenged
token (the embedding row, `rms1`, `k_proj`, `k_norm`), the prover commits in a commitment of the
check's own, in R2's place (`slices.l0_groups`, key tag `L0/<j>`), whose root and key commitment
come with the proofs. The root is chosen after the challenge, but every element of the check is
proven against it, so it only binds the values one proof writes to those another reads; it reveals
nothing about them. A check holds iff all its elements do: 68 proofs (one each for the lookup,
`rms1`, QK-norm and RoPE, 32 each for `k_proj` and `v_proj`). On the test vectors' check of token
269: 7.1 minutes to prove on 4 cores (6.5 s per batch of 32 projections) at 4.5 GB peak memory,
769 MB of proofs, about 19 s to verify (`protocol.verify`, 22 s with 16 sampled elements); the
prover's `poc-zk check` of all its elements takes 12 s.

**They do not close the general case.** A prover that knows layer 0 is checked commits honest
layer-0 rows for the prefix positions and swaps those positions' residual stream for the hidden
prompt's state after layer 0, or after any later layer; everything downstream is again honest
arithmetic. The false elements are then the residual adds of one layer in the prefix positions' own
columns. They are found only if one of those positions is challenged, about 1 − (1 − P/M)^n with
n challenged tokens (18% for 46 of 500 with n = 2), and the false adds are sampled: 0.06% per
layer's worth under work weighting, 36% under output-bits weighting. Sampling bounds the fraction of
falsified positions; a short hidden prompt is a small fraction. Not demonstrated.

## The placeholder

`prove(statement, witness)` and `verify(statement, proof, tok, E)` in `poc/placeholder.py`: what
every proof is about, and its plaintext check.

- **Statement (public):** `{"token", "M", "element", "roots": {"W", "Wkey", "R1", "R1key", "R2",
  "R2key"}}`, plus `R0`, `R0key` with a cached context (`…key` is the unkeyed BLAKE3 hash of that
  commitment's key).
- **Witness (private):** for each input and for the output: the 1024-byte chunks holding the
  values, each chunk's BLAKE3 path (sibling chaining values), and the commitment's key. Plus the
  token id for `embed`.
- **To prove:** every opening hashes to the stated root as keyed BLAKE3 under a key that hashes to
  the stated key commitment, and the output equals the element's relation applied to the inputs.

The placeholder hands over the witness in plaintext and the verifier recomputes the relation with
the emulator. No verdict depends on it any more: `protocol.prove` hands the witness that
`placeholder.prove` holds to `poc/zk.py`, and `protocol.verify` checks zero-knowledge proofs only.
`verify` remains the plaintext reference of the relations, which the tests hold the proofs to
(`tests/test_zk_mlp.py`).

## Zero-knowledge proofs

Every element kind has real zero-knowledge proofs (`zk/`, Plonky3 STARKs, called from `poc/zk.py`):
`("embed",)`, `("rms", l, 1 | 2)`, `("final_norm",)`, `("gemm", l, proj, n)` of all seven
projections, `("lm_head", n)`, `("qk_norm", l, "q" | "k", h)`, `("rope", l, "q" | "k", j)`,
`("fa2_score", l, h, n)`, `("fa2_state", l, h, j)`, `("fa2_soft", l, h, n)`,
`("fa2_value", l, h, b)`, `("fa2_norm", l, h)`, `("silu", l, j)`, `("mul", l, j)` and
`("res", l, 1 | 2, j)`; and so has every layer-0 spot check, as its elements (above).

- **What a proof shows:** with the same statement and witness as the placeholder's, the openings
  hash to the roots of the commitments it reads, W, R1 and R2, and R0 for the key and value rows
  of a cached context (`fa2_score`, `fa2_value`), under keys that hash to the key commitments
  (keyed BLAKE3 inside the circuit), and the committed outputs are the relation on the committed
  inputs, bit for bit as on the H100: the embedding row of the committed token id (below), the
  K-walk of block FMAs and the BF16 epilogue, RMSNorm and
  QK-norm with PyTorch's reduction tree and MUFU.RSQ, RoPE with the public cos and sin tables the
  verifier accepts (preprocessed columns: a proof holds for those tables only), FlashAttention's scores (the
  K-walk, its FP32 result), running state (the tile's maximum, at least each of its scores and
  attained by one, Python's `max` with the previous running maximum, and the rescale factor
  through MUFU.EX2), probabilities and lane sums (MUFU.EX2 of `fma32`, one rounding, the BF16
  record, and the lane's case: its first key, the rescale fused into the first add of a later
  tile, or an add), value blocks (the FP32 rescale of the accumulators at the first block of a
  tile after the first, and the block FMA on the live accumulator) and final division (the four
  lane sums in FlashAttention's order, MUFU.RCP of the total or 1.0 for a total of ±0 or NaN, the
  BF16 outputs), in FlashAttention's order of tiles, lanes and blocks (`fa2.rs`, `fa2_state.rs`,
  `fa2_soft.rs`, `fa2_norm.rs`), SiLU (its table computed from the formula at build time and checked
  against the H100's, `data/h100_tables.sha256`), the product and the residual add. Keys, values
  and paths stay private.
- **The embedding lookup at a private row** (`zk/src/embed.rs`): the opened row is row `token_id`
  of `embed.w`, the token id being R1's, and neither is revealed. `embed.w` is committed row by
  row, so the row's digest is entry `token_id` of the list of 151,936 row digests (4,748 chunks
  under 13 levels), whose chunk and path a public schedule would give away. The operation's own
  AIR opens it with the same rows for every index: the row (80 block compressions and 4 parents
  up to its digest D; its words are R2's `embed`), chunk c = `token_id` / 32 of the list (16
  blocks) and its path, one row per level, up to the list's root, which the openings place into
  W's list of tensor digests. The index is in columns, the same on every row: c's bits are the
  counter of the chunk's blocks (counter binding) and the side of the node at each level
  (direction bits = index bits); the token id's halves, received from R1, are 32c + 2j + h, with j
  one-hot over the chunk's blocks and h the half of block j where D is received (offset
  selection), and the token id is below the vocabulary. BLAKE3's tree carries the odd last node of
  a level up instead of hashing it; the path carries c's node exactly where it is the level's last
  and even (c's bits from that level up are those of n − 1, whose bit there is 0), the level's row
  computing a compression nothing reads. Every index thus has the same 13 level rows and 16 block
  rows (rows past the end of a shorter last chunk are dummies too), and the proof reveals nothing
  about the id; by collision resistance of the compression, the opened row is the token id's and
  no other. An AIR of its own keeps the other operations' openings unchanged (private columns in
  theirs would widen every one; a lookup into the list would hash all of it, about 80,000
  compressions): a `gate` batch of 32 has the same 3,785 compressions and proves in 6.6 s (6.9 s
  before) at 4.5 GB, 11.2 MB.
- **Batches:** one proof covers up to 32 `q`, `k`, `v`, `gate` or `up` elements, 28 `lm_head`, 16
  `o`, 8 `down`, 40 `qk_norm` (every head row of a layer, q's and k's), 1,024 `rope`, 64
  `fa2_score`, 64 `fa2_state`, 48 `fa2_soft`, 8 `fa2_value`, 32 `fa2_norm` (every head of a
  layer), 64 `silu`, `mul`, `res1` or `res2`, or one RMSNorm row (`rms1`, `rms2`, `final_norm`)
  or embedding lookup, of one operation, layer and token, in challenge order (`zk_caps` in the run
  config changes the caps). The verifier forms the batches itself from the challenge.
- **Scope:** every operation takes every BF16 input as its reference computes it, the embedding
  lookup any row of a vocabulary of up to 2^20 rows: the GEMMs and
  the scores as the emulator does (subnormals, ±inf, whose products count as zero, and NaN as its
  `extract_parts` decodes them, the maximum exponent's floor of -200, block results that
  underflow to +0 or overflow to ±inf: `fixed_to_fp32_trunc`), and the value blocks too, with
  every FP32 accumulator as its `fp32_parts` decodes it (a subnormal one, and a NaN as exponent
  128 with its fraction: a committed accumulator is any pattern, and its rescale can be
  subnormal or the default NaN of inf · 0), partial last blocks included; the product, the
  residual add, RoPE's products and add, the rescale and RMSNorm's FP32 steps as numpy does on
  x86-64 (subnormals, results that underflow, rounded at 2^-149 or to ±0, or overflow to ±inf,
  BF16 results that round to inf, exact cancellation to +0, signed zeros, ±inf, and NaN: an
  invalid operation gives 0xFFC0, a NaN operand itself with its quiet bit set); RMSNorm's and
  QK-norm's sum and MUFU.RSQ over every exponent, a sum that overflows to +inf included
  (MUFU.RSQ(+inf) is +0 in the emulator); FlashAttention's running state, probabilities, lane
  sums and final division on every FP32 pattern of their inputs as numpy, `fma32` and the
  emulator's MUFU.EX2 and RCP compute them (±0, subnormals, ±inf, a rescale or a probability
  that MUFU.EX2 flushes to zero, overflow, the default NaN of inf · 0 or −inf + inf in a lane
  sum, a NaN accumulator, lanes without a key for m < 7, a total of ±0 or NaN that divides by
  1.0, ±inf); SiLU by its table. Rejected, and nothing else:
  1. two NaN operands of the product, the residual add, RoPE's products or add, or the
     rescale (a NaN accumulator and a NaN factor), whose result numpy takes from the first in
     some code paths and from the second in others (the second for scalars, as `poc/slices.py`
     calls all but the rescale, the first for arrays of length 1);
  2. a NaN in RMSNorm's or QK-norm's input or weight (it would reach the sum and MUFU.RSQ, or
     meet the NaN that an infinite input makes in the last multiply);
  3. RMSNorm over fewer than 16 rows to normalise: tokens, and for QK-norm tokens times heads
     (PyTorch then reduces with another tree);
  4. shapes the model does not have: a hidden size or (QK-norm) head dimension that is not a
     multiple of 128, a GEMM's or score's K that is not a multiple of 64, an odd head dimension
     (RoPE);
  5. in FlashAttention's softmax, which meets NaN and infinities from inputs without NaN only
     through a score that overflowed: a NaN score, running maximum or lane sum, and a NaN
     rescale factor where a lane's first key of a later tile reads it (elsewhere it is unread;
     none has an order, and `fma32`, the FP32 adds and MUFU.EX2 do not take NaN); inf − inf in
     prev_max − mx (prev_max = +inf, or both −inf) or in s·c − mx·c (s = mx = ±inf), whose default
     NaN MUFU.EX2 does not take; a tile whose maximum is a zero attained with both signs (numpy's
     `max` returns either by the zeros' places); in the final division a NaN partial sum
     (+inf − inf in l_0 + l_2 or l_1 + l_3), a subnormal total or a finite one above 2^126
     (MUFU.RCP's model, `mufu_rcp.rs`), and a product O[d] · inv from the pattern 0xFFFF8000 on (a
     NaN accumulator whose BF16 conversion wraps past 0xFFFF in `f32_to_bf16`).

  Edge-case vectors check it: from the emulator for the GEMMs
  (`zk/tests/full_range_vectors.json`, written by `zk/tests/gen_full_range_vectors.py`) and for
  FlashAttention's scores and value blocks (`fa2_vectors.json`, `gen_fa2_vectors.py`) and its
  softmax (`fa2_softmax_vectors.json`, `gen_fa2_softmax_vectors.py`: `poc/slices.py`'s
  `Token.compute` and `fa2_row`, and FlashAttention's order of lanes and blocks for every m up to
  4,096); from numpy for the product and the residual add (`zk/tests/pointwise_vectors.json`,
  `gen_pointwise_vectors.py`), and every pair of BF16 patterns against the machine's FP32
  (`exhaustive_bf16` in `zk/tests/pointwise.rs`, ignored by default: 7 minutes); from
  `poc/slices.py`'s `rope` for RoPE (`rope_vectors.json`, `gen_rope_vectors.py`); from
  `poc/slices.py`'s `rmsnorm` with the emulator's tree and MUFU.RSQ for RMSNorm and QK-norm
  (`zk/tests/rmsnorm_vectors.json`, `gen_rmsnorm_vectors.py`), and every mantissa of MUFU.RSQ
  against the H100's tables (`exhaustive_rsq` in `zk/tests/rmsnorm.rs`, ignored by default,
  needs `POC_TABLES`), and of MUFU.RCP, and every pattern of MUFU.EX2 (`mufu_vectors.json`,
  `gen_mufu_vectors.py`; `exhaustive_rcp`, `exhaustive_ex2` in `zk/tests/mufu.rs`). `prove`
  reports an element outside (or one whose relation does not hold) and gives it no proof, so it
  fails verification; the rest of its batch is proven. Of the 2,570 elements of the test
  vectors' honest run, none is outside.
- **Files:** `prove` writes one proof per batch, `proofs/zk_<t>/<i>.bin` (`zk_layer0_<j>/` for
  the layer-0 check of token j, whose statement with its commitment's root is in
  `proofs/layer0.pkl`), and puts `{"system": "zk", "batch": i}` in place of an element's
  placeholder proof; `verify` checks them with `poc-zk verify` from public data only, and the
  roots of W and R1 of a layer-0 check against its own.
- **A known hang:** Plonky3 0.8.0's hiding PCS holds a spin lock on its RNG across parallel work
  (`HidingFriPcs::get_quotient_ldes`) while the prover computes the AIRs' quotients in parallel;
  rarely a proof deadlocks on it (once in about 290 proofs here). `poc-zk prove` therefore proves
  each batch in a child process and starts it again after 120 s (`--timeout`), up to 3 times.

```
cd zk && cargo build --release            # zk/target/release/poc-zk (POC_ZK); Rust from rust-toolchain.toml;
                                          # build.rs runs python3 (or POC_PYTHON), standard library only
cargo test --release -- --test-threads=1  # AIRs, openings, tampering, 128-bit security, the command line,
                                          # every kind of opened value (tests/plan.rs), the embedding
                                          # lookup at a private row (tests/embed.rs),
                                          # the GEMM's edge cases (tests/full_range.rs), the product's and
                                          # the residual add's (tests/pointwise.rs), RMSNorm's and QK-norm's
                                          # (tests/rmsnorm.rs), RoPE's (tests/rope.rs), FlashAttention's (tests/fa2.rs,
                                          # tests/fa2_softmax.rs), MUFU.RCP's and EX2's (tests/mufu.rs)
POC_VECTORS=PACKAGE python -m pytest -s tests/test_zk_mlp.py    # on the test-vector package (POC_ZK_FULL=1: every batch)
```

Measured on the test vectors' honest run: all 2,568 elements of tokens 385 and 434 but their
embedding lookups in 858 batches, proven from the package's witnesses and verified, one batch at a
time on 4 cores (AMD Ryzen AI MAX+ 395, 11 GB), and the two lookups since:

| | Batches | Elements | Prove / batch (median, range) | Verify / batch | Proof |
|---|---|---|---|---|---|
| `embed` | 2 | 2 | 0.7 s (0.7–0.7) | 0.20 s | 19.1 MB |
| `rms1` | 24 | 24 | 2.7 s (2.5–2.8) | 0.21 s | 11.0 MB |
| `rms2` | 20 | 20 | 2.6 s (2.5–2.7) | 0.21 s | 11.0 MB |
| `final_norm` | 2 | 2 | 2.6 s (2.6–2.6) | 0.21 s | 11.0 MB |
| `q` | 69 | 188 | 2.3 s (2.0–3.8) | 0.21 s | 11.2 MB |
| `k` | 34 | 49 | 2.1 s (2.0–2.3) | 0.21 s | 11.2 MB |
| `v` | 29 | 38 | 2.2 s (2.1–2.3) | 0.21 s | 11.2 MB |
| `o` | 67 | 195 | 2.7 s (2.2–4.1) | 0.21 s | 11.2 MB |
| `gate` | 72 | 476 | 2.9 s (2.1–4.1) | 0.21 s | 11.2 MB |
| `up` | 72 | 449 | 2.9 s (2.2–4.0) | 0.21 s | 11.2 MB |
| `down` | 85 | 432 | 6.0 s (2.8–6.9) | 0.21 s | 11.2 MB |
| `lm_head` | 8 | 196 | 6.8 s (3.8–7.0) | 0.21 s | 11.2 MB |
| `qk_norm` | 35 | 49 | 2.0 s (2.0–2.4) | 0.21 s | 11.0 MB |
| `rope` | 39 | 50 | 2.0 s (2.0–2.2) | 0.21 s | 10.8 MB |
| `fa2_score` | 36 | 50 | 2.0 s (2.0–2.2) | 0.21 s | 11.2 MB |
| `fa2_state` | 37 | 50 | 2.0 s (2.0–2.1) | 0.21 s | 10.9 MB |
| `fa2_soft` | 36 | 50 | 2.0 s (2.0–2.1) | 0.21 s | 11.2 MB |
| `fa2_value` | 38 | 50 | 2.2 s (2.0–3.5) | 0.21 s | 11.3 MB |
| `fa2_norm` | 39 | 50 | 2.0 s (2.0–2.1) | 0.21 s | 10.9 MB |
| `silu` | 38 | 50 | 1.3 s (1.3–1.4) | 0.21 s | 10.3 MB |
| `mul` | 35 | 50 | 2.0 s (1.9–2.1) | 0.21 s | 10.6 MB |
| `res1` | 17 | 21 | 2.0 s (2.0–2.1) | 0.21 s | 10.6 MB |
| `res2` | 26 | 29 | 2.0 s (1.9–2.1) | 0.21 s | 10.6 MB |

Proving all of them took 46 minutes, at 4.6 GB peak memory (verify: the mean per batch of each
token); two proofs met the known hang below and were started again after 120 s. The test
vectors' cached-context set, 80 scores and value blocks of a request after 20,000 cached
positions, whose key and value rows are R0's, takes 8 batches: 3.6–4.5 s per batch of scores,
5.5–5.9 s of value blocks, at 4.1 GB. At the caps (synthetic data, one run each
of `cargo test --release --test poc bench -- --ignored` with `POC_OP` and `POC_N`): 32 `gate`
elements 6.1 s at 4.5 GB peak memory, 8 `down` 6.1 s at 4.5 GB, 32 `q`, `k` or `v` 6.5–6.8 s at
4.5 GB, 16 `o` 5.9 s at 4.2 GB, 28 `lm_head` 6.7 s at 4.5 GB, 40 `qk_norm` 3.8 s at 2.4 GB,
1,024 `rope` 2.2 s at 1.6 GB, 64 `fa2_score` 3.5 s at 2.7 GB (4.1 GB when every key row lies in
a chunk of its own, the openings' 4,096 rows), 64 `fa2_state` 3.3 s at 2.2 GB, 48 `fa2_soft` 3.3 s
at 2.6 GB, 8 `fa2_value` 5.5 s at 4.1 GB, 32 `fa2_norm` 4.1 s at 3.0 GB, 64 `silu` 1.8 s at
1.5 GB, 64 `mul` 2.4 s at 1.9 GB, 64 `res1` or `res2` 2.0–2.1 s at 1.6 GB, an RMSNorm row 2.5 s
at 1.8 GB, the embedding lookup (one per token) 0.7 s at 0.4 GB, 19.1 MB (two AIRs of BLAKE3 rows:
the openings' 153 compressions and the lookup's 113); each verifies in 0.17–0.27 s. After a 20,000-position cached context, with the
elements far apart (`bench_at_caps`, the statements of the security test): 64 `fa2_state` 4.0 s
at 2.9 GB (1,841 compressions), 48 `fa2_soft` 5.2 s at 4.0 GB (each key the first of its lane in a
tile, whose rescale reads another tile's lane sum: 3,416 compressions, the openings' 4,096 rows),
32 `fa2_norm` 4.0 s at 3.0 GB (1,795). A proof is about 11 MB whatever its batch: opening the BLAKE3 rows (9,168 columns)
at 114 FRI queries dominates it (the embedding lookup has two AIRs of them: 19 MB). FRI has blowup 4, 114 queries and 16 bits of grinding: 128 bits
proven security for every operation at its cap.

## Results (H100, measured)

Runs `runs/b3_smoke500`, `runs/b3_smoke500_cheat` and `runs/b3_smoke8000`. Serving-path times are
medians of 15 rounds, interleaved in rotating order; the hash alone is timed with CUDA events. The
CPU times (round two, prove, verify) are from one job at a time on the node.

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

These runs used the placeholder for the embedding lookup and the layer-0 checks. In zero knowledge
the verdicts are the same on the test-vector package (`tests/test_zk_mlp.py`): token 20's embedding
lookup gets no proof (`hidden_prefix_kv_shared`: its committed embedding is the hidden token's, the
relation fails), and of the layer-0 checks of `hidden_prefix_layer0` those of the replaced tokens 1
and 33 fail, in the elements that write R1's committed rows (of 1,024 each, 1,022 and 1,024
`v_proj` outputs, 1,022 and 1,021 RoPE values), while those of tokens 51 and 71 and the honest
run's three hold.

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

**Round one costs under 1 ms.** At 500 tokens the 0.60 ms is: 0.26 ms for keeping references to
the tensors (Python work per layer, visible because a 500-token prefill in eager HF is bound by
kernel launches), 0.20 ms for the hash, and the rest for the hasher's setup and reading back the
root. At 8,000 tokens the difference is below the run-to-run spread of the prefill (±3 ms); the
hash alone is 0.34% of it. The kernel hands each thread 16 chunks (tuned for 50 GB), so a 76 MB
message keeps only about 4,700 threads busy, which is why it reaches 0.38 TB/s at 500 tokens and
1.57 TB/s at 8,000. For comparison, SHA-256 over the same data on one CPU core,
after synchronous copies off the GPU: 101 ms and 1.19 s.

### Scaling up (measured)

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

## Setup

One NVIDIA H100 (every result here is from an H100 80GB HBM3, SXM), CUDA 13, Python 3.12.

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
- **Model:** `Qwen/Qwen3-4B` from Hugging Face, in the local cache (`HF_HOME`).
- **GPU BLAKE3 kernel** (`poc/b3gpu.py`): compiled on first use (nvcc and ninja, `CUDA_HOME`),
  cached in `build/b3gpu/`. `scripts/bringup_b3gpu.sh` runs its self-test under compute-sanitizer
  first, then at full speed.
- **Machine settings** (where the tables are, the Python and paths for jobs, Slurm partition and
  node) are environment variables, or lines in a `local.env` file in the repository root; see
  `poc/config.py`.

## Running

```
python -m poc.cli all runs/NAME [--set seq_len=500 ...]   # everything in one GPU process
```
or phase by phase (`init`, `commit-weights`, `serve`, `challenge1`, `replay`, `commit2`,
`challenge2`, `prove`, `verify`); `poc/jobs.py` runs a phase as a Slurm job or, without Slurm, as a
local process. Settings and their defaults are in `poc/protocol.py` (`DEFAULTS`). `runs/NAME/public`
is what the verifier sees, `runs/NAME/private` is the prover's. The repository keeps the `public/`
outputs of every run cited here (configs, roots, challenges, verdicts) and the public weights
commitment (`runs/weights_qwen3_4b/root.json`); the prover's data and keys are not in it, so a run
is reproduced by running it again.

```
python tests/test_relations_on_bundle.py [BUNDLE_DIR]   # every relation against an independent H100 capture
```
checks the element relations against Qwen3-4B layer 20 on 500 tokens, every op's inputs and outputs
as written by the H100 kernels, captured with the predictor repository's tools rather than this
repository's GPU code (`zk_testdata_L20_S500_H100`, 5 GB, `POC_BUNDLE`): 5,855 elements of every
kind, 0 mismatches; 0 of 352 FlashAttention rows differ.

`emulator/` is an unmodified copy of the bit-exact emulator (`emulator/VENDORED.txt`).
`data/moby_dick.txt` is the prompt text (public domain); `data/blake3_test_vectors.json` are the
official BLAKE3 test vectors. Licence: Apache-2.0 (`LICENSE`); third-party code and data, with
their licences, are listed in `THIRD_PARTY_NOTICES.md`.

## Limits

- Prefill, batch 1, one sequence, optionally continuing an earlier request's KV cache
  (`context_len`, a multiple of 16; honest prover only). No decode, no sampler (temperature, top-p,
  random draw).
- H100 only, and `seq_len >= 385`: below that FlashAttention-2 uses kernels the emulator does not
  model. cuBLAS must not pick a split-K kernel; the round-one job reports the kernels it saw.
- RoPE's cos/sin tables are produced on the GPU and checked against the verifier's own (above); at
  about 1e-4 of the entries either BF16 neighbour is accepted.
- Layer-0 spot checks are off by default (`layer0_checks: 0`); each one is 68 proofs, about 7 minutes to
  prove and 770 MB (above).
- FlashAttention's interior values are emulator values, validated through the output match.
- R1 is hashed on the GPU. W and R2 are hashed on the CPU with BLAKE3 compiled by numba (about
  0.5 GB/s on 10 cores; `blake3.FAST = False` switches to the numpy / pure-Python reference, which
  the self-test checks against the official vectors too); "GPU estimate" times divide R2's size by
  the GPU kernel's rate measured in round one.
- Runs served before round one recorded the W root (every run in `runs/` except the notebook's) are
  verified against the current W root; the verdict says so (`weights_root_recorded_at_round_one:
  false`).
- The placeholder hands the commitment's key to the verifier in plaintext with every opening. With
  the key and the sibling chaining values of the opened paths, anyone can test guesses for unopened
  chunks; per-leaf salts would not have this property. In the real proof
  the key, chunks and paths are private witness, so this only matters if values are ever opened in
  plaintext without a proof.
