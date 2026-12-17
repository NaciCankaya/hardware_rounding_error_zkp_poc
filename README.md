# Sampled replay of GPU inference, with zero-knowledge proofs of its elements

Floating-point rounding errors produced by ML hardware are understandable and predictable, with
full-software emulation. The emulator and its validation are in
[hardware_rounding_error_predictor](https://github.com/NaciCankaya/hardware_rounding_error_predictor),
documented in [arXiv:2606.00279](https://arxiv.org/abs/2606.00279). This repository builds a
verification protocol on it.

A proof of concept for verifying GPU inference bit for bit by sampling: the prover commits to its
computation, the verifier samples small pieces of it, and each sampled piece is proven to be
exactly what the hardware and software stack computes. Every element kind and the layer-0 spot
checks have real zero-knowledge proofs (`zk/`, [below](#zero-knowledge-proofs)).
The **placeholder** (`poc/placeholder.py`), which hands the witness over in plaintext, is left as
the plaintext reference the proofs are tested against; no verdict depends on it. Everything
around the proofs is real.

**Scenario:** prefill inference, Qwen3-4B, one H100, stock HuggingFace transformers with cuBLAS and
FlashAttention-2 2.8.3, batch 1. Generated tokens and padded batches have their own protocol,
with zero-knowledge proofs too ([below](#the-decode-protocol)).

Start with `poc.ipynb`. It runs the whole protocol and is checked in with its outputs. `decode.ipynb` does the same
for a batch of generated tokens.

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
and received, with the key it got (`poc client`; [T](#t-the-clients-commitment-of-the-token-ids)).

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

**R1 (round one, on the serving path)** (`poc/r1.py`), computed on the GPU by a keyed-BLAKE3 kernel
(`poc/b3gpu.py`; its BLAKE3 rounds follow Pearl Research Labs' CUDA implementation, see
`THIRD_PARTY_NOTICES.md`). The message is

    token ids (uint32, zero-padded to whole 1024-byte chunks) ‖ last-layer hidden states [M, 2560]
    ‖ K₀ ‖ V₀ ‖ K₁ ‖ V₁ ‖ … ‖ K₃₅ ‖ V₃₅          (each [M, 8 KV heads, 128], BF16, token-major)

where K_l and V_l are exactly the tensors FlashAttention reads (post-RoPE keys, `v_proj` values).
They are hashed where they are: nothing is copied off the GPU, and only the 32-byte root leaves
it. One head's key row is a quarter of a chunk, a hidden-state row exactly 5 chunks.

They are hashed as the prefill produces them (`b3gpu.Stream`, `gpu.R1Stream`). Each aligned group of
128 chunks is a complete BLAKE3 subtree, so a group that lies inside one launch's data is reduced to
its 32-byte chaining value at once; only the groups a launch boundary cuts keep their chunks' values
until the end. The root is the standard keyed BLAKE3 of the message above. A launch costs about the
same GPU and CPU time at any size (about 30 and 13 µs), so the key and value rows go by groups of
consecutive layers, each group hashed once its last layer's attention has run, with as many layers
as fit in 64 MiB: a 500-token prompt is three launches, and from about 16,000 tokens each layer is
its own. At most 64 MiB plus one layer is kept beyond the forward's own tensors (counting the
storage a layer keeps alive, an earlier request's context included).

| Round one on Qwen3-4B, H100 NVL | 500 tokens | 4,096 tokens | 16,000 tokens | 500 after 8,000 |
|---|---|---|---|---|
| Extra peak GPU memory, keeping the rows and hashing at the end | 73 MiB | 596 MiB | 2,328 MiB | 1,268 MiB |
| Extra peak GPU memory, hashed as produced | 0.03 MiB | 0.2 MiB | 0.8 MiB | 0.2 MiB |
| Time added to the prefill, keeping and hashing at the end | +3.7% | +1.6% | +0.7% | |
| Time added to the prefill, hashed as produced | +3.7% | +0.8% | +0.3% | |

Times are medians of 15 rounds (7 at 16,000 tokens) in rotating order on random prompts
(`research/round1_prefill_timing.py`). Hashing as produced takes about the same time as keeping
the rows and hashing at the end; what it saves is the memory. At 500 tokens the figure moves by more
than a percentage point between runs: round one adds 1.0 to 1.5 ms to a prefill of 26 to 27 ms, of
which the hash kernels' own GPU time is 0.23 ms. Per request on the serving path, decode included:
the table below.

Decode (`b3gpu.DecodeStream`, `poc/decode_hash.cu`) hashes each forward's last-layer output as it
returns, every sequence with its own key, keeping 12 KiB per sequence plus 32 bytes for every 128 KiB
hashed. When generate ends, one pass finishes all the sequences' trees: it adds their token ids and
reads their keys and values in place from HF's cache. Over a whole generate this added less than
0.01 MiB to the peak GPU memory, for one prompt of 520 or 16,000 tokens, four of 520 to 1,851 and
two of 63 and 64; gathering each sequence's rows and hashing them after generate added up to
1,223 MiB (at 16,000 tokens). The decode kernels are written for Qwen3-4B's shapes (36 layers, hidden
size 2,560, 8 key/value heads of 128) and refuse others.

Same roots both ways in every case, prefill (with and without key and value rows, after an earlier
request's context, with the hidden-prefix prover's patch, with device-checked kernels) and decode:
`research/round1_stream_check.py`. Both streams' kernels pass compute-sanitizer's memory, race,
barrier and initialisation checks: `scripts/bringup_b3gpu.sh` runs the self-tests under all four
tools, and `tests/test_b3gpu.py` runs them at full speed.

**Round one's cost per request.** The serving path as served against the plain prefill or generate,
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
| 32,000 tokens in 4 chunks of 8,000 | 2,095 ms | 2,102 ms (+7.3 ms, +0.35%) | 4.88 GB | 7.71 ms |
| 32,000 tokens in 8 chunks of 4,000 | 2,192 ms | 2,204 ms (+11.2 ms, +0.51%) | 4.88 GB | 10.43 ms |
| Decode: 4 prompts (7,900 tokens), 24 new tokens each | 1.34 s | 1.35 s (+0.48%) | 1.2 GB | 2.4 ms |
| Decode: 4 prompts, 256 new tokens each | 11.01 s | 11.07 s (+0.48%) | 1.4 GB | 15.9 ms |
| Decode: 64 prompts (126,500 tokens), 24 new tokens each | 9.30 s | 9.31 s (+0.13%) | 19.5 GB | 15.6 ms |
| Decode: 64 prompts, 256 new tokens each | 37.56 s | 37.65 s (+0.24%) | 21.8 GB | 22.2 ms |

Beyond its kernels, round one costs CPU time per request and per launch, about 1 ms at 500 tokens,
which is why short requests show the largest share. Serving engines prefill a long request in chunks
of a few thousand tokens; each chunk here reads the cache of those before it and commits its own
positions as its forward produces them, one root per chunk, as the 2,000 new tokens on a cache do. A
chunk adds about 1.4 ms, so 4,000-token chunks cost +0.5% where the request in one forward costs
+0.23%. At 8,000 tokens the added time moved between 1.3
and 2.4 ms (+0.45% to +0.8%) across runs that day. Serving also computes T on the CPU, 0.07 ms at 500
tokens to 1.1 ms at 20,000, outside these times. The November figures in
[Results](#results-h100-measured) come from an H100 SXM, whose prefill is about a quarter faster at
8,000 and 16,000 tokens, and from the earlier path.

Concurrent requests' prefill chunks in one forward are not measured: the PoC captures round one in a
batched forward for decode only. `research/vllm_overhead/` estimates round one in vLLM 0.28.1, which
prefills in chunks of up to 16,384 tokens per forward alongside up to 256 concurrent requests: from
vLLM's measured times and the hash kernels' measured speed, round one would take 0.4–0.5% of a whole
batch's time for Qwen3-4B, 0.1% for Qwen3-32B on one GPU and 0.12–0.15% on two. The estimate counts
GPU time only, about 30 µs per launch, and no integration is built. On HF, round one also costs about
0.9 ms of CPU time per 500-token prefill beyond its kernels; vLLM prefills 512 tokens of Qwen3-4B in
13 ms, so an integration that paid that time on the critical path would add about 7% there.

Until these measurements the `benchmark` phase and decode's timing ran the serving path with CUDA
events around every hash launch inside the timed rounds. The events cost 0.2 ms at 500 tokens and
0.8 ms at 8,000, and 0.2 percentage points of decode's generate; the notebook's +5.3% includes them.
Both now time the path as served and take the kernels' time from separate runs.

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

### T: the client's commitment of the token ids

R1 is keyed with the prover's key, so from R1's root a client cannot tell whether the token ids every proof is
about are the ones it sent and received. Round one therefore also publishes T for each sequence (`poc/tokens.py`):
the bytes of R1's token section (the ids as uint32, zero-padded to whole chunks) under a fresh key that the prover
gives only that sequence's client, with the response. The client recomputes T's root from its tokens and the key
(`poc client`). The verifier sees neither. It checks a zero-knowledge proof that R1's token section is T's, word for
word (`zk/src/bind.rs`): one column of words, each sent on the bus as word j of R1 and of T, whose openings receive
every word once. It is proven for every sequence, not sampled: one proof of about 300 BLAKE3 compressions for
2,000 ids, about a second. In a batch, each client gets only its own key.

Without T, the hidden-prefix prover ([Results](#results-h100-measured)) could also commit honestly, with the ids it
computed: every check would pass, and the client could not tell. With T, round one's ids must be the client's, and
the layer-0 spot checks then catch the rows computed from other ids.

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
With N of M columns checked (drawn without replacement), K columns holding a lie, and s the chance that a
checked lying column's lie is sampled, a lie evades with probability E[(1 − s)^J], J hypergeometric (N
draws, K of M marked): about e^(−N·q·s) with q = K/M when N is much smaller than M. In general the
columns' lies differ, and the exact probability is the mean over all N-column draws of the product of
their miss probabilities (`sampling.request_evasion`). The two levels do not combine into a bound on
the request's total faked work: a lie concentrated in few columns evades whenever none of them is
drawn, however large it is. What a request's challenge does bound is the number of columns: with 2 of
500 positions challenged, as in the demo, a lie must reach at least 277 of them to be caught with
probability 80% (`sampling.columns_for_detection`); a deployment draws its N from many requests.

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
work per unit of risk wherever they cheat within a column. Once a column is challenged, its faked
elements are all missed with probability at most e^(−λ · their work), so faking more than
`ln(1/evasion) / λ` multiply-accumulates in it is caught with probability at least 1 − `evasion`.
This is a statement about a challenged column, not about the request (above). Sampling bounds how
much can be wrong, not whether one element is wrong: the single flipped bit in the notebook's cheater
demo is sampled with probability about 2·10⁻⁶ unless forced.

**By threshold and confidence** (`bound` and `confidence` in the config, in place of `phi`):
λ = ln(1/(1 − confidence)) / (bound · W) for a challenged token of work W, so faking more than a share
`bound` of its work is caught with probability at least `confidence`, given that the token is challenged. The expected number of samples,
ln(1/(1 − confidence)) / bound, is then the same for every model (2,302 for 0.1% at 90%), while `phi`
gives a larger model more of them: at `phi` = 0.1% Qwen3-32B draws about 3,000 per token, Qwen3-4B
about 990.

**Combined weighting** (`weighting: "combined"`, `phi_bits`): p = min(1, max(λ_w·work, λ_b·bits)),
with λ_w set so the work rule alone proves `phi` of the work and λ_b so the bits rule alone samples
`phi_bits` of the token's output bits. Both bounds hold at once in a challenged column: skipped work at
most ln(1/evasion)/λ_w, falsified output bits at most ln(1/evasion)/λ_b. Work and output bits are fixed by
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
lookup, RMSNorm, `k_proj`/`v_proj`, QK-norm, RoPE, each element of it proven in zero knowledge
([below](#layer-0-spot-checks-in-zero-knowledge)). One check is about 5.2M multiply-accumulates
(0.13% of a token's work), so a verifier can afford many: with c checks drawn without replacement, a
replaced or shifted prefix of P tokens out of M is caught with probability 1 − C(M − P, c)/C(M, c)
(95.0% for 46 of 500 with 30 checks; 1 − (1 − P/M)^c = 94.5% is a slightly lower approximation). The RoPE tables come from the verifier: `poc/rope.py` computes them from the
positions (float64 cos/sin) and accepts either BF16 neighbour only where the value lies within 4
FP32 ulps of a rounding midpoint, where CUDA's cosf/sinf may land on the other side (6 of 128,000
entries at 500 tokens, 8 of 2 million differ in practice at 8,000).

**They do not close the general case.** A prover that knows layer 0 is checked commits honest
layer-0 rows for the prefix positions and swaps those positions' residual stream for the hidden
prompt's state after layer 0, or after any later layer; everything downstream is again honest
arithmetic. The false elements are then the residual adds of one layer in the prefix positions' own
columns. They are found only if one of those positions is challenged, 1 − C(M − P, n)/C(M, n) with
n challenged tokens (17.6% for 46 of 500 with n = 2), and the false adds are sampled: 0.06% per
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
`placeholder.prove` holds to `poc/zk.py`, and `protocol.verify` checks zero-knowledge proofs only
(its verdict's `by_system` counts every element as `zk`). `verify`, and `verify_layer0` for a whole
layer-0 spot check, remain the plaintext reference of the relations, which the tests hold the
proofs to (`tests/test_zk_mlp.py`, `scripts/check_vectors.py`).

## Zero-knowledge proofs

The elements of the MLP have real zero-knowledge proofs (`zk/`, Plonky3 STARKs, called from
`poc/zk.py`): `("rms", l, 2)`, `("gemm", l, "gate" | "up" | "down", n)`, `("silu", l, j)`,
`("mul", l, j)` and `("res", l, 2, j)`; the last layer's `res2` writes the token's row of R1's
`hidden`, opened from R1 as the attention block's key and value rows are (below). So have the
attention block's elements, the elements around the layers and the layer-0 spot checks (the
sections after this one): every element kind.

- **What a proof shows:** with the same statement and witness as the placeholder's, the openings
  hash to the W and R2 roots under keys that hash to the key commitments (keyed BLAKE3 inside the
  circuit), and the committed outputs are the relation on the committed inputs, bit for bit as on
  the H100: the K-walk of block FMAs and the BF16 epilogue, RMSNorm with PyTorch's reduction tree
  and MUFU.RSQ, SiLU (its table computed from the formula at build time and checked against the
  H100's, `data/h100_tables.sha256`), the product and the residual add. Keys, values and paths stay
  private.
- **The lookups' terminals are masked:** a proof also publishes one LogUp terminal per AIR, the
  sum of its lookups' fractions under the proof's public challenges. A table's is a function of
  how often each entry is looked up, an operation's of the values it sends: in a small batch, of
  a few private values (one SiLU: its input), so anyone could confirm a guess of them. Every AIR,
  the tables included, therefore also looks up the 5 keys of a bus of its own, with
  multiplicities the prover draws at random for each AIR and proof, and a table of the 5 keys
  counts their sums (`zk/src/mask.rs`). Each published terminal is then uniformly random: 5 keys
  because the challenge field has degree 5 over Goldilocks, so their fractions span it (with 4,
  a guess is still confirmed); the keys' table's terminal is minus the others' sum. The keys are
  constants and the table's preprocessed, so a mask balances no other message.
  `zk/tests/mask.rs` recovers a SiLU's input from the SiLU table's terminal without masks and
  with masks of 4 keys, finds every input consistent with 5, and rejects masks that do not
  balance. Each AIR has 5 more columns and one more LogUp column for it, and a proof one more
  AIR: 1.1–1.4% more bytes (one SiLU 10.29 → 10.41 MB, two `gate` rows 11.21 → 11.36 MB, an
  RMSNorm row 10.97 → 11.12 MB). The other sizes and times in this README were measured
  before.
- **Batches:** one statement covers up to 32 `gate` or `up` elements, 8 `down`, 64 `silu`, `mul` or
  `res`, or one RMSNorm row, of one layer and token, in challenge order (`zk_caps` in the run
  config changes the caps). The verifier forms the batches itself from the challenge.
- **Bundles:** the batches of a token share proofs (below): one proof covers a bundle of batches.
- **Scope:** every operation takes every BF16 input as its reference computes it: the GEMMs as
  the emulator does (subnormals, ±inf, whose products count as zero, and NaN as its
  `extract_parts` decodes them, the maximum exponent's floor of -200, block results that
  underflow to +0 or overflow to ±inf: `fixed_to_fp32_trunc`); the product, the residual add
  and RMSNorm's FP32 steps as numpy does on x86-64 (subnormals, results that underflow, rounded
  at 2^-149 or to ±0, or overflow to ±inf, BF16 results that round to inf, exact cancellation
  to +0, signed zeros, ±inf, and NaN: an invalid operation gives 0xFFC0, a NaN operand itself
  with its quiet bit set); RMSNorm's sum and MUFU.RSQ over every exponent, a sum that
  overflows to +inf included (MUFU.RSQ(+inf) is +0, on the H100 as in the emulator); SiLU by its table.
  Rejected, and nothing else:
  1. two NaN operands of the product or the residual add: numpy returns the second for
     scalars, as `poc/slices.py` calls them, and the first for arrays of length 1;
  2. a NaN in RMSNorm's input or weight (it would reach the sum and MUFU.RSQ, or meet the NaN
     that an infinite input makes in the last multiply);
  3. RMSNorm over fewer than 16 tokens (PyTorch then reduces with another tree);
  4. shapes the model does not have: a hidden size that is not a multiple of 128, a GEMM's K
     that is not a multiple of 64.

  Edge-case vectors check it: from the emulator for the GEMMs
  (`zk/tests/full_range_vectors.json`, written by `zk/tests/gen_full_range_vectors.py`); from
  numpy for the product and the residual add (`zk/tests/pointwise_vectors.json`,
  `gen_pointwise_vectors.py`), and every pair of BF16 patterns against the machine's FP32
  (`exhaustive_bf16` in `zk/tests/pointwise.rs`, ignored by default: 7 minutes); from
  `poc/slices.py`'s `rmsnorm` with the emulator's tree and MUFU.RSQ for RMSNorm
  (`zk/tests/rmsnorm_vectors.json`, `gen_rmsnorm_vectors.py`), and every mantissa of MUFU.RSQ
  against the H100's tables (`exhaustive_rsq` in `zk/tests/rmsnorm.rs`, ignored by default,
  needs `POC_TABLES`). `prove` reports an element outside (or one whose relation does not
  hold) and gives it no proof, so it fails verification; the rest of its batch is proven. Of
  the 2,570 elements of the test vectors' honest run, every one of them covered now, none is
  outside (`poc-zk check`).
- **Files:** `prove` writes one proof per bundle, `proofs/zk_<t>/<i>.bin` (i the bundle's first
  batch; `zk_layer0_<j>/` for the layer-0 spot check of token j), and puts `{"system": "zk",
  "batch": i}` in place of an element's placeholder proof, or `{"system": "zk", "batch": i,
  "error": kind}` for one it could not prove: the kind only, since the reason may hold private
  values (the token id of an embedding lookup); the reason stays in the prover's summary.
  `verify` checks them with `poc-zk verify` from public data only and counts the elements per
  proof system (`by_system`: every one `zk`).
- **A hang, fixed:** Plonky3 0.8.0's hiding PCS holds a spin lock on its RNG across parallel work
  (`HidingFriPcs::get_quotient_ldes`) while the prover computes the AIRs' quotients in parallel;
  rarely a proof deadlocked on it (once in about 290 proofs; 7 of 271 attempts in the honest 500-token
  prove phase, 18–19 Nov), its threads spinning. Tests that prove in parallel threads hit it far more
  often (2 of 4 runs of `cargo test --release --test poc` hung, with or without the terminals' masks
  above). `zk/vendor/p3-fri` is p3-fri 0.8.0 with Plonky3 0.9.0-rc.2's fix: it locks only to seed a
  local RNG (`zk/vendor/p3-fri/VENDORED.txt`, `[patch.crates-io]` in `zk/Cargo.toml`). Three runs of
  that prove phase, 396 proofs, had no hang (20 Nov); the unpatched verifier accepts their proofs.
  `poc-zk prove` still proves each bundle in a child process and starts it again after 60 s per 4,096
  BLAKE3 compressions (`--timeout`; the slowest proof took 18.5 s), up to 3 times, and the tests still
  run with `--test-threads=1`.

```
cd zk && cargo build --release            # zk/target/release/poc-zk (POC_ZK); Rust from rust-toolchain.toml;
                                          # build.rs runs python3 (or POC_PYTHON), standard library only;
                                          # for the CPU it is built on (zk/.cargo/config.toml: AVX-512 where
                                          # there is one, 2.4x faster proofs): build where it runs
cargo test --release -- --test-threads=1  # AIRs, openings, tampering, 128-bit security, the command line,
                                          # the masks of the lookups' terminals (tests/mask.rs),
                                          # the embedding lookup at a private row (tests/embed.rs),
                                          # the GEMM's edge cases (tests/full_range.rs), the product's and
                                          # the residual add's (tests/pointwise.rs), RMSNorm's (tests/rmsnorm.rs)
POC_VECTORS=PACKAGE python -m pytest -s tests/test_zk_mlp.py    # on the test-vector package (POC_ZK_FULL=1: every batch)
```

Measured on the test vectors' honest run, one proof per batch (before bundles): all 1,506 covered
elements of tokens 385 and 434 in 348 batches, proven from the package's witnesses and verified,
one batch at a time on 4 cores (AMD Ryzen AI MAX+ 395, 11 GB):

| | Batches | Elements | Prove / batch (median, range) | Verify / batch | Proof |
|---|---|---|---|---|---|
| `rms` | 20 | 20 | 2.5 s (2.4–2.6) | 0.19 s | 11.0 MB |
| `gate` | 72 | 476 | 2.8 s (1.9–4.4) | 0.19 s | 11.2 MB |
| `up` | 72 | 449 | 2.8 s (2.1–3.7) | 0.19 s | 11.2 MB |
| `down` | 85 | 432 | 5.5 s (2.6–6.4) | 0.19 s | 11.2 MB |
| `silu` | 38 | 50 | 1.2 s (1.2–1.3) | 0.19 s | 10.3 MB |
| `mul` | 35 | 50 | 1.9 s (1.9–2.0) | 0.19 s | 10.6 MB |
| `res` | 26 | 29 | 1.9 s (1.9–2.0) | 0.19 s | 10.6 MB |

Proving all of them took 18 minutes, at 4.5 GB peak memory. At the caps (synthetic data, one run each
of `cargo test --release --test poc bench -- --ignored` with `POC_OP` and `POC_N`): 32 `gate`
elements 6.1 s at 4.5 GB peak memory, 8 `down` 6.1 s at 4.5 GB, 64 `silu` 1.8 s at 1.5 GB, 64
`mul` 2.4 s at 1.9 GB, 64 `res` 2.1 s at 1.6 GB, an RMSNorm row 2.5 s at 1.8 GB; each verifies in
0.17–0.23 s. A proof is about 11 MB whatever its batch: opening the BLAKE3 rows (9,168 columns)
at 114 FRI queries dominates it. FRI has blowup 4, 114 queries and 16 bits of grinding: 128 bits
proven security for every operation at its cap.

### Attention block

The same statement, batching and proof system cover every element of the attention block:

| Element | Operation | Cap per batch |
|---|---|---|
| `("rms", l, 1)` | RMSNorm on the layer's input (`res2` of the layer before, the embedding row for layer 0) | one row |
| `("gemm", l, "q" \| "k" \| "o", n)` | K-walk and BF16 epilogue | 32, 32, 16 |
| `("gemm", l, "v", n)` | the same; the output is a value of the token's rows in R1 | 32 |
| `("qk_norm", l, "q" \| "k", h)` | RMSNorm over one head row of 128 values | one row |
| `("rope", l, "q" \| "k", j)` | two BF16 products with the public cosine and sine, and their sum; the keys' output is a value of the token's rows in R1 | 64 |
| `("fa2_score", l, h, n)` | K-walk of 8 block FMAs, FP32 result | 64 keys of one head |
| `("fa2_state", l, h, tile)` | the running maximum over the tile's scores and the tile before; the rescale factor MUFU.EX2((prev − max) · c) | 32 tiles of one head |
| `("fa2_soft", l, h, n)` | the probability MUFU.EX2(fma(score, c, −max · c)), its BF16 rounding, and the lane's running sum (an add, or fused with the rescale) | 48 keys of one head |
| `("fa2_value", l, h, block)` | per output value: the rescale of the accumulator and one block FMA over the block's 16 probabilities and value-row entries | 8 blocks of one head |
| `("fa2_norm", l, h)` | the softmax sum (three FP32 adds), MUFU.RCP, and 128 products rounded to BF16 | 16 heads |
| `("res", l, 1, j)` | residual add | 64 |

- **R1 and R0 inside the proof:** `v`, the keys' `rope`, `fa2_score` and `fa2_value` open the round-one commitment, and the earlier
  request's for cached positions: chunks of the one message with their paths to the public root, in
  the same opening circuit. Their statement also names the roots and key commitments of R1 and R0,
  the token's position, the request's tokens and the context length, which fix where the rows are.
  In the protocol variant without key and value rows in round one (`r1_kv: false`) the four open
  them in R2, where the token's round two commits them (a tensor per layer, KV head and kind, of
  the positions up to the token's, `slices.r2_groups(kv_rows=True)`); the circuits are the same,
  only the openings differ.
- **FP32 values:** a score reaches the opening circuit as the two 16-bit halves of its pattern.
- **RoPE's constants:** the statement carries the public cosine and sine of the token's position;
  the sign of the rotated value is moved into the sine, which is exact for every value but NaN.
- **Rejected,** besides the MLP's list: QK-norm over fewer than 16 head rows (tokens × heads), and
  a NaN in a head row that RoPE reads.
- **MUFU.EX2 and MUFU.RCP** are a small ROM with one quadratic interpolation each (`zk/src/ex2.rs`,
  `zk/src/rcp.rs`), as MUFU.RSQ is. `research/ex2_datapath.py` and `research/rcp_datapath.py` check
  the closed forms against the measured tables on every input (0 of 4,278,190,082 non-NaN inputs
  differ for EX2, 0 of 2,113,929,217 positive normal inputs with a normal result for RCP).
- **The fused multiply-add** (`zk/src/fma.rs`) rounds once, as the H100's instruction does: its
  function and `fma32` of `poc/bf16.py` equal the hardware's results on operand triples that tell
  one rounding from two (`tests/fma32_h100_vectors.json`; a product and sum through float64,
  rounded to float32 afterwards, differs on a quarter of them). Its operands and results must be
  ±0 or normal numbers.
- **The running maximum** compares FP32 values as integers; a candidate that is infinite or NaN is
  rejected. If a tile's maximum is a zero and zeros of both signs attain it, the first is kept.
- **The output accumulation** rejects an accumulator that is subnormal or NaN after its rescale
  (the block FMA takes ±0, normal numbers and ±inf), and **the final division** a softmax sum
  that is not a positive normal number (for a zero sum the PoC divides by 1).
- **Around the layers,** the last layer's `res2`, `final_norm`, `lm_head` and `embed`, and the
  layer-0 spot checks have proofs too (below, after the bundles).

Measured on the test vectors' honest run, the first batch of each operation per token, one proof per
batch, one at a time on 12 cores (Intel Xeon Platinum 8480CL):

| | Elements | Prove / batch | Verify / batch | Proof |
|---|---|---|---|---|
| `rms1` | 2 | 2.7 s | 0.25 s | 11.0 MB |
| `q` | 7 | 3.0 s | 0.25 s | 11.2 MB |
| `k` | 3 | 2.2 s | 0.25 s | 11.2 MB |
| `v` | 3 | 2.3 s | 0.25 s | 11.2 MB |
| `o` | 13 | 4.0 s | 0.25 s | 11.2 MB |
| `qnorm`, `knorm` | 2 each | 2.0–2.1 s | 0.25 s | 11.0 MB |
| `res1` | 2 | 2.0 s | 0.25 s | 10.6 MB |
| `score` | 2 | 2.1 s | 0.25 s | 11.2 MB |

End to end through `prove` and `verify`, with every element of the MLP and of the attention block
proven in zero knowledge (three proofs at a time, four threads each, on the 12 cores above, with
other work on the node; the bundles are described below):

| Run | Elements: proven, placeholder | Batches | Proofs | Proof bytes | Prove | Verify | Verdict |
|---|---|---|---|---|---|---|---|
| honest (`runs/b3_smoke500`), one proof per batch | 2,370, 200 | 918 | 918 | 9.5 GB | 61 min | 4.1 min | accepted |
| honest, bundles | 2,370, 200 | 918 | 138 | 2.0 GB | 34 min | 54 s | accepted |
| bit-flip (`runs/b3_smoke500_cheat`), bundles | 1,771, 190 | 463 | 124 | 1.6 GB | 26 min | 29 s | rejected: the flipped element |
| hidden prefix (`runs/kv_prefix_shared`), bundles | 3,511, 185 | 1,780 | 217 | 3.5 GB | 46 min | 51 s | rejected: token 20's embedding lookup |

The bit-flip run fails on exactly the flipped element ("value 1234 of L5/gate is committed as
0xbf65, the operation gives 0xbf6d"), which gets no proof; the other elements of its batch are
proven without it. The hidden-prefix run fails on the one element that is false in it, which the
placeholder still checked then. A proof of a bundle takes 35 s (median; at most 56 s) and at most 5.2 GB.
The prover's hang (above, fixed since) hit 4 of the 479 bundle proofs and 15 of the 918 single ones; each was
proven on a later attempt. These runs predate the proofs around the layers: their placeholder
elements (`embed`, `final_norm`, `lm_head`, the last layer's `res2`) are now proven in zero
knowledge too, token 20's embedding lookup among them (its proof fails: the test vectors' set,
below), so their counts, batches, bundles and times are no longer those of `prove`; they have not
been measured again. The current honest run is `poc.ipynb`'s: all 2,061 of its sampled elements are proven in
zero knowledge.

### Bundles: batches that share a proof

A proof is about 11 MB whatever it proves, because opening the BLAKE3 rows dominates it, and every
proof pads its opening circuit to a power of two. So the batches of a token share proofs
(`zk/src/bundle.rs`): a *bundle* is a list of batches, of any operations and layers, proven by one
circuit per batch and one opening circuit for all of them.

- **Statement:** every batch's statement holds. The operation circuits are the ones above,
  unchanged. Each gets its own range of names on the two buses where a circuit chooses names
  (the values it reads and writes, and RMSNorm's wires), and its openings receive under the same
  names, so each bus equation splits into the batches' own, as in separate proofs. Without this
  a prover could feed one operation with another's values; `zk/tests/bundle.rs` has such
  witnesses, which are rejected.
- **Who forms them:** `poc-zk`, from the challenge alone: the batches in the order of their
  layers, each with the BLAKE3 compressions of its openings on all its challenged elements,
  filled into bundles of up to 4,096 compressions and 32 batches (`zk_bundle` in the run config
  changes the caps; `{"rows": 0, "parts": 1}` is one proof per batch). An element the prover
  cannot prove only leaves its bundle, so the verifier forms the same bundles; a proof is
  rejected for any other list of batches, elements or order.
- **Not shared yet:** a tensor that two batches of a bundle read is opened twice. Sharing the
  openings would save 8 to 12% of the compressions on the honest run (`poc-zk plan` counts
  both); it needs one bus name per tensor value, whichever operation reads it.

Measured on three layers of one token of the honest run (111 elements in 38 batches, 23,500
compressions), one proof at a time on four threads, with other work on the node:

| Caps (compressions, batches) | Proofs | Proof bytes | Largest proof | Prove | Verify | Peak memory |
|---|---|---|---|---|---|---|
| one proof per batch | 38 | 421 MB | 11.4 MB | 494 s | 39.9 s | 4.5 GB |
| 4,096, 32 (the default) | 7 | 101 MB | 18.1 MB | 327 s | 4.6 s | 5.0 GB |
| 16,384, 64 | 2 | 49 MB | 30.9 MB | 589 s | 4.9 s | 14.4 GB |

Every further batch in a proof adds about 0.7 MB (its circuit's columns at the 114 queries).
Larger bundles save bytes but not time: a proof of 16,314 compressions took 469 s. On the whole
honest run (2,370 covered elements, 918 batches, 473,864 compressions) one proof per batch pads
the opening circuits to 744,448 rows; the default caps give 138 proofs and 550,912 rows.
128 bits proven security hold for bundles of up to 128 batches and 65,536 rows
(`security` in `zk/tests/bundle.rs`).



### Around the layers: the embedding lookup, the last residual add, the final norm, the LM head

The elements outside the layers, and the last layer's residual add, which writes R1:

| Element | Operation | Cap per batch |
|---|---|---|
| `("embed",)` | the row of `embed.w` at the token id, which is R1's: R2's `embed` is that row (at a private row, below) | 1 |
| `("res", L-1, 2, j)` | residual add; the output is value j of the token's row of R1's `hidden` | 64 |
| `("final_norm",)` | RMSNorm of the token's row of R1's `hidden`, weight `norm.w` | one row |
| `("lm_head", n)` | K-walk and BF16 epilogue of `final_norm` and row n of `embed.w` (the tied LM head) | 28 |

- **Statement:** as the attention block's, with R1's root and key commitment where they read R1:
  the token id at its position, and the hidden state, chunks of R1's one message whose place the
  token's position and the request's tokens fix (the token ids, padded to whole chunks, then the
  hidden states; in both protocol variants). The three without a layer take the layer whose
  elements they follow: the embedding lookup layer 0, the final norm and the LM head the last one
  (`poc/zk.py`, which gives them those bundles); a statement of another layer is rejected. The
  operation circuits are the ones above (RMSNorm, the K-walk, the residual add), but for the
  embedding lookup's.
- **The embedding lookup at a private row** (`zk/src/embed.rs`): the opened row is row `token_id`
  of `embed.w`, the token id being R1's, and neither is revealed. `embed.w` is committed row by
  row, so the row's digest is entry `token_id` of the list of 151,936 row digests (4,748 chunks
  under 13 levels), whose chunk and path a public schedule would give away. The operation's own
  AIR opens it with the same rows for every index: the row (80 block compressions and 4 parents
  up to its digest D; its words are R2's `embed`), chunk c = `token_id` / 32 of the list (16
  blocks) and its path, one row per level, up to the list's root, which the openings place into
  W's list of tensor digests (node `EXTERNAL` on their bus of chaining values). The index is in
  columns, the same on every row: c's bits are the counter of the chunk's blocks (counter
  binding) and the side of the node at each level (direction bits = index bits); the token id's
  halves, received from R1, are 32c + 2j + h, with j one-hot over the chunk's blocks and h the
  half of block j where D is received (offset selection), and the token id is below the
  vocabulary. BLAKE3's tree carries the odd last node of a level up instead of hashing it; the
  path carries c's node exactly where it is the level's last and even (c's bits from that level
  up are those of n − 1, whose bit there is 0), the level's row computing a compression nothing
  reads. Every index thus has the same 13 level rows and 16 block rows (rows past the end of a
  shorter last chunk are dummies too), and the proof reveals nothing about the id; by collision
  resistance of the compression, the opened row is the token id's and no other. Its rows start
  from W's key, received from the openings' row of W's key commitment, which counts them. An AIR
  of its own keeps the other operations' openings unchanged: their circuits and columns are the
  same.
- **In a bundle:** the lookup's AIR is a part like the others, its streams named by its part. Its
  key is the index of W's key in the bundle's openings, its row's tree has a bus of its own, and
  it sends the list's root as node `EXTERNAL`: names that are not a part's, so a bundle holds at
  most one lookup (a token has one). Its 113 compressions are its own AIR's rows, not counted in
  the bundle's caps, which bound the openings.
- **The LM head's cap:** a row costs its 84 compressions, the chunk of the list of row digests
  that holds its digest (16 blocks, 13 levels) and its logit's chunk of R2's `logits` (16 and 9),
  wherever the rows lie: 28 rows keep the openings within 4,096 compressions (at most 3,970, with
  no node of a path shared; 29 could need 4,108), as 32 `gate` rows do.
- **Scope:** the embedding lookup takes every row of a vocabulary of up to 2^20 rows; the others
  are RMSNorm, the GEMM and the residual add with their scope above.
- **Tested:** `zk/tests/embed.rs` proves and verifies the lookup for vocabularies of every shape of
  the list's tree (one chunk, a partial last chunk, a last block of one digest, the model's), rows
  in its perfect and in its irregular part (levels that carry a node up), the first and the last,
  and checks that the preprocessed columns are the same for every row of a vocabulary; and forged
  witnesses, each rejected by the one constraint or bus that excludes it (another row than the
  token id's, the token id in another index's halves, a node on the other side, another counter,
  another entry of the chunk, a level that carries its node or not against the tree, an entry
  past the vocabulary, a list root other than W's entry, among others). `zk/tests/poc.rs`,
  `bundle.rs` and `cli.rs` take the four elements through the tampering, statement-binding,
  bundle and job checks of the others.

On the test vectors: the honest run's 2 embedding lookups, 2 final norms and 196 LM-head rows pass
`poc-zk check`, and the first batch of each proves and verifies with the other operations' in the
token's bundles (`tests/test_zk_mlp.py`); the run has no element of the last layer's residual add,
which `test_offsets` proves and verifies on random data at small dimensions, committed with the
PoC's own code. In the hidden-prefix set, token 20's lookup gets no proof (its relation fails: R2's
`embed` is the hidden text's row, not that of R1's token id), and the proof says so by the kind of
failure only; every other element of the set is proven.

Measured at the caps (synthetic data, one run each of `cargo test --release --test poc bench --
--ignored` with `POC_OP` `embed`, `final_norm`, `lm_head` and `POC_N` 28, `res2last` and 64), one
proof at a time on the 4 cores above, in a session where 32 `gate` elements took 11.4 s (6.1 s
above, on the same machine at another time): the embedding lookup 0.7 s at 0.4 GB peak memory,
19.1 MB (two AIRs of BLAKE3 rows: the openings' 153 compressions and the lookup's 113); the final
norm 2.6 s at 1.8 GB, 11.0 MB; 28 LM-head rows 10.5 s at 4.5 GB, 11.2 MB (3,699 compressions); 64
residual adds of the last layer 2.2 s at 1.6 GB, 10.6 MB; each verifies in 0.19–0.25 s. 128 bits
proven security hold for each at its cap, alone and in bundles (`security` in `zk/tests/poc.rs` and
`zk/tests/bundle.rs`), and for the four elements that read the key and value rows with them in R2.

### Layer-0 spot checks in zero knowledge

A check of token j is the elements of j that compute its layer-0 key and value rows from its token
id (`layer0.specs`): the embedding lookup, `rms1`, all 1,024 outputs of `k_proj` and of `v_proj`,
QK-norm of the 8 key heads and RoPE of the 1,024 key values, 3,082 elements, each proven as a
sampled element is (above), the RoPE tables of position j as for a challenged token. What they pass
to one another, which nothing committed before the challenge holds for an unchallenged token (the
embedding row, `rms1`, `k_proj`, `k_norm`), the prover commits in a commitment of the check's own,
in R2's place (`slices.l0_groups`: those four tensors, key tag `L0/<j>`), whose root and key
commitment come with the proofs (`proofs/layer0.pkl`). The root is chosen after the challenge, but
every element of the check is proven against it, so it only binds the values one proof writes to
those another reads; it reveals nothing about them. The roots of W and R1 are the verifier's own: a
check under any other is rejected. A check holds iff all its elements are proven.

- **Statements:** a job file of the check's token says so (`"layer0": true`); its statements take
  the check's commitment's four tensors for R2's, and are rejected for any other operation, layer,
  a cached context, or the key and value rows in R2 (`layer0_checks` needs them in round one).
- **Batches and bundles:** the caps of a challenged token's batches: 32 `k` or `v` outputs, one
  QK-norm head row, 64 RoPE values. The check's 3,082 elements are 90 batches in 65 bundles: a
  batch of 32 consecutive outputs of `k_proj` or `v_proj` is about 2,840 compressions, a bundle
  of its own; the lookup and `rms1` share the first `k` batch's, the 8 QK-norm rows and 13 of the
  16 RoPE batches the last `v` batch's (4,007 compressions), and the other 3 RoPE batches one more.
  So no larger caps are needed for the whole rows a check proves: the small batches share proofs.

Measured on the test vectors' check of token 269 (honest run), every element proven and verified
through `zk.prove_token` and `zk.verify_token`, one proof at a time on the 4 cores above (in the
same session as the measurements of the section before): 65 proofs, 751 MB, 10.5 minutes to prove (9.7 s
per proof, median; at most 12.0 s), 15.5 s to verify, 4.9 GB peak memory. `poc-zk check` of the
check's 3,082 elements takes 6 s. The honest run's three checks hold; the hidden-prefix run's
checks of tokens 1 and 33, inside the replaced prefix, fail in the elements that write R1's rows
(1,022 and 1,024 outputs of `v_proj`, 1,022 and 1,021 of RoPE: the committed rows are the hidden
text's), every other element holding, and those of tokens 51 and 71 hold (`test_layer0` in
`tests/test_zk_mlp.py`, which also proves and verifies the first batch of every operation of one
check per set, and changes one value of `k_proj` in a check's commitment: the two elements that
write and read it fail).

### How the circuits' constraints are tested

Three kinds of tests, each for another question:

- **Is the function right?** The witness generators reproduce `poc/slices.py` on every element of
  the test-vector package (`tests/test_zk_mlp.py`). MUFU.EX2 and MUFU.RCP: the closed forms
  against the measured tables on every input in scope (`research/`), and the circuits' tables
  against the closed forms over all 2^23 fractions (`zk/tests/mufu.rs`). The fused multiply-add:
  4.3 million triples against `f32::mul_add` (`zk/tests/fma.rs`).
- **Is every constraint needed, and does a test notice when it is gone?** For each constraint
  there is a witness that a cheating prover could give: one false value, every other column
  fitted to it. The test checks that it breaks this constraint and nothing else, so without the
  constraint it would pass (`zk/src/faults.rs`; the `tests` module of `state.rs`, `soft.rs`,
  `value.rs`, `norm.rs`, `rope.rs`, `rmsnorm.rs` and `fma.rs`, and of the gadgets they share with the MLP,
  `fp32.rs`, `bf16_add.rs`, `epilogue.rs` and `decode.rs`; `zk/tests/mufu.rs` for EX2 and RCP;
  `every_constraint_is_needed` in `zk/tests/embed.rs` for the embedding lookup, whose witnesses
  are of the whole statement, the openings with W committing what the forged trace hashes to, so
  that every bus balances too but where named; for decode, the `tests` module of `splitkv.rs`,
  `combine.rs`, `lg2.rs`, `splitk.rs` and `argmax.rs`). Some of
  these are real attacks: a sign "bit" of 1/2 hides a score from the running maximum, a flag of
  1/2 makes any sum cancel to zero, an exponent of -5 with the sign bit passes 2^124 off as tiny;
  a pick of the lookup's digest at another entry of its chunk than the token id's opens another
  row. Mutation testing confirms it: with each constraint removed in turn, a test fails.

  | Circuit | Constraints removed in turn | A test fails | Implied by the others |
  |---|---|---|---|
  | `state.rs` | 20 | 20 | |
  | `soft.rs` | 10 | 10 | |
  | `norm.rs` | 9 | 9 | |
  | `value.rs` | 5 | 5 | |
  | `rope.rs` | 8 | 8 | |
  | `rmsnorm.rs` (a row) | 17 | 16 | 1: the square's NaN flag of x_j (both operands are x_j, and the multiply refuses two NaNs) |
  | `ex2.rs` | 37 | 35 | 2: the middle case is a bit; the 7 bits of n |
  | `rcp.rs` | 9 | 8 | 1: the 8 bits of the exponent |
  | `fma.rs` | 50 | 45 | 5: the three modes are bits; a cap only in its mode (two) |
  | name separation of bundles | 5 | 5 | |
  | `fp32.rs` (rounding, multiply, add) | 61 | 61 | 7: bits of the cases, an overflow only of a normal result, not two NaNs |
  | `bf16_add.rs` | 36 | 36 | 3: bits of the cases |
  | `epilogue.rs` | 7 | 7 | |
  | `decode.rs` | 13 | 13 | 1: the accumulator's inf flag is a bit |
  | `embed.rs` (the embedding lookup) | 24 | 24 | none; but j one-hot also follows from the bus of the row's digest (received once) with the bits of j and h, and 3 fix columns nothing else reads (bits of c and e past the tree's levels, of V − 1 − i past its width) |
  | Decode: `splitkv.rs`, a split's end | 21 | 21 | |
  | Decode: `combine.rs`, the weights; the outputs | 27; 4 | 26; 4 | 1: the start's sign bit (a sign of 0 would start the maximum at the NaN 0x7FFFFFFF, which the FMAs refuse) |
  | Decode: `lg2.rs` | 15 | 15 | |
  | Decode: `splitk.rs` | 8 | 8 | |
  | Decode: `argmax.rs` | 13 | 13 | |

  For the four shared gadgets the tests the MLP came with noticed 9 of 61, 4 of 37, 0 of 7 and 0
  of 4 (of the first 4 tried) removals: they compare results with the reference, which a missing
  constraint does not change. Their new tests name each constraint's place in `eval`, so they
  also notice the removal of an implied one. The embedding lookup's forged witnesses (the other
  tests of `zk/tests/embed.rs`) noticed 20 of its 24 removals: not j one-hot, nor the three on
  columns nothing else reads. RMSNorm's own tests (`zk/tests/rmsnorm.rs`) noticed 1 of its 17:
  they build every trace with the honest generator, while the witnesses in `rmsnorm.rs` forge it
  with one lie each, every later gadget refilled.

  A constraint in the last column follows from the others, so no witness breaks it alone; each
  has its argument in the circuit's test, and for the multiply-add's alignment a solver checks
  it (`research/fma_alignment_check.py`: over every exponent distance the constraints fix the
  mode, the caps and the shift, and 11 of the 17 are needed for that).

  The bind statement (`bind.rs`, the token ids against T) has no constraint, only its bus messages.
  `rmsnorm_tree.rs` has none of its own: its AIR is `rmsnorm.rs`'s with another preprocessed
  schedule, so the witnesses of `rmsnorm.rs`'s row (the table above) are those of its constraints.
- **Do the pieces fit?** Tampered openings, statements the proof is not for, masks of the
  terminals that do not balance, and the package's cheat and tamper sets through the real
  prover and verifier (`zk/tests/poc.rs`, `zk/tests/bundle.rs`, `zk/tests/mask.rs`,
  `tests/test_zk_mlp.py`); for decode's statements and the binding of the token ids,
  `zk/tests/decode.rs` and `zk/tests/bind.rs`, with the masks of their terminals.

### Are the constraints complete? One output per input

The tests above show that each constraint is needed. That none is missing is another question: a
circuit with a constraint missing accepts a witness with the right inputs and a wrong output, and
no test of the honest witness sees it. `research/constraint_uniqueness.py` looks for such a
witness in the circuits themselves:

- `zk/src/export.rs` writes an AIR's constraints and bus messages as expressions over its
  columns, taken from the AIR's `eval` by Plonky3's symbolic builder (nothing is modelled by
  hand), with the tables and honest rows (the tests named `export`).
- For each row, z3 is asked for an assignment of the row's columns that satisfies every
  constraint and lookup over the field, agrees with the honest row on the inputs and differs in
  an output. If there is none, the constraints fix the outputs for these inputs.
- A gadget's inputs and outputs are columns. An operation's inputs are the committed values it
  reads and what the row before hands it, its outputs the committed values it writes and what it
  hands on. The schedule of an operation's rows is preprocessed, so with every row's outputs
  fixed by its inputs the trace's are.
- The check's own test: with `--without` a constraint is left out, and the check must find
  another output where the constraint is needed. It does for each constraint of the rounding and
  ten of its eleven range lookups (without the eleventh, of a limb whose top bits are looked up
  as well, the outputs stay fixed on these rows), and for the constraint the residual add was
  missing (below): without it, the four forged rows are back.

**It found a missing constraint** in the residual add (`bf16_add.rs`): its flag "the exact sum is
not 0" was tied to the sum in one direction only. A zero sum taken as non-zero and subnormal has
fraction 0 and the big operand's sign, so +0 + -0, and x - x for |x| < 2^-105, were accepted with
the result -0 in place of +0. The flag is now `is_nonzero` of the sum (one more column), with a
test of the forged witness.

| Circuit | Rows checked | Outputs fixed by the inputs |
|---|---|---|
| `fp32.rs`: rounding, multiply, add | 192, 426, 370 | all |
| `bf16_add.rs` | 642 | all (before the fix: all but 4) |
| `epilogue.rs` | 298 | all |
| `decode.rs`: FP32 operand, accumulator | 300, 259 | all |
| `fma.rs` | 424 | all |
| `ex2.rs`, `rcp.rs` | 419, 406 | all |
| SiLU, product, the two residual adds (`PointAir`) | 4 each | all |
| RoPE of q and of k (`rope.rs`) | 4, 4 | all |
| GEMM: gate, up, down, q, k, o, v, and the scores (`hidden.rs`, `air.rs`) | 10, 6, 10, 10, 6, 8, 7, 7 | all |
| RMSNorm: both of a layer, and q's and k's norm (`rmsnorm.rs` with MUFU.RSQ) | 15, 15, 5, 5 | all |
| state, soft, norm, value (`state.rs`, `soft.rs`, `norm.rs`, `value.rs`) | 9, 7, 7, 7 | all |
| Decode: MUFU.LG2 (`lg2.rs`) | 414 | all |
| Decode: split-K GEMM, `o_proj` in 2 chains and `down_proj` in 3 (`splitk.rs`) | 16, 22 | all |
| Decode: split-KV state, soft, value at 128-key tiles; a split's end; the combine's weights and output (`splitkv.rs`, `combine.rs`) | 7, 6, 6, 8, 13, 8 | all (one soft row with longer solver queries, below) |
| Decode: a column's split-KV statements as `zk/tests/decode.rs` builds them (state, soft, value, a split's end, the combine's weights and output, the scores), of a long and a short row | 9, 8, 8, 7, 11, 7, 7; 9, 6, 6, 7, 10, 6 | all |
| Decode: RMSNorm under 16 rows, by its reduction tree (`rmsnorm_tree.rs`): a layer's norms at 64, 128, 256 and 512 threads, the final norm, k's norm; the tree's own tests at 512 and 64 | 15, 15, 14, 13, 15, 5; 13, 15 | all |
| Decode: the next token (`argmax.rs`): a column of 4 and of 7,404 rows; the maximum last, a NaN, ties, all zeros | 6, 6; 6, 6, 6, 6 | all |

A gadget's rows are all the rows of its `export` test. An operation's rows are one of every
*kind* of row of its test statement (`--kinds 1`): a kind is a setting of the selectors of the
preprocessed schedule, the row's own and those of the row before (a chain's first row, one
inside, its last, RMSNorm's tail row with MUFU.RSQ, padding). That is 3,735 rows of gadgets and
158 rows of operations. No row returned another output, and none was left without a verdict.

The decode circuits add 414 rows of a gadget and 328 rows of operations. No row returned another output. One row
needs more time per solver query than the default 120 s: the soft circuit's row for a tile with a single key. That
key's score is its own maximum, so the exponent's fused multiply-add, score × c − RN(score × c), cancels down to the
product's rounding error (here −1.03 · 10⁻⁸). With queries of up to an hour (`--timeout 3600`) the row is unique,
in 29 minutes. Split along that multiply-add it is fixed in about a minute, a second proof of the same:

1. the row's inputs fix the multiply-add's operands (`--ask` of their columns: fixed, 49 s);
2. on these operands the multiply-add's output is unique (the gadget's own export, which has this row's triple: 9 s);
3. that output is EX2's input, whose sign, exponent and mantissa columns it fixes (they are a bit, 8 bits and 23
   bits, range-checked, so the number they make is below 2^32 and decomposes one way);
4. with those columns given (`--pin`), the row's outputs are fixed (1 s).

The multiply-add's constraints in the soft row are the gadget's own (the same `fma::eval`), so the four steps prove
the row's outputs fixed by its inputs.

One fix to an export: in the short row's state statement every read of the tile before's maximum read a tile the
export also writes, so the check, which tells a read by an entry that no exported row writes, took that read for a
write, and asked of the row that it fix a value it only reads. The statement now also has the row's first tile,
which reads a maximum no exported row writes; with that, all its rows are fixed.

Most rows need no search: the values follow one from another (a constraint with one unknown, a
lookup with a known key, a number's digits). Where they do not, the check pins intermediate
values by proofs of their own before it asks about the outputs: an operand that a table decodes,
a bit whose other value leads to a contradiction, a column that a part of the system fixes. A
row of the GEMM (386 columns, 16 products, 17 aligned terms) takes about 20 seconds, the slowest
rows (of the value circuit) up to 400; the whole table takes about half an hour on 12 cores.

Limits, in the order of their weight:

- It is a statement about the rows checked, not about all inputs. The gadgets' rows cover their
  cases (zeros, subnormal numbers, ties, overflow, infinities, the caps of every shift); the
  operations' rows are those of the test statements, whose values are ordinary numbers.
- An operation is checked row by row. That the rows compose (every row's input is another's
  output or a committed value, under the name the schedule gives it) is by the preprocessed
  schedule and the bus. The check of a first row takes a value that every row repeats (RMSNorm's
  r) from the row after it. So does the first row of a segment, where the row before hands such a
  value nothing: the split-KV combine's weights circuit has one segment per head row, whose
  log-sum-exp is the same on every row and fixed on one of them (the circuit's cheat test checks
  that row's constraint). Without this rule the check reported that column as another output on
  the second head row's first row.
- The openings are not checked: Plonky3's BLAKE3 circuit and `blake3_open.rs` around it (the
  chaining of compressions, the tree, the keys), nor the embedding lookup's AIR (`embed.rs`),
  which is an opening too. The final norm, the LM head and the last layer's residual add are the
  circuits of `rms`, `gate` and `res` above, of the same shapes; the check was not run again for
  them.
- It says nothing about the honest value being the right one. That is what the comparisons with
  the reference and the hardware are for.


## Results (H100, measured)

The runs in this section and in [Scaling up](#scaling-up-measured) were made in November on an H100 80GB HBM3
(SXM), before every element had a zero-knowledge proof and before round one was hashed as the prefill produces it.
Their verdicts and the emulator's matches stand; their proving and verifying times are the plaintext reference's,
and their round-one costs are the earlier path's. Current figures: `poc.ipynb` on an H100 NVL (all 2,061 sampled
elements of the honest run proven in zero knowledge; round one +4.2% of a 500-token prefill, [Commitments](#commitments)) and, for round one,
[Commitments](#commitments).

Runs `runs/b3_smoke500`, `runs/b3_smoke500_cheat` and `runs/b3_smoke8000`. Serving-path times are
medians of 15 rounds, interleaved in rotating order; the hash alone is timed with CUDA events. The
CPU times (round two, prove, verify) are from one job at a time on the node. These runs predate the
`benchmark` phase: their serve job ran the timing rounds itself. Serving is now one committed
prefill and nothing else, and the timing is its own phase (`python -m poc.cli benchmark RUN`).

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
[Commitments](#commitments)). At 500 tokens the 0.60 ms is: 0.26 ms for keeping references to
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

### A larger model: Qwen3-32B (measured)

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
  [`research/proving_cost/`](research/proving_cost/README.md).
- **Memory**: the weights take 65.5 GB of the H100's 80; the serving step ran at 16,000 tokens, when it
  still kept every layer's key and value rows on the GPU until a hash at the end. It now hashes them
  layer by layer ([R1](#commitments)), so they cost no memory beyond the forward's own.

## Decode and batched requests: the emulator (measured)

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

The checks behind each are in [`research/decode/`](research/decode/README.md). The split-K choices
(`data/h100_decode_splitk.json`) were measured on the H100 NVL and differ on other GPU models.

### The decode protocol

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
  Each sequence also gets its T ([above](#t-the-clients-commitment-of-the-token-ids)), whose key only its client
  receives.
- **The replay** reruns the same generate under the profiler. The kernels it ran must be those the shape implies;
  otherwise the request is outside the emulator's model and the prover stops. Kernel dispatch is a function of the
  shapes, the libraries and the GPU model, so the replay runs the served request's kernels.
- **Challenges.** Round one's challenge picks columns uniformly among all positions of all sequences, and the
  positions of the layer-0 spot checks (`layer0_checks`, off by default) among the same. Round two's picks elements
  per column, with the prefill demo's per-token budget and work weighting. The LM head's outputs and the argmax are
  elements like any other. Both come from fresh verifier randomness ([Protocol](#protocol)).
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
  [Commitments](#commitments).)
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

## Setup

One NVIDIA H100, CUDA 13, Python 3.12. The November prefill runs ([Results](#results-h100-measured)) and the Qwen3-32B
runs were made on an H100 80GB HBM3 (SXM); the notebooks, the decode work and the round-one streaming figures on an
H100 NVL. The hardware tables measured on the two are identical (`data/h100_tables.sha256`).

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
  decode protocol ([above](#the-decode-protocol)), greedy only; no sampler (temperature,
  top-p, random draw).
- H100 only. Prefill needs `seq_len >= 385`: below that FlashAttention-2 uses kernels the emulator
  does not model; and cuBLAS must not pick a split-K kernel there (the decode protocol models
  split-K). The replay checks the kernels it ran.
- RoPE's cos/sin tables are produced on the GPU and checked against the verifier's own (above); at
  about 1e-4 of the entries either BF16 neighbour is accepted.
- Layer-0 spot checks are off by default (`layer0_checks: 0`), in both protocols; each one is 3,082
  elements in 65 proofs (above; about 3.5 minutes on 96 cores), and needs the key and value rows in
  round one.
- Challenges come from fresh verifier randomness unless a run pins `verifier_seed`. The notebooks pin
  it so that they reproduce; their challenges are predictable, and their verdicts say so.
- Decode's round one, as built here: a sequence's root exists only once `generate` has returned, so a
  server that streams tokens would send them before committing to anything; it would have to finish
  each sequence's tree as the sequence ends, or commit as it streams. The keys and values are read
  from HF's final cache, not at the step that used them. The cache keeps each row as written: the
  replay's emulated attention, from those rows, gives the GPU's output of the step at every challenged
  head row.
- FlashAttention's interior values are emulator values, validated through the output match.
- R1 is hashed on the GPU. W and R2 are hashed on the CPU with BLAKE3 compiled by numba (about
  0.5 GB/s on 10 cores; `blake3.FAST = False` switches to the numpy / pure-Python reference, which
  the self-test checks against the official vectors too); "GPU estimate" times divide R2's size by
  the GPU kernel's rate measured by the `benchmark` phase (in round one for runs from before it).
- Runs served before round one recorded the W root (most runs in `runs/` before the notebooks') are
  verified against the W root in `runs/weights_qwen3_4b/root.json`; the verdict says so
  (`weights_root_recorded_at_round_one: false`). That root was made anew on 2026-12-12 (a new key, on
  another machine), so those runs, proven against the earlier one (`c02b…`), verify only against it.
- The placeholder hands the commitment's key to the verifier in plaintext with every opening. With
  the key and the sibling chaining values of the opened paths, anyone can test guesses for unopened
  chunks; per-leaf salts would not have this property. In the real proof, which is what `prove`
  now gives for every element, the key, chunks and paths are private witness, so this only matters
  if values are ever opened in plaintext without a proof.
