# Elements and sampling

What gets a proof, and how the verifier chooses what to check: tokens (round one's challenge), elements within a
challenged token (round two's), and layer-0 spot checks across the whole sequence.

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
the last case (the per-challenge demo in [Results](results.md#prefill-runs-h100-sxm-november)): every challenged column is honest arithmetic over the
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

The default `weighting` is still `work`; the runs in [Results](results.md) that name `combined` set it explicitly.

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
([Layer-0 spot checks in zero knowledge](zero-knowledge-proofs.md#layer-0-spot-checks-in-zero-knowledge)). One check is about 5.2M multiply-accumulates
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
