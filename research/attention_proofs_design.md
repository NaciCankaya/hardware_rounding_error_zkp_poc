# Attention-block proofs: design

Status, 2026-11-13: approved, with the limits of section 5 accepted as a first version. Steps 1 to 4
of section 7 are built (based on the MLP's proofs, PR #2); section 9 says what step 4 became and
what is left. The circuits are still to be reviewed. Since then the elements around the layers
(the last layer's `res 2`, `final_norm`, `lm_head`, `embed` at a private row) and the layer-0 spot
checks are proven too, and the four elements that read the key and value rows also where R2 holds
them (`r1_kv: false`): no element is left on the placeholder (`docs/zero-knowledge-proofs.md`, "Around the layers"
and "Layer-0 spot checks in zero knowledge").

## 1. Goal and statement

Replace the placeholder for every element of the attention block: `rms 1`, `gemm q|k|v|o`, `qk_norm`,
`rope`, `fa2_score`, `fa2_state`, `fa2_soft`, `fa2_value`, `fa2_norm`, `res 1`. The element split is the
PoC's (`poc/slices.py`); it does not change.

The statement is the MLP's: for public roots and key commitments, a token, and a list of elements, the
prover knows keys, values and paths such that the openings hash to the roots and every committed output
is the reference relation on the committed inputs, bit for bit. New here: an element may also open
`R1` or `R0` (the key and value rows).

## 2. What is reused and what is new

| Element | Arithmetic | Status |
|---|---|---|
| `rms 1`, `gemm q/k/v/o`, `res 1` | RMSNorm, K-walk with epilogue, BF16 add | existing circuits, new tensor names |
| `qk_norm` | RMSNorm over one head row (128 values) | existing circuit at H = 128; tree shape to confirm against `E.tree_sum` |
| `rope` | two BF16 products, one BF16 add, public cos/sin | existing gadgets, new small circuit |
| `fa2_score` | K-walk of 8 block FMAs, FP32 result (no epilogue) | existing block FMA |
| `fa2_state` | max of 64 FP32 scores and the previous max; FP32 subtract, multiply, EX2 | **new**: max, signed add, EX2 |
| `fa2_soft` | FP32 multiply, FMA, EX2, BF16 rounding; lane sum by add or FMA | **new**: FMA |
| `fa2_value` | optional rescale (128 FP32 multiplies), 128 block FMAs | existing gadgets, new circuit |
| `fa2_norm` | three FP32 adds, RCP, 128 multiplies with BF16 rounding | **new**: RCP |

New shared components:

1. **Flat openings** of `R1` and `R0`: chunks of one message with paths to a public root. The opening
   circuit already hashes chunks and paths; this adds the layout (`poc/r1.py`) and partial last chunks.
   It also unlocks the last layer's `res 2` and `final_norm` (both built since).
2. **FP32 values on the commitment bus**: sent as two 16-bit halves, which also covers the 6-byte
   `soft` records that straddle word boundaries.
3. **FP32 signed add and FMA** (one rounding), every finite operand; the existing add covers only
   non-negative operands.
4. **FP32 max** of signed values.
5. **EX2 and RCP** gadgets (section 3).

## 3. EX2 and RCP (done: closed forms, verified)

Both are the interpolator recovered for MUFU.RSQ (`zk/src/mufu.rs`), with their own ROMs:
`floor((C0·2^13 ± C1·xl + C2·sq + bias) / 2^15)`, `sq` from the same truncated squarer.

| | ROM | Input handling | Check against the measured table |
|---|---|---|---|
| EX2 | 64 entries | `t = floor(abs(x)·2^23)`; negative x inverts the fraction bits; flush to zero | 0 of 4,278,190,082 non-NaN inputs differ |
| RCP | 128 entries | mantissa only; exponent negated | 0 of 2,113,929,217 positive normal inputs differ |

Scripts: `research/ex2_datapath.py`, `research/rcp_datapath.py`. A gadget is one ROM lookup, the
squarer on the bits of `xl`, and one division with remainder, like `zk/src/mufu.rs`.

## 4. Cost model

Hashing dominates, as in the MLP. BLAKE3 compressions per element if proven alone, counted from the
real openings of the honest 500-token run (token 385):

| Element | Compressions | Arithmetic rows |
|---|---|---|
| `fa2_state` | 41 | 64 comparisons, 1 EX2 |
| `fa2_soft` | 62 | 1 |
| `rope` | 71 | 1 |
| `qk_norm` | 85 | 128 + 128 |
| `fa2_norm` | 94 | 128 |
| `res 1` | 100 | 1 |
| `fa2_score` | 106 | 8 |
| `gemm q / k / v` | 251–269 | 160 |
| `rms 1` | 297 | 2,560 + 128 |
| `gemm o` | 356 | 256 |
| `fa2_value` | 379 | 128 (+128 for a rescale) |

For comparison, `gemm gate` is 259 and `gemm down` 731. Paths grow by about one compression per chunk
for every doubling of the context.

A proof costs about 11 MB and 1–3 s before its first element, so the lever is fewer proofs:

- **GEMMs, `rms 1`, `res 1`:** batches as in the MLP (same caps logic, by compressions).
- **FA2 kinds, `rope`, `qk_norm`:** one proof per token and layer, all heads together. In the honest
  run that is at most 1,186 compressions per layer, well under the 4,096 rows of today's largest
  batches. It needs several operation circuits next to one opening circuit in a proof, which the batch
  prover supports but `poc.rs` does not use yet.

Expected: 36 FA2 proofs per token plus the GEMM batches. The honest run's FA2 sample is small (125
elements per token, mostly the forced minimum); a long context draws more FA2 elements, and a layer
that exceeds the row cap is split by head. Real numbers come from measuring each step.

## 5. Out of scope (rejected, the element fails)

- NaN in any input (the hardware's special functions return 0x7FFFFFFF for every NaN).
- A softmax sum of zero or NaN (the reference then uses 1.0 instead of RCP); cannot occur for a real row,
  whose largest score contributes about 1.
- A subnormal accumulator entering a block FMA (possible only after a rescale by a tiny factor).
- `qk_norm` when tokens × heads is below 16 (another reduction tree), as for RMSNorm today.

Each will be counted on the real runs before it is accepted as a limit.

## 6. Soundness and tests

1. `poc/slices.py` is the specification. Every witness generator must reproduce all package vectors of
   its kind and edge-case vectors from the emulator.
2. For every constraint, a witness with one false value and every other column fitted to it, which
   breaks this constraint and nothing else (`zk/src/faults.rs`, the `tests` module of each circuit,
   `zk/tests/mufu.rs`). Tampering with one cell, or splicing honest rows, does not do this: such
   witnesses are rejected by several constraints at once, and a test built on them still passes
   when one of those is removed.
3. Mutation: each constraint is disabled in turn; a test must fail. A constraint whose removal no
   test notices is either shown to follow from the others (stated in its circuit's test) or gets
   a witness as in 2.
4. Each equation carries its argument that it holds over the integers (no wrap-around modulo p).
5. Statement binding: a proof must fail for another root, token, element list or batch; the package's
   tampered openings must fail.
6. STARK configuration and security calculation unchanged; a test asserts 128 bits at every cap.
7. Every step ends with a run through the real prover and verifier (honest, bit-flip, hidden-prefix).
8. Review of the circuits before merge. Tests are evidence, not proof.

## 7. Order of work

1. Flat openings, FP32 on the bus, and the reuse-only elements (`rms 1`, `gemm q/k/v/o`, `res 1`,
   `qk_norm`, `fa2_score`).
2. Signed add, FMA, max, EX2 and RCP gadgets, each with exhaustive or edge-case vectors.
3. `rope`, `fa2_state`, `fa2_soft`, `fa2_value`, `fa2_norm`.
4. One proof per token and layer; measurements.

## 8. Decisions

- The flat `R1` and `R0` openings are built here, with the elements that need them.
- Several operation circuits in one proof: built as bundles (section 9).
- The limits of section 5 stand for this version: values a real model run does not produce are
  rejected, and the element fails.

## 9. Step 4 as built: bundles

Measured first: an operation circuit is 2 to 440 columns wide, the opening circuit 9,168; a proof
is about 11 MB whatever it proves, plus about 0.65 MB for every further operation circuit in it
(its lookup columns at 114 queries). So the statements of a token share proofs, across layers too,
not only the FA2 kinds of one layer.

- **Bundle:** a list of statements (batches, as before) proven by one circuit per statement and
  one opening circuit for all (`zk/src/bundle.rs`). The operation circuits are unchanged; each
  gets its own range of names on the commitment bus and on RMSNorm's wire bus, added by a wrapper
  around the constraint builder, and its openings receive under the same names. The bus equations
  then split by statement, as in separate proofs.
- **Who forms them:** `poc-zk`, from the challenge alone (`job::plan`): the batches in layer order,
  each with the compressions of its openings on all challenged elements, filled into bundles up
  to a cap of compressions and of statements. What the prover cannot prove later only leaves its
  bundle, so the verifier forms the same bundles.
- **Not built:** shared openings. Two statements that read one tensor each open it. Sharing needs
  one name per tensor value whichever operation reads it (today the GEMMs, RMSNorm and the
  pointwise circuits name values by their place in the statement). Counted on the honest run
  (`poc-zk plan`): its 918 batches need 473,864 compressions, and 418,000 to 436,000 with shared
  openings, depending on the bundle size: 8 to 12% fewer. The larger gain of one name per value
  is that one circuit per kind could then serve all statements of a bundle, which removes the
  per-statement share of a proof.
- **Where the rows went before:** one proof per batch pads every opening circuit to a power of
  two: 744,448 rows for those 473,864 compressions. Bundles of up to 4,096 compressions need
  550,912 rows in 138 proofs, of up to 16,384 need 495,616 rows in 31 proofs.

