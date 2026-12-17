# Zero-knowledge proofs

The plaintext reference every proof is held to, then the circuits (`zk/`) by part of the model: the MLP and what
every proof shares, the attention block, bundles of batches, the elements around the layers, and the layer-0 spot
checks. How the circuits' constraints are tested: [Testing the circuits' constraints](constraint-tests.md).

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

The placeholder hands the commitment's key to the verifier in plaintext with every opening. With
the key and the sibling chaining values of the opened paths, anyone can test guesses for unopened
chunks; per-leaf salts would not have this property. In the real proof, which is what `prove`
now gives for every element, the key, chunks and paths are private witness, so this only matters
if values are ever opened in plaintext without a proof.

## The proof system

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
  RMSNorm row 10.97 → 11.12 MB). The other sizes and times in these documents were measured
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

## Attention block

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

## Bundles: batches that share a proof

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

## Around the layers: the embedding lookup, the last residual add, the final norm, the LM head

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

## Layer-0 spot checks in zero knowledge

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
