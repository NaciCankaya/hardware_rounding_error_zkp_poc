# Test vectors for the zero-knowledge proof of sampled GPU inference

Everything needed to build and test the proof's components without a GPU: sampled *elements* of real
Qwen3-4B prefill runs on an H100, each with its public statement, the commitment openings that form
the proof's private witness, the decoded input and output values, and the verdict the proof system
must reach. The package is standalone: the reference code, every lookup table the emulator needs,
and the public outputs of the source runs are included (some of this duplicates earlier bundles).

The protocol, the commitments and the element kinds are described in `code/README.md` and `code/docs/`; this file
describes the package. Code: `code/` (`code/SNAPSHOT.txt` names the repository commit).

## Contents

```
README.md               this file
SHA256SUMS              checksums of every file below
vectors/<set>/          elements.jsonl (one element per line), openings.bin, values.bin
vectors/summary.json    vectors per set
runs/<set>/public/      what the verifier saw for that run: config, round-one commitment (round1.json),
                        challenges, round-two roots (round2.json), verdict, RoPE tables (rope.npz)
weights/root.json       the public weights commitment (root, key commitment)
tables/H100/            the emulator's hardware tables (see "Tables")
code/                   the PoC: reference relations (poc/slices.py), commitments (poc/b3commit.py,
                        poc/blake3.py), placeholder prover and verifier (poc/placeholder.py), emulator
code/runs/              prover data of the honest run and the weights tree, to draw more samples ("Regenerate")
```

## Sets

<!-- COUNTS -->

- **honest_500** — a 500-token prefill, two challenged tokens (positions 385 and 434), every element
  the work-weighted sample drew plus at least 25 of every kind per token (where that many exist), and
  three layer-0 checks. All accept.
- **cheat_gemm_bitflip** — the prover flipped one bit of one `gate_proj` output (layer 5, token 200,
  element 1234) and computed everything after it from the flipped value, so its commitments are
  consistent. The flipped element is rejected (relation fails); the others shown accept, including
  the SiLU that reads the flipped value.
- **hidden_prefix_layer0** — the prover computed with hidden text in place of the first 46 declared
  tokens. Layer-0 checks of replaced positions are rejected; other elements accept.
- **hidden_prefix_kv_shared** — the same kind of prover; the embedding lookup of a replaced token
  (token 20) is rejected.
- **cached_context_r0** — a 2,000-token request that reads the KV cache of an earlier 20,000-token
  request; these elements open the earlier request's round-one commitment `R0`. All accept.
- **tamper** — honest openings with one thing changed (a bit of a chunk, of a path sibling, of a
  weight row, of a tensor-digest chunk, or a different key). All reject.

Rejections are listed with the reason the placeholder verifier gives (`reason`).

## A vector (`elements.jsonl`)

| field | meaning |
|---|---|
| `kind`, `element` | element kind and its spec, e.g. `["gemm", 5, "gate", 1234]` (layer, projection, output index); kinds and specs: `code/poc/slices.py` (top of file) |
| `token`, `M`, `context` | challenged position (absolute), tokens in this request, cached positions before it |
| `roots` | the statement's public commitments: `W`, `R1`, `R2` (and `R0` with a cached context), each with its key commitment `…key` |
| `aux` | public auxiliary input (`token_id` for `embed` and `layer0`) |
| `rope_row` | for `rope` and `layer0`: row of `runs/<set>/public/rope.npz` (`cos`, `sin`, BF16 bits) |
| `expected`, `reason` | `accept` or `reject`, and why |
| `openings` | the witness: one opening per input, then the output (layer0: 6 inputs, then 16 output rows) |
| `inputs` | decoded input values, one entry per opening: `dtype`, `shape`, `values` (byte range in `values.bin`) |
| `output` | `committed`: the committed output values; `relation`: the element's relation applied to the inputs (equal when accepted). Byte ranges in `values.bin`. |

Byte ranges are `[offset, length]` into the set's `.bin` files. Values are little-endian:
`bf16` = uint16 bit patterns, `f32` = IEEE float32, `u32` = uint32, `soft` = packed 6-byte records
(probability as BF16 bits, then the running lane sum as float32).

## Openings

All commitments are standard **keyed BLAKE3** (1024-byte chunks, the chunk index is the counter,
BLAKE3's binary tree with an odd last node carried up, ROOT flag on the final compression). Each
opening carries the 32-byte `key`; the statement's key commitment is the **unkeyed** BLAKE3 hash of
it. A path lists, from the chunk upwards, the sibling chaining value at each level (32 bytes, hex,
eight little-endian words), or `null` where the node has no sibling and is carried up.

- **flat** (`R1`, `R0`): one message of `message_len` bytes. `chunks` hold the requested leaves;
  `leaves` gives each leaf's `[offset, size]` in the message. Each chunk with its path must hash to
  the root.
- **hierarchical** (`W`, `R2`): one message per group (tensor), `group_message_len` bytes, hashed to
  a *group digest*; the root is the keyed BLAKE3 hash of all group digests in order (`top_len` bytes).
  - values mode (`R2`, and W's norm vectors): the group message is the group's values; leaf `i` is
    at byte `i * leaf_bytes`. Every opened chunk with its path must hash to the same group digest.
  - row mode (`W` matrices, `row_mode: true`): `rows` are the opened weight rows themselves; the
    group message is the rows' digests (32 bytes each, keyed BLAKE3 of each row). `chunks` hold the
    digests of the opened rows (32 per chunk) and hash to the group digest.
  - `top`: the chunk of the group-digest list holding this group's digest (at byte
    `32 * group_index`), with its path to the root.

## Elements

Inputs, output and relation of every kind are in `code/poc/slices.py` (`Token.inputs`,
`Token.output`, `Token.compute`); `code/docs/elements-and-sampling.md` has a table. The emulator primitives they use are
in `code/poc/emu.py` and `code/emulator/`: the tensor-core dot product (`E.dot`, H100 MMA K-walk),
PyTorch's reduction tree (`E.tree_sum`), MUFU.RSQ / EX2 / RCP, and the SiLU table.

FlashAttention-2 is cut finer than the kernel's 64-key tiles, so its elements carry values the GPU
never writes out (from the emulator, which reproduces the hardware output of every head):

| kind | per | output |
|---|---|---|
| `fa2_score` | key | FP32 score q·k (tensor-core dot, unscaled) |
| `fa2_state` | 64-key tile | running max after the tile, and the factor that rescales earlier tiles (`fa2_state`) |
| `fa2_soft` | key | BF16 probability `MUFU.EX2(fma(s, c, -max·c))`, and the key's lane's running FP32 sum after adding it (`fa2_prob`, `fa2_lane_add`) |
| `fa2_value` | 16-key block | the 128 FP32 output accumulators after this block's tensor-core FMA (`fa2_value`) |
| `fa2_norm` | head | the head's 128 BF16 outputs: accumulators × MUFU.RCP of the summed lanes (`fa2_norm`) |

Tiles are processed last to first; each 64-key tile is split among 4 lanes (lane `t` owns columns
`8a + 2t` and `8a + 2t + 1`). `c` = softmax scale × log2(e) = `0x3e0293ee` (FP32 bits).

## Tables (`tables/H100/`)

| file | content |
|---|---|
| `mufu_rsq_even.npy`, `mufu_rsq_odd.npy` | MUFU.RSQ: int8 correction to the correctly rounded result, per mantissa, by exponent parity |
| `mufu_rcp.npy` | MUFU.RCP: int8 correction per mantissa |
| `mufu_ex2_full.npy` | MUFU.EX2: int8 correction for every FP32 input (4.3 GB) |
| `silu_bf16.npy` | `torch.nn.functional.silu` on the H100 for all 65,536 BF16 inputs, BF16 bits |

Every entry was measured on the H100 (`code/scripts/make_h100_tables.py`); checksums of the array
data are in `code/data/h100_tables.sha256`. `mufu_ex2_full.npy` and `silu_bf16.npy` are identical to
`mufu_ex2_H100_full_correction.npy` and `silu_bf16_H100.npy` in `zk_testdata_L20_S500_H100`.

## Checking the package

```
pip install numpy numba                   # Python 3.12; numba is optional (much faster BLAKE3); no PyTorch, no GPU
POC_TABLES=$PWD/tables python code/scripts/check_vectors.py .
```
The emulator compiles a small C library with `gcc` when it starts (`code/emulator/tc_emulator.py`).
rebuilds every opening from the package files, checks the statement against the published
commitments, runs the placeholder verifier (BLAKE3 openings plus the relation, recomputed with the
emulator), and compares verdict and decoded values with the package's. CPU only.

## Regenerate: more samples on a CPU

`code/runs/honest_500` holds that run's prover data (its rerun's round-one tensors and the challenged
tokens' rows, its BLAKE3 trees and its prover key, a test key) and `code/runs/weights_qwen3_4b` the
weights tree and weights key. With the model checkpoint (`Qwen/Qwen3-4B` from Hugging Face, in the
local cache):

```
cd code
export POC_TABLES=$PWD/../tables
# edit runs/honest_500/public/config.json: min_per_kind, force_elements, weighting, phi, verifier_seed, layer0_checks
python -m poc.cli challenge2 runs/honest_500
python -m poc.cli prove runs/honest_500
python -m poc.cli verify runs/honest_500
```
The challenged tokens (385, 434) stay fixed; other tokens need a GPU rerun. Proofs land in
`runs/honest_500/proofs/` (Python pickles); `scripts/export_vectors.py` turns them into this format.
