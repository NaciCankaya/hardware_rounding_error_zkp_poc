# Commitments

How the commitments of the [protocol](../README.md#protocol) are built (W, R1, R2 and T), where they are hashed,
and what the prover keeps. Round one's cost per request: [Results](results.md#round-ones-cost-per-request).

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
[Round one's cost per request](results.md#round-ones-cost-per-request).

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

**Where each is hashed.** R1 is hashed on the GPU. W and R2 are hashed on the CPU with BLAKE3 compiled
by numba (about 0.5 GB/s on 10 cores; `blake3.FAST = False` switches to the numpy / pure-Python
reference, which the self-test checks against the official vectors too); "GPU estimate" times divide
R2's size by the GPU kernel's rate measured by the `benchmark` phase (in round one for runs from
before it).

## T: the client's commitment of the token ids

R1 is keyed with the prover's key, so from R1's root a client cannot tell whether the token ids every proof is
about are the ones it sent and received. Round one therefore also publishes T for each sequence (`poc/tokens.py`):
the bytes of R1's token section (the ids as uint32, zero-padded to whole chunks) under a fresh key that the prover
gives only that sequence's client, with the response. The client recomputes T's root from its tokens and the key
(`poc client`). The verifier sees neither. It checks a zero-knowledge proof that R1's token section is T's, word for
word (`zk/src/bind.rs`): one column of words, each sent on the bus as word j of R1 and of T, whose openings receive
every word once. It is proven for every sequence, not sampled: one proof of about 300 BLAKE3 compressions for
2,000 ids, about a second. In a batch, each client gets only its own key.

Without T, the hidden-prefix prover ([Results](results.md#prefill-runs-h100-sxm-november)) could also commit honestly, with the ids it
computed: every check would pass, and the client could not tell. With T, round one's ids must be the client's, and
the layer-0 spot checks then catch the rows computed from other ids.
