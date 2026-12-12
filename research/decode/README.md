# Decode and batched requests: the emulator's checks

The scripts behind the emulator's decode model (`poc/decode.py`). Each one compares the H100's output with the CPU
emulator's, bit for bit. All of them ran on an H100 NVL with Qwen3-4B, HF transformers 5.12.1 (greedy `generate`,
`attn_implementation="flash_attention_2"`), FlashAttention 2.8.3, torch 2.13.0+cu130 and cuBLASLt 130101.

| What | Script | Compared | Differing |
|---|---|---|---|
| Which kernels a decode step launches: every GEMM at M = 1 .. 256, FlashAttention by batch size and context | `survey.py`, `survey_summary.py` | | |
| GEMMs without split-K, every projection and LM head, M = 1 .. 256, real weights | `gemm_check.py`, `gemm_check_summary.py` | about 17.1M outputs, 105 kernels | 0 |
| How cuBLAS splits K: crafted inputs that show where chunks start, the partials' precision and the order of the adds | `splitk_probe.py` | | |
| The split-K model against the GPU's outputs | `splitk_check.py` | 1,622,458 outputs | 0 (one chain over K: 7,552) |
| FlashAttention's standard kernel in a decode step, batch 32 .. 256, contexts 512 .. 32,000 | `fa2_check.py` | 184,320 rows | 0 |
| FlashAttention's split-KV kernel and combine, batch 1 .. 16, contexts 512 .. 32,000 | `fa2_split_check.py` | 35,840 outputs; 280 log-sum-exps | 0 |
| Unequal prompt lengths, batch 2 .. 16 (split-KV, splits sized from the longest sequence, empty splits) | `fa2_varlen_small_check.py` | 29,440 outputs | 0 |
| Unequal prompt lengths, batch 32 .. 128 (standard kernel), from real `generate` calls and synthetic | `fa2_varlen_check.py`, `gen_trace.py` | 30,720 rows | 0 |
| RMSNorm and QK-norm at every decode shape, batch 1 .. 256 | `rms_check.py` | 359,936 rows | 0 |
| Greedy token selection: `torch.argmax` against the first index of the maximum | `gen_trace.py select` | 4,096 steps (114 with a tie) | 0 |
| Whole generated tokens of a real `generate`, batch 4 and 64 | `decode_demo.py` | 12 tokens, 34.2M values | 0; next token 12/12 |
| The prompt's forward of a padded batch, batch 4 and 64 | `prefill_batch_check.py` | 12 positions, 33.0M values | 0; first token 4/4 |

`checks_summary.py` makes the tables of `fa2_check.py`, `rms_check.py` and `fa2_varlen_check.py`.
`protocol_proposal.md` is a draft of how decode would enter the protocol.

**What decode changes, against the batch-1 prefill the protocol covers** (details in `poc/decode.py`):
- **GEMMs** have M = batch rows. At some batch sizes cuBLAS splits K: `o_proj` (K = 4096) at 34 batch sizes up to 48 into 2 chunks;
  `down_proj` (K = 9728) at 153 batch sizes into 3 chunks and at 9 into 2.
  - A chunk is ⌈K/s⌉ rounded up to a multiple of 64; the last takes the rest.
  - Each chunk is its own tensor-core chain from +0.
  - The FP32 partials are added in chunk order and rounded once to BF16.
  
  Neither the kernel's name nor its grid shows s. It is measured per projection and batch size
  (`data/h100_decode_splitk.json`). It differs between GPU models: an H200 picks other splits at 14 of 81 shapes
  that Verity's device pin lists.
- **RMSNorm and QK-norm** reduce with PyTorch's tree for the step's row count, including fewer than 16 rows.
- **FlashAttention** decides how many splits to run with its own heuristic (`decode.fa2_num_splits`, matching all
  363 launches seen). The heuristic depends on the batch size and the batch's longest sequence.
  - With one split (always from batch 27 up), the standard kernel runs: prefill's model.
  - With more, the split-KV kernel runs. It uses 128-key tiles, and each split ends with MUFU.LG2 (`poc/lg2.py`).
    The combine kernel then weights the splits.
- **The next token** is the first index of the maximum of the logits widened to FP32. A NaN is above everything.

**Not modelled:** sampling with temperature, top-p or a random draw; flushing of FP32 values below the normal range
inside FlashAttention (no input here produced any); a split-K partial of exactly −0 (the emulator, like the ZK
gadget, starts the sum from the first partial). Batch sizes above 256 are outside the measured split-K table.

## Running

Each script's docstring gives its command. One GPU, picked by UUID, and the repo's environment:

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-...      # one GPU, by UUID
export PYTHONPATH=$POC_FA2_PATH:$PWD/poc/fa2_meta                    # the FlashAttention build, and its metadata
export POC_TABLES=... HF_HOME=... HF_HUB_OFFLINE=1
python research/decode/decode_demo.py gpu OUT 4 24 && python research/decode/decode_demo.py emu OUT
```

`poc/fa2_meta/` holds only package metadata (`flash_attn-2.8.3.dist-info`). It lets transformers find a FlashAttention
that was built from source and put on `PYTHONPATH` rather than installed with pip.

The scripts with a `gpu` and an `emu` phase save the GPU's outputs first. The CPU then recomputes them, on as many
cores as `OMP_NUM_THREADS` allows: about 1 minute per generated token on 64 cores. `splitk_probe.py` takes
`gemm_check.py`'s output directory, and `gen_trace.py unequal` takes `survey.py`'s GEMM table (`GEMM_SURVEY`).
