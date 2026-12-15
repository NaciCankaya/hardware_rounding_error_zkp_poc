"""Writes decode.ipynb (unexecuted): the decode protocol end to end, as poc.ipynb has it for prefill.

    python scripts/make_decode_notebook.py decode.ipynb
"""
import json
import sys

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}

cells = [
    md("""
# Sampled replay of generated tokens, with zero-knowledge proofs

A batch of prompts through HuggingFace transformers' greedy `generate` on one H100 (Qwen3-4B, cuBLAS, FlashAttention-2 2.8.3), with the same two rounds as the prefill demo (`poc.ipynb`):

1. **Round-one commitment**, per sequence: its token ids (the last generated one included), its last-layer hidden states, and its key and value rows in every layer, hashed on the GPU while generate runs: each forward's last-layer output as it returns, the keys and values where they are, in HF's cache. And T, the same token ids under a key that only the sequence's client gets: the client checks T against what it received, and a proof binds round one's ids to T.
2. **First challenge**: the verifier picks *columns*, positions of the batch's sequences. A column is a prompt position in the batch's prefill forward, or a generated token's position in its decode step. It also picks positions for layer-0 spot checks.
3. **Round-two commitment**, for each challenged column: every interior value of its forward, cut into elements.
4. **Second challenge**: the verifier samples elements in proportion to their work.
5. **Zero-knowledge proofs** of the sampled elements, of the layer-0 spot checks, and of every sequence's token binding (Plonky3 STARKs, `zk/`).
6. **Verification** from public data only: the commitment roots, the challenges and the batch's shape.

What decode adds to prefill:
- **The forward's row count:** B × P in the prefill, B in a decode step. It sets every norm's reduction tree and cuBLAS's split-K, which the verifier takes from a measured table (`data/h100_decode_splitk.json`).
- **FlashAttention's split-KV kernel** for small batches: 128-key tiles in splits, each split's output and log-sum-exp, and the combine.
- **The next token's argmax.**

The batch's shape (the prompt lengths and the number of new tokens) is public, and the verifier derives all of these from it (`decode_column.Shape.forward`). For the prompt forward, FlashAttention splits only without padding (one prompt, or prompts of equal length): for one prompt of 129 to 320 tokens.

Prover phases run as separate jobs (`poc/jobs.py`): generate and its replay on an H100, everything else on CPUs. Verifier phases run in this kernel.
"""),
    code("""
import json, os, sys, warnings
warnings.filterwarnings("ignore", message="IProgress not found")   # tqdm, imported by transformers
sys.path.insert(0, os.getcwd())
from poc import config, jobs, decode_protocol as DP, decode_report as R
from poc import protocol as P                                     # the weights commitment is the prefill demo's

PROVE = dict(cpus=64, mem="160G", minutes=360)    # proving jobs: CPUs only, 16 proofs at a time on 4 threads each


def run_all(run):
    \"\"\"Every phase of a run, as in sections 1-6 below: the prover's as jobs, the verifier's here.\"\"\"
    jobs.submit("serve", run, gpu=True, mem="96G")
    DP.challenge1(run)
    jobs.submit("replay", run, gpu=True, mem="96G")
    jobs.submit("commit2", run, cpus=32, mem="96G")
    DP.challenge2(run)
    jobs.submit("prove", run, **PROVE)
    DP.verify(run)


RUN = "runs/decode_notebook"
BATCH = dict(prompt_tokens=[520, 962, 1379, 1851],  # four prompts: consecutive passages of Moby-Dick, unique
             new_tokens=24,                          # tokens generated per sequence
             n_columns=4,                            # columns challenged in round one
             phi=0.001,                              # fraction of a challenged column's work that gets proven
             layer0_checks=3,                        # layer-0 spot checks, on positions of every sequence
             verifier_seed=7,                        # demo aid: pinned so the run reproduces (predictable: demo only)
             weights_dir="runs/weights_qwen3_4b_decode")   # this notebook's own weights commitment
cfg = DP.init(RUN, **BATCH,
              force_columns=[[3, 1860]],   # demo aid: one decode step (sequence 3's 10th new token), with split-KV
              min_per_kind=2)              # demo aid: also sample 2 elements of every kind
cfg
"""),
    md("""
## 0. Weights commitment (once per model)
As in the prefill demo: every weight row gets its own keyed BLAKE3 digest, each tensor a digest of its row digests, and the model a root over the tensor digests. Round one records which root was in force. Only the root is public (and in git). The prover keeps the tree and the key, so the commitment is made anew where they are missing.
"""),
    code("""
wroot = os.path.join(config.path(cfg["weights_dir"]), "root.json")
if not os.path.exists(os.path.join(config.path(cfg["weights_dir"]), "tree.pkl")):   # the prover's part
    print(jobs.submit("commit-weights", RUN, cpus=8, mem="48G", minutes=40)[-300:])
json.load(open(wroot))
"""),
    md("""
## 1. Prover: generate and round-one commitment (GPU)
The generate a client would get: the prompts left-padded to one length, HF's own FlashAttention integration, and greedy decoding without end-of-sequence stopping, so every token is the argmax of its logits (checked on every forward).

The only addition is a hook on the last layer: each forward's output there is hashed on the GPU as soon as it returns, every sequence with its own key, keeping 32 bytes for every 128 KiB hashed. When generate ends, one pass finishes all the sequences' commitments: it adds their token ids and reads their keys and values in place in HF's cache. Nothing else runs on the request: no profiler, and no timing beyond CUDA events around the hash kernels.
"""),
    code("""
jobs.submit("serve", RUN, gpu=True, mem="96G")
r1 = R.round1(RUN)
"""),
    md("""
**The client's check.** Round one also publishes each sequence's T: its token ids under a fresh key that the prover gives only that sequence's client, with the response. Each client recomputes T from the tokens it sent and received (here from `private/client.json`, which stands for what the clients got). The verifier never sees the tokens or the key; a proof in section 5 shows that round one's ids are T's.
"""),
    code("""
_ = R.client(RUN)
"""),
    md("""
**Round one's cost**, measured apart from serving (`benchmark`): plain generate against the serving path (generate with round one), in alternating rounds, and the hash kernels' GPU time for the whole batch.
"""),
    code("""
jobs.submit("benchmark", RUN, gpu=True, mem="96G")
_ = R.benchmark(RUN)
"""),
    md("""
## 2. Verifier: challenge columns
Uniformly among all positions of all sequences, and the positions of the layer-0 spot checks among the same. A real verifier draws each challenge from fresh randomness once the commitment it answers exists; this run pins `verifier_seed` so that it reproduces, which makes its challenges predictable to the prover, and the challenge files and the verdict say so.
"""),
    code("""
DP.challenge1(RUN)
c1 = R.challenge1(RUN)
"""),
    md("""
## 3. Prover: replay and round-two commitment
The prover reruns the same generate (GPU) and keeps the challenged columns' rows of every tensor. It profiles the rerun and checks that the GPU ran the kernels the batch's shape implies. Kernel dispatch follows from the shapes, the libraries and the GPU model, so the rerun runs the served request's kernels. If they differ, the request is outside the emulator's model and the prover stops. Then, on CPUs:
- It rebuilds each challenged sequence's round-one message, which must give the GPU's root.
- It recomputes FlashAttention's interiors with the emulator, one head row at a time: the standard kernel's, or the split-KV kernel's splits and combine. Every head row must reproduce the GPU's output bit for bit.
- It commits every interior value of a column in R2, with its own key per column.
"""),
    code("""
jobs.submit("replay", RUN, gpu=True, mem="96G")
jobs.submit("commit2", RUN, cpus=32, mem="96G")
r2 = R.round2(RUN)
"""),
    md("""
## 4. Verifier: challenge elements
Per column, with the prefill demo's budget: each element is sampled with probability proportional to its work. The LM head's outputs and the argmax are elements like any other.
"""),
    code("""
DP.challenge2(RUN)
c2 = R.challenge2(RUN)
"""),
    md("""
## 5. Prover: zero-knowledge proofs of the sampled elements
As for a prefill token: a column's sampled elements of one operation in one layer form a batch, and batches share proofs in bundles.

A decode column's statements also carry what its forward computes. That is the row count, the token ids, whether the LM head ran, and FlashAttention's split schedule. Each GEMM's split-K comes from the table.

A layer-0 spot check proves the elements that compute a position's layer-0 key and value rows from its token id, with the kernels of the forward that computed it. Every sequence's token ids get a proof that they are its T's.
"""),
    code("""
jobs.submit("prove", RUN, **PROVE)
_ = R.proving(RUN)
"""),
    md("""
## 6. Verifier: check every proof
From public data only. The verifier first checks that the request's shape is inside what the emulator and the circuits model. It then builds every statement from the commitment roots and from the batch's shape, never from the prover. That covers each column's row count, its FlashAttention splits and the split-K of each GEMM. It reads no kernel report: one would only be the prover's own claim, and the circuits bind the arithmetic.
"""),
    code("""
DP.verify(RUN)
v = R.verdict(RUN)
assert v["accepted"] and v["by_system"]["placeholder"] == 0 and all(v["tokens_bound"]) and v["layer0_checks"] == [3, 0]
"""),
    md("""
## 7. A dishonest prover: a token that is not the argmax
This prover emits token 1000 as sequence 3's 10th new token, where the argmax is another token. It generates honestly from then on, and replays the same way. Its commitments are self-consistent: round one holds the token it served, and round two the logits the LM head computed.

Here the verifier is forced to challenge that column and to sample its argmax element. The prover cannot prove that element, because its relation does not hold.
"""),
    code("""
CHEAT = "runs/decode_notebook_cheat"
DP.init(CHEAT, **{**BATCH, "n_columns": 1, "layer0_checks": 0},
        cheat={"sequence": 3, "step": 10, "token": 1000},
        force_columns=[[3, 1860]], force_elements=[["argmax"]])
run_all(CHEAT)
vc = R.verdict(CHEAT)
assert not vc["accepted"] and [f["element"] for f in vc["failures"]] == [["argmax"]]
"""),
    code("""
# Without forcing: how likely is this one wrong token to be caught in a run like section 1's?
_ = R.detection(RUN, 3, 1860, ("argmax",))
# and if the prover also raises the wrong token's logit above the maximum: the argmax holds, one LM-head output is false
_ = R.detection(RUN, 3, 1860, ("lm_head",))
print("Sampling bounds how MUCH can be wrong (work skipped, bits hidden), not whether a single element is wrong.")
"""),
    md("""
## Where the proofs are
The prefill demo's circuits (`zk/`), and those decode adds:
- cuBLAS's split-K (`splitk.rs`);
- the split-KV kernel's main loop at 128-key tiles, a split's end, and the combine's weights and output (`splitkv.rs`, `combine.rs`, with MUFU.LG2 in `lg2.rs`);
- the next token's argmax (`argmax.rs`);
- RMSNorm's reduction tree below 16 rows (`rmsnorm_tree.rs`);
- the binding of a sequence's token ids to its client's T (`bind.rs`, with `poc/tokens.py`).

`poc/decode_column.py` defines a column's elements: their inputs, outputs and relations. `poc/decode_protocol.py` runs the phases. The emulator's checks against the H100 are in `research/decode/`.
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
json.dump(nb, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
