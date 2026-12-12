"""Condense the survey's JSON into tables (markdown): GEMM kernels by M range per projection, FA2's kernels and splits by
batch size and context, and the real decode steps checked against both.

    python survey_summary.py SURVEY_DIR > SURVEY_DIR/summary.md
"""
import collections
import json
import os
import sys

D = sys.argv[1]
out = []
P = out.append


def load(name):
    p = os.path.join(D, name)
    return json.load(open(p)) if os.path.exists(p) else None


g = load("gemm.json")
if g:
    P(f"# Decode kernel survey: {g['env']['gpu']} ({g['env']['sms']} SMs), torch {g['env']['torch']}, "
      f"allow_bf16_reduced_precision_reduction={g['env']['allow_bf16_reduced_precision_reduction']}\n")
    P("## A. GEMMs, F.linear([M, 1, K] x [N, K]^T), M = 1 .. 256\n")
    P("| projection | K | N | M range | kernels (launch order) | grid of the first |")
    P("|---|---:|---:|---|---|---|")
    fam = collections.Counter()
    for op in dict.fromkeys(r["op"] for r in g["rows"]):
        rows = [r for r in g["rows"] if r["op"] == op]
        start = 0
        for i in range(1, len(rows) + 1):
            if i == len(rows) or rows[i]["kernels"] != rows[start]["kernels"]:
                r0, r1 = rows[start], rows[i - 1]
                ks = " + ".join(r0["kernels"])
                grids = sorted({str(r["grid"][-1] if "splitK" not in ks else r["grid"][0]) for r in rows[start:i]})
                P(f"| {op} | {r0['K']} | {r0['N']} | {r0['M']}–{r1['M']} | `{ks}` | {grids[0] if len(grids) == 1 else f'{len(grids)} grids'} |")
                for k in r0["kernels"]:
                    fam[k] += i - start
                start = i
    P("\nKernel families over all projections and M (count of (projection, M) pairs):\n")
    for k, n in fam.most_common():
        P(f"- `{k}`: {n}")
    splitk = [(r["op"], r["M"], r["grid"][0]) for r in g["rows"] if any("splitK" in k for k in r["kernels"])]
    P(f"\nSplit-K: {len(splitk)} of {len(g['rows'])} (projection, M) pairs.\n")

f = load("fa2.json")
if f:
    P("## B. FlashAttention 2.8.3, q [B, 1, 32, 128], k/v [B, C + 1, 8, 128], causal\n")
    P("FA2 runs a decode step (seqlen_q = 1, GQA) as seqlen_q = 4 query rows of 8 KV heads (`seqlenq_ngroups_swapped`). "
      "Cell: kernel(s); for the split-KV kernel the number of splits (grid y; grid z = B x 8).\n")
    Bs = sorted({r["B"] for r in f["rows"]})
    Cs = sorted({r["C"] for r in f["rows"]})
    P("| C \\ B | " + " | ".join(str(b) for b in Bs) + " |")
    P("|---|" + "---|" * len(Bs))
    for C in Cs:
        cells = []
        for B in Bs:
            r = next(r for r in f["rows"] if r["B"] == B and r["C"] == C)
            ks = r["kernels"]
            if any("splitkv" in k for k in ks):
                i = next(i for i, k in enumerate(ks) if "splitkv" in k and "combine" not in k)
                gy, gz = r["grid"][i][1], r["grid"][i][2]
                cells.append(f"split {gy}" + ("" if gz == B * 8 else f" (z={gz})") + (" +comb" if any("combine" in k for k in ks) else ""))
            else:
                cells.append("std" if ks == ["flash::flash_fwd_kernel"] else "+".join(ks))
        P(f"| {C} | " + " | ".join(cells) + " |")
    P("\nstd = `flash::flash_fwd_kernel` (the emulator's); split n = `flash_fwd_splitkv_kernel` with n splits, "
      "+comb = `flash_fwd_splitkv_combine_kernel`.\n")

m = load("model.json")
if m:
    P("## C. Real decode steps (Qwen3-4B, PoC's model loading and attention)\n")
    P("| B | C | agrees with A (per projection) | FA2 | kernels in the step |")
    P("|---:|---:|---|---|---:|")
    other = collections.Counter()
    for r in m["rows"]:
        B, C = r["B"], r["C"]
        agree = []
        if g:
            for op in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"):
                a = next(x for x in g["rows"] if x["op"] == op and x["M"] == B)
                got = r["per_kind"].get(op, [])
                want = "+".join(a["kernels"])
                agree.append(all(w.replace("Memset +", "") == want.replace("Memset +", "") or w == want for w in got))
        P(f"| {B} | {C} | {'yes' if all(agree) else 'NO: ' + str(r['per_kind'])} | {', '.join(r['per_kind'].get('fa2', []))} | "
          f"{len(r['all_kernels'])} |")
        for k in set(r["all_kernels"]):
            other[k] += 1
    P("\nEvery kernel name in the decode steps (in how many of the surveyed steps it appears):\n")
    for k, n in sorted(other.items()):
        P(f"- `{k}`: {n}")
print("\n".join(out))
