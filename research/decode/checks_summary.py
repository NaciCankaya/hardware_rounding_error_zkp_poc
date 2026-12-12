"""Tables for summary.md from the checks' result files (prints markdown)."""
import json
import os
import sys
from collections import defaultdict

D = os.path.dirname(os.path.abspath(__file__))


def fa2():
    print("### FA2 standard kernel, flash_attn_func, decode (every row compared)\n")
    print("| variant | C | B | kernel (grid) | rows compared | rows differing | values differing | keys with p > 0 (min / median) |")
    print("|---|---:|---:|---|---:|---:|---:|---|")
    tot = defaultdict(int)
    for f in sorted(x for x in os.listdir(os.path.join(D, "fa2")) if x.startswith("results")):
        for r in json.load(open(os.path.join(D, "fa2", f)))["runs"]:
            k = ",".join(f"{n} {g}" for n, g in zip(r["kernels"], r["grid"]))
            b = f"{r['B']}" + (" (k/v broadcast)" if r["kv_broadcast"] else "")
            print(f"| {r['variant']} | {r['C']} | {b} | {k} | {r['rows_compared']} | {r['rows_mismatching']} | "
                  f"{r['values_mismatching']} | {r['p_nonzero_min']} / {r['p_nonzero_median_of_medians']} of {r['C'] + 1} |")
            tot["rows"] += r["rows_compared"]
            tot["bad"] += r["rows_mismatching"]
            tot["bits"] += r["bits_compared"]
            tot["std"] += all(k == "flash::flash_fwd_kernel" for k in r["kernels"])
            tot["runs"] += 1
            tot["rep"] += r["repeat_identical"]
    print(f"\nTotal: {tot['rows']} rows ({tot['bits']} bits), {tot['bad']} rows differ; standard kernel in "
          f"{tot['std']} of {tot['runs']} calls; repeated call identical in {tot['rep']} of {tot['runs']}.\n")


def rms():
    p = os.path.join(D, "rms", "results.json")
    if not os.path.exists(p):
        return
    rs = json.load(open(p))["results"]
    print("### RMSNorm at decode shapes (every row compared)\n")
    print("| variant | norm | shapes (B) | rows | values | rows differing | values differing | reduce block = emulator's |")
    print("|---|---|---|---:|---:|---:|---:|---|")
    for v in ("normal", "wide"):
        for k in ("in", "post", "final", "q", "k"):
            s = [r for r in rs if r["variant"] == v and r["kind"] == k]
            bs = sorted(r["B"] for r in s)
            print(f"| {v} | {k} | {len(s)} ({bs[0]}..{bs[-1]}) | {sum(r['rows_compared'] for r in s)} | "
                  f"{sum(r['rows_compared'] * r['width'] for r in s)} | {sum(r['rows_bad'] for r in s)} | "
                  f"{sum(r['values_bad'] for r in s)} | {sum(r['block_match'] for r in s)} of {len(s)} |")
    blocks = sorted({(r["kind"] in ("q", "k"), r["rows"] if r["rows"] < 16 else 16, tuple(r["reduce_block"][:2]),
                      tuple(r["emu_block_shape"])) for r in rs})
    print("\nreduce_kernel launch block (block_width, block_height) vs the emulator's compute_block_shape:\n")
    for qk, rows, hw, emu in blocks:
        print(f"- {'head-dim 128' if qk else 'hidden 2560'}, rows {'>= 16' if rows == 16 else rows}: GPU {hw}, emulator {emu}")
    print()


def varlen():
    p = os.path.join(D, "fa2_varlen", "results.json")
    if not os.path.exists(p):
        return
    print("### FA2 standard kernel, unequal lengths (flash_attn_varlen_func), every row compared\n")
    print("| source | B | layer / variant | keys per sequence | kernel (grid) | rows | rows differing |")
    print("|---|---:|---|---|---|---:|---:|")
    for m in json.load(open(p))["results"]:
        what = f"layer {m['layer']}" if m["kind"] == "captured" else m["variant"]
        kern = ",".join(f"{n} {g}" for n, g in zip(m.get("kernels", []), m.get("grid", []))) or "(from generate)"
        print(f"| {m['kind']} | {m['B']} | {what} | {min(m['lens'])}..{max(m['lens'])} | {kern} | {m['rows']} | "
              f"{m['rows_bad']} |")
    print()


if __name__ == "__main__":
    {"fa2": fa2, "rms": rms, "varlen": varlen}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: (fa2(), rms(), varlen()))()
