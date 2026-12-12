"""Readable summaries of a generated batch's run (poc/decode_protocol.py), for decode.ipynb."""
import json
import os

from . import decode_protocol as DP
from .report import _fmt_bytes, proving  # noqa: F401  (proving: the prove job's log, the same for both protocols)


def _where(c):
    """A column's place: its forward and what that forward runs."""
    fwd = "the prefill" if c["forward"] == 0 else f"decode step {c['forward']}"
    fa2 = "FlashAttention's standard kernel" if c["fa2_splits"] == 1 else f"split-KV in {c['fa2_splits']} splits"
    sk = ", ".join(f"{k}_proj in {s} chains" for k, s in c["split_k"].items()) or "no split-K"
    return f"{fwd} ({c['rows']:,} rows): {fa2}; {sk}" + ("; the LM head runs" if c["lm_head"] else "")


def round1(run):
    r, cfg = DP.load(run, "round1.json"), DP.load(run, "config.json")
    lens, new = r["shape"]["lens"], r["shape"]["new"]
    print(f"batch            {len(lens)} prompts of {', '.join(map(str, lens))} tokens, left-padded to {max(lens)}; "
          f"{new} new tokens each (greedy, no end-of-sequence stop); {r['gpu']}")
    print(f"every token is its logits' argmax: {r['every_token_is_its_logits_argmax']}")
    for b, s in enumerate(r["sequences"]):
        print(f"sequence {b}       root {s['root'][:16]}… (keyed BLAKE3; key commitment {s['key_commitment'][:12]}…)  "
              f"{s['positions']:,} positions, {s['token_ids']:,} token ids, {_fmt_bytes(s['data_bytes'])}")
    print(f"committed        {_fmt_bytes(r['data_bytes'])} in all, gathered from HF's cache and hashed on the GPU "
          f"in {1e3 * r['hash_seconds']:.0f} ms")
    if "timing" in r:
        t = r["timing"]
        print(f"timing           plain generate {t['generate_seconds']:.3f} s; generate + round one {t['serve_with_round1_seconds']:.3f} s "
              f"(+{100 * t['overhead_fraction']:.2f}%; medians of {t['timing_rounds']} rounds in rotating order)")
        print(f"                 the hashes alone {1e3 * t['hash_gpu_seconds_median']:.1f} ms for {_fmt_bytes(t['round1_bytes'])} "
              f"(CUDA events); same roots every round and as served: {t['repeat_roots_identical'] and t['same_roots_as_served']}")
    flash = sorted({k.split(" ")[0] for f in r["forwards"].values() for k in f["flash"]})
    splitk = sum("cublasLt::splitKreduce_kernel" in f["gemm"] for f in r["forwards"].values())
    print(f"kernels          {len(r['forwards'])} forwards; FlashAttention: {', '.join(flash)}; "
          f"cuBLAS split-K in {splitk} of them")
    return r


def challenge1(run):
    c = DP.load(run, "challenge1.json")
    print(f"{len(c['columns'])} of {c['population']:,} columns (positions of all sequences) challenged: "
          + ", ".join(f"sequence {b} position {i}" for b, i in c["columns"]))
    return c


def round2(run):
    r = DP.load(run, "round2.json")
    for b, s in r["sequences"].items():
        print(f"sequence {b}: the replay rebuilds its round-one root: {s['replay_reproduces_root']} "
              f"(CPU, {s['rebuild_seconds_cpu']:.1f} s)")
    for key, v in r["columns"].items():
        print(f"column {key}: {_where(v['column'])}")
        print(f"   root {v['root'][:16]}…  {_fmt_bytes(v['data_bytes'])} in {v['chunks']:,} BLAKE3 chunks ({v['leaves']:,} leaves), "
              f"tree kept {_fmt_bytes(v['tree_bytes_kept'])}; {v['commit_seconds']:.0f} s; FlashAttention interiors of "
              f"{v['fa2_rows_computed']:,} head rows emulated, {v['fa2_heads_differing_from_hardware']} differ from the GPU's output")
    return r


def challenge2(run):
    c = DP.load(run, "challenge2.json")
    for key, pl in c["plans"].items():
        print(f"column {key}: {pl['sampled']:,} of {pl['elements']:,} elements sampled ({pl['weighting']} weighting, "
              f"{100 * pl['proven_work_fraction']:.2f}% of the column's work)")
    return c


def verdict(run):
    v = DP.load(run, "verdict.json")
    print(f"ACCEPTED: {v['accepted']}   ({v['proofs_checked']:,} elements checked in {v['verify_seconds']:.1f} s, "
          f"{v['n_failures']} failed)")
    if "by_system" in v:
        extra = f"  (placeholder: {v['placeholder_by_kind']})" if v.get("placeholder_by_kind") else ""
        print(f"   proven in zero knowledge: {v['by_system']['zk']:,}; by the plaintext reference: "
              f"{v['by_system']['placeholder']:,}{extra}")
    print(f"   {'element kind':<12} {'checked':>8} {'failed':>7}")
    for kind, (n, bad) in sorted(v["by_kind"].items(), key=lambda kv: -kv[1][0]):
        print(f"   {kind:<12} {n:>8} {bad:>7}")
    print(f"   RoPE tables equal the verifier's own: {v['rope_tables_ok']} ({v['rope_ambiguous_entries']} entries where "
          f"both neighbours are accepted); kernels as the batch's shape implies: {v['kernels_as_shape_implies']}")
    for f in v["failures"][:10]:
        print(f"   FAILED column {f.get('column')} element {f.get('element')}: {f['reason']}")
    return v


def detection(run, b, i, family):
    """How likely a fault in one element of `family` (an element family's prefix, e.g. ("argmax",)) of column (b, i) is
    to be caught without forcing: the column is challenged, and then the element is sampled, p = min(1, lam * work)
    with the lam of the run's challenge-two plan for that column (poc/sampling.py)."""
    c1, c2 = DP.load(run, "challenge1.json"), DP.load(run, "challenge2.json")
    cfg = DP.load(run, "config.json")
    p_col = cfg["n_columns"] / c1["population"]
    pl = c2["plans"][f"{b}/{i}"]
    work = next(f[2] for f in DP._column(run, cfg, b, i).families() if tuple(f[0]) == tuple(family))
    p_el = min(1.0, pl["lam"] * work)
    print(f"column challenged: {p_col:.3%}   the element sampled, given the column: {p_el:.3%}   both: {p_col * p_el:.2e}")
    return p_col, p_el
