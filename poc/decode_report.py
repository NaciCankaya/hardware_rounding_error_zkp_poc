"""Readable summaries of a generated batch's run (poc/decode_protocol.py), for decode.ipynb."""
import json
import os

from . import decode_protocol as DP
from .protocol import PINNED, current_benchmark
from .report import _fmt_bytes, client, proving, request_line  # noqa: F401  (proving, client: the same for both protocols)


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
    print(f"committed        {_fmt_bytes(r['data_bytes'])} in all, hashed on the GPU from the last layer and HF's cache "
          f"in {1e3 * r['hash_seconds']:.0f} ms")
    return r


def benchmark(run):
    """The benchmark phase's timings (poc/decode_protocol.benchmark): apart from serving."""
    t = current_benchmark(run)
    if t is None:
        print("No matching benchmark for this batch. Run the benchmark phase again.")
        return
    print(f"timing           plain generate {t['generate_seconds']:.3f} s; generate + round one {t['serve_with_round1_seconds']:.3f} s "
          f"(+{100 * t['overhead_fraction']:.2f}%; medians of {t['timing_rounds']} rounds in rotating order)")
    print(f"                 the hashes alone {1e3 * t['hash_gpu_seconds']:.1f} ms for {_fmt_bytes(t['round1_bytes'])} "
          f"(batch median, CUDA events); same roots every round and as served: "
          f"{t['repeat_roots_identical'] and t['same_roots_as_served']}")
    return t


def challenge1(run):
    c = DP.load(run, "challenge1.json")
    print(f"{len(c['columns'])} of {c['population']:,} columns (positions of all sequences) challenged: "
          + ", ".join(f"sequence {b} position {i}" for b, i in c["columns"]))
    if c.get("layer0_columns"):
        print(f"layer-0 spot checks on {len(c['layer0_columns'])} positions of every sequence: "
              + ", ".join(f"{b}/{i}" for b, i in c["layer0_columns"]))
    r = c.get("randomness", {})
    print("drawn from fresh verifier randomness" if r.get("fresh") else f"NOTE: {PINNED}")
    return c


def round2(run):
    r = DP.load(run, "round2.json")
    if r.get("replay_kernels_as_schedule_implies") is not None:
        print(f"the replay ran the kernels the batch's shape implies (the prover's own check): "
              f"{r['replay_kernels_as_schedule_implies']}")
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
        print(f"column {key}: {pl['sampled']:,} of {pl['elements']:,} elements sampled ({pl['weighting']} weighting; "
              f"expected share of the column's work: {100 * pl['proven_work_fraction']:.2f}%)")
    if c.get("request"):
        print(request_line(c["request"], "columns (positions of all sequences)"))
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
          f"both neighbours are accepted); the request's shape inside the modelled domain: {v['shape_supported']}")
    if "tokens_bound" in v:
        print(f"   every sequence's token ids are its client's (bound to the client's commitment, zero-knowledge proofs): "
              f"{v['tokens_bound']}")
    if v.get("layer0_columns"):
        n, bad = v["layer0_checks"]
        print(f"   layer-0 spot checks: {n} checked, {bad} failed (positions {', '.join(f'{b}/{i}' for b, i in v['layer0_columns'])})")
    if not v.get("challenges_fresh"):
        print(f"   NOTE: {PINNED}")
    for f in v["failures"][:10]:
        print(f"   FAILED column {f.get('column')} element {f.get('element')}: {f['reason']}")
    return v


def detection(run, b, i, family):
    """How likely a fault in one element of `family` (an element family's prefix, e.g. ("argmax",)) of column (b, i) is
    to be caught without forcing: the column is challenged (n_columns of the population, forced columns aside), and
    then the element is sampled, with the probability the sampler itself gives that family (poc/sampling.plan, under
    the run's own weighting rule)."""
    from . import sampling
    c1 = DP.load(run, "challenge1.json")
    cfg = DP.load(run, "config.json")
    p_col = cfg["n_columns"] / c1["population"]
    col = DP._column(run, cfg, b, i)
    pl = sampling.plan(col, cfg["phi"], cfg["weighting"], cfg.get("phi_bits"), cfg.get("bound"), cfg.get("confidence"))
    p_el = float(next(p for f, p in zip(pl["families"], pl["p"]) if tuple(f[0]) == tuple(family)))
    print(f"column challenged: {p_col:.3%}   the element sampled, given the column: {p_el:.3%}   both: {p_col * p_el:.2e}")
    return p_col, p_el
