"""Readable summaries of a run, and extrapolation of the commitment footprint to longer contexts."""
import json
import os
import pickle
import re

from . import b3commit as BC
from . import protocol as P
from . import r1 as R1
from . import slices as S


def _fmt_bytes(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000


def _timing(r):
    """The serving timings of a run: the benchmark phase's (benchmark.json), or round one's in runs from before it was
    a phase of its own (serve then ran the timing harness)."""
    return r if "forward_seconds" in r else None


def round1(run):
    r = P.load(run, "round1.json")
    t = P.current_benchmark(run, r) or _timing(r)
    M = r["M"]
    if "prior_request" in r:
        p, tp = r["prior_request"], (t or {}).get("prior_request")
        print(f"earlier request  {p['M']} tokens, its own round one R0 {p['root'][:16]}…: {_fmt_bytes(p['data_bytes'])}"
              + (f"; prefill {1e3 * tp['forward_seconds']:.1f} ms, + commitment {1e3 * tp['serve_seconds']:.1f} ms "
                 f"(+{100 * (tp['serve_seconds'] / tp['forward_seconds'] - 1):.2f}%), hash alone "
                 f"{1e3 * tp['hash_gpu_seconds_median']:.2f} ms" if tp else ""))
        print(f"this request     reads the earlier request's {r['context']} cached positions; commits only its own rows")
    print(f"round-one root   {r['root']}  (keyed BLAKE3; key commitment {r['key_commitment'][:16]}…)")
    print(f"sequence         {M} tokens, starting {r['first_tokens']!r}")
    print(f"committed        {_fmt_bytes(r['data_bytes'])} ({_fmt_bytes(r['data_bytes'] / M)} per token), "
          f"{r['chunks']:,} BLAKE3 chunks, hashed on the GPU "
          + ("in place after the prefill" if "forward_seconds" in r else "as the prefill produced it"))   # runs from before the stream
    if t:
        print(f"timing           plain prefill {1e3 * t['forward_seconds']:.1f} ms; prefill + commitment "
              f"{1e3 * t['serve_seconds']:.1f} ms end to end (+{100 * (t['serve_seconds'] / t['forward_seconds'] - 1):.1f}%)")
        print(f"GPU hash alone   {1e3 * t['hash_gpu_seconds_median']:.3f} ms median "
              f"({t['hash_gpu_bytes_per_second'] / 1e12:.2f} TB/s); same root with bounds checks: "
              f"{t['bounds_checked_kernel_same_root']}, error flag {t['kernel_error_flag']}")
    else:
        print(f"GPU hash         {1e3 * r['hash_gpu_seconds']:.3f} ms (its kernels during the prefill, CUDA events), error flag "
              f"{r['kernel_error_flag']}; timings: the benchmark phase")
    if "kernels" in r:                                     # runs from before the kernels were the replay's check
        print(f"kernels          inside the emulator's domain: {r['kernels']['in_emulator_domain']}")
        for k, v in r["kernels"].items():
            if k != "in_emulator_domain":
                print(f"                   {k:<10} {', '.join(v)}")
    return r


def request_line(r, what="positions"):
    """What a request's first challenge bounds (sampling.request_record)."""
    drawn = r["challenged"] - r.get("forced", 0)
    head = (f"across the request: {drawn:,} of {r['positions'] - r.get('forced', 0):,} {what} drawn"
            + (f" (and {r['forced']} forced)" if r.get("forced") else ""))
    if r["positions_for_detection"] is None:
        return head + ", so a lie outside the forced ones is never looked at"
    return (head + f": a lie must reach at least {r['positions_for_detection']:,} of them to be caught with probability "
            f"{100 * (1 - r['evasion']):.0f}%, even if each is caught once challenged; in fewer it evades more often, "
            f"however large")


def benchmark(run):
    """The benchmark phase's timings (public/benchmark.json): the prefill with and without round one, and the hash
    kernels alone."""
    t = P.current_benchmark(run)
    if t is None:
        print("No matching benchmark for this request. Run the benchmark phase again.")
        return
    print(f"timing           plain prefill {1e3 * t['forward_seconds']:.1f} ms; prefill + commitment "
          f"{1e3 * t['serve_seconds']:.1f} ms end to end (+{100 * (t['serve_seconds'] / t['forward_seconds'] - 1):.1f}%; "
          f"medians of {t['timing_rounds']} rounds in rotating order)")
    print(f"GPU hash alone   {1e3 * t['hash_gpu_seconds_median']:.3f} ms median, its kernels' GPU time "
          f"({t['hash_gpu_bytes_per_second'] / 1e12:.2f} TB/s); same root with device checks: "
          f"{t['bounds_checked_kernel_same_root']}, every round and as served: "
          f"{t['repeat_roots_identical'] and t['same_root_as_served']}, error flag {t['kernel_error_flag']}")
    return t


def round2(run):
    r = P.load(run, "round2.json")
    if r.get("replay_kernels_in_emulator_domain") is not None:
        print(f"the replay's kernels inside the emulator's model (the prover's own check): {r['replay_kernels_in_emulator_domain']}")
    print(f"replay reproduces the round-one root: {r['replay_reproduces_round1_root']} "
          f"(CPU rebuild of the BLAKE3 tree: {r['r1_rebuild_seconds_cpu']:.1f} s)")
    if "replay_reproduces_r0_root" in r:
        print(f"replay reproduces the earlier request's root R0: {r['replay_reproduces_r0_root']}; "
              f"KV cache equals that request's committed rows: {r['cache_equals_earlier_requests_rows']}")
    for t, v in r["tokens"].items():
        print(f"token {t}: root {v['root'][:16]}…  {_fmt_bytes(v['data_bytes'])} in {v['chunks']:,} BLAKE3 chunks "
              f"({v['leaves']:,} leaves; FA2 interior {_fmt_bytes(v['fa2_interior_bytes'])}), tree kept {_fmt_bytes(v['tree_bytes_kept'])}; "
              f"FA2 replay {v['fa2_replay_seconds']:.1f} s, "
              f"{v['fa2_heads_differing_from_hardware']} of {P._dims(P.load(run, 'config.json')).layers * P._dims(P.load(run, 'config.json')).heads} heads differ from hardware; "
              f"hashing {v['hash_seconds_python']:.1f} s numpy / {1e3 * v['hash_seconds_gpu_estimate']:.2f} ms at the GPU kernel's rate")
    return r


def challenge2(run):
    c = P.load(run, "challenge2.json")
    cfg = P.load(run, "config.json")
    for t, pl in c["plans"].items():
        extra = f", {100 * pl['sampled_bits_fraction']:.2f}% of its output bits" if "sampled_bits_fraction" in pl else ""
        print(f"token {t}: {pl['sampled']:,} of {pl['elements']:,} elements sampled "
              f"({pl['weighting']} weighting, {100 * pl.get('proven_work_fraction', pl['phi']):.2f}% of the token's work proven{extra})")
        if "falsifiable_bits_if_token_challenged" in pl:
            print(f"   output bits a cheater can falsify with a {100 * cfg['evasion']:.0f}% chance of going undetected: "
                  f"{pl['falsifiable_bits_if_token_challenged']:,.0f} if this token is challenged "
                  f"(about {pl['falsifiable_bits_if_token_challenged'] / 16:,.0f} BF16 values)")
        if "skippable_work_if_token_challenged" in pl:
            print(f"   work-weighted mean element: {pl['work_weighted_mean_element']:,.0f} multiply-accumulates")
            print(f"   work a cheater can skip with a {100 * cfg['evasion']:.0f}% chance of going undetected: "
                  f"{pl['skippable_work_if_token_challenged'] / 16e6:.2f}M block FMAs if this token is challenged "
                  f"(one token is {pl['total_work'] / 16e6:.0f}M)")
    if c.get("request"):
        print(request_line(c["request"]))
    return c


def verdict(run):
    v = P.load(run, "verdict.json")
    print(f"ACCEPTED: {v['accepted']}   ({v['proofs_checked']:,} elements checked in {v['verify_seconds']:.1f} s, {v['n_failures']} failed)")
    print(f"   {'element kind':<12} {'checked':>8} {'failed':>7}")
    for kind, (n, bad) in sorted(v["by_kind"].items(), key=lambda kv: -kv[1][0]):
        print(f"   {kind:<12} {n:>8} {bad:>7}")
    if v.get("layer0_checks", [0])[0]:
        print(f"   {'layer-0 spot checks':<12} {v['layer0_checks'][0]:>8} {v['layer0_checks'][1]:>7}   (tokens {v['layer0_tokens']})")
    if "rope_tables_ok" in v:
        print(f"   RoPE tables equal the verifier's own: {v['rope_tables_ok']} ({v['rope_ambiguous_entries']} entries where both neighbours are accepted)")
    if "tokens_bound" in v:
        print(f"   the token ids are the client's (bound to its commitment, zero-knowledge proof): {v['tokens_bound']}")
    if not v.get("challenges_fresh"):
        print(f"   NOTE: {P.PINNED}")
    for f in v["failures"][:10]:
        print(f"   FAILED token {f.get('token')} element {f.get('element')}: {f['reason']}")
    return v


def client(run):
    """Each client's own check: round one's commitment T of its token ids is of the ids it sent and received, under
    the key it got with the response (poc/tokens.py)."""
    ok = P.client_check(run)
    print(f"client's check of round one's token commitment: {ok[0] if len(ok) == 1 else ok}")
    return ok


def proving(run):
    """The prover's work, from its log (logs/prove.log): proofs, BLAKE3 compressions they open, proof bytes, time."""
    text = open(os.path.join(run, "logs", "prove.log")).read()
    found = [(int(m[1]), float(m[2]), float(m[3])) for m in
             re.finditer(r"(\d+) compressions\): proved in ([\d.]+) s, ([\d.]+) MB", text)]
    wall = re.search(r'"prove_seconds": ([\d.]+)', text)
    print(f"{len(found)} proofs (one per bundle) of {sum(c for c, _, _ in found):,} BLAKE3 compressions of openings; "
          f"{sum(b for _, _, b in found) / 1e3:.2f} GB of proofs; {sum(s for _, s, _ in found) / 3600:.2f} h of proving "
          f"summed over proofs" + (f", {float(wall[1]) / 60:.0f} min end to end" if wall else ""))
    return found


def one_proof(run, token, index=0):
    """Size and shape of one statement and its proof."""
    with open(os.path.join(run, "proofs", f"token_{token}.pkl"), "rb") as f:
        st, proof = pickle.load(f)[index]
    print("statement (public):", json.dumps({**st, "roots": {k: v[:16] + "…" for k, v in st["roots"].items()}}))
    print(f"proof system: {proof['system']}")
    if proof["system"] == "zk":
        files = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(run, "proofs", f"zk_{token}")) for f in fs]
        print(f"   batch {proof['batch']} of this token: a STARK (Plonky3) proves every element of its batch, with the other "
              f"batches of its bundle, against the roots above; it holds no input, output or opening.")
        print(f"   this token: {len(files)} proofs, {sum(map(os.path.getsize, files)) / 1e6:.0f} MB")
        return st, proof
    w = proof["witness"]
    for name, o in [(f"input {i}", o) for i, o in enumerate(w["inputs"])] + [("output", w["output"])]:
        what = f"{o['tree']}:{o['group']}[{o['start']}:+{o['count']}]"
        ch = f"{len(o['chunks'])} chunk(s), path {len(o['chunks'][0][2])}"
        if o.get("rows"):
            print(f"   {name:<8} {what:<26} {len(o['rows'])} row(s) of {len(o['rows'][0]):,} bytes; their digests: {ch}; "
                  f"tensor digest: 1 chunk, path {len(o['top'][2])}")
        elif "top" in o:
            print(f"   {name:<8} {what:<26} tensor message: {ch}; tensor digest: 1 chunk, path {len(o['top'][2])}")
        else:
            print(f"   {name:<8} {what:<26} {ch}")
    return st, proof


def extrapolate(run, contexts=(500, 8000, 64000), r1_rate_run=None):
    """Second-round footprint of one challenged token at other context lengths, from this run's
    measured rates.  Data and chunk counts are exact; times scale the measured per-byte and per-key rates.
    GPU hash times use this run's GPU BLAKE3 rate up to its own length and the rate of `r1_rate_run`
    (a long run) beyond it, since the kernel is latency-bound on short messages."""
    cfg = P.load(run, "config.json")
    d, kv = P._dims(cfg), cfg.get("r1_kv", True)
    r2, r1 = P.load(run, "round2.json"), P.load(run, "round1.json")
    t, v = max(r2["tokens"].items(), key=lambda kv: int(kv[0]))
    m0 = int(t) + 1
    py_per_byte = v["hash_seconds_python"] / v["data_bytes"]
    fa2_per_key = v["fa2_replay_seconds"] / m0
    r1_rate = P.gpu_hash_rate(r1_rate_run or run)
    gpu_rate = lambda b: P.gpu_hash_rate(run) if b <= r1["data_bytes"] else r1_rate
    print(f"rates measured on token {t} of this run: numpy BLAKE3 {1 / py_per_byte / 1e6:.0f} MB/s, "
          f"{1e3 * fa2_per_key:.2f} ms of FA2 replay per key position; "
          f"GPU BLAKE3 {r1_rate / 1e12:.2f} TB/s (from {os.path.basename(os.path.normpath(r1_rate_run or run))})")
    print(f"{'context':>8} {'R2 data':>10} {'R2 chunks':>10} {'tree kept':>10} {'R2 hash, GPU est.':>18} {'hash, this PoC':>15} "
          f"{'FA2 replay':>11} {'R1 data (whole seq.)':>21} {'R1 hash, GPU est.':>18}")
    for m in contexts:
        L = BC.groups_layout("R2", d, m - 1, not kv)     # the run's layout: key/value rows here without them in R1
        data = L.data_bytes
        chunks = sum(max(1, -(-L.msg_len(g) // BC.CH)) for g in L.names)   # a BLAKE3 tree per group message
        b1 = R1.segments(d, m, kv)[1]                     # token ids padded to whole chunks
        print(f"{m:>8} {_fmt_bytes(data):>10} {chunks / 1e3:>9.0f}k {_fmt_bytes(64 * chunks / 2 ** BC.KEEP_FROM):>10} "
              f"{1e3 * data / gpu_rate(data):>15.2f} ms {py_per_byte * data:>13.1f} s {fa2_per_key * m:>9.0f} s "
              f"{_fmt_bytes(b1):>21} {1e3 * b1 / gpu_rate(b1):>15.2f} ms")
