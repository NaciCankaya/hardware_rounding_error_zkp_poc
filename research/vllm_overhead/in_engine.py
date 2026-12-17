"""Per-token commitment measured inside a vLLM worker: its share of serving time, from the timing fields in measured/.

The worker (not part of this repository) commits every step: for each token it computed or imported, keyed BLAKE3 over
the token's FP8 keys and values (128 KiB for Qwen3-32B) and its hidden output (zeros for an imported token), written
as the token's record; then one hash over all records (12 MiB) per step. CUDA events around those calls, read after
the worker's own stream synchronization, give their GPU time; a host timer gives the CPU work that chains the step's
commitment. Two runs per role, one H100 NVL at 400 W, Qwen3-32B FP8, chunked prefill at 8,192 tokens per step.
measured/ keeps only these timing fields and the setup of the worker's result files.

    python research/vllm_overhead/in_engine.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def shares(run):
    """Seconds in each part over the run's serving time, in percent."""
    s, t = run["steps"], run["serving_seconds"]
    pct = lambda key: 100 * sum(s[key]) / 1e9 / t
    new, imported, root, chain = pct("new_records_ns"), pct("imported_records_ns"), pct("root_ns"), pct("cpu_chain_ns")
    return {"new records": new, "root": root, "imported records": imported, "all records and root": new + root + imported,
            "computed tokens only (new records and root)": new + root, "CPU chain": chain,
            "computed tokens only, with the CPU chain": new + root + chain}


def main():
    runs = [json.load(open(os.path.join(HERE, "measured", f"{n}.json"))) for n in ("p1", "p2", "d1", "d2")]
    for role in ("prefill", "decode"):
        rs = [r for r in runs if r["role"] == role]
        s = rs[0]["steps"]
        print(f"{role}: {len(s['step'])} steps, {rs[0]['setup']['requests']} requests, {sum(s['new_tokens']):,} tokens computed, "
              f"{sum(s['imported_tokens']):,} imported; serving {', '.join(f'{r['serving_seconds']:.1f} s' for r in rs)}")
        for part in shares(rs[0]):
            v = [shares(r)[part] for r in rs]
            print(f"   {part}: {min(v):.3f}% to {max(v):.3f}% of serving time")


if __name__ == "__main__":
    main()
