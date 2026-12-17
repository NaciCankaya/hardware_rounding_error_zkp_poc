"""The forward schedule (poc/decode_column.Shape.forward) on the shapes around its boundaries, through the protocol's
own phases: for each shape, serve, a forced column at the critical position, replay (which stops if the GPU ran other
kernels than the schedule says) and round two (which counts the head rows whose emulated attention differs from the
GPU's output); with --prove, also the element challenge, zero-knowledge proofs and the verdict.

Shapes: one prompt of 128 / 129 / 192 / 256 / 257 / 320 / 321 tokens (FlashAttention's dense entry point: 1, 2, 2, 2,
3, 3, 1 splits in the prompt forward), and two prompts of 63 and 64 tokens (padded, 128 rows: split-K in the prompt
forward) and of 64 and 64 (equal lengths: the dense entry point, 128 rows).

    python schedule_check.py OUT_DIR [--prove] [--only NAME,...]     (one GPU; OUT_DIR/<shape>/ are runs)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from poc import decode_protocol as DP  # noqa: E402

SHAPES = {"p128": ([128], [0, 127]), "p129": ([129], [0, 128]), "p192": ([192], [0, 191]), "p256": ([256], [0, 255]),
          "p257": ([257], [0, 256]), "p320": ([320], [0, 319]), "p321": ([321], [0, 320]),
          "p63_64": ([63, 64], [1, 63]), "p64_64": ([64, 64], [0, 63])}


def main(out, prove, only):
    from poc import decode_gpu as G
    os.makedirs(out, exist_ok=True)
    weights = os.environ.get("POC_WEIGHTS_DIR")
    loaded = None
    summary = {}
    for name, (lens, col) in SHAPES.items():
        if only and name not in only:
            continue
        run = os.path.join(out, name)
        t0 = time.time()
        over = dict(prompt_tokens=lens, new_tokens=2, n_columns=1, force_columns=[col], phi=0.0001, min_per_kind=1,
                    verifier_seed=11)
        if weights:
            over["weights_dir"] = weights
        rec = {"lens": lens, "column": col}
        try:
            cfg = DP.init(run, **over)
            if loaded is None:
                loaded = G.load(cfg["model"])
            rec["schedule"] = DP.shape(cfg).forward(0)
            DP.serve(run, loaded)
            DP.challenge1(run)
            rep = DP.replay(run, loaded)
            r2 = DP.commit2(run)
            c = r2["columns"][f"{col[0]}/{col[1]}"]
            rec.update(kernels_as_schedule_implies=rep["kernels_as_schedule_implies"], same_tokens=rep["same_tokens_as_served"],
                       replay_reproduces_root=all(s["replay_reproduces_root"] for s in r2["sequences"].values()),
                       column=c["column"], fa2_rows_computed=c["fa2_rows_computed"],
                       fa2_heads_differing_from_hardware=c["fa2_heads_differing_from_hardware"])
            if prove:
                DP.challenge2(run)
                DP.prove(run)
                v = DP.verify(run)
                rec.update(accepted=v["accepted"], elements=v["proofs_checked"], by_system=v["by_system"],
                           failures=v["failures"][:3])
        except Exception as e:                           # a shape the schedule gets wrong stops at replay
            rec["error"] = f"{type(e).__name__}: {e}"[:500]
        rec["seconds"] = round(time.time() - t0, 1)
        summary[name] = rec
        print(name, json.dumps({k: v for k, v in rec.items() if k != "schedule"})[:600], flush=True)
        with open(os.path.join(out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
    return all("error" not in r and r["kernels_as_schedule_implies"] and r["same_tokens"]
               and r["replay_reproduces_root"] and r["fa2_heads_differing_from_hardware"] == 0
               and (not prove or r["accepted"]) for r in summary.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("--prove", action="store_true")
    parser.add_argument("--only", metavar="NAME,...", type=lambda s: s.split(","))
    args = parser.parse_args()
    if args.only and set(args.only) - SHAPES.keys():
        parser.error("choose --only from " + ", ".join(SHAPES))
    sys.exit(0 if main(args.out, args.prove, args.only) else 1)
