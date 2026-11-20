"""The cost model's prediction of a run's BLAKE3 compressions, made before its prove phase.

    python research/proving_cost/predict.py RUN STAGE [OUT_DIR]        (from the repository root)

STAGE:
  expected  from the run's config alone: random challenged tokens averaged over ~50 positions, forced ones at theirs;
  drawn     after challenge 1: the expectation at the drawn token positions;
  sampled   after challenge 2: from the elements actually sampled, batched as the PoC batches them.
Costs per operation: costs.costs(dims) (Qwen3-4B fit, rescaled by row length to the run's model).  Sampling: the
run's own rule (phi, or bound and confidence).  Writes OUT_DIR/<run>_<stage>.json (default: predictions/), once.
"""
import collections
import datetime
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import costs  # noqa: E402
from poc import protocol as P, sampling, slices as S, zk  # noqa: E402

ATT = {"score", "state", "soft", "value", "norm"}


def token(cfg, t):
    d = P._dims(cfg)
    z = np.zeros(d.head_dim, np.uint16)                    # the families and batches do not depend on RoPE's values
    return S.Token(d, cfg["seq_len"], t, z, z, cfg.get("r1_kv", True), cfg.get("context_len", 0))


def plan(cfg, tok):
    return sampling.plan(tok, cfg["phi"], cfg["weighting"], cfg.get("phi_bits"), cfg.get("bound"), cfg.get("confidence"))


def split(by):
    out = collections.Counter()
    for op, (n, c) in by.items():
        g = "att" if op in ATT else "rest"
        out[g + "_elements"] += n
        out[g + "_compressions"] += c
    return out


def sampled_token(cfg, t, specs, C):
    tok = token(cfg, t)
    specs = [tuple(tuple(x) if isinstance(x, list) else x for x in s) for s in specs]
    out = collections.Counter()
    for op, layer, batch in zk.groups(tok, specs, None):
        a, b = C[op]
        g = "att" if op in ATT else "rest"
        out[g + "_elements"] += len(batch)
        out[g + "_compressions"] += a + b * len(batch)
    return out


def predict(run, stage, out_dir):
    cfg = P.load(run, "config.json")
    d = P._dims(cfg)
    C, path = costs.costs(d)
    M, forced = cfg["seq_len"], list(cfg.get("force_tokens", []))
    replay = lambda t: costs.replay_s(d.heads, d.layers, t + 1, d.head_dim, d.head_dim)
    if stage == "expected":
        positions = list(range(M - 1, -1, -max(1, M // 50)))
        avg = collections.Counter()
        for t in positions:
            tok = token(cfg, t)
            avg.update(split(costs.expected_compressions(tok, plan(cfg, tok), C)))
        n_random = cfg["n_tokens"] - len(forced)
        per = {f"random x{n_random} (mean over {len(positions)} positions)": {k: v / len(positions) * n_random for k, v in avg.items()}}
        for t in forced:
            tok = token(cfg, t)
            per[f"forced {t}"] = dict(split(costs.expected_compressions(tok, plan(cfg, tok), C)))
        rep = n_random * float(np.mean([replay(t) for t in positions])) + sum(replay(t) for t in forced)
    else:
        tokens = P.load(run, "challenge1.json")["tokens"]
        if stage == "drawn":
            per = {}
            for t in tokens:
                tok = token(cfg, t)
                per[f"token {t}"] = dict(split(costs.expected_compressions(tok, plan(cfg, tok), C)))
        else:
            c2 = P.load(run, "challenge2.json")
            per = {f"token {t}": dict(sampled_token(cfg, int(t), specs, C)) for t, specs in c2["elements"].items()}
        rep = sum(replay(t) for t in tokens)
    comp = sum(v.get("att_compressions", 0) + v.get("rest_compressions", 0) for v in per.values())
    res = {"run": os.path.relpath(run), "stage": stage,
           "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "model": cfg["model"], "dims": cfg.get("dims"), "seq_len": M, "phi": cfg["phi"], "bound": cfg.get("bound"),
           "confidence": cfg.get("confidence"), "weighting": cfg["weighting"], "per_token": per, "compressions": comp,
           "fa2_replay_s_before_proving": rep,
           "rescaling": {"gemm_B": f"{costs.ICPT:.2f} + {costs.SLOPE:.5f} x K + {path:.2f}",
                         "per_op": {op: [round(a, 1), round(b, 2)] for op, (a, b) in sorted(C.items())}}}
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{os.path.basename(os.path.normpath(run))}_{stage}.json")
    assert not os.path.exists(out), f"{out} exists: a prediction is written once"
    json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    r = predict(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "predictions"))
    print(json.dumps({k: r[k] for k in ("stage", "written_utc", "compressions", "fa2_replay_s_before_proving")}))
    for k, v in r["per_token"].items():
        print(f"  {k}: " + ", ".join(f"{a} {b:,.0f}" for a, b in sorted(v.items())))
