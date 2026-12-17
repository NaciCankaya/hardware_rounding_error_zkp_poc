"""Run the decode protocol (poc/decode_protocol.py) end to end in one process: the GPU phases share one loaded model.

    python research/decode/protocol_run.py RUN_DIR [key=json_value ...]      e.g. new_tokens=24 n_columns=4

Each phase's summary is printed; the verdict is RUN_DIR/public/verdict.json.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from poc import decode_protocol as DP  # noqa: E402


def main(run, overrides):
    t = time.time()
    cfg = DP.init(run, **overrides)
    print("config", json.dumps({k: cfg[k] for k in ("prompt_tokens", "new_tokens", "n_columns", "phi")}))
    from poc import decode_gpu as G
    loaded = G.load(cfg["model"])
    for name in ("serve", "challenge1", "replay"):
        t0 = time.time()
        out = DP.PHASES[name](run, loaded) if name in ("serve", "replay") else DP.PHASES[name](run)
        show = {k: v for k, v in out.items() if k not in ("forwards", "sequences")} if isinstance(out, dict) else out
        print(f"{name} ({time.time() - t0:.0f} s):", json.dumps(show, default=str)[:1500], flush=True)
    del loaded
    import torch
    torch.cuda.empty_cache()
    for name in ("commit2", "challenge2", "prove", "verify"):
        t0 = time.time()
        out = DP.PHASES[name](run)
        if name == "challenge2":
            out = {k: {"sampled": v["sampled"], "column": v["column"]} for k, v in out["plans"].items()}
        print(f"{name} ({time.time() - t0:.0f} s):", json.dumps(out, default=str)[:3000], flush=True)
    print(f"total {time.time() - t:.0f} s")


if __name__ == "__main__":
    kv = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], {k: json.loads(v) for k, v in kv.items()})
