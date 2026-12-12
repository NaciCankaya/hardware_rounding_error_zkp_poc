"""python -m poc.cli PHASE RUN_DIR [--decode] [--set key=json ...]

Phases: init, commit-weights, serve, challenge1, replay, commit2, challenge2, prove, verify, and
`all` (everything in one process; needs a GPU; prefill runs only).  `benchmark` (GPU, optional) times the request with
and without round one, apart from serving.

A run is a prefill request's (poc/protocol.py) or a generated batch's (poc/decode_protocol.py): `init --decode`
makes a batch's run, and every later phase takes the protocol from the run's config.

Exit status: 0 when the phase ran (and, for verify, the run was accepted); REJECTED (3) when verify ran and rejected the
run (its verdict.json says why); anything else is a failure to run."""
import argparse
import json
import os
import sys

REJECTED = 3

from . import decode_protocol as DP
from . import protocol as P


def _show(title, obj, keys=None):
    obj = {k: obj[k] for k in keys} if keys else obj
    print(f"[{title}] " + json.dumps(obj, default=str)[:1500], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase")
    ap.add_argument("run")
    ap.add_argument("--set", action="append", default=[], metavar="key=json")
    ap.add_argument("--decode", action="store_true", help="init: a generated batch's run (poc/decode_protocol.py)")
    a = ap.parse_args()
    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        over[k] = json.loads(v)
    run = a.run
    if a.phase == "init" and a.decode:
        return _show("config", DP.init(run, **over))
    if a.decode and a.phase != "init":
        sys.exit("--decode is init's: every later phase takes the protocol from the run's config")
    if a.phase != "init" and DP.is_decode(run):
        return _decode(a.phase, run)
    if a.phase == "init" or (a.phase == "all" and not os.path.exists(os.path.join(run, "public", "config.json"))):
        _show("config", P.init(run, **over))
        if a.phase == "init":
            return
    cfg = P.load(run, "config.json")
    if a.phase == "commit-weights":
        return _show("weights", P.commit_weights(cfg))
    if a.phase == "all":
        from . import gpu
        loaded = gpu.load(cfg["model"])
        r1 = P.serve(run, loaded)
        _show("round1", r1, ["root", "data_bytes", "serve_seconds_once", "hash_gpu_seconds", "hash_gpu_bytes_per_second",
                             "kernel_error_flag"])
        _show("challenge1", P.challenge1(run))
        _show("replay", P.replay(run, loaded))
        del loaded
        r2 = P.commit2(run)
        _show("round2", {"replay_reproduces_round1_root": r2["replay_reproduces_round1_root"],
                         **{t: {k: v[k] for k in ("chunks", "data_bytes", "fa2_interior_bytes", "fa2_replay_seconds",
                                                  "hash_seconds_python", "fa2_heads_differing_from_hardware")}
                            for t, v in r2["tokens"].items()}})
        c2 = P.challenge2(run)
        _show("challenge2", c2["plans"])
        _show("prove", P.prove(run))
        v = P.verify(run)
        _show("verdict", v)
        sys.exit(0 if v["accepted"] else REJECTED)
    fn = {"serve": P.serve, "benchmark": P.benchmark, "challenge1": P.challenge1, "replay": P.replay,
          "commit2": P.commit2, "challenge2": P.challenge2, "prove": P.prove, "verify": P.verify}[a.phase]
    out = fn(run)
    _show(a.phase, {k: v for k, v in out.items() if k not in ("elements",)})
    if a.phase == "verify" and not out["accepted"]:
        sys.exit(REJECTED)


def _decode(phase, run):
    if phase == "commit-weights":
        return _show("weights", P.commit_weights(DP.load(run, "config.json")))
    if phase not in DP.PHASES:
        sys.exit(f"{phase}: not a phase of a generated batch's run ({', '.join(DP.PHASES)})")
    out = DP.PHASES[phase](run)
    _show(phase, {k: v for k, v in out.items() if k not in ("elements", "forwards", "sequences")} if isinstance(out, dict) else out)
    if phase == "verify" and not out["accepted"]:
        sys.exit(REJECTED)


if __name__ == "__main__":
    main()
