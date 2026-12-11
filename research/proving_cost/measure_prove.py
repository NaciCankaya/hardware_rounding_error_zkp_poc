"""The prove phase of one run (poc.protocol.prove, as `poc.cli prove` runs it), with the CPU time of this Python
process (the prover's openings, FA2 replay, job files) and of its children (poc-zk and every proof process it
waited for) recorded separately via getrusage; their sum equals Slurm's TotalCPU of the job.  data/measured/*.json
hold its "[rusage]" lines.  Run it as the prove job (64 CPUs, POC_ZK_WORKERS=16, RAYON_NUM_THREADS=4, and
OMP_NUM_THREADS=1, NUMBA_NUM_THREADS=1 as poc/jobs.py sets them for prove):

    python research/proving_cost/measure_prove.py runs/RUN          (from the repository root)
"""
import json, os, resource, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from poc import protocol as P
run = sys.argv[1]
t0 = time.time()
out = P.prove(run)
wall = time.time() - t0
cpu = lambda r: r.ru_utime + r.ru_stime
s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
print("[prove]", json.dumps({k: out[k] for k in ("proofs", "fa2_rows_recomputed", "prove_seconds")}))
print("[rusage]", json.dumps({"wall_s": wall, "python_cpu_s": cpu(s), "python_user_s": s.ru_utime, "python_sys_s": s.ru_stime,
                              "children_cpu_s": cpu(c), "children_user_s": c.ru_utime, "children_sys_s": c.ru_stime,
                              "python_max_rss_kb": s.ru_maxrss, "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS", "POC_ZK_WORKERS", "NUMBA_NUM_THREADS")}}), flush=True)
