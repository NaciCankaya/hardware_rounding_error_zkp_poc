"""Run a phase (`python -m poc.cli PHASE RUN`) as its own process: a Slurm job, or a local
subprocess when there is no Slurm (config.RUNNER).  Each phase writes run_dir/logs/PHASE.log."""
import os
import shlex
import subprocess

from . import config as C


THREADS_PER_PROOF = 4      # poc-zk proves cpus // THREADS_PER_PROOF bundles at a time, each on this many threads


def submit(phase, run, sets=(), gpu=False, cpus=16, mem="64G", minutes=60, wait=True):
    """Returns the phase's log text (if wait), or the Slurm job id / local process."""
    run = os.path.abspath(run)
    os.makedirs(os.path.join(run, "logs"), exist_ok=True)
    log = os.path.join(run, "logs", f"{phase}.log")
    # prove: the CPUs belong to poc-zk's proofs.  The Python prover's numpy/BLAS and numba (OpenMP) threads would
    # only spin between its small calls (at 32,000 tokens 45% of the job's CPU time with 64 of them, 2026-11-20),
    # so it gets one of each
    env = {**C.job_env(), "OMP_NUM_THREADS": "1" if phase == "prove" else str(cpus),
           "RAYON_NUM_THREADS": str(min(cpus, THREADS_PER_PROOF)), "POC_ZK_WORKERS": str(max(1, cpus // THREADS_PER_PROOF))}
    if phase == "prove":
        env["NUMBA_NUM_THREADS"] = "1"
    argv = [C.PYTHON, "-u", "-m", "poc.cli", phase, run] + [a for s in sets for a in ("--set", s)]
    if C.RUNNER == "local":
        full = {**{k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}, **env}
        with open(log, "w") as f:
            p = subprocess.Popen(argv, cwd=C.ROOT, env=full, stdout=f, stderr=subprocess.STDOUT)
        if not wait:
            return p
        rc = p.wait()
    else:
        exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        wrap = f"cd {shlex.quote(C.ROOT)} && export {exports} && " + " ".join(shlex.quote(a) for a in argv)
        cmd = ["sbatch", "--parsable", f"--cpus-per-task={cpus}", f"--mem={mem}", f"--time={minutes}",
               f"--job-name=poc_{phase}", "-o", log]
        cmd += [f"--partition={C.SLURM_PARTITION}"] if C.SLURM_PARTITION else []
        cmd += [f"--nodelist={C.SLURM_NODE}"] if C.SLURM_NODE else []
        cmd += [f"--gres={C.SLURM_GRES}"] if gpu else []
        cmd += (["--wait"] if wait else []) + ["--wrap", wrap]
        sub_env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}   # a new job, not a step
        r = subprocess.run(cmd, capture_output=True, text=True, env=sub_env)
        if not wait:
            return r.stdout.strip()
        rc = r.returncode
    text = open(log).read() if os.path.exists(log) else ""
    if rc != 0 and not (phase == "verify" and rc == 3):       # 3: verify ran and rejected the run (poc/cli.py)
        raise RuntimeError(f"{phase} failed (exit {rc}):\n{text[-3000:]}")
    return text
