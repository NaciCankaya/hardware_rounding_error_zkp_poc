"""Paths and job settings.  Every value comes from an environment variable; `local.env` in the
repository root (KEY=VALUE lines, not in git) sets machine-specific values without exporting them,
and a variable already in the environment wins over it.

  POC_PYTHON            Python that runs the phases                  default: this interpreter
  POC_TABLES            hardware tables, <dir>/H100/*.npy            default: <repo>/tables
                        (built on an H100 by scripts/make_h100_tables.py)
  POC_FA2_PATH          FlashAttention 2.8.3 build to put first on PYTHONPATH   default: none (installed package)
  POC_EXTRA_PATH        directories put first on PATH (ninja, nvcc) for jobs    default: none
  CUDA_HOME, HF_HOME    passed to jobs when set
  POC_RUNNER            "slurm" or "local"                           default: slurm if sbatch exists, else local
  POC_SLURM_PARTITION   Slurm partition                              default: none
  POC_SLURM_NODE        Slurm node for every job                     default: none
  POC_SLURM_GRES        GPU request of GPU jobs                      default: gpu:1
  POC_BUNDLE            layer-20 capture bundle for tests/test_relations_on_bundle.py (optional)
  POC_ZK                zero-knowledge prover/verifier (zk/, poc/zk.py)        default: <repo>/zk/target/release/poc-zk
  POC_ZK_WORKERS        batches poc-zk proves or verifies at a time          default: 1
  POC_VECTORS           test-vector package for tests/test_zk_mlp.py (optional)
  COMPUTE_SANITIZER     compute-sanitizer binary for scripts/bringup_b3gpu.sh   default: on PATH
"""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def _local_env():
    out, path = {}, os.path.join(ROOT, "local.env")
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return out


_LOCAL = _local_env()


def get(name, default=None):
    return os.environ.get(name) or _LOCAL.get(name) or default


def path(p):
    """A path from a run config: relative paths are relative to the repository root."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


PYTHON = get("POC_PYTHON", sys.executable)
TABLES = get("POC_TABLES", os.path.join(ROOT, "tables"))
FA2_PATH = get("POC_FA2_PATH")
EXTRA_PATH = get("POC_EXTRA_PATH")
RUNNER = get("POC_RUNNER", "slurm" if shutil.which("sbatch") else "local")
SLURM_PARTITION = get("POC_SLURM_PARTITION")
SLURM_NODE = get("POC_SLURM_NODE")
SLURM_GRES = get("POC_SLURM_GRES", "gpu:1")
BUNDLE = get("POC_BUNDLE")
ZK = get("POC_ZK", os.path.join(ROOT, "zk", "target", "release", "poc-zk"))
ZK_WORKERS = int(get("POC_ZK_WORKERS", "1"))
VECTORS = get("POC_VECTORS")


def job_env():
    """Environment variables a phase needs, as {name: value} (for a job script or a subprocess)."""
    env = {"PYTHONWARNINGS": "ignore", "USE_HUB_KERNELS": "0"}
    for k in ("CUDA_HOME", "HF_HOME"):
        if get(k):
            env[k] = get(k)
    if FA2_PATH:
        env["PYTHONPATH"] = FA2_PATH
    if EXTRA_PATH:
        env["PATH"] = EXTRA_PATH + ":" + os.environ.get("PATH", "")
    return env
