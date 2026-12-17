"""Shared helpers of the decode checks of 2026-12-11 (scripts in this folder; nothing in the repo is changed).

- make_emulator(): poc.emu.Emulator, but the vendored tensor-core emulator's C source, its .so and the PoC's lock file go
  to TMPDIR instead of the hard-coded /tmp (same source, same gcc flags: the code is taken from the vendored
  methods and only the directory is replaced).
- traced(fn): the CUDA kernels fn launches, with grid and block, from the profiler's trace (as survey.py does).
- gpu_guard(): stop at once on any sign of a GPU fault.
"""
import inspect
import json
import os
import subprocess
import sys
import tempfile
import textwrap

import numpy as np

TMP = os.environ.get("TMPDIR") or tempfile.gettempdir()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
HERE = os.path.dirname(os.path.abspath(__file__))


def _rebind(cls, name, glb):
    src = textwrap.dedent(inspect.getsource(getattr(cls, name)))
    assert "/tmp/" in src, name
    src = src.replace('"/tmp/', f'"{TMP}/').replace("f\"/tmp/", f"f\"{TMP}/")
    ns = {}
    exec(compile(src, f"<{cls.__name__}.{name} with {TMP}>", "exec"), glb, ns)
    setattr(cls, name, ns[name])


def make_emulator():
    os.makedirs(TMP, exist_ok=True)
    import poc.emu as pe
    import tc_emulator as te
    _rebind(te.TensorCoreEmulator, "_compile", vars(te))
    _rebind(pe.Emulator, "__init__", vars(pe))
    E = pe.Emulator()
    assert E.tc._lib._name.startswith(TMP), E.tc._lib._name
    return E


def short(n):
    n = n.replace("void ", "").replace("cublasLt::", "").replace("(anonymous namespace)::", "")
    return n.split("<")[0].split("(")[0]


def traced(fn, out_dir=TMP):
    """Run fn once under the profiler; returns [(full kernel name, grid, block)] in launch order, and fn's result."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        res = fn()
        torch.cuda.synchronize()
    fd, path = tempfile.mkstemp(suffix=".json", dir=out_dir)
    os.close(fd)
    prof.export_chrome_trace(path)
    ev = json.load(open(path))
    os.remove(path)
    ks = sorted((e for e in ev.get("traceEvents", []) if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    return [(e["name"], e.get("args", {}).get("grid"), e.get("args", {}).get("block")) for e in ks], res


def gpu_guard():
    """Raise if the one GPU in CUDA_VISIBLE_DEVICES (a UUID, with CUDA_DEVICE_ORDER=PCI_BUS_ID) shows any sign of a fault
    (ERR!, N/A in its health fields, or nvidia-smi failing)."""
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid:
        raise SystemExit("set CUDA_VISIBLE_DEVICES to one GPU's UUID")
    r = subprocess.run(["nvidia-smi", "-i", uuid, "--query-gpu=pci.bus_id,uuid,memory.used,temperature.gpu,"
                        "ecc.errors.uncorrected.volatile.total", "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=60)
    line = r.stdout.strip()
    if r.returncode != 0 or "ERR" in line or "N/A" in line or uuid not in line or "reset" in (r.stdout + r.stderr).lower():
        raise SystemExit(f"GPU FAULT SIGN on {uuid}: rc={r.returncode} out={line!r} err={r.stderr.strip()!r}")
    return line


def env_info():
    import torch
    p = torch.cuda.get_device_properties(0)
    import transformers
    return {"gpu": p.name, "sms": p.multi_processor_count, "pci_bus": f"{p.pci_bus_id:02x}", "torch": torch.__version__,
            "transformers": transformers.__version__, "cuda_runtime": torch.version.cuda}


def bits(t):
    import torch
    return t.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
