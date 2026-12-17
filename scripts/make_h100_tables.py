"""Build the hardware tables the emulator needs, on an H100, and check them against the tables every
result in this repository was computed with (data/h100_tables.sha256, SHA-256 of each array's data).

    python scripts/make_h100_tables.py            # build what is missing in $POC_TABLES/H100, then check
    python scripts/make_h100_tables.py --check    # only check existing tables (no GPU)

Tables (POC_TABLES/H100/):
  mufu_rsq_even.npy, mufu_rsq_odd.npy, mufu_rcp.npy   MUFU.RSQ / RCP corrections (8 MB each)
  mufu_ex2_full.npy                                   MUFU.EX2 correction for every FP32 input (4.3 GB)
      all four measured by the vendored emulator (emulator/mufu_emulator.py), which runs the PTX
      instructions on the GPU for every input when a table is missing
  silu_bf16.npy                                       torch.nn.functional.silu on the GPU for all 65,536
                                                      BF16 inputs (the op Qwen3's MLP runs), as BF16 bits
  mufu_lg2.npy                                        MUFU.LG2 (lg2.approx.ftz.f32), the fixed-point log2 of every
                                                      mantissa (64 MB), measured by poc/lg2.py on all 2^32 inputs,
                                                      which also checks its emulator on every input
"""
import argparse
import hashlib
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from poc import config  # noqa: E402

SUMS = os.path.join(config.DATA, "h100_tables.sha256")


def digest(path):
    """SHA-256 of the array's data (not the .npy header, which depends on the numpy version)."""
    a = np.load(path, mmap_mode="r")
    h, flat = hashlib.sha256(), a.reshape(-1).view(np.uint8)
    for i in range(0, flat.size, 1 << 28):
        h.update(np.ascontiguousarray(flat[i:i + (1 << 28)]))
    return h.hexdigest(), str(a.dtype), list(a.shape)


def build(d):
    import torch
    sys.path.insert(0, os.path.join(ROOT, "emulator"))
    from mufu_emulator import MUFUEmulator
    assert torch.cuda.is_available(), "needs a GPU"
    name = torch.cuda.get_device_name(0)
    assert "H100" in name, f"the tables describe the H100; this GPU is {name}"
    MUFUEmulator("H100", cache_dir=os.path.dirname(d))          # measures the missing MUFU tables into d
    path = os.path.join(d, "silu_bf16.npy")
    if not os.path.exists(path):
        bits = np.arange(1 << 16, dtype=np.uint16)
        x = torch.from_numpy(bits.view(np.int16)).cuda().view(torch.bfloat16)
        y = torch.nn.functional.silu(x)
        np.save(path, y.view(torch.int16).cpu().numpy().view(np.uint16))
        print(f"SiLU: measured on {name}, saved to {path}")
    from poc import lg2
    path = os.path.join(d, lg2.TABLE)
    if not os.path.exists(path):
        lg2.build(path)


def check(d):
    want = {}
    for line in open(SUMS):
        if line.strip() and not line.startswith("#"):
            h, name = line.split()[:2]
            want[name] = h
    ok = True
    for name, h in want.items():
        path = os.path.join(d, name)
        if not os.path.exists(path):
            print(f"MISSING   {name}")
            ok = False
            continue
        got = digest(path)[0]
        print(f"{'ok      ' if got == h else 'MISMATCH'}  {name}")
        ok &= got == h
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check existing tables")
    ap.add_argument("--out", default=config.TABLES, help="tables directory (default: POC_TABLES)")
    ap.add_argument("--write-sums", action="store_true", help=argparse.SUPPRESS)   # record the reference checksums
    a = ap.parse_args()
    d = os.path.join(a.out, "H100")
    if a.write_sums:
        with open(SUMS, "w") as f:
            f.write("# SHA-256 of each table's array data (scripts/make_h100_tables.py), name, dtype, shape\n")
            for name in ("mufu_rsq_even.npy", "mufu_rsq_odd.npy", "mufu_rcp.npy", "mufu_ex2_full.npy", "silu_bf16.npy",
                         "mufu_lg2.npy"):
                h, dt, shape = digest(os.path.join(d, name))
                f.write(f"{h}  {name}  {dt} {'x'.join(map(str, shape))}\n")
        print(open(SUMS).read())
        return
    if not a.check:
        build(d)
    ok = check(d)
    print("tables match the reference" if ok else "tables DIFFER from the reference")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
