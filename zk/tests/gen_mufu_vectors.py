"""Vectors for MUFU.EX2 and MUFU.RCP (tests/mufu.rs): inputs over every case of the closed forms
(zk/src/ex2.rs, zk/src/rcp.rs) with the emulator's results, and checksums of the two significand
tables as research/ex2_datapath.py and research/rcp_datapath.py compute them.

    POC_TABLES=build/vectors/zk_poc_vectors_Qwen3-4B_H100/tables \\
        build/venv/bin/python zk/tests/gen_mufu_vectors.py [OUT]     # from the repository root

Writes OUT (default zk/tests/mufu_vectors.json). The reference is the emulator's MUFUEmulator.ex2 and
MUFUEmulator.rcp (../../emulator, unmodified) on the H100's tables (POC_TABLES, checked against
data/h100_tables.sha256). Needs numpy; reads the 4.3 GB EX2 table memory-mapped.

`ex2`: x and ex2(x) for both signs, the biased exponents around every case boundary (103/104,
126/127, 133/134) and across the range, and mantissas 0, 1, all ones, the edges of the ROM's
segments and random ones; no NaN.  `rcp`: v and rcp(v) for positive normal v below 2^126.
`*_sums`: two weighted sums modulo 2^64 of the tables S(f) - 2^23 (EX2, every 23-bit f) and
Y(m) - 2^23 (RCP, every mantissa), which tests/mufu.rs recomputes from the Rust ROMs; the research
scripts check these tables against the measured ones on every input.
"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))

from poc import config  # noqa: E402
from poc.emu import Emulator  # noqa: E402,F401  (puts ../emulator on the path)
from mufu_emulator import MUFUEmulator  # noqa: E402
import ex2_datapath  # noqa: E402
import rcp_datapath  # noqa: E402


def emulator():
    """MUFUEmulator with the EX2 and RCP tables only, checked against the reference checksums."""
    d = os.path.join(config.TABLES, "H100")
    want = {line.split()[1]: line.split()[0] for line in open(os.path.join(config.DATA, "h100_tables.sha256")) if line.strip() and line[0] != "#"}
    m = MUFUEmulator.__new__(MUFUEmulator)
    for attr, name in (("ex2_full_table", "mufu_ex2_full.npy"), ("corr_rcp", "mufu_rcp.npy")):
        a = np.load(os.path.join(d, name), mmap_mode="r")
        h, flat = hashlib.sha256(), a.reshape(-1).view(np.uint8)
        for i in range(0, flat.size, 1 << 28):
            h.update(np.ascontiguousarray(flat[i:i + (1 << 28)]))
        assert h.hexdigest() == want[name], f"{name} is not the reference table"
        setattr(m, attr, a)
    return m


def sums(table):
    """Two weighted sums of a table modulo 2^64."""
    t = table.astype(np.uint64)
    i = np.arange(t.size, dtype=np.uint64)
    with np.errstate(over="ignore"):
        return [int((t * (2 * i + 1)).sum(dtype=np.uint64)), int((t * t * (i + 7)).sum(dtype=np.uint64))]


def main(out_path):
    m, rng = emulator(), np.random.default_rng(7)
    edges = [0, 1, 2, 3, 0x7FFFFF, 0x7FFFFE, 0x400000, 0x3FFFFF, 0x20000, 0x1FFFF, 0x7E0000, 0x7DFFFF, 0x10000, 0xFFFF]
    x = []
    for sign in (0, 1):
        for biased in [0, 1, 50] + list(range(100, 137)) + [200, 254]:
            for mant in edges + rng.integers(0, 1 << 23, 10).tolist():
                x.append((sign << 31) | (biased << 23) | mant)
        x.append((sign << 31) | (255 << 23))                           # ±inf
    x = np.array(sorted(set(x)), np.uint32)
    with np.errstate(all="ignore"):
        y = m.ex2(x.view(np.float32)).view(np.uint32)
    model = ex2_datapath.ex2(x.astype(np.int64), ex2_datapath.significand_table())
    assert (model == y.astype(np.int64)).all(), "research/ex2_datapath.py differs from the emulator"
    v = np.array(sorted({(b << 23) | mant for b in (1, 2, 3, 64, 126, 127, 128, 129, 200, 251, 252)
                         for mant in edges + rng.integers(0, 1 << 23, 30).tolist()}), np.uint32)
    r = m.rcp(v.view(np.float32)).view(np.uint32)
    assert (rcp_datapath.rcp(v.astype(np.int64), rcp_datapath.significand_table()) == r.astype(np.int64)).all()
    out = {"reference": "MUFUEmulator.ex2 and MUFUEmulator.rcp of emulator/mufu_emulator.py on the H100 tables",
           "ex2": [[f"{a:08x}", f"{b:08x}"] for a, b in zip(x.tolist(), y.tolist())],
           "rcp": [[f"{a:08x}", f"{b:08x}"] for a, b in zip(v.tolist(), r.tolist())],
           "ex2_sums": sums(ex2_datapath.significand_table()),
           "rcp_sums": sums(rcp_datapath.significand_table() - (1 << 23))}
    with open(out_path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"{len(out['ex2'])} EX2 and {len(out['rcp'])} RCP vectors; sums {out['ex2_sums']} {out['rcp_sums']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "zk", "tests", "mufu_vectors.json"))
