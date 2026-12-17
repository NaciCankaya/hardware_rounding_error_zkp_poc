"""Vectors for MUFU.LG2 (tests/lg2.rs): inputs over every case of the closed form (zk/src/lg2.rs) with the
emulator's results, and checksums of the table F(m) as research/lg2_datapath.py computes it.

    POC_TABLES=TABLES_DIR python zk/tests/gen_lg2_vectors.py [OUT]     # from the repository root

Writes OUT (default zk/tests/lg2_vectors.json). The reference is poc/lg2.py's emulator on the H100's measured table
(POC_TABLES/H100/mufu_lg2.npy, checked against data/h100_tables.sha256), which poc/lg2.py checked against the
hardware on all 2^32 inputs when it built the table. Needs numpy.

`lg2`: x and lg2(x) for positive normal x: the biased exponents 1, 2, 3, 64, 100..154 and 200, 252..254 (the
results' sign changes at 127, and their leading bit crosses 2^23, where the shift turns from left to right, around
it), and mantissas 0, 1, 2, 3, all ones, the edges of the ROM's segments, the first partial products of the
squarer (2^10, 2^10 + 2^8), the smallest magnitude (0x7FFFFF under 126), the mantissa where the bits of a
negative S are inverted rather than negated (0x7FF73D), and random ones; also softmax-sum-like values in [1, 2^14).
`lg2_sums`: two weighted sums modulo 2^64 of the table F(m) (every mantissa), which tests/lg2.rs recomputes from
the Rust ROM; the research script checks that table against the measured one on every positive normal input.
"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))

from poc import config, lg2  # noqa: E402
import lg2_datapath  # noqa: E402


def emulator():
    """poc.lg2.Lg2 on the measured table, checked against the reference checksum."""
    want = {line.split()[1]: line.split()[0] for line in open(os.path.join(config.DATA, "h100_tables.sha256"))
            if line.strip() and line[0] != "#"}
    a = np.load(os.path.join(config.TABLES, "H100", lg2.TABLE), mmap_mode="r")
    h, flat = hashlib.sha256(), a.reshape(-1).view(np.uint8)
    for i in range(0, flat.size, 1 << 28):
        h.update(np.ascontiguousarray(flat[i:i + (1 << 28)]))
    assert h.hexdigest() == want[lg2.TABLE], f"{lg2.TABLE} is not the reference table"
    return lg2.Lg2()


def sums(table):
    """Two weighted sums of a table modulo 2^64."""
    t = table.astype(np.uint64)
    i = np.arange(t.size, dtype=np.uint64)
    with np.errstate(over="ignore"):
        return [int((t * (2 * i + 1)).sum(dtype=np.uint64)), int((t * t * (i + 7)).sum(dtype=np.uint64))]


def main(out_path):
    e, rng = emulator(), np.random.default_rng(11)
    seg = [s << 17 for s in (1, 2, 31, 32, 63)]
    edges = [0, 1, 2, 3, 0x7FFFFF, 0x7FFFFE, 0x400000, 0x3FFFFF, 1023, 1024, 1279, 1280, 0x7FF73D, 0x1FFFF] + \
        seg + [s - 1 for s in seg] + [s + 1 for s in seg]
    x = []
    for biased in [1, 2, 3, 64] + list(range(100, 155)) + [200, 252, 253, 254]:
        for mant in edges + rng.integers(0, 1 << 23, 6).tolist():
            x.append((biased << 23) | mant)
    sums_like = (rng.random(400) * 14).astype(np.float64)                     # softmax sums: 1 .. 2^14
    x += np.exp2(sums_like).astype(np.float32).view(np.uint32).tolist()
    x = np.array(sorted(set(x)), np.uint32)
    y = e.lg2(x.view(np.float32)).view(np.uint32)
    model = lg2_datapath.lg2(x.astype(np.int64), lg2_datapath.log_table())
    assert (model == y.astype(np.int64)).all(), "research/lg2_datapath.py differs from the emulator"
    out = {"reference": "poc/lg2.py (Lg2.lg2, lg2.approx.ftz.f32) on the H100's measured table mufu_lg2.npy",
           "lg2": [[f"{a:08x}", f"{b:08x}"] for a, b in zip(x.tolist(), y.tolist())],
           "lg2_sums": sums(lg2_datapath.log_table())}
    with open(out_path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"{len(out['lg2'])} LG2 vectors; sums {out['lg2_sums']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "zk", "tests", "lg2_vectors.json"))
