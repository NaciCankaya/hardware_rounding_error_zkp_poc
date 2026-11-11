"""Commitments (poc/b3commit.py, poc/r1.py): openings of every shape check against the root, and
tampered openings are rejected.  No GPU, no data.

  - hierarchical, row mode (W): rows -> row digests -> tensor digest -> root
  - hierarchical, values mode (R2): tensor values -> tensor digest -> root
  - flat (R1): one message, strided key/value leaves, truncated prover tree

    python -m pytest tests/test_commitments.py      or      python tests/test_commitments.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poc import b3commit as BC, blake3 as B3, r1 as R1, slices as S  # noqa: E402

U2, F4, SOFT = S.U2, S.F4, S.SOFT


def _values(groups, rng):
    vals = {}
    for name, (n, dt, size) in groups.items():
        raw = rng.integers(0, 256, n * size * dt.itemsize, dtype=np.uint8)
        vals[name] = raw.view(dt).reshape(n, size) if dt is not SOFT else raw.view(dt)
    return vals


def _flip(b):
    return bytes([b[0] ^ 1]) + b[1:]


def _check_hier(rows_mode, groups):
    rng = np.random.default_rng(0)
    vals = _values(groups, rng)
    get = lambda n: vals[n]
    lay = BC.Hier(groups, rows=rows_mode)
    k = BC.key(b"secret", "T")
    kc = BC.key_commitment(k)
    for keep in (None, 0, 3):
        ht = BC.HierTree(lay, get, k, keep)
        # the root, recomputed from its definition
        dig = []
        for name, (n, dt, size) in groups.items():
            raw = np.ascontiguousarray(vals[name]).view(np.uint8).reshape(n, -1)
            msg = b"".join(bytes.fromhex(B3.blake3(r, k)) for r in raw) if rows_mode and n > 1 else raw.reshape(-1)
            dig.append(B3.blake3(msg, k))
        assert ht.root == B3.blake3(b"".join(bytes.fromhex(x) for x in dig), k)
        for name, (n, dt, size) in groups.items():
            other = next(g for g in groups if g != name)
            for start, count in [(0, 1), (n - 1, 1), (0, n), (n // 2, 17), (0, 1 << 20)]:
                o = BC.open_hier(ht, get, k, lay, "X", name, start, count)
                ok, why, buf = BC.read_hier(o, lay, "X", name, start, count, ht.root, kc)
                assert ok, why
                assert buf == np.ascontiguousarray(vals[name][start:min(start + count, n)]).tobytes()
                bad = [dict(o, key=b"x" * 32), dict(o, group=other),
                       dict(o, chunks=[(o["chunks"][0][0], _flip(o["chunks"][0][1]), o["chunks"][0][2])] + o["chunks"][1:]),
                       dict(o, top=(o["top"][0], _flip(o["top"][1]), o["top"][2]))]
                if o["rows"]:
                    bad.append(dict(o, rows=[_flip(o["rows"][0])] + o["rows"][1:]))
                for t in bad:
                    g = t.get("group", name)
                    assert not BC.read_hier(t, lay, "X", g, start, count, ht.root, kc)[0]


def test_hier_rows():
    _check_hier(True, {"m": (100, U2, 2560), "v": (1, U2, 128), "big": (64, U2, 9728), "w": (1, U2, 2560)})


def test_hier_values():
    _check_hier(False, {"a": (3, U2, 700), "b": (1000, F4, 1), "c": (77, SOFT, 1), "d": (5, U2, 128), "e": (1, U2, 3)})


def test_flat_r1():
    rng = np.random.default_rng(1)
    d, M = S.Dims(), 300
    r1 = {"tokens": rng.integers(0, 150000, M).astype(np.uint32),
          "hidden": rng.integers(0, 1 << 16, (M, d.hidden)).astype(np.uint16),
          "k": rng.integers(0, 1 << 16, (d.layers, M, d.kv_heads, d.head_dim)).astype(np.uint16)}
    r1["v"] = r1["k"][::-1].copy()
    m = R1.message(r1, d, M)
    k = R1.key(b"secret")
    kc = BC.key_commitment(k)
    lay = R1.Layout(d, M)
    tree = B3.Tree(m, k, BC.KEEP_FROM)
    read = lambda lo, hi: m[lo:hi]
    for group, start, count, want in [("tokens", 5, 1, r1["tokens"][5:6]), ("hidden", 299, 1, r1["hidden"][299:300]),
                                      ("k/7/3", 16, 16, r1["k"][7, 16:32, 3]), ("v/35/7", 0, 300, r1["v"][35, :, 7])]:
        o = BC.open_leaves(tree, read, k, lay, "R1", group, start, count)
        ok, why, buf = BC.read_leaves(o, lay, "R1", group, start, count, tree.root, kc)
        assert ok, why
        assert buf == np.ascontiguousarray(want).tobytes()
        t = dict(o, chunks=[(o["chunks"][0][0], _flip(o["chunks"][0][1]), o["chunks"][0][2])] + o["chunks"][1:])
        assert not BC.read_leaves(t, lay, "R1", group, start, count, tree.root, kc)[0]


if __name__ == "__main__":
    for f in (test_hier_rows, test_hier_values, test_flat_r1):
        f()
        print("ok", f.__name__)
