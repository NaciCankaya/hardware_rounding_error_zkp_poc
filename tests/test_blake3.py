"""BLAKE3 on the CPU (poc/blake3.py): every official test vector (hash and keyed hash), chunk openings,
truncated trees, partial last chunks and many-message hashing, for the numba code and the
numpy / pure-Python reference.  No GPU, no data beyond data/blake3_test_vectors.json.

    python -m pytest tests/test_blake3.py      or      python tests/test_blake3.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poc import blake3 as B3  # noqa: E402


def test_blake3():
    r = B3.selftest()
    assert all(v["failures"] == 0 for v in r.values()), r
    assert all(v["vectors"] == 35 for v in r.values()), r


if __name__ == "__main__":
    test_blake3()
    print("ok", B3.selftest())
