"""BLAKE3 on the GPU (poc/b3gpu.py) against the CPU reference: the bulk hasher (official keyed vectors, multi-tensor
messages) and the streaming one round one uses (spans in any order, strided views, cut groups).  Needs a CUDA GPU
and a build toolchain; skipped otherwise.  The bring-up with compute-sanitizer is scripts/bringup_b3gpu.sh.

    python -m pytest tests/test_b3gpu.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_bulk():
    from poc import b3gpu
    r = b3gpu.selftest()
    assert r["failures"] == 0, r


def test_stream():
    from poc import b3gpu
    r = b3gpu.selftest_stream()
    assert r["failures"] == 0, r


def test_decode_stream():
    """Batched decode commitments: unequal prompts, the 256-id and 128-chunk boundaries, two tree depths."""
    from poc import b3gpu
    r = b3gpu.selftest_decode()
    assert r["failures"] == 0, r
