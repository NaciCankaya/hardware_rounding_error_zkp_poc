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
    """Unequal prompts, a hidden group spanning steps, two tree depths and the 256-ID boundary."""
    from types import SimpleNamespace
    from poc import b3gpu, blake3, decode_gpu, r1, slices

    lens, new = [1, 25, 106, 250, 251], 6
    B, P = len(lens), max(lens)
    keys = [bytes([b]) * 32 for b in range(B)]
    ids = torch.randint(0, 151936, (B, P + new), device="cuda")
    hidden = torch.randn(B, P + new - 1, 2560, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(36, 2, B, 8, P + new - 1, 128, dtype=torch.bfloat16, device="cuda")
    cache = SimpleNamespace(layers=[SimpleNamespace(keys=k, values=v) for k, v in kv])
    stream = b3gpu.DecodeStream(lens, new, keys, ids.device)
    stream.add(hidden[:, :P].contiguous())
    for i in range(P, P + new - 1):
        stream.add(hidden[:, i:i+1].contiguous())
    roots, errors = stream.digest(ids, cache)
    assert not any(errors)
    for b, length in enumerate(lens):
        pad, m = P - length, length + new - 1
        k, v = decode_gpu._bits(kv[:, :, b, :, pad:].transpose(2, 3)).transpose(1, 0, 2, 3, 4)
        rows = dict(tokens=ids[b, pad:].cpu().numpy(), hidden=decode_gpu._bits(hidden[b, pad:]), k=k, v=v)
        msg = r1.message(rows, slices.Dims(), m, n_tokens=m + 1)
        assert roots[b] == blake3.Tree(msg, keys[b]).root
