"""The verifier's own RoPE tables: cos/sin for positions 0..M-1, as HF's Qwen3 rotary embedding
produces them (inv_freq in float32 on the CPU, position * inv_freq in float32, cos/sin, BF16).

The GPU evaluates cos/sin with CUDA's cosf/sinf (within a few FP32 ulps); the verifier evaluates them
in float64.  The BF16 result is then determined except where the value lies within TOL FP32 ulps of a
BF16 rounding midpoint (about 1e-4 of all entries); there either neighbour is accepted.  Measured on
8,000 positions: all 8 differences between the two are such cases (0.1 to 0.5 ulp from the midpoint).
"""
import numpy as np

from .bf16 import F32, bf16_to_f32, f32_to_bf16

TOL = 4                                    # FP32 ulps around a BF16 midpoint where both neighbours are accepted


def _ord(b):
    b = np.asarray(b, np.uint16).astype(np.int32)
    return np.where(b & 0x8000, -(b & 0x7FFF), b)


def _unord(o):
    o = np.asarray(o, np.int64)
    return np.where(o < 0, (-o) | 0x8000, o).astype(np.uint16)


def tables(M, theta=1_000_000.0, dim=128, offset=0):
    """{"cos", "sin"}: BF16 bits [M, dim] for positions offset..offset+M-1; {"cos_alt", "sin_alt"}: the
    other accepted value where ambiguous (else equal to the main one)."""
    import torch
    inv = (1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim))).numpy()
    freqs = (inv[None, :].astype(F32) * np.arange(offset, offset + M, dtype=F32)[:, None]).astype(F32)
    emb = np.concatenate([freqs, freqs], 1).astype(np.float64)
    out = {}
    for name, fn in (("cos", np.cos), ("sin", np.sin)):
        exact = fn(emb)
        b = f32_to_bf16(exact.astype(F32))
        o = _ord(b)
        v = lambda x: bf16_to_f32(_unord(x)).astype(np.float64)
        tol = TOL * np.abs(np.spacing(exact.astype(F32))).astype(np.float64)
        up = np.abs(exact - (v(o) + v(o + 1)) / 2) < tol
        down = np.abs(exact - (v(o) + v(o - 1)) / 2) < tol
        out[name] = b
        out[name + "_alt"] = np.where(up, _unord(o + 1), np.where(down, _unord(o - 1), b))
    return out


def check(cos_bits, sin_bits, theta=1_000_000.0, offset=0):
    """Are the given tables the ones for positions offset..offset+M-1?  Returns (ok, entries that differ,
    ambiguous entries)."""
    M, dim = cos_bits.shape
    t = tables(M, theta, dim, offset)
    bad = 0
    for name, got in (("cos", cos_bits), ("sin", sin_bits)):
        bad += int(((got != t[name]) & (got != t[name + "_alt"])).sum())
    amb = int((t["cos"] != t["cos_alt"]).sum() + (t["sin"] != t["sin_alt"]).sum())
    return bad == 0, bad, amb
