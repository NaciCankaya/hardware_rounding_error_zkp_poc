"""Layer-0 spot checks: the verifier picks tokens j anywhere in the sequence (not only challenged
ones) and the prover proves that the round-one key and value rows of layer 0 at position j follow
from the committed token id:

    token id (R1) -> embedding row (W) -> RMSNorm (W) -> k_proj, v_proj (W) -> QK-norm on k (W)
    -> RoPE at position j (verifier's tables) == committed K_0 row and V_0 row (R1), all KV heads

About 5.2M multiply-accumulates, ~0.13% of a token's forward pass, so a verifier can afford many.
Layer 0 is the only place where a token's committed rows depend on nothing but its id and position,
so this is where a computed input that differs from the declared one shows up: the embedding lookup
of a replaced token (a work-1 element that work-weighted sampling almost never draws), or keys
rotated for the wrong position.

A check is the elements of token j that compute these rows (`specs`), each proven as a sampled element is
(poc/zk.py), every one of them: a check holds iff all do.  What they compute in between (`interior`) is
committed in a commitment of the check's own (key tag "L0/<j>", slices.l0_groups), which takes R2's place in
their statements; its root is the prover's, and binds the elements' values to one another.
"""
import numpy as np

from .bf16 import bf16_to_f32, f32_to_bf16
from .slices import rmsnorm


def specs(d):
    """The elements of a check, in the order of the computation."""
    return ([("embed",), ("rms", 0, 1)] + [("gemm", 0, p, n) for p in ("k", "v") for n in range(d.kv_dim)]
            + [("qk_norm", 0, "k", g) for g in range(d.kv_heads)] + [("rope", 0, "k", j) for j in range(d.kv_dim)])


def _gemv(E, x_bits, w_bits):
    """Every output element one tensor-core K-walk (as the `gemm` relation's E.dot), rounded to BF16."""
    return f32_to_bf16(E.tc.matmul(bf16_to_f32(x_bits)[None, :], np.ascontiguousarray(bf16_to_f32(w_bits).T))[0])


def interior(E, d, M, w):
    """What the check's commitment holds (slices.l0_groups).  w(group): W's values, of "embed.w" the token id's row."""
    e = w("embed.w").reshape(-1)
    x = rmsnorm(E, e, w("L0/rms1.w").reshape(-1), d.eps, M)
    k = _gemv(E, x, w("L0/k.w"))
    kn = [rmsnorm(E, k[d.head_dim * g:d.head_dim * (g + 1)], w("L0/k_norm.w").reshape(-1), d.eps, M * d.kv_heads)
          for g in range(d.kv_heads)]
    return {"embed": e, "L0/rms1": x, "L0/k_proj": k, "L0/k_norm": np.stack(kn)}
