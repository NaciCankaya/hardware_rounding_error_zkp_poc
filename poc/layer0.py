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

`input_refs`, `output_refs` and `compute` are the check as one relation, in plaintext: what the placeholder's
`verify_layer0` recomputes, the reference the test vectors' layer-0 records are written and checked with
(scripts/export_vectors.py, scripts/check_vectors.py).
"""
import numpy as np

from .bf16 import F32, bf16_to_f32, f32_to_bf16
from .slices import rmsnorm, rope


def input_refs(d, j, token_id):
    return [("R1", "tokens", j, 1), ("W", "embed.w", token_id, 1), ("W", "L0/rms1.w", 0, 1),
            ("W", "L0/k.w", 0, d.kv_dim), ("W", "L0/v.w", 0, d.kv_dim), ("W", "L0/k_norm.w", 0, 1)]


def output_refs(d, j):
    return [("R1", f"k/0/{g}", j, 1) for g in range(d.kv_heads)] + [("R1", f"v/0/{g}", j, 1) for g in range(d.kv_heads)]


def specs(d):
    """The elements of a check, in the order of the computation."""
    return ([("embed",), ("rms", 0, 1)] + [("gemm", 0, p, n) for p in ("k", "v") for n in range(d.kv_dim)]
            + [("qk_norm", 0, "k", g) for g in range(d.kv_heads)] + [("rope", 0, "k", j) for j in range(d.kv_dim)])


def _gemv(E, x_bits, w_bits):
    """Every output element one tensor-core K-walk (as the `gemm` relation's E.dot), rounded to BF16."""
    return f32_to_bf16(E.tc.matmul(bf16_to_f32(x_bits)[None, :], np.ascontiguousarray(bf16_to_f32(w_bits).T))[0])


def compute(E, d, M, token_id, vals, cos_j, sin_j):
    """vals: the opened inputs in input_refs order.  Returns (k rows, v rows), BF16 bits [kv_heads, head_dim]."""
    assert int(vals[0].reshape(-1)[0]) == token_id, "token id does not match the opened embedding row"
    x = rmsnorm(E, vals[1].reshape(-1), vals[2].reshape(-1), d.eps, M)
    k = _gemv(E, x, vals[3]).reshape(d.kv_heads, d.head_dim)
    v = _gemv(E, x, vals[4]).reshape(d.kv_heads, d.head_dim)
    kr = np.zeros_like(k)
    for g in range(d.kv_heads):
        kn = rmsnorm(E, k[g], vals[5].reshape(-1), d.eps, M * d.kv_heads)
        kr[g] = [np.asarray(rope(kn, i, cos_j, sin_j)).reshape(-1)[0] for i in range(d.head_dim)]
    return kr, v


def interior(E, d, M, w, gemv=_gemv):
    """What the check's commitment holds (slices.l0_groups).  w(group): W's values, of "embed.w" the token id's row.
    M: the rows of the forward that computed the token (RMSNorm's and QK-norm's schedules); gemv: k_proj's kernel
    (a decode column's: cuBLAS's split-K, if its table splits k_proj at the forward's rows)."""
    e = w("embed.w").reshape(-1)
    x = rmsnorm(E, e, w("L0/rms1.w").reshape(-1), d.eps, M)
    k = gemv(E, x, w("L0/k.w"))
    kn = [rmsnorm(E, k[d.head_dim * g:d.head_dim * (g + 1)], w("L0/k_norm.w").reshape(-1), d.eps, M * d.kv_heads)
          for g in range(d.kv_heads)]
    return {"embed": e, "L0/rms1": x, "L0/k_proj": k, "L0/k_norm": np.stack(kn)}
