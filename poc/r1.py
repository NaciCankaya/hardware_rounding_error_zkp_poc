"""Round-one commitment R1: one standard keyed BLAKE3 hash, computed on the GPU, over

    token ids (uint32, zero-padded to a whole number of 1024-byte chunks)
    || last-layer hidden states [M, hidden] (BF16)
    || K_0 || V_0 || K_1 || V_1 || ... || K_{L-1} || V_{L-1}

where K_l, V_l are layer l's FlashAttention key and value inputs [M, kv_heads, head_dim] (BF16,
post-RoPE keys, v_proj values), hashed in place in GPU memory.  The key is secret to the prover
(it hides the committed values); its unkeyed BLAKE3 hash is published next to the root.

The groups of slices.r1_groups ("tokens", "hidden", "k/l/g", "v/l/g", one leaf per token) stay the
logical view the elements read; `Layout` maps them onto this message, and poc/b3commit.py opens and
checks them like every other commitment.  The same layout serves R0, an earlier request's round one.

kv=False is the protocol variant without key/value rows in round one: the message is only the token
ids and the last-layer hidden states.

n_tokens: token ids committed, M (the positions with rows) unless given.  A generated sequence (poc/decode_protocol.py)
commits one more id than it has positions: its last generated token, which no forward pass reads.
"""
import functools

import numpy as np

from . import b3commit as BC

CH = BC.CH
key_commitment = BC.key_commitment


def key(prover_key, tag="R1"):
    """tag "R0": the commitment of an earlier request whose KV cache this request reads."""
    return BC.key(prover_key, tag)


def tokens_padded(M):
    return -(-M // 256) * 256


@functools.lru_cache(maxsize=None)
def segments(d, M, kv=True, n_tokens=None):
    """({segment name: byte offset}, total bytes) in message order."""
    off, pos = {}, 0
    for name, nb in [("tokens", 4 * tokens_padded(n_tokens or M)), ("hidden", 2 * d.hidden * M)] + \
            [(f"{s}/{l}", 2 * d.kv_dim * M) for l in range(d.layers if kv else 0) for s in ("K", "V")]:
        off[name] = pos
        pos += nb
    return off, pos


def leaf_range(d, M, group, n, kv=True, n_tokens=None):
    """(byte offset, size) of leaf n of an R1 group inside the message."""
    off, _ = segments(d, M, kv, n_tokens)
    if group == "tokens":
        return off["tokens"] + 4 * n, 4
    if group == "hidden":
        return off["hidden"] + 2 * d.hidden * n, 2 * d.hidden
    kind, l, g = group.split("/")
    return off[f"{kind.upper()}/{l}"] + 2 * d.kv_dim * n + 2 * d.head_dim * int(g), 2 * d.head_dim


class Layout:
    """The R1 (or R0) message seen through its groups (a flat commitment: see poc/b3commit.py)."""

    def __init__(self, d, M, kv=True, n_tokens=None):
        self.d, self.M, self.kv, self.n_tokens = d, M, kv, n_tokens or M
        self.size = segments(d, M, kv, n_tokens)[1]

    def n(self, group):
        return self.n_tokens if group == "tokens" else self.M

    def leaf(self, group, i):
        return leaf_range(self.d, self.M, group, i, self.kv, self.n_tokens)

    def chunks(self, group, start, end):
        need = set()
        for i in range(start, end):
            o, s = self.leaf(group, i)
            need.update(range(o // CH, (o + s - 1) // CH + 1))
        return sorted(need)


# ---------------- prover ----------------
def gpu_tensors(ids, hidden, ks, vs):
    """The message as GPU tensors in order (read in place; only the padded token ids are a new tensor)."""
    import torch
    M = ids.shape[-1]
    tok = torch.zeros(tokens_padded(M), dtype=torch.int32, device=ids.device)
    tok[:M] = ids.reshape(-1).to(torch.int32)
    out = [tok, hidden]
    for k, v in zip(ks, vs):
        out += [k, v]
    return out


def message(r1, d, M, kv=True, kv_from=0, n_tokens=None):
    """The same message on the CPU, from round-one arrays (tokens [n_tokens], hidden [M, H], k/v [L, >= kv_from + M,
    kvh, D]; kv_from: position of this request's first token when k/v also hold an earlier context)."""
    n_tokens = n_tokens or M
    tok = np.zeros(tokens_padded(n_tokens), "<u4")
    tok[:n_tokens] = r1["tokens"]
    parts = [tok.view(np.uint8), np.ascontiguousarray(r1["hidden"], "<u2").reshape(-1).view(np.uint8)]
    for l in range(d.layers if kv else 0):
        parts += [np.ascontiguousarray(r1["k"][l, kv_from:kv_from + M], "<u2").reshape(-1).view(np.uint8),
                  np.ascontiguousarray(r1["v"][l, kv_from:kv_from + M], "<u2").reshape(-1).view(np.uint8)]
    msg = np.concatenate(parts)
    assert msg.size == segments(d, M, kv, n_tokens)[1]
    return msg
