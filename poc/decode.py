"""Decode on the H100: one generated token per sequence per step (HF transformers greedy `generate`, FlashAttention
2.8.3, torch 2.13 cu130), as the emulator computes it.  What differs from prefill (poc/slices.py), each measured on
the H100 NVL bit for bit (research/decode/):

* **GEMMs.** A decode step multiplies B rows (B = the step's batch).  cuBLAS's kernel depends on B, but every kernel
  without split-K walks K like prefill's (one chain from +0, ascending).  o_proj and down_proj run split-K at some B
  (`SplitK`): K in s chunks of ceil(K / s) rounded up to 64, each chunk its own chain from +0, the FP32 partials added
  in chunk order, one rounding to BF16.  s comes from a table measured per GPU and cuBLAS version
  (data/h100_decode_splitk.json), so the prover does not choose it.
* **RMSNorm and QK-norm** reduce like prefill's, with B rows (B x heads for QK-norm) setting PyTorch's tree.
* **FlashAttention.** A decode step runs as 4 query rows per KV head (GQA swap), not causal.  `fa2_num_splits`,
  FA2's own heuristic, gives the number of KV splits.
  - With 1 (batch >= 27 here) the standard kernel runs: prefill's `slices.fa2_row`.
  - Otherwise the split-KV kernel and the combine (`split_row`). The split kernel uses 128-key tiles; split s of NS
    takes the key blocks [s * nps, min((s + 1) * nps, ceil(T / 128))), nps = ceil(ceil(T_max / 128) / NS), where
    T_max is the batch's longest sequence. Each split runs last tile first, from scratch.
  - A split's end (SASS): o = acc * MUFU.RCP(sum), lse = FFMA(max, scale, FMUL(MUFU.LG2(sum), ln 2)).
  - The combine: the max over splits; weights EX2(FMUL(FADD(lse, -max), log2 e)) summed per lane, then a butterfly
    over min(32, kMaxSplits) lanes; logsum = FFMA(LG2(sum), ln 2, max); scale_s = EX2(FMUL(FADD(lse_s, -logsum),
    log2 e)); out = BF16 of the FFMA chain over the splits in order from +0.
* **The next token** (greedy): the first index of the maximum of the logits widened to FP32 (NaN above everything),
  as torch.argmax.

`column` computes one generated token from its token id, its position, the keys and values of the earlier positions
and the step's batch (B, T_max), keeping every intermediate value.
"""
import json
import math
import os

import numpy as np

from .bf16 import F32, bf16_to_f32, f32_to_bf16, fma32
from . import slices
from .slices import bf16_add, bf16_mul, fa2_row, rmsnorm

U2 = np.uint16
LN2 = F32(0.69314718246459960938)          # ln 2 in FP32, as the SASS has it
LOG2E = F32(1.4426950216293334961)         # log2 e in FP32
TILE_SPLIT, BLOCK = 128, 16
SPLITK_TABLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "h100_decode_splitk.json")


# ============================================================
# GEMMs: cuBLAS split-K
# ============================================================
class SplitK:
    """s of every projection at each batch size M = 1..256, measured (data/h100_decode_splitk.json); 1 = one chain."""

    def __init__(self, path=SPLITK_TABLE):
        self.t = json.load(open(path))

    def splits(self, proj, M):
        s = self.t["projections"][proj]["splits"]
        if not 1 <= M <= len(s):
            raise KeyError(f"{proj}: batch size {M} is outside the measured table (1..{len(s)})")
        return int(s[M - 1])


def splitk_chunks(K, s):
    c = -(-(-(-K // s)) // 64) * 64
    b = list(range(0, K, c)) + [K]
    assert len(b) == s + 1, (K, s)
    return list(zip(b, b[1:]))


def gemm(E, x_bits, w_bits, splits=1):
    """BF16 outputs of one row x [K] against the weight rows w [N, K]: one chain per output (splits = 1), or split-K."""
    x = bf16_to_f32(np.asarray(x_bits, U2))[None, :]
    acc = None
    for lo, hi in splitk_chunks(x.shape[1], splits) if splits > 1 else [(0, x.shape[1])]:
        p = E.tc.matmul(np.ascontiguousarray(x[:, lo:hi]),
                        np.ascontiguousarray(bf16_to_f32(np.asarray(w_bits[:, lo:hi], U2)).T))[0].astype(F32)
        acc = p if acc is None else (acc + p).astype(F32)
    return f32_to_bf16(acc)


# ============================================================
# FlashAttention 2.8.3: how many splits, the split-KV kernel and the combine
# ============================================================
def fa2_splits(batch_nheads_mblocks, max_seqlen_k, num_sms=132, head_dim=128, max_splits=128):
    """flash_api.cpp's set_params_splitkv + num_splits_heuristic: the splits of a launch with this many (sequence, head,
    64-row query block) work units over keys of max_seqlen_k."""
    block_n = 256 if head_dim <= 64 else (128 if head_dim <= 128 else 64)
    n_blocks = (max_seqlen_k + block_n - 1) // block_n
    bm, sms = batch_nheads_mblocks, num_sms * 2
    if bm >= F32(0.8) * sms:
        return 1
    max_splits = min(max_splits, sms, n_blocks)
    eligible = lambda s: s == 1 or -(-n_blocks // s) != -(-n_blocks // (s - 1))
    eff = []
    for s in range(1, max_splits + 1):
        if eligible(s):
            waves = F32(F32(bm * s) / F32(sms))
            eff.append(F32(waves / F32(math.ceil(waves))))
        else:
            eff.append(F32(0.0))
    best = max(eff)
    for s in range(1, max_splits + 1):
        if eligible(s) and float(eff[s - 1]) >= 0.85 * float(best):
            return s
    return 1


def fa2_num_splits(batch, kv_heads, max_seqlen_k, num_sms=132, head_dim=128, max_splits=128):
    """A decode step's splits (GQA swap: the query heads of one KV head are one 64-row block; heads = the KV heads).
    Both of FlashAttention's entry points apply it to a single-query launch."""
    return fa2_splits(batch * kv_heads, max_seqlen_k, num_sms, head_dim, max_splits)


def fa2_prompt_splits(batch, heads, seqlen, padded, num_sms=132, head_dim=128):
    """The prompt forward's splits.  With padding HF calls FlashAttention's variable-length entry point, which splits
    single-query launches only (flash_api.cpp, mha_varlen_fwd: "Only apply split-k for decoding"): 1.  Without (one
    sequence, or prompts of one length) the dense entry point (mha_fwd), whose heuristic counts batch x heads x
    ceil(seqlen / 64) query blocks: 2 or 3 splits for one prompt of 129 to 320 tokens on the H100 NVL."""
    if padded:
        return 1
    return fa2_splits(batch * heads * -(-seqlen // 64), seqlen, num_sms, head_dim)


def split_blocks(T, ns, T_max=None, tile=TILE_SPLIT):
    nps = -(-(-(-(T if T_max is None else T_max) // tile)) // ns)
    nb = -(-T // tile)
    return [(s * nps, min((s + 1) * nps, nb)) for s in range(ns)]


def _lane_cols(lane, tile):
    return [8 * a + 2 * lane + s for a in range(tile // 8) for s in (0, 1)]


def split_tiles(E, score, v_bits, c, blo, bhi, T, tile=TILE_SPLIT):
    """One split's main loop over the key tiles [blo, bhi) (keys >= T masked), last tile first: the FP32 accumulator,
    the four lane sums and the running max; (None, None, None) for a split with no tile."""
    if blo >= bhi:
        return None, None, None
    lane, O, prev_max = [None] * 4, None, None
    for j in range(bhi - 1, blo - 1, -1):
        a, b = tile * j, min(tile * j + tile, T)
        mx, r = slices.fa2_state(E, score[a:b], prev_max, c)
        p = slices.fa2_prob(E, score[a:b], mx, c)
        pb = f32_to_bf16(p)
        for ln in range(4):
            for i, col in enumerate(_lane_cols(ln, tile)):
                if col < b - a:
                    lane[ln] = slices.fa2_lane_add(lane[ln], p[col], r, i == 0)
        for blk in range(a // BLOCK, -(-b // BLOCK)):
            ka, kb = BLOCK * blk, min(BLOCK * blk + BLOCK, b)
            first = blk == a // BLOCK and prev_max is not None
            O = slices.fa2_value(E, O, pb[ka - a:kb - a], v_bits[ka:kb], r if first else None)
        prev_max = mx
    return O, lane, prev_max


def _lane_total(lanes):
    l = [F32(0.0) if x is None else F32(x) for x in lanes]
    return F32(F32(l[0] + l[2]) + F32(l[1] + l[3]))


def split_end(E, O, lanes, mx, scale, lg2):
    """A split's (o FP32 [D], lse)."""
    if O is None:
        return None, F32(-np.inf)
    total = _lane_total(lanes)
    if total == 0 or np.isnan(total):
        return np.asarray(O, F32), F32(-np.inf)
    inv = E.mufu.rcp(np.array([total], F32))[0]
    return (np.asarray(O, F32) * F32(inv)).astype(F32), F32(fma32(F32(mx), F32(scale), F32(F32(lg2(total)) * LN2)))


def _ex2(E, x):
    return E.mufu.ex2(np.array([F32(x)], F32))[0]


def combine(E, lses, outs, lg2, D=128):
    """flash_fwd_splitkv_combine_kernel (kBlockM 4): BF16 output bits [D]."""
    return combine_out(combine_weights(E, lses, lg2), outs, D)


def combine_weights(E, lses, lg2):
    """The combine's weight of every split: EX2((lse_s - logsum) log2 e), 0 for a split without keys."""
    ns = len(lses)
    kmax = max(2, 1 << math.ceil(math.log2(ns)))
    R, per_lane = min(32, kmax), -(-kmax * 4 // 128)
    lse = [F32(lses[s]) if s < ns else F32(-np.inf) for s in range(kmax)]
    mx = max(lse)
    mx = F32(0.0) if mx == -np.inf else mx
    e = [_ex2(E, F32(F32(v - mx) * LOG2E)) for v in lse]
    lanes = []
    for t in range(R):
        acc = None
        for l in range(per_lane):
            v = e[l * R + t]
            acc = v if acc is None else F32(acc + v)
        lanes.append(acc)
    k = R // 2
    while k >= 1:
        lanes = [F32(lanes[t] + lanes[t ^ k]) for t in range(R)]
        k //= 2
    total = lanes[0]
    logsum = F32(np.inf) if (total == 0 or np.isnan(total)) else F32(fma32(F32(lg2(total)), LN2, mx))
    return np.array([_ex2(E, F32(F32(F32(lses[s]) - logsum) * LOG2E)) for s in range(ns)], F32)


def combine_out(weights, outs, D=128):
    """The combine's output: BF16 of the FFMA chain over the splits, from +0."""
    out = np.zeros(D, F32)
    for w, o in zip(weights, outs):
        o = np.zeros(D, F32) if o is None else o
        out = fma32(np.full(D, w, F32), o, out).astype(F32)
    return f32_to_bf16(out)


def scale_log2(scale):
    """params.scale_softmax_log2 = softmax_scale (as float) * M_LOG2E (double), stored as float."""
    return F32(float(F32(scale)) * 1.4426950408889634)


def split_row(E, q_bits, k_bits, v_bits, scale, ns, lg2, T_max=None):
    """One query row of one head through the split-KV kernel and the combine: BF16 output bits [D]."""
    T, c = k_bits.shape[0], scale_log2(scale)
    score = E.tc.matmul(bf16_to_f32(q_bits)[None, :], np.ascontiguousarray(bf16_to_f32(k_bits).T))[0].astype(F32)
    parts = [split_end(E, *split_tiles(E, score, v_bits, c, lo, hi, T), scale, lg2)
             for lo, hi in split_blocks(T, ns, T_max)]
    return combine(E, [p[1] for p in parts], [p[0] for p in parts], lg2, q_bits.shape[0])


def attention(E, q_bits, k_bits, v_bits, *, batch, T_max, lg2, scale=None, num_sms=132, prefill=False, ns=None):
    """One sequence's decode attention: q [H, D] (after RoPE), its own keys and values [T, HK, D] (positions 0..T-1, this
    step's included).  ns: the splits, if not this function's own choice (one for a prompt row, as a padded batch's
    prompt forward has it; fa2_prompt_splits).  Returns ([H, D] BF16 bits, the number of splits)."""
    H, D = q_bits.shape
    HK = k_bits.shape[1]
    scale = F32(1.0 / math.sqrt(D)) if scale is None else F32(scale)
    if ns is None:
        ns = 1 if prefill else fa2_num_splits(batch, HK, T_max, num_sms, D)  # a padded prefill: the standard kernel
    out = np.zeros((H, D), U2)
    for h in range(H):
        kb = np.ascontiguousarray(k_bits[:, h // (H // HK)])
        vb = np.ascontiguousarray(v_bits[:, h // (H // HK)])
        out[h] = fa2_row(E, q_bits[h], kb, vb, scale_log2(scale))["out"] if ns == 1 else \
            split_row(E, q_bits[h], kb, vb, scale, ns, lg2, T_max)
    return out, ns


# ============================================================
# The next token, and one generated token's whole computation
# ============================================================
def rope_rows(x_bits, cos_bits, sin_bits):
    """slices.rope for every value of every head row at once: x [n, D] BF16 bits, cos/sin [D]."""
    x = np.asarray(x_bits, U2)
    half = x.shape[1] // 2
    rot = np.concatenate([x[:, half:] ^ U2(0x8000), x[:, :half]], 1)                     # (-x2, x1)
    return bf16_add(bf16_mul(x, np.asarray(cos_bits, U2)), bf16_mul(rot, np.asarray(sin_bits, U2)))


def next_token(logit_bits):
    """torch.argmax of the logits widened to FP32: the first index of the maximum; a NaN is above everything."""
    return int(np.argmax(bf16_to_f32(np.asarray(logit_bits, U2))))


class Model:
    """The checkpoint's tensors (BF16 bits, memory-mapped) by role."""

    def __init__(self, model_name):
        from .weights import Checkpoint, model_dims
        self.ck, self.d = Checkpoint(model_name), model_dims(model_name)

    def t(self, name):
        return self.ck.tensor(name)

    def layer(self, l, name):
        return self.ck.tensor(f"model.layers.{l}.{name}.weight")

    def lm_head(self):
        return self.t("model.embed_tokens.weight" if self.d.tied else "lm_head.weight")


def column(E, model, token_id, pos, kv_prev, cos_bits, sin_bits, *, batch, T_max, splitk, lg2, keep=True, rows=None,
           prefill=False, gemm_splits=None, lm_head=True):
    """One token's whole computation: its token id at position pos, with kv_prev[l] = (K, V) BF16 bits [pos, HK, D] of the
    sequence's earlier positions (no padding), cos/sin [D] at pos.  Returns {name: values} (every intermediate value when
    keep) and the next token id (None without the LM head).

    Decode (default): the step's batch size and its longest sequence T_max (in keys, this step's included); every GEMM
    has M = batch rows, the norms reduce over batch rows.
    Prefill of a padded batch (prefill=True): rows = batch x padded length, the M of the layers' GEMMs and the row count of
    every norm (the final norm included); FlashAttention's causal standard kernel (no split-KV); the LM head runs on the
    last position only (M = batch).  gemm_splits(proj, M) overrides the table (prefill's M are beyond it)."""
    d, m = model.d, model
    rows = batch if rows is None else rows
    sk = gemm_splits or splitk.splits
    H, HK, D = d.heads, d.kv_heads, d.head_dim
    v = {}
    h = np.asarray(m.t("model.embed_tokens.weight")[token_id], U2)
    v["embed"] = h
    for l in range(d.layers):
        p = f"L{l}/"
        x = rmsnorm(E, h, m.layer(l, "input_layernorm"), d.eps, rows)
        q = gemm(E, x, m.layer(l, "self_attn.q_proj"), sk("q_proj", rows)).reshape(H, D)
        k = gemm(E, x, m.layer(l, "self_attn.k_proj"), sk("k_proj", rows)).reshape(HK, D)
        vv = gemm(E, x, m.layer(l, "self_attn.v_proj"), sk("v_proj", rows)).reshape(HK, D)
        qn = np.stack([rmsnorm(E, q[i], m.layer(l, "self_attn.q_norm"), d.eps, rows * H) for i in range(H)])
        kn = np.stack([rmsnorm(E, k[i], m.layer(l, "self_attn.k_norm"), d.eps, rows * HK) for i in range(HK)])
        qr, kr = rope_rows(qn, cos_bits, sin_bits), rope_rows(kn, cos_bits, sin_bits)
        K = np.concatenate([kv_prev[l][0], kr[None]], 0)
        V = np.concatenate([kv_prev[l][1], vv[None]], 0)
        att, ns = attention(E, qr, K, V, batch=batch, T_max=T_max, lg2=lg2, prefill=prefill)
        o = gemm(E, att.reshape(-1), m.layer(l, "self_attn.o_proj"), sk("o_proj", rows))
        h1 = bf16_add(h, o)
        x2 = rmsnorm(E, h1, m.layer(l, "post_attention_layernorm"), d.eps, rows)
        g = gemm(E, x2, m.layer(l, "mlp.gate_proj"), sk("gate_proj", rows))
        u = gemm(E, x2, m.layer(l, "mlp.up_proj"), sk("up_proj", rows))
        s = E.silu[g]
        mu = bf16_mul(s, u)
        dn = gemm(E, mu, m.layer(l, "mlp.down_proj"), sk("down_proj", rows))
        h = bf16_add(h1, dn)
        if keep:
            v.update({p + "in_norm": x, p + "q": q, p + "k": k, p + "v": vv, p + "q_norm": qn, p + "k_norm": kn,
                      p + "q_rope": qr, p + "k_rope": kr, p + "attn": att, p + "o": o, p + "res1": h1,
                      p + "post_norm": x2, p + "gate": g, p + "up": u, p + "silu": s, p + "mul": mu, p + "down": dn,
                      p + "res2": h, p + "splits": np.array([ns])})
    fn = rmsnorm(E, h, m.t("model.norm.weight"), d.eps, rows)
    v["final_norm"] = fn
    if not lm_head:
        return v, None
    logits = gemm(E, fn, m.lm_head(), sk("lm_head", batch))
    v["logits"] = logits
    return v, next_token(logits)
