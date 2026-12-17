"""How one token's forward pass is cut into elements.

Three commitments, all keyed BLAKE3 (poc/b3commit.py; W row -> tensor -> model, R2 tensor -> token, R1 flat):
  W   the model weights (public root, committed once): one leaf per weight row
  R1  round one, per sequence: token ids, last-layer hidden state, and every token's FA2 key and
      value rows per layer (one leaf per token and KV head)
  R2  round two, per challenged token: every interior value of that token's forward pass
      (a layer-0 spot check's token: what its layer 0 computes for its key and value rows, l0_groups)
Leaves are the logical view; an opening is the 1024-byte chunks that hold the leaves.

An *element* is the smallest unit that gets its own proof.  It has committed inputs (ranges of
leaves), one committed output, and a relation computed with the emulator's primitives.  Elements
are grouped into *families* (same kind, layer and head) for sampling.

Element kinds and their specs (tuples):
  ("embed",)                          token id -> embedding row
  ("rms", l, which)                   RMSNorm row; which = 1 (input_layernorm) or 2 (post_attention)
  ("final_norm",)                     model.norm row
  ("gemm", l, proj, n)                one output element; proj in q k v o gate up down
  ("lm_head", n)                      one logit
  ("qk_norm", l, which, head)         QK-norm of one head row; which in q k
  ("rope", l, which, j)               one RoPE output value
  ("fa2_score", l, h, n)              query . key n
  ("fa2_state", l, h, tile)           running max and rescale factor after one 64-key tile
  ("fa2_soft", l, h, n)               key n's probability and its add to the lane sum
  ("fa2_value", l, h, block)          16 keys' contribution to all 128 output accumulators
  ("fa2_norm", l, h)                  final division by the softmax sum
  ("res", l, which, j)                residual add; which = 1 (after attention) or 2 (after FFN)
  ("silu", l, j)   ("mul", l, j)      SiLU(gate), SiLU(gate) * up
"""
import math
from dataclasses import dataclass

import numpy as np

from .bf16 import F32, bf16_to_f32, f32_to_bf16, fma32
from . import b3commit as BC
from . import r1 as R1

U2, U4, F4 = np.dtype("<u2"), np.dtype("<u4"), np.dtype("<f4")
SOFT = np.dtype([("p", "<u2"), ("l", "<f4")])           # BF16 probability, FP32 lane sum (6 bytes)
PROJ = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
        "o": "self_attn.o_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


@dataclass(frozen=True)
class Dims:
    layers: int = 36
    hidden: int = 2560
    ffn: int = 9728
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    vocab: int = 151936
    eps: float = 1e-6
    tied: bool = True        # the LM head reads the embedding's weight (Qwen3-4B); False: its own (Qwen3-32B)

    @property
    def q_dim(self):
        return self.heads * self.head_dim

    @property
    def kv_dim(self):
        return self.kv_heads * self.head_dim

    def out_dim(self, proj):
        return {"q": self.q_dim, "k": self.kv_dim, "v": self.kv_dim, "o": self.hidden,
                "gate": self.ffn, "up": self.ffn, "down": self.hidden}[proj]

    def in_dim(self, proj):
        return {"o": self.q_dim, "down": self.ffn}.get(proj, self.hidden)

    @property
    def scale_log2(self):
        """FA2's softmax_scale * log2(e): float(1/sqrt(head_dim)) times M_LOG2E in double, stored as float."""
        return F32(np.float64(F32(1.0 / math.sqrt(self.head_dim))) * math.log2(math.e))


# ============================================================
# Committed groups: name -> (number of leaves, dtype, values per leaf)
# ============================================================
def w_groups(d):
    g = {}
    for l in range(d.layers):
        for proj in PROJ:
            g[f"L{l}/{proj}.w"] = (d.out_dim(proj), U2, d.in_dim(proj))
        g[f"L{l}/rms1.w"] = g[f"L{l}/rms2.w"] = (1, U2, d.hidden)
        g[f"L{l}/q_norm.w"] = g[f"L{l}/k_norm.w"] = (1, U2, d.head_dim)
    g["norm.w"] = (1, U2, d.hidden)
    g["embed.w"] = (d.vocab, U2, d.hidden)                 # tied: also the LM head
    if not d.tied:
        g["lm_head.w"] = (d.vocab, U2, d.hidden)
    return g


def w_param_name(group):
    """Checkpoint tensor behind a W group."""
    if group == "norm.w":
        return "model.norm.weight"
    if group == "embed.w":
        return "model.embed_tokens.weight"
    if group == "lm_head.w":
        return "lm_head.weight"
    layer, name = group[1:].split("/")
    name = name[:-2]
    sub = {"rms1": "input_layernorm", "rms2": "post_attention_layernorm",
           "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm"}.get(name) or PROJ[name]
    return f"model.layers.{layer}.{sub}.weight"


def r1_groups(d, M, kv=True, n_tokens=None):
    """kv=False: the protocol variant without key/value rows in round one (they move to R2).  n_tokens: token ids
    committed (M unless given; poc/r1.py)."""
    g = {"tokens": (n_tokens or M, U4, 1), "hidden": (M, U2, d.hidden)}
    for l in range(d.layers if kv else 0):
        for h in range(d.kv_heads):
            g[f"k/{l}/{h}"] = (M, U2, d.head_dim)
            g[f"v/{l}/{h}"] = (M, U2, d.head_dim)
    return g


def r2_groups(d, t, kv_rows=False):
    """kv_rows=True (no KV in round one): the key/value rows of positions 0..t that this token reads
    are committed here, after the token challenge, as groups "k/l/g", "v/l/g"."""
    m = t + 1
    g = {"embed": (1, U2, d.hidden)}
    for l in range(d.layers if kv_rows else 0):
        for h in range(d.kv_heads):
            g[f"k/{l}/{h}"] = (m, U2, d.head_dim)
            g[f"v/{l}/{h}"] = (m, U2, d.head_dim)
    for l in range(d.layers):
        p = f"L{l}/"
        g[p + "rms1"] = (1, U2, d.hidden)
        g[p + "q_proj"] = (d.q_dim, U2, 1)
        g[p + "k_proj"] = (d.kv_dim, U2, 1)
        g[p + "q_norm"] = (d.heads, U2, d.head_dim)
        g[p + "k_norm"] = (d.kv_heads, U2, d.head_dim)
        g[p + "q_rope"] = (d.q_dim, U2, 1)
        for h in range(d.heads):
            f = f"{p}fa2/{h}/"
            g[f + "score"] = (m, F4, 1)
            g[f + "soft"] = (m, SOFT, 1)
            g[f + "state"] = (n_tiles(m), F4, 2)
            g[f + "acc"] = (n_blocks(m), F4, d.head_dim)
        g[p + "fa2_out"] = (d.heads, U2, d.head_dim)
        g[p + "o_proj"] = (d.hidden, U2, 1)
        g[p + "res1"] = (d.hidden, U2, 1)
        g[p + "rms2"] = (1, U2, d.hidden)
        for name in ("gate", "up", "silu", "mul"):
            g[p + name] = (d.ffn, U2, 1)
        g[p + "down"] = (d.hidden, U2, 1)
        if l < d.layers - 1:                               # the last layer's output is R1 "hidden"
            g[p + "res2"] = (d.hidden, U2, 1)
    g["final_norm"] = (1, U2, d.hidden)
    g["logits"] = (d.vocab, U2, 1)
    return g


def l0_groups(d):
    """A layer-0 spot check's commitment (poc/layer0.py), in R2's place: R2's groups that its token's layer-0 key and
    value rows are computed through."""
    return {"embed": (1, U2, d.hidden), "L0/rms1": (1, U2, d.hidden), "L0/k_proj": (d.kv_dim, U2, 1),
            "L0/k_norm": (d.kv_heads, U2, d.head_dim)}


# ============================================================
# FlashAttention-2 order of operations for one query row (keys 0..m-1)
# ============================================================
TILE, BLOCK = 64, 16


def n_tiles(m):
    return (m + TILE - 1) // TILE


def n_blocks(m):
    return (m + BLOCK - 1) // BLOCK


def lane_cols(lane):
    """Columns of a 64-key tile owned by one of the 4 lanes, in the order the lane adds them."""
    return [8 * a + 2 * lane + s for a in range(8) for s in (0, 1)]


def lane_of(n):
    return ((n % TILE) % 8) // 2


def lane_prev_key(n, m):
    """The key the same lane added just before key n (tiles are processed last to first), or None."""
    j, c = divmod(n, TILE)
    cols = lane_cols(lane_of(n))
    i = cols.index(c)
    if i:
        return TILE * j + cols[i - 1]
    earlier = [TILE * (j + 1) + cc for cc in cols if TILE * (j + 1) + cc < m]
    return earlier[-1] if earlier else None


def lane_final_key(lane, m):
    cols = [c for c in lane_cols(lane) if c < m]
    return cols[-1] if cols else None


def prev_block(b, m):
    """The 16-key block processed just before block b, or None if b is the first."""
    if b % 4:
        return b - 1
    j = b // 4
    return None if j == n_tiles(m) - 1 else min(4 * j + 7, n_blocks(m) - 1)


def final_block(m):
    return min(3, n_blocks(m) - 1)


def fa2_state(E, scores, prev_max, c):
    """Running max after a tile, and the factor that rescales earlier tiles' sums to it."""
    mx = F32(scores.max())
    if prev_max is None:
        return mx, F32(0.0)
    mx = max(mx, F32(prev_max))
    r = E.mufu.ex2(np.array([F32(F32(prev_max - mx) * c)], F32))[0]
    return mx, F32(r)


def fa2_prob(E, scores, mx, c):
    """FP32 probabilities exp2(fma(s, c, -max*c)) through MUFU.EX2."""
    return E.mufu.ex2(fma32(scores, c, -F32(mx * c))).astype(F32)


def fa2_lane_add(l_prev, p, r, first_in_tile):
    """New lane sum.  The first add of a later tile is fused with the rescale (one rounding)."""
    if l_prev is None:
        return F32(p)
    return F32(fma32(l_prev, r, p)) if first_in_tile else F32(F32(l_prev) + F32(p))


def fa2_value(E, O_in, p_bits, v_bits, r):
    """One 16-key block FMA into the live output accumulators (all 128 dimensions)."""
    O = np.zeros((1, v_bits.shape[1]), F32) if O_in is None else np.ascontiguousarray(O_in, F32)[None, :]
    if r is not None:
        O = (O * F32(r)).astype(F32)
    return E.tc.block_fma_batch(O, bf16_to_f32(p_bits)[None, :], np.ascontiguousarray(bf16_to_f32(v_bits)))[0]


def fa2_norm(E, O, lanes):
    """Divide by the softmax sum: (l0 + l2) + (l1 + l3), MUFU.RCP, FP32 multiply, round to BF16."""
    l = [F32(0.0) if x is None else F32(x) for x in lanes]
    total = F32(F32(l[0] + l[2]) + F32(l[1] + l[3]))
    inv = F32(1.0) if (total == 0 or np.isnan(total)) else E.mufu.rcp(np.array([total], F32))[0]
    return f32_to_bf16((np.asarray(O, F32) * F32(inv)).astype(F32))


def fa2_row(E, q_bits, k_bits, v_bits, c):
    """Prover side: every interior value of FA2 for one query row and one head.

    q_bits [D], k_bits [m, D], v_bits [m, D]: BF16 bits of the post-RoPE query, and of the keys and
    values of positions 0..m-1.  Returns the leaf arrays of the four FA2 groups plus the output."""
    m = k_bits.shape[0]
    score = E.tc.matmul(bf16_to_f32(q_bits)[None, :], np.ascontiguousarray(bf16_to_f32(k_bits).T))[0]
    soft = np.zeros(m, SOFT)
    state = np.zeros((n_tiles(m), 2), F32)
    acc = np.zeros((n_blocks(m), v_bits.shape[1]), F32)
    lane, O, prev_max = [None] * 4, None, None
    for j in range(n_tiles(m) - 1, -1, -1):
        a, b = TILE * j, min(TILE * j + TILE, m)
        mx, r = fa2_state(E, score[a:b], prev_max, c)
        state[j] = (mx, r)
        p = fa2_prob(E, score[a:b], mx, c)
        soft["p"][a:b] = f32_to_bf16(p)
        for ln in range(4):
            for i, col in enumerate(lane_cols(ln)):
                if col < b - a:
                    lane[ln] = fa2_lane_add(lane[ln], p[col], r, i == 0)
                    soft["l"][a + col] = lane[ln]
        for blk in range(a // BLOCK, n_blocks(b)):
            ka, kb = BLOCK * blk, min(BLOCK * blk + BLOCK, b)
            O = fa2_value(E, O, soft["p"][ka:kb], v_bits[ka:kb], r if (blk % 4 == 0 and prev_max is not None) else None)
            acc[blk] = O
        prev_max = mx
    return {"score": score.astype(F32), "soft": soft, "state": state, "acc": acc,
            "out": fa2_norm(E, O, lane)}


# ============================================================
# Other relations
# ============================================================
def rmsnorm(E, x_bits, gamma_bits, eps, n_outputs):
    """HF's RMSNorm on one row: widen, square, PyTorch's tree sum, x fp32(1/N), + eps, MUFU.RSQ,
    FP32 multiply, round to BF16, BF16 multiply by the weight."""
    x = bf16_to_f32(x_bits)
    total = E.tree_sum((x * x).astype(F32), n_outputs)
    var = F32(total * F32(1.0 / x.size))
    r = E.mufu.rsq(np.array([F32(var + F32(eps))], F32))[0]
    normed = bf16_to_f32(f32_to_bf16((x * r).astype(F32)))
    return f32_to_bf16((normed * bf16_to_f32(gamma_bits)).astype(F32))


def bf16_mul(a, b):
    return f32_to_bf16((bf16_to_f32(a) * bf16_to_f32(b)).astype(F32))       # product exact in FP32


def bf16_add(a, b):
    return f32_to_bf16((bf16_to_f32(a) + bf16_to_f32(b)).astype(F32))


def rope(x_bits, j, cos_bits, sin_bits):
    """Rotate-half RoPE for output value j of one head row."""
    half = x_bits.size // 2
    rot = (x_bits[j + half] ^ np.uint16(0x8000)) if j < half else x_bits[j - half]   # (-x2, x1)
    return bf16_add(bf16_mul(x_bits[j], cos_bits[j]), bf16_mul(rot, sin_bits[j]))


# ============================================================
# Elements of one challenged token
# ============================================================
class Token:
    """Public description of one challenged token's forward pass: its elements, what each reads
    and writes, and how to recompute it.  Shared by prover and verifier."""

    def __init__(self, dims, M, t, cos_bits, sin_bits, r1_kv=True, ctx=0, layer0=False):
        """M: tokens in this request's forward pass; t: absolute position of the challenged token.
        ctx: tokens of an earlier request already in the KV cache (positions 0..ctx-1, committed in R0 by
        that request's round one); this request covers positions ctx..ctx+M-1.
        layer0: the token of a layer-0 spot check, whose "R2" is the check's commitment (l0_groups)."""
        assert ctx % BLOCK == 0 and (r1_kv or not ctx) and ctx <= t < ctx + M and (not layer0 or (r1_kv and not ctx))
        self.d, self.M, self.t, self.m, self.ctx, self.layer0 = dims, M, t, t + 1, ctx, layer0
        self.cos, self.sin = np.asarray(cos_bits, U2), np.asarray(sin_bits, U2)
        self.c = dims.scale_log2
        self.r1_kv, self.kv = r1_kv, ("R1" if r1_kv else "R2")      # tree holding the key/value rows
        self.groups = {"W": w_groups(dims), "R1": r1_groups(dims, M, r1_kv),
                       "R2": l0_groups(dims) if layer0 else r2_groups(dims, t, not r1_kv)}
        if ctx:
            self.groups["R0"] = r1_groups(dims, ctx)
        self.layouts = {"W": BC.groups_layout("W", dims), "R1": R1.Layout(dims, M, r1_kv),
                        "R2": BC.groups_layout("L0", dims) if layer0 else BC.groups_layout("R2", dims, t, not r1_kv)}
        if ctx:
            self.layouts["R0"] = R1.Layout(dims, ctx)

    # ---------------- sampling families: (spec prefix, count, work, output bits) ----------------
    def families(self):
        d, m = self.d, self.m
        fam = [(("embed",), 1, 1, 16 * d.hidden)]
        for l in range(d.layers):
            for which in (1, 2):
                fam.append((("rms", l, which), 1, 4 * d.hidden, 16 * d.hidden))
            for proj in PROJ:
                fam.append((("gemm", l, proj), d.out_dim(proj), d.in_dim(proj), 16))
            fam.append((("qk_norm", l, "q"), d.heads, 4 * d.head_dim, 16 * d.head_dim))
            fam.append((("qk_norm", l, "k"), d.kv_heads, 4 * d.head_dim, 16 * d.head_dim))
            fam.append((("rope", l, "q"), d.q_dim, 3, 16))
            fam.append((("rope", l, "k"), d.kv_dim, 3, 16))
            for h in range(d.heads):
                fam.append((("fa2_score", l, h), m, d.head_dim, 32))
                fam.append((("fa2_state", l, h), n_tiles(m), TILE + 2, 64))
                fam.append((("fa2_soft", l, h), m, 4, 48))
                fam.append((("fa2_value", l, h), n_blocks(m), (BLOCK + 1) * d.head_dim, 32 * d.head_dim))
                fam.append((("fa2_norm", l, h), 1, 2 * d.head_dim + 4, 16 * d.head_dim))
            for which in (1, 2):
                fam.append((("res", l, which), d.hidden, 1, 16))
            fam.append((("silu", l), d.ffn, 1, 16))
            fam.append((("mul", l), d.ffn, 1, 16))
        fam.append((("final_norm",), 1, 4 * d.hidden, 16 * d.hidden))
        fam.append((("lm_head",), d.vocab, d.hidden, 16))
        return fam

    @staticmethod
    def spec(prefix, index, count):
        return prefix if count == 1 and prefix[0] in ("embed", "rms", "final_norm", "fa2_norm") else prefix + (index,)

    # ---------------- what an element reads and writes ----------------
    def _whole(self, tree, group):
        return (tree, group, 0, self.groups[tree][group][0])

    def _fa2(self, l, h, name):
        return f"L{l}/fa2/{h}/{name}"

    def output(self, s):
        """(tree, group, leaf, offset, n_values) of the element's committed output."""
        d, t, k = self.d, self.t, s[0]
        last = d.layers - 1
        if k == "embed":
            return ("R2", "embed", 0, 0, d.hidden)
        if k == "rms":
            return ("R2", f"L{s[1]}/rms{s[2]}", 0, 0, d.hidden)
        if k == "final_norm":
            return ("R2", "final_norm", 0, 0, d.hidden)
        r = t - self.ctx                                       # this token's leaf in R1
        if k == "gemm":
            _, l, proj, n = s
            if proj == "v":                                   # FA2's value rows live in round one
                return (self.kv, f"v/{l}/{n // d.head_dim}", r, n % d.head_dim, 1)
            name = {"q": "q_proj", "k": "k_proj", "o": "o_proj"}.get(proj, proj)
            return ("R2", f"L{l}/{name}", n, 0, 1)
        if k == "lm_head":
            return ("R2", "logits", s[1], 0, 1)
        if k == "qk_norm":
            return ("R2", f"L{s[1]}/{s[2]}_norm", s[3], 0, d.head_dim)
        if k == "rope":
            _, l, which, j = s
            if which == "k":                                  # FA2's key rows live in round one
                return (self.kv, f"k/{l}/{j // d.head_dim}", r, j % d.head_dim, 1)
            return ("R2", f"L{l}/q_rope", j, 0, 1)
        if k == "fa2_score":
            return ("R2", self._fa2(s[1], s[2], "score"), s[3], 0, 1)
        if k == "fa2_state":
            return ("R2", self._fa2(s[1], s[2], "state"), s[3], 0, 2)
        if k == "fa2_soft":
            return ("R2", self._fa2(s[1], s[2], "soft"), s[3], 0, 1)
        if k == "fa2_value":
            return ("R2", self._fa2(s[1], s[2], "acc"), s[3], 0, d.head_dim)
        if k == "fa2_norm":
            return ("R2", f"L{s[1]}/fa2_out", s[2], 0, d.head_dim)
        if k == "res":
            _, l, which, j = s
            if which == 2 and l == last:                      # last layer's output is R1 "hidden"
                return ("R1", "hidden", r, j, 1)
            return ("R2", f"L{l}/res{which}", j, 0, 1)
        if k in ("silu", "mul"):
            return ("R2", f"L{s[1]}/{k}", s[2], 0, 1)
        raise ValueError(s)

    def _kv(self, group, start, count):
        """Key/value rows of positions start..start+count-1: the earlier request's R0 for the cached
        context, this request's own tree otherwise (ctx is a multiple of BLOCK, so no range straddles)."""
        if start < self.ctx:
            return ("R0", group, start, count)
        return (self.kv, group, start - self.ctx, count)

    def inputs(self, s, aux=None):
        """Leaf ranges the element reads: [(tree, group, start, count)].  The embedding row is the token id's (aux),
        which only the prover knows: None without it."""
        d, t, m, k = self.d, self.t, self.m, s[0]
        D = d.head_dim
        if k == "embed":
            return [("R1", "tokens", t - self.ctx, 1), ("W", "embed.w", None if aux is None else int(aux["token_id"]), 1)]
        if k == "rms":
            _, l, which = s
            x = (("R2", "embed", 0, 1) if l == 0 else self._whole("R2", f"L{l - 1}/res2")) if which == 1 \
                else self._whole("R2", f"L{l}/res1")
            return [x, ("W", f"L{l}/rms{which}.w", 0, 1)]
        if k == "final_norm":
            return [("R1", "hidden", t - self.ctx, 1), ("W", "norm.w", 0, 1)]
        if k == "gemm":
            _, l, proj, n = s
            x = self._whole("R2", f"L{l}/fa2_out") if proj == "o" else self._whole("R2", f"L{l}/mul") if proj == "down" \
                else ("R2", f"L{l}/rms2", 0, 1) if proj in ("gate", "up") else ("R2", f"L{l}/rms1", 0, 1)
            return [x, ("W", f"L{l}/{proj}.w", n, 1)]
        if k == "lm_head":
            return [("R2", "final_norm", 0, 1), ("W", "embed.w" if d.tied else "lm_head.w", s[1], 1)]
        if k == "qk_norm":
            _, l, which, h = s
            return [("R2", f"L{l}/{which}_proj", D * h, D), ("W", f"L{l}/{which}_norm.w", 0, 1)]
        if k == "rope":
            return [("R2", f"L{s[1]}/{s[2]}_norm", s[3] // D, 1)]
        if k == "fa2_score":
            _, l, h, n = s
            return [("R2", f"L{l}/q_rope", D * h, D), self._kv(f"k/{l}/{h // (d.heads // d.kv_heads)}", n, 1)]
        if k == "fa2_state":
            _, l, h, j = s
            r = [("R2", self._fa2(l, h, "score"), TILE * j, TILE)]
            if j < n_tiles(m) - 1:
                r.append(("R2", self._fa2(l, h, "state"), j + 1, 1))
            return r
        if k == "fa2_soft":
            _, l, h, n = s
            r = [("R2", self._fa2(l, h, "score"), n, 1), ("R2", self._fa2(l, h, "state"), n // TILE, 1)]
            prev = lane_prev_key(n, m)
            if prev is not None:
                r.append(("R2", self._fa2(l, h, "soft"), prev, 1))
            return r
        if k == "fa2_value":
            _, l, h, b = s
            r = [("R2", self._fa2(l, h, "soft"), BLOCK * b, BLOCK),
                 self._kv(f"v/{l}/{h // (d.heads // d.kv_heads)}", BLOCK * b, BLOCK)]
            pb = prev_block(b, m)
            if pb is not None:
                r.append(("R2", self._fa2(l, h, "acc"), pb, 1))
            if b % 4 == 0 and b // 4 < n_tiles(m) - 1:
                r.append(("R2", self._fa2(l, h, "state"), b // 4, 1))
            return r
        if k == "fa2_norm":
            _, l, h = s
            r = [("R2", self._fa2(l, h, "acc"), final_block(m), 1)]
            r += [("R2", self._fa2(l, h, "soft"), lane_final_key(ln, m), 1) for ln in range(4)
                  if lane_final_key(ln, m) is not None]
            return r
        if k == "res":
            _, l, which, j = s
            if which == 1:
                a = ("R2", "embed", 0, 1) if l == 0 else ("R2", f"L{l - 1}/res2", j, 1)
                return [a, ("R2", f"L{l}/o_proj", j, 1)]
            return [("R2", f"L{l}/res1", j, 1), ("R2", f"L{l}/down", j, 1)]
        if k == "silu":
            return [("R2", f"L{s[1]}/gate", s[2], 1)]
        if k == "mul":
            return [("R2", f"L{s[1]}/silu", s[2], 1), ("R2", f"L{s[1]}/up", s[2], 1)]
        raise ValueError(s)

    # ---------------- the relation ----------------
    def compute(self, E, s, v, aux=None):
        """Recompute the element's output from its opened inputs v (one array of leaves per input
        range, padding dropped).  Returns the output values in the output group's dtype."""
        d, m, k, c = self.d, self.m, s[0], self.c
        if k == "embed":
            assert int(v[0].reshape(-1)[0]) == int(aux["token_id"]), "token id does not match the opened embedding row"
            return v[1].reshape(-1)
        if k == "rms":
            return rmsnorm(E, v[0].reshape(-1), v[1].reshape(-1), d.eps, self.M)
        if k == "final_norm":
            return rmsnorm(E, v[0].reshape(-1), v[1].reshape(-1), d.eps, self.M)
        if k in ("gemm", "lm_head"):
            return f32_to_bf16(np.array([E.dot(bf16_to_f32(v[0].reshape(-1)), bf16_to_f32(v[1].reshape(-1)))], F32))
        if k == "qk_norm":
            heads = d.heads if s[2] == "q" else d.kv_heads
            return rmsnorm(E, v[0].reshape(-1), v[1].reshape(-1), d.eps, self.M * heads)
        if k == "rope":
            return np.array([rope(v[0].reshape(-1), s[3] % d.head_dim, self.cos, self.sin)], U2)
        if k == "fa2_score":
            return np.array([E.dot(bf16_to_f32(v[0].reshape(-1)), bf16_to_f32(v[1].reshape(-1)))], F32)
        if k == "fa2_state":
            prev_max = v[1].reshape(-1)[0] if len(v) > 1 else None
            return np.array(fa2_state(E, v[0].reshape(-1), prev_max, c), F32)
        if k == "fa2_soft":
            n = s[3]
            mx, r = v[1].reshape(-1)
            p = fa2_prob(E, v[0].reshape(-1), mx, c)[0]
            l_prev = v[2]["l"].reshape(-1)[0] if len(v) > 2 else None
            out = np.zeros(1, SOFT)
            out["p"] = f32_to_bf16(np.array([p], F32))
            out["l"] = fa2_lane_add(l_prev, p, r, lane_cols(lane_of(n)).index(n % TILE) == 0)
            return out
        if k == "fa2_value":
            b = s[3]
            keys = min(BLOCK * b + BLOCK, m) - BLOCK * b
            rest = list(v[2:])
            O_in = rest.pop(0).reshape(-1) if prev_block(b, m) is not None else None
            r = rest.pop(0).reshape(-1)[1] if rest else None
            return fa2_value(E, O_in, v[0]["p"].reshape(-1)[:keys], v[1].reshape(-1, d.head_dim)[:keys], r)
        if k == "fa2_norm":
            present = [ln for ln in range(4) if lane_final_key(ln, m) is not None]
            lanes = [None] * 4
            for ln, leaf in zip(present, v[1:]):
                lanes[ln] = leaf["l"].reshape(-1)[0]
            return fa2_norm(E, v[0].reshape(-1), lanes)
        if k == "res":
            _, l, which, j = s
            a = v[0].reshape(-1)[j] if (which == 1 and l == 0) else v[0].reshape(-1)[0]
            return np.array([bf16_add(a, v[1].reshape(-1)[0])], U2)
        if k == "silu":
            return E.silu[v[0].reshape(-1)[:1]]
        if k == "mul":
            return np.array([bf16_mul(v[0].reshape(-1)[0], v[1].reshape(-1)[0])], U2)
        raise ValueError(s)
