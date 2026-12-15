"""How one column of a generated batch is cut into elements: the decode counterpart of slices.Token.

A batch is B sequences, left-padded to the longest prompt (P tokens), from which HF transformers' greedy `generate`
makes N new tokens each (poc/decode_protocol.py). A *column* is one position i of one sequence b that a forward pass
computes: a prompt position, computed by the batch's prefill (one forward over B x P rows), or a generated
position, computed by decode step j = i - len_b + 1 (one row per sequence). Sequence b has len_b + N - 1 columns;
its last generated token is never read by a forward pass.

What differs from a prefill token (slices.Token), all public, from the batch's shape (`Shape`):
- **Rows.** The norms reduce with PyTorch's tree for the forward's row count (B x P in the prefill, B in a decode
  step), and the GEMMs have that many rows, which decides cuBLAS's split-K: o_proj and down_proj at some batch sizes
  (`decode.SplitK`, measured; `("gemm", l, "o" | "down", n)` then has the split-K relation).
- **FlashAttention.** The prefill and a decode step that FlashAttention runs with one split use the standard kernel:
  prefill's elements (64-key tiles). A decode step with NS > 1 splits (`decode.fa2_num_splits`, from the batch size
  and its longest sequence) runs the split-KV kernel: 128-key tiles in NS ranges, each processed last tile first and
  from scratch; then each split's end and the combine.
- **The next token.** The LM head runs on the last prompt position and on every generated one, and ("argmax",)
  proves that round one's next token id is the first index of the logits' maximum. Round one holds one more token id
  than positions: the last generated token.

Element kinds added to slices.Token's (split-KV columns only, but for argmax):
  ("fa2_end", l, h, s)        split s's o: its accumulator times MUFU.RCP of its lane total, FP32 [D]
  ("fa2_lse", l, h, s)        split s's log-sum-exp: FFMA(max, scale, FMUL(MUFU.LG2(total), ln 2))
  ("fa2_weights", l, h)       the combine's weights of the splits with keys
  ("fa2_combine", l, h)       the combine's output: head h's 128 BF16 values (fa2_out)
  ("argmax",)                 the next token id (round one's token i + 1)
In a split-KV column fa2_state, fa2_soft and fa2_value are those of 128-key tiles within their split; fa2_norm does
not exist. Splits with keys are a prefix 0 .. filled - 1 of the NS; an empty split's o, lse and weight are committed
but never read (its lse is -inf and its weight +0, constants of the public schedule).
"""
import math
from dataclasses import dataclass

import numpy as np

from . import b3commit as BC
from . import decode as DC
from . import r1 as R1
from . import slices as S
from .bf16 import F32
from .slices import F4, SOFT, U2, U4

W = DC.TILE_SPLIT                      # keys per tile of the split-KV kernel
PER = W // S.BLOCK                     # 16-key blocks per tile
SPLITK_NAME = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj", "gate": "gate_proj", "up": "up_proj",
               "down": "down_proj"}
NO_INDEX = ("embed", "rms", "final_norm", "fa2_norm", "fa2_weights", "fa2_combine", "argmax")


@dataclass(frozen=True)
class Shape:
    """The batch's public shape: its prompts' lengths (in tokens) and the tokens generated per sequence."""
    lens: tuple
    new: int

    @property
    def B(self):
        return len(self.lens)

    @property
    def P(self):
        return max(self.lens)

    def positions(self, b):
        """Columns of sequence b (positions with a forward row)."""
        return self.lens[b] + self.new - 1

    def step(self, b, i):
        """The forward that computes column (b, i): 0 the prefill, j >= 1 decode step j."""
        return 0 if i < self.lens[b] else i - self.lens[b] + 1

    def rows(self, step):
        return self.B * self.P if step == 0 else self.B

    @property
    def padded(self):
        """Whether the prompts differ in length.  HF then calls FlashAttention's variable-length entry point; without
        padding (masking_utils.flash_attention_mask: no mask) the dense one."""
        return len(set(self.lens)) > 1

    def t_max(self, step):
        """FlashAttention's longest sequence in keys (params.seqlen_k) at a decode step."""
        return self.P + step

    def forward(self, step, dims=None, splitk=None):
        """Forward `step`'s schedule, from the shape alone: its rows, FlashAttention's splits and the keys its split
        ranges span, and cuBLAS's split-K per projection (the measured table up to 256 rows, none above).  The column,
        the replay's check of the kernels it ran, and the verifier all take it from here."""
        d = dims or S.Dims()
        rows = self.rows(step)
        if step == 0:
            ns = DC.fa2_prompt_splits(self.B, d.heads, self.P, self.padded, head_dim=d.head_dim)
        else:
            ns = DC.fa2_num_splits(self.B, d.kv_heads, self.t_max(step), head_dim=d.head_dim)
        if rows <= 256:
            sk = splitk or DC.SplitK()
            split_k = {p: sk.splits(SPLITK_NAME[p], rows) for p in S.PROJ}
            lm_head = sk.splits("lm_head", self.B)
        else:                                                   # a batch's prefill: cuBLAS runs no split-K
            split_k, lm_head = {p: 1 for p in S.PROJ}, 1
        return {"rows": rows, "fa2_splits": ns, "t_max": self.t_max(step), "split_k": split_k, "lm_head_split_k": lm_head}


_LG2 = None


def lg2(x):
    """MUFU.LG2 of one FP32 value (poc/lg2.py, the measured table)."""
    global _LG2
    if _LG2 is None:
        from .lg2 import Lg2
        _LG2 = Lg2()
    return _LG2.lg2(np.array([x], np.float32))[0]


def lane_cols(lane):
    """Columns of a 128-key tile owned by one of the 4 lanes, in the order the lane adds them."""
    return [8 * a + 2 * lane + s for a in range(W // 8) for s in (0, 1)]


class Splits:
    """The split-KV schedule of one query row over m keys: NS splits of 128-key tiles, sized from T_max."""

    def __init__(self, m, ns, t_max):
        self.m, self.ns = m, ns
        self.ranges = DC.split_blocks(m, ns, t_max)              # (lo, hi) tiles per split
        self.filled = sum(lo < hi for lo, hi in self.ranges)
        assert all(lo < hi for lo, hi in self.ranges[:self.filled]), "splits with keys are a prefix"
        self.n_tiles = -(-m // W)
        self.of_tile = {j: s for s, (lo, hi) in enumerate(self.ranges) for j in range(lo, hi)}

    def end(self, j):
        """Keys of tile j's split: its keys end at min(m, 128 hi)."""
        return min(self.m, W * self.ranges[self.of_tile[j]][1])

    def first_processed(self, j):
        """Tile j is its split's highest, processed first (no maximum, lane sum or block before it)."""
        return j == self.ranges[self.of_tile[j]][1] - 1

    def lane_prev_key(self, n):
        j, c = divmod(n, W)
        cols = lane_cols(S.lane_of(n))
        i = cols.index(c)
        if i:
            return W * j + cols[i - 1]
        if self.first_processed(j):
            return None
        end = self.end(j)
        earlier = [W * (j + 1) + cc for cc in cols if W * (j + 1) + cc < end]
        return earlier[-1] if earlier else None

    def first_in_tile(self, n):
        return lane_cols(S.lane_of(n)).index(n % W) == 0

    def prev_block(self, b):
        if b % PER:
            return b - 1
        j = b // PER
        if self.first_processed(j):
            return None
        return min(PER * j + 2 * PER - 1, S.n_blocks(self.end(j)) - 1)

    def rescaled(self, b):
        """Block b is its tile's first and the tile is not its split's first processed: the accumulator is
        rescaled by the tile's r before its FMA."""
        return b % PER == 0 and not self.first_processed(b // PER)

    def tile_keys(self, lo):
        """Keys of tile lo, the split's last processed: [128 lo, min(128 lo + 128, m))."""
        return W * lo, min(W * lo + W, self.m)

    def final_block(self, s):
        a, b = self.tile_keys(self.ranges[s][0])
        return S.n_blocks(b) - 1

    def lane_final_key(self, lane, s):
        a, b = self.tile_keys(self.ranges[s][0])
        cols = [a + c for c in lane_cols(lane) if a + c < b]
        return cols[-1] if cols else None


def split_row_interiors(E, q_bits, k_bits, v_bits, c, scale, sp):
    """Prover side, the split-KV kernel for one query row and one head: every interior value in R2's groups, and the
    output.  Mirrors decode.split_tiles, split_end and combine (and must agree with decode.split_row)."""
    m, D = k_bits.shape
    score = E.tc.matmul(S.bf16_to_f32(q_bits)[None, :], np.ascontiguousarray(S.bf16_to_f32(k_bits).T))[0].astype(F32)
    soft = np.zeros(m, SOFT)
    state = np.zeros((sp.n_tiles, 2), F32)
    acc = np.zeros((S.n_blocks(m), D), F32)
    o = np.zeros((sp.ns, D), F32)
    lse = np.full(sp.ns, -np.inf, F32)
    for s in range(sp.filled):
        lo, hi = sp.ranges[s]
        end = sp.end(lo)
        lane, O, prev_max = [None] * 4, None, None
        for j in range(hi - 1, lo - 1, -1):
            a, b = W * j, min(W * j + W, end)
            mx, r = S.fa2_state(E, score[a:b], prev_max, c)
            state[j] = (mx, r)
            p = S.fa2_prob(E, score[a:b], mx, c)
            soft["p"][a:b] = S.f32_to_bf16(p)
            for ln in range(4):
                for i, col in enumerate(lane_cols(ln)):
                    if col < b - a:
                        lane[ln] = S.fa2_lane_add(lane[ln], p[col], r, i == 0)
                        soft["l"][a + col] = lane[ln]
            for blk in range(a // S.BLOCK, S.n_blocks(b)):
                ka, kb = S.BLOCK * blk, min(S.BLOCK * blk + S.BLOCK, b)
                O = S.fa2_value(E, O, soft["p"][ka:kb], v_bits[ka:kb], r if (blk % PER == 0 and prev_max is not None) else None)
                acc[blk] = O
            prev_max = mx
        o_s, lse_s = DC.split_end(E, O, lane, prev_max, scale, lg2)
        o[s], lse[s] = o_s, lse_s
    weight = DC.combine_weights(E, list(lse), lg2)
    out = DC.combine_out(weight, [o[s] if s < sp.filled else None for s in range(sp.ns)], D)
    return {"score": score, "soft": soft, "state": state, "acc": acc, "o": o, "lse": lse,
            "weight": weight[None, :sp.ns], "out": out}


def r2_groups(d, i, sp, head):
    """R2 of column i: slices.r2_groups, with the split-KV kernel's tensors per head row when sp (a Splits) is given,
    and without the logits where the LM head does not run."""
    g = S.r2_groups(d, i)
    if not head:
        del g["logits"]
    if sp is not None:
        for l in range(d.layers):
            for h in range(d.heads):
                f = f"L{l}/fa2/{h}/"
                g[f + "state"] = (sp.n_tiles, F4, 2)
                g[f + "o"] = (sp.ns, F4, d.head_dim)
                g[f + "lse"] = (sp.ns, F4, 1)
                g[f + "weight"] = (1, F4, sp.ns)
    return g


class Column(S.Token):
    """Public description of one challenged column's forward pass (see the module docstring).  Shared by prover and
    verifier: everything here follows from the batch's shape, the column and the public tables."""

    def __init__(self, dims, shape, b, i, cos_bits, sin_bits, splitk=None, layer0=False):
        """layer0: the column of a layer-0 spot check (poc/layer0.py), whose "R2" is the check's own commitment
        (slices.l0_groups), computed with the kernels of the forward that computed position i."""
        M = shape.positions(b)
        super().__init__(dims, M, i, cos_bits, sin_bits, layer0=layer0)
        self.shape, self.b, self.i = shape, b, i
        self.step = shape.step(b, i)
        self.head = i >= shape.lens[b] - 1                     # the LM head and the next token
        fs = shape.forward(self.step, dims, splitk)            # the forward's schedule (Shape.forward)
        self.rows, self.ns, self.t_max, self.splits = fs["rows"], fs["fa2_splits"], fs["t_max"], fs["split_k"]
        # a split column's keys are its own (the prompt's causal row: positions 0..i); the split ranges are those of
        # the forward's longest sequence
        self.sp = Splits(self.m, self.ns, self.t_max) if self.ns > 1 else None
        self.scale = F32(1.0 / math.sqrt(dims.head_dim))      # FlashAttention's softmax scale (lse's factor)
        assert fs["lm_head_split_k"] == 1
        self.groups["R1"] = S.r1_groups(dims, M, True, M + 1)
        self.layouts["R1"] = R1.Layout(dims, M, True, M + 1)
        if not layer0:
            self.groups["R2"] = r2_groups(dims, i, self.sp, self.head)
            self.layouts["R2"] = BC.Hier(self.groups["R2"])

    def describe(self):
        return {"sequence": self.b, "position": self.i, "forward": self.step, "rows": self.rows, "fa2_splits": self.ns,
                "split_k": {p: s for p, s in self.splits.items() if s > 1}, "lm_head": self.head}

    @property
    def proof_name(self):
        """The directory of the column's zero-knowledge proofs under proofs/ (poc/zk.py)."""
        return f"zk_layer0_{self.b}_{self.i}" if self.layer0 else f"zk_{self.b}_{self.i}"

    def zk_column(self):
        """The column as poc-zk's job file has it (zk/src/job.rs, "column"; poc::Column): the forward's rows, R1's
        token ids, whether the LM head runs, and FlashAttention's split-KV schedule (its splits, T_max, the tile
        width), or None for the standard kernel.  All from the batch's shape."""
        fa2 = None if self.sp is None else {"splits": self.ns, "t_max": self.t_max, "tile": W}
        return {"rows": self.rows, "n_tokens": self.layouts["R1"].n_tokens, "lm_head": self.head, "fa2": fa2}

    # ---------------- sampling families: (spec prefix, count, work, output bits) ----------------
    def families(self):
        d, m = self.d, self.m
        D = d.head_dim
        fam = []
        for f in super().families():
            k = f[0][0]
            if k in ("lm_head",) and not self.head:
                continue
            if self.sp is not None and k in ("fa2_state", "fa2_norm"):
                if k == "fa2_state":
                    fam.append((f[0], self.sp.n_tiles, W + 2, 64))
                continue
            fam.append(f)
        if self.sp is not None:
            ns, filled = self.sp.ns, self.sp.filled
            for l in range(d.layers):
                for h in range(d.heads):
                    fam.append((("fa2_end", l, h), filled, D + 8, 32 * D))
                    fam.append((("fa2_lse", l, h), filled, 8, 32))
                    fam.append((("fa2_weights", l, h), 1, 4 * ns + 8, 32 * filled))
                    fam.append((("fa2_combine", l, h), 1, filled * D, 16 * D))
        if self.head:
            fam.append((("argmax",), 1, d.vocab, 32))
        return fam

    @staticmethod
    def spec(prefix, index, count):
        return prefix if prefix[0] in NO_INDEX else prefix + (index,)

    # ---------------- what an element reads and writes ----------------
    def output(self, s):
        d, k = self.d, s[0]
        if k == "argmax":
            return ("R1", "tokens", self.i + 1, 0, 1)
        if self.sp is not None:
            if k in ("fa2_state", "fa2_soft", "fa2_value", "fa2_score"):
                return super().output(s)
            if k == "fa2_end":
                return ("R2", self._fa2(s[1], s[2], "o"), s[3], 0, d.head_dim)
            if k == "fa2_lse":
                return ("R2", self._fa2(s[1], s[2], "lse"), s[3], 0, 1)
            if k == "fa2_weights":
                return ("R2", self._fa2(s[1], s[2], "weight"), 0, 0, self.sp.filled)
            if k == "fa2_combine":
                return ("R2", f"L{s[1]}/fa2_out", s[2], 0, d.head_dim)
        return super().output(s)

    def inputs(self, s, aux=None):
        d, k = self.d, s[0]
        if k == "argmax":
            return [("R2", "logits", 0, d.vocab)]
        sp = self.sp
        if sp is None or k not in ("fa2_state", "fa2_soft", "fa2_value", "fa2_end", "fa2_lse", "fa2_weights",
                                   "fa2_combine"):
            return super().inputs(s, aux)
        l, h = s[1], s[2]
        f = lambda name: self._fa2(l, h, name)
        if k == "fa2_state":
            j = s[3]
            a, b = W * j, min(W * j + W, self.m)
            r = [("R2", f("score"), a, b - a)]
            if not sp.first_processed(j):
                r.append(("R2", f("state"), j + 1, 1))
            return r
        if k == "fa2_soft":
            n = s[3]
            r = [("R2", f("score"), n, 1), ("R2", f("state"), n // W, 1)]
            prev = sp.lane_prev_key(n)
            if prev is not None:
                r.append(("R2", f("soft"), prev, 1))
            return r
        if k == "fa2_value":
            blk = s[3]
            r = [("R2", f("soft"), S.BLOCK * blk, S.BLOCK),
                 self._kv(f"v/{l}/{h // (d.heads // d.kv_heads)}", S.BLOCK * blk, S.BLOCK)]
            pb = sp.prev_block(blk)
            if pb is not None:
                r.append(("R2", f("acc"), pb, 1))
            if sp.rescaled(blk):
                r.append(("R2", f("state"), blk // PER, 1))
            return r
        if k in ("fa2_end", "fa2_lse"):
            sx = s[3]
            r = [("R2", f("acc"), sp.final_block(sx), 1)]
            r += [("R2", f("soft"), sp.lane_final_key(ln, sx), 1) for ln in range(4)
                  if sp.lane_final_key(ln, sx) is not None]
            r.append(("R2", f("state"), sp.ranges[sx][0], 1))
            return r
        if k == "fa2_weights":
            return [("R2", f("lse"), 0, sp.filled)]
        if k == "fa2_combine":
            return [("R2", f("weight"), 0, 1), ("R2", f("o"), 0, sp.filled)]
        raise ValueError(s)

    # ---------------- the relation ----------------
    def compute(self, E, s, v, aux=None):
        d, k = self.d, s[0]
        if k == "argmax":
            return np.array([DC.next_token(v[0].reshape(-1))], U4)
        if k in ("rms", "final_norm"):
            return S.rmsnorm(E, v[0].reshape(-1), v[1].reshape(-1), d.eps, self.rows)
        if k == "qk_norm":
            heads = d.heads if s[2] == "q" else d.kv_heads
            return S.rmsnorm(E, v[0].reshape(-1), v[1].reshape(-1), d.eps, self.rows * heads)
        if k == "gemm" and self.splits[s[2]] > 1:
            return DC.gemm(E, v[0].reshape(-1), v[1].reshape(1, -1), self.splits[s[2]])
        sp = self.sp
        if sp is None or k not in ("fa2_state", "fa2_soft", "fa2_value", "fa2_end", "fa2_lse", "fa2_weights",
                                   "fa2_combine"):
            return super().compute(E, s, v, aux)
        c = self.c
        if k == "fa2_state":
            prev_max = None if sp.first_processed(s[3]) else v[1].reshape(-1)[0]
            return np.array(S.fa2_state(E, v[0].reshape(-1), prev_max, c), F32)
        if k == "fa2_soft":
            n = s[3]
            mx, r = v[1].reshape(-1)
            p = S.fa2_prob(E, v[0].reshape(-1), mx, c)[0]
            l_prev = v[2]["l"].reshape(-1)[0] if len(v) > 2 else None
            out = np.zeros(1, SOFT)
            out["p"] = S.f32_to_bf16(np.array([p], F32))
            out["l"] = S.fa2_lane_add(l_prev, p, r, sp.first_in_tile(n))
            return out
        if k == "fa2_value":
            blk = s[3]
            keys = min(S.BLOCK * blk + S.BLOCK, self.m) - S.BLOCK * blk
            rest = list(v[2:])
            O_in = rest.pop(0).reshape(-1) if sp.prev_block(blk) is not None else None
            r = rest.pop(0).reshape(-1)[1] if sp.rescaled(blk) else None
            return S.fa2_value(E, O_in, v[0]["p"].reshape(-1)[:keys], v[1].reshape(-1, d.head_dim)[:keys], r)
        if k in ("fa2_end", "fa2_lse"):
            sx = s[3]
            present = [ln for ln in range(4) if sp.lane_final_key(ln, sx) is not None]
            lanes = [None] * 4
            for ln, leaf in zip(present, v[1:1 + len(present)]):
                lanes[ln] = leaf["l"].reshape(-1)[0]
            mx = v[1 + len(present)].reshape(-1)[0]
            o, lse = DC.split_end(E, v[0].reshape(-1), lanes, mx, self.scale, lg2)
            return np.asarray(o, F32) if k == "fa2_end" else np.array([lse], F32)
        if k == "fa2_weights":
            lses = list(v[0].reshape(-1)) + [F32(-np.inf)] * (sp.ns - sp.filled)
            return DC.combine_weights(E, lses, lg2)[:sp.filled].astype(F32)
        if k == "fa2_combine":
            w = v[0].reshape(-1)[:sp.filled]
            o = v[1].reshape(sp.filled, d.head_dim)
            return DC.combine_out(list(w), list(o), d.head_dim)
        raise ValueError(s)
