"""Proving cost per challenged token for DeepSeek-V3 in its decode form, extrapolated from the Qwen3-4B fit (costs.py;
model only: the PoC has no MoE, MLA or FP8 circuits).  plot_costs.py uses it for the serving-ratio figure.

Shapes: deepseek-ai/DeepSeek-V3 config.json: hidden 7168, 61 layers, the first 3 dense (MLP 18432), 58 MoE (256
routed experts of width 2048, 8 per token, 1 shared expert, sigmoid router); MLA attention, 128 heads, q low-rank 1536,
kv latent 512, RoPE 64, nope 128, v 128; vocab 129280, untied LM head; weights FP8 e4m3 with 128x128 block scales,
activations quantised dynamically (128-wide groups).  The MTP module is left out (speculative decoding).

Decode form (DeepSeek's serving; FlashMLA): MLA with the up-projections absorbed.  Per layer and token:
  q_a (7168 -> 1536), q_a norm, q_b (1536 -> 128 x (128 + 64)), kv_a (7168 -> 512 + 64), kv_a norm (FP8 GEMMs);
  absorption of W_UK: each head's 128 nope dims -> the 512-wide latent (BF16, K = 128); RoPE on q (128 x 64) and k (64);
  attention per head over t + 1 cached keys of 512 + 64 dims, values = the 512-wide latent (one KV "head" shared);
  W_UV: latent 512 -> 128 per head (BF16, K = 512); o_proj (16384 -> 7168, FP8); residual; norm; MLP or MoE
  (router 7168 -> 256 in BF16, the shared expert and 8 routed experts, FP8: gate/up 7168 -> 2048, down 2048 -> 7168).
Element costs: costs.gemm (Qwen3-4B fit rescaled by row length K; FP8 halves the hashing part; weight openings get
log2(671 GB / 8.04 GB) more Merkle-path compressions).  Attention: the PoC's FA2 elements with q/k rows of 576 dims
(score) and 512-wide values (value and norm elements cost 4x Qwen3-4B's 128-wide ones).  Router top-k, the combine of 9
expert outputs and FP8 activation quantisation: placeholder costs (tiny work share)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import costs  # noqa: E402

A, B, CAPS = costs.A, costs.B, costs.CAPS

DSV3 = dict(name="DeepSeek-V3", d=7168, layers=61, dense_layers=3, ff=18432, experts=256, topk=8, shared=1, ff_e=2048,
            heads=128, q_lora=1536, kv_lora=512, nope=128, rope=64, v=128, vocab=129280, params=671e9)


def families(m, t):
    """[(key, count, work, A, B, cap)] of one decode token at position t (it attends to t + 1 keys)."""
    d, H, L = m["d"], m["heads"], m["layers"]
    path = math.log2(m["params"] * 1 / costs.QWEN_BYTES)                 # FP8: one byte per weight
    f8 = lambda ref, K: costs.gemm(ref, K, True, path)
    bf = lambda ref, K: costs.gemm(ref, K, False, path)
    row = lambda op, n: (A[op], B[op] * n / 2560, CAPS[op])             # a row of n values (RMSNorm)
    same = lambda op: (A[op], B[op], CAPS[op])
    wide = lambda op, k: (A[op] * k, B[op] * k, CAPS[op])              # k times as wide as Qwen3-4B's element
    keys, qk, lat = t + 1, m["kv_lora"] + m["rope"], m["kv_lora"]
    tiles, blocks = math.ceil(keys / 64), math.ceil(keys / 16)
    out = [(("embed", 0), 1, 1, *same("embed"))]
    for l in range(L):
        out += [(("rms1", l), 1, 4 * d, *row("rms1", d)),
                (("q_a", l), m["q_lora"], d, *f8("q", d)),
                (("q_a_norm", l), 1, 4 * m["q_lora"], *row("rms1", m["q_lora"])),
                (("q_b", l), H * (m["nope"] + m["rope"]), m["q_lora"], *f8("q", m["q_lora"])),
                (("kv_a", l), qk, d, *f8("k", d)),
                (("kv_a_norm", l), 1, 4 * lat, *row("rms1", lat)),
                (("w_uk", l), H * lat, m["nope"], *bf("q", m["nope"])),
                (("qrope", l), H * m["rope"], 3, *same("qrope")),
                (("krope", l), m["rope"], 3, *same("qrope"))]
        sA, sB, sc = A["score"], B["score"] + 2 * (qk - 128) * 2 / 64, CAPS["score"]
        for h in range(H):
            out += [(("score", l, h), keys, qk, sA, sB, sc),
                    (("soft", l, h), keys, 4, *same("soft")),
                    (("state", l, h), tiles, 66, *same("state")),
                    (("value", l, h), blocks, 17 * lat, *wide("value", lat // 128))]
        out += [(("norm", l), H, 2 * lat + 4, *wide("norm", lat // 128)),
                (("w_uv", l), H * m["v"], lat, *bf("q", lat)),
                (("o", l), d, H * m["v"], *f8("o", H * m["v"])),
                (("res1", l), d, 1, *same("res1")),
                (("rms", l), 1, 4 * d, *row("rms", d))]
        if l < m["dense_layers"]:
            mlps = [("dense", m["ff"])]
        else:
            mlps = [("shared", m["ff_e"])] + [(f"e{e}", m["ff_e"]) for e in range(m["topk"])]
            out += [(("router", l), m["experts"], d, *bf("q", d)),
                    (("route", l), m["experts"], 1, *same("silu")),                       # sigmoid, bias, top-k (placeholder)
                    (("combine", l), d, len(mlps), A["res"], B["res"] * len(mlps) / 2, CAPS["res"])]
        groups = (2 * d + m["q_lora"] + H * m["v"]) // 128 + sum(ff // 128 for _, ff in mlps)
        out.append((("quant", l), groups, 2 * 128, *same("norm")))                          # FP8 activations (placeholder)
        for e, ff in mlps:
            out += [(("gate", l, e), ff, d, *f8("gate", d)), (("up", l, e), ff, d, *f8("up", d)),
                    (("silu", l, e), ff, 1, *same("silu")), (("mul", l, e), ff, 1, *same("mul")),
                    (("down", l, e), d, ff, *f8("down", ff))]
        out.append((("res", l), d, 1, *same("res")))
    out.append((("final_norm", L - 1), 1, 4 * d, *row("final_norm", d)))
    out.append((("lm_head", L - 1), m["vocab"], d, *bf("lm_head", d)))                     # LM head in BF16
    return out


def replay_s(m, t):
    """Attention replay on the emulator before proving (single-threaded CPU-s), scaled from the 4B 32k run."""
    return costs.replay_s(m["heads"], m["layers"], t + 1, m["kv_lora"] + m["rope"], m["kv_lora"])


if __name__ == "__main__":
    for t in (499, 4988, 31999):
        fam = families(DSV3, t)
        W = costs.work_of(fam)
        att = sum(c * w for key, c, w, *_ in fam if key[0] in ("score", "soft", "state", "value", "norm")) / W
        by = costs.expected(fam, 1000 / W)
        comp = sum(v[1] for v in by.values())
        print(f"context {t + 1:>6}: {W / 1e9:6.1f} G MACs per token ({att:.0%} attention); 1,000 samples -> "
              f"{sum(v[0] for v in by.values()):6.0f} elements, {comp:,.0f} compressions; replay {replay_s(DSV3, t):,.0f} CPU-s")
