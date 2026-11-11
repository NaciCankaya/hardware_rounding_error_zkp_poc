"""Check every element relation against hardware values: the layer-20 capture bundle is treated
as a one-layer model, and sampled elements of every kind are recomputed from their opened inputs.

The bundle (zk_testdata_L20_S500_H100, about 5 GB) holds every op's inputs and outputs of Qwen3-4B
layer 20 on 500 tokens, written to memory by the H100 kernels that computed them; it was captured
with hardware_rounding_error_predictor's tools, independently of this repository's GPU code.  The
test is skipped when the bundle is absent (POC_BUNDLE, or the first argument).

    python tests/test_relations_on_bundle.py [BUNDLE_DIR] [tokens...]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poc import config
from poc.emu import Emulator
from poc import slices as S

if "pytest" in sys.modules:
    import pytest
    if not (config.BUNDLE and os.path.exists(config.BUNDLE)):
        pytest.skip("capture bundle not available (set POC_BUNDLE)", allow_module_level=True)
    pytest.skip("run as a script: python tests/test_relations_on_bundle.py", allow_module_level=True)
B = sys.argv[1] if len(sys.argv) > 1 else config.BUNDLE
if not (B and os.path.exists(B)):
    sys.exit("capture bundle not available: pass its directory or set POC_BUNDLE")
TOKENS = [int(x) for x in sys.argv[2:]] or [0, 1, 15, 16, 63, 64, 65, 127, 128, 383, 499]
ix = json.load(open(f"{B}/index.json"))
steps = [s for s in ix["steps"] if s["kind"] == "compute"]
ld = lambda f: np.load(f"{B}/{f}")
find = lambda mod, op, n=0, seg="layer": [s for s in steps if s["segment"] == seg and s["module"] == mod and s["op"] == op][n]
out = lambda mod, op, n=0: ld(find(mod, op, n)["outputs"][0]["file"])[0]
w = lambda name: ld(f"weights/model.layers.20.{name}.weight.npy")

d = S.Dims(layers=1)
M = 500
fa = [s for s in steps if s["op"].startswith("flash_attn")][0]
rot = [s for s in steps if s["segment"] == "rotary_emb" and s["op"] == "aten._to_copy.default" and s["outputs"][0]["dtype"].startswith("bf16")]
cos, sin = (ld(s["outputs"][0]["file"])[0] for s in rot)                      # [M, 128] each
x_in = ld(find("input_layernorm", "aten._to_copy.default")["inputs"][0]["file"])[0]
hw = {
    "embed": x_in, "rms1": out("input_layernorm", "aten.mul.Tensor", 1),
    "q_proj": out("self_attn.q_proj", "emu.cutlass_linear.default"), "k_proj": out("self_attn.k_proj", "emu.cutlass_linear.default"),
    "q_norm": out("self_attn.q_norm", "aten.mul.Tensor", 1), "k_norm": out("self_attn.k_norm", "aten.mul.Tensor", 1),
    "q_rope": ld(fa["inputs"][0]["file"])[0], "k": ld(fa["inputs"][1]["file"])[0], "v": ld(fa["inputs"][2]["file"])[0],
    "fa2_out": ld(fa["outputs"][0]["file"])[0], "o_proj": out("self_attn.o_proj", "emu.cutlass_linear.default"),
    "res1": out("(block)", "aten.add.Tensor", 0), "rms2": out("post_attention_layernorm", "aten.mul.Tensor", 1),
    "gate": out("mlp.gate_proj", "emu.cutlass_linear.default"), "up": out("mlp.up_proj", "emu.cutlass_linear.default"),
    "silu": out("mlp.act_fn", "aten.silu.default"), "mul": out("mlp", "aten.mul.Tensor"),
    "down": out("mlp.down_proj", "emu.cutlass_linear.default"), "hidden": out("(block)", "aten.add.Tensor", 1),
}
W = {"L0/q.w": w("self_attn.q_proj"), "L0/k.w": w("self_attn.k_proj"), "L0/v.w": w("self_attn.v_proj"),
     "L0/o.w": w("self_attn.o_proj"), "L0/gate.w": w("mlp.gate_proj"), "L0/up.w": w("mlp.up_proj"),
     "L0/down.w": w("mlp.down_proj"), "L0/rms1.w": w("input_layernorm")[None], "L0/rms2.w": w("post_attention_layernorm")[None],
     "L0/q_norm.w": w("self_attn.q_norm")[None], "L0/k_norm.w": w("self_attn.k_norm")[None]}
R1 = {"hidden": hw["hidden"]}
for g in range(d.kv_heads):
    R1[f"k/0/{g}"], R1[f"v/0/{g}"] = hw["k"][:, g], hw["v"][:, g]

E = Emulator()
rng = np.random.default_rng(0)
total = fails = 0
fa2_rows = fa2_bad = 0
t0 = time.time()
for t in TOKENS:
    tok = S.Token(d, M, t, cos[t], sin[t])
    R2 = {"embed": hw["embed"][t][None], "L0/rms1": hw["rms1"][t][None], "L0/q_proj": hw["q_proj"][t],
          "L0/k_proj": hw["k_proj"][t], "L0/q_norm": hw["q_norm"][t], "L0/k_norm": hw["k_norm"][t],
          "L0/q_rope": hw["q_rope"][t].reshape(-1), "L0/fa2_out": hw["fa2_out"][t], "L0/o_proj": hw["o_proj"][t],
          "L0/res1": hw["res1"][t], "L0/rms2": hw["rms2"][t][None], "L0/gate": hw["gate"][t], "L0/up": hw["up"][t],
          "L0/silu": hw["silu"][t], "L0/mul": hw["mul"][t], "L0/down": hw["down"][t]}
    for h in range(d.heads):                               # FA2 interiors from the single-row replay
        g = h // 4
        r = S.fa2_row(E, hw["q_rope"][t, h], hw["k"][:t + 1, g], hw["v"][:t + 1, g], tok.c)
        fa2_rows += 1
        fa2_bad += int(not np.array_equal(r["out"], hw["fa2_out"][t, h]))
        for name in ("score", "soft", "state", "acc"):
            R2[f"L0/fa2/{h}/{name}"] = r[name]
    trees = {"W": W, "R1": R1, "R2": R2}

    def get(ref):
        tree, group, start, count = ref
        n = tok.groups[tree][group][0]
        return np.asarray(trees[tree][group][start:min(start + count, n)])

    for prefix, count, _, _ in tok.families():
        if prefix[0] in ("embed", "final_norm", "lm_head"):
            continue
        for idx in sorted(set(rng.integers(0, count, 3).tolist() + [0, count - 1])):
            s = tok.spec(prefix, idx, count)
            got = tok.compute(E, s, [get(r) for r in tok.inputs(s)])
            tree, group, leaf, off, n = tok.output(s)
            want = np.asarray(trees[tree][group][leaf]).reshape(-1)[off:off + n]
            total += 1
            if got.tobytes() != np.ascontiguousarray(want).tobytes():
                fails += 1
                if fails <= 10:
                    print("  MISMATCH", t, s)
print(f"single-row FA2 replay vs hardware FA2 output: {fa2_bad} of {fa2_rows} (token, head) rows differ")
print(f"elements recomputed from their inputs: {total}, mismatches: {fails}  ({time.time() - t0:.0f}s)")

# cross-check the single-row internals against the emulator's whole-sequence FA2 core (bundle's recorded trace)
z = np.load(f"{B}/fa2_internals/h05.npz")
t, h, bad = 499, 5, 0
r = S.fa2_row(E, hw["q_rope"][t, h], hw["k"][:t + 1, h // 4], hw["v"][:t + 1, h // 4], S.Dims().scale_log2)
row = t - 384                                             # q tile 3 starts at row 384
for nb in range(8):
    Sraw = z[f"q3_kv{nb}__S"][row]
    keys = np.arange(64 * nb, min(64 * nb + 64, 500))
    bad += int(np.sum(Sraw[:len(keys)].view(np.uint32) != r["score"][keys].view(np.uint32)))
    bad += int(np.sum(z[f"q3_kv{nb}__P_bf16"][row][:len(keys)] != r["soft"]["p"][keys]))
    bad += int(np.sum(z[f"q3_kv{nb}__O_acc"][row].view(np.uint32) != r["acc"][min(4 * nb + 3, S.n_blocks(500) - 1)].view(np.uint32)))
    lanes = [r["soft"]["l"][max(k for k in keys if S.lane_of(k) == ln)] for ln in range(4)]
    bad += int(np.sum(z[f"q3_kv{nb}__row_sum_lane"][row].view(np.uint32) != np.array(lanes, np.float32).view(np.uint32)))
print(f"single-row internals vs whole-sequence FA2 core (token 499, head 5: scores, probabilities, lane sums, accumulators): {bad} differences")
