"""Decode, recomputed: a real batched greedy generation of Qwen3-4B on the H100 (HF transformers, FlashAttention 2.8.3,
left padding), and the CPU emulator (poc/decode.py) recomputing whole generated tokens from their inputs, bit for bit.

For each chosen (decode step, sequence), the emulator gets only what a verifier would have:
- the token id fed in and its position;
- the sequence's keys and values of the earlier positions, from the GPU's cache;
- RoPE's cos/sin at that position;
- the step's batch: its size and its longest sequence.

From these it recomputes all 36 layers, the LM head and the next token. Every intermediate value is compared with
what the GPU computed in that step, and the next token with what generate chose.

    python research/decode/decode_demo.py gpu OUT [B] [STEPS]    one GPU: generate, capture the chosen tokens' values
    python research/decode/decode_demo.py emu OUT                CPU: recompute and compare; writes OUT/report.json

Environment: flash_attn importable as the package "flash-attn" (transformers checks its metadata), POC_TABLES with
the H100 tables including mufu_lg2.npy, HF_HOME with Qwen/Qwen3-4B.
"""
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

MODEL = "Qwen/Qwen3-4B"
TASKS = ["Explain in simple terms", "Write a short poem about", "List three surprising facts about",
         "Summarize the history of", "Describe how an engineer would think about", "Give a beginner's guide to",
         "What are the open questions in", "Tell a short story involving"]
SUBJECTS = ["tides", "the printing press", "honeybees", "error-correcting codes", "glaciers", "the violin",
            "prime numbers", "lighthouses"]


def prompts(B):
    """A passage of Moby-Dick (data/moby_dick.txt) of a different length per sequence, then an instruction: unequal
    lengths of a few hundred to about two thousand tokens, so attention spans several 128-key blocks."""
    text = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "moby_dick.txt")).read()
    out = []
    for i in range(B):
        t, s = TASKS[i % len(TASKS)], SUBJECTS[(i // len(TASKS) + 3 * i) % len(SUBJECTS)]
        start, n = 20_000 + 7_919 * i, 2_000 + 1_700 * (i % 5) + 97 * i
        out.append(text[start:start + n] + f"\n\n{t} {s}.")
    assert len(set(out)) == B, "the batch's prompts must all be different"
    return out


def gpu(out_dir, B, steps):
    import torch
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    bits = lambda t: t.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    enc = tok(prompts(B), return_tensors="pt", padding=True)
    lens = enc["attention_mask"].sum(1).tolist()
    ids = [tuple(enc["input_ids"][b][enc["attention_mask"][b].bool()].tolist()) for b in range(B)]
    assert len(set(ids)) == B, "the batch's prompts must all tokenize differently"
    P = enc["input_ids"].shape[1]
    rows = sorted({int(np.argmax(lens)), int(np.argmin(lens))})          # the longest and the shortest prompt
    chosen = sorted({1, steps // 2, steps - 1})                          # decode forwards (0 is the prefill)
    state = {"fwd": -1}
    cap = {}

    def want():
        return state["fwd"] in chosen

    def put(name, x):                                                    # x: [B, 1, ...] of this step
        if want():
            for b in rows:
                cap.setdefault((state["fwd"], b), {}).setdefault(name, []).append(bits(x[b].reshape(-1)))

    orig = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]

    def fa2(module, query, key, value, attention_mask, **kw):           # HF's own FA2 path, recorded
        o = orig(module, query, key, value, attention_mask, **kw)
        if want():
            meta[state["fwd"]]["fa2"].append({"query": list(query.shape), "key": list(key.shape)})
            put("q_rope", query.transpose(1, 2))                         # [B, H, 1, D] -> [B, 1, H, D]
            put("k_rope", key[:, :, -1:].transpose(1, 2))                # this step's key row
            put("attn", o[0])
        return o
    AttentionInterface.register("flash_attention_2", fa2)

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    model = model.cuda().eval()
    base = model.model
    meta, ranges = {}, {}

    def pre(m, a, kw):                                                   # each forward of generate: what it was fed
        state["fwd"] += 1
        ids, pkv, cp = kw.get("input_ids"), kw.get("past_key_values"), kw.get("cache_position")
        meta[state["fwd"]] = {"input_ids": list(ids.shape), "cache_len_before": int(pkv.get_seq_length()) if pkv is not None else 0,
                              "cache_position": [int(cp[0]), int(cp[-1])] if cp is not None else None, "fa2": []}
        ranges[state["fwd"]] = torch.profiler.record_function(f"forward {state['fwd']}")
        ranges[state["fwd"]].__enter__()

    def post(m, a, kw, o):
        ranges[state["fwd"]].__exit__(None, None, None)
    hs = [model.register_forward_pre_hook(pre, with_kwargs=True), model.register_forward_hook(post, with_kwargs=True)]
    out = lambda n: (lambda m, a, o: put(n, o[0] if isinstance(o, tuple) else o))
    inp = lambda n: (lambda m, a: put(n, a[0]))
    hs.append(base.embed_tokens.register_forward_hook(out("embed")))
    for l, layer in enumerate(base.layers):
        at, mlp = layer.self_attn, layer.mlp
        for mod, n in ((layer.input_layernorm, "in_norm"), (at.q_proj, "q"), (at.k_proj, "k"), (at.v_proj, "v"),
                       (at.q_norm, "q_norm"), (at.k_norm, "k_norm"), (at.o_proj, "o"),
                       (layer.post_attention_layernorm, "post_norm"), (mlp.gate_proj, "gate"), (mlp.up_proj, "up"),
                       (mlp.act_fn, "silu"), (mlp.down_proj, "down"), (layer, "res2")):
            hs.append(mod.register_forward_hook(out(n)))
        hs.append(layer.post_attention_layernorm.register_forward_pre_hook(inp("res1")))
        hs.append(mlp.down_proj.register_forward_pre_hook(inp("mul")))
    hs.append(base.norm.register_forward_hook(out("final_norm")))
    hs.append(model.lm_head.register_forward_hook(out("logits")))
    def rot(m, a, o):                                                    # a hook that returns a value replaces the output
        put("cos", o[0])
        put("sin", o[1])
    hs.append(base.rotary_emb.register_forward_hook(rot))

    import tempfile
    from torch.profiler import ProfilerActivity, profile
    t0 = time.time()
    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        g = model.generate(enc["input_ids"].cuda(), attention_mask=enc["attention_mask"].cuda(), do_sample=False,
                           max_new_tokens=steps, pad_token_id=tok.pad_token_id, return_dict_in_generate=True)
        torch.cuda.synchronize()
    t_gen = time.time() - t0
    fd, tr = tempfile.mkstemp(suffix=".json", dir=out_dir)
    os.close(fd)
    prof.export_chrome_trace(tr)
    ev = json.load(open(tr))["traceEvents"]
    os.remove(tr)
    kern = [e for e in ev if e.get("cat") == "kernel"]
    for j in chosen:
        span = [e for e in ev if e.get("cat") == "gpu_user_annotation" and e.get("name") == f"forward {j}"]
        assert len(span) == 1, (j, len(span))
        a, b = span[0]["ts"], span[0]["ts"] + span[0]["dur"]
        ks = [e for e in kern if a <= e["ts"] <= b]
        short = lambda e: e["name"].replace("void ", "").split("<")[0].split("(")[0]
        meta[j]["kernels"] = len(ks)
        meta[j]["flash"] = sorted({(short(e), tuple(e["args"].get("grid", []))) for e in ks if "flash" in e["name"]})
        meta[j]["gemm_kernels"] = sorted({short(e) for e in ks if "nvjet" in e["name"] or "splitKreduce" in e["name"]})
    for j in chosen:
        m = meta[j]
        assert m["input_ids"] == [B, 1], ("not a decode step", j, m["input_ids"])
        assert m["cache_len_before"] == P + j - 1, ("cache", j, m["cache_len_before"], P + j - 1)
        assert all(c["query"][2] == 1 and c["key"][2] == P + j for c in m["fa2"]) and len(m["fa2"]) == len(base.layers), j
        print(f"forward {j}: input_ids {m['input_ids']}, KV cache {m['cache_len_before']} positions before it, "
              f"FlashAttention got q_len 1 and {P + j} keys in all {len(m['fa2'])} layers; {m['kernels']} kernels, "
              f"flash {m['flash']}, GEMM kernels {len(m['gemm_kernels'])} kinds"
              f"{' incl. split-K' if any('splitK' in k for k in m['gemm_kernels']) else ''}", flush=True)
    for h in hs:
        h.remove()
    seq = g.sequences.cpu().numpy()
    cache = g.past_key_values
    kv = {}
    for b in rows:                                                       # the sequence's real positions only
        pad = P - lens[b]
        kv[b] = (np.stack([bits(cache.layers[l].keys[b].transpose(0, 1)[pad:]) .reshape(-1, 8, 128)
                           for l in range(len(base.layers))]),
                 np.stack([bits(cache.layers[l].values[b].transpose(0, 1)[pad:]).reshape(-1, 8, 128)
                           for l in range(len(base.layers))]))
    p = torch.cuda.get_device_properties(0)
    rec = {"forwards": {j: meta[j] for j in [0] + chosen}, "gpu": p.name, "pci_bus": f"{p.pci_bus_id:02x}", "torch": torch.__version__, "B": B, "steps": steps,
           "P": P, "lens": lens, "rows": rows, "chosen": chosen, "sequences": seq, "kv": kv, "generate_s": t_gen,
           "cap": {k: {n: (v[0] if len(v) == 1 else np.stack(v)) for n, v in d.items()} for k, d in cap.items()},
           "texts": {b: tok.decode(seq[b][P:]) for b in rows}}
    pickle.dump(rec, open(os.path.join(out_dir, "gpu.pkl"), "wb"))
    print(f"B={B} prompts {min(lens)}..{max(lens)} tokens, {steps} new tokens in {t_gen:.1f} s; captured "
          f"{len(cap)} (step, sequence) pairs", flush=True)


NAMES = ["in_norm", "q", "k", "v", "q_norm", "k_norm", "q_rope", "k_rope", "attn", "o", "res1", "post_norm", "gate",
         "up", "silu", "mul", "down", "res2"]


def emu(out_dir):
    import poc
    lg2_dir = os.environ.get("POC_LG2_DIR")                              # until poc/lg2.py is on this branch
    if lg2_dir:
        poc.__path__.append(lg2_dir)
    from poc.lg2 import Lg2
    from poc.emu import Emulator
    from poc import decode as DC
    from poc import rope as R
    r = pickle.load(open(os.path.join(out_dir, "gpu.pkl"), "rb"))
    E, L, model, splitk = Emulator(), Lg2(), DC.Model(MODEL), DC.SplitK()
    lg2 = lambda x: L.lg2(np.array([x], np.float32))[0]
    B, P, report = r["B"], r["P"], []
    for (j, b), cap in sorted(r["cap"].items()):
        t0 = time.time()
        pos = r["lens"][b] + j - 1                                       # 0-based position of the token fed in
        token = int(r["sequences"][b][P + j - 1])
        K, V = r["kv"][b]
        kv_prev = [(K[l, :pos], V[l, :pos]) for l in range(model.d.layers)]
        cos, sin = cap["cos"], cap["sin"]
        tables = R.tables(1, offset=pos)
        rope_ok = bool(((cos == tables["cos"][0]) | (cos == tables["cos_alt"][0])).all() and
                       ((sin == tables["sin"][0]) | (sin == tables["sin_alt"][0])).all())
        vals, nxt = DC.column(E, model, token, pos, kv_prev, cos, sin, batch=B, T_max=P + j, splitk=splitk, lg2=lg2)
        row = {"step": j, "seq": b, "pos": pos, "token": token, "batch": B, "T_max": P + j,
               "fa2_splits": int(vals["L0/splits"][0]),
               "splitk": {p: splitk.splits(p, B) for p in ("o_proj", "down_proj")},
               "rope_tables_match_verifier": rope_ok, "values": {}, "mismatch": {}}
        for name in ["embed"] + [f"L{l}/{n}" for l in range(model.d.layers) for n in NAMES] + ["final_norm", "logits"]:
            kind = name.split("/")[-1]
            gpu_v = cap[kind] if "/" not in name else cap[kind][int(name.split("/")[0][1:])]
            em = np.asarray(vals[name]).reshape(-1)
            assert em.size == gpu_v.size, (name, em.size, gpu_v.size)
            row["values"][kind] = row["values"].get(kind, 0) + int(em.size)
            row["mismatch"][kind] = row["mismatch"].get(kind, 0) + int((em != gpu_v.reshape(-1)).sum())
        gen = int(r["sequences"][b][P + j])
        row.update({"next_token_emulated": nxt, "next_token_generated": gen, "next_token_match": nxt == gen,
                    "seconds": round(time.time() - t0, 1)})
        report.append(row)
        print(f"step {j} seq {b} pos {pos} B={B} T_max={P + j} splits {row['fa2_splits']} split-K {row['splitk']}: "
              f"{sum(row['values'].values()):,} values, {sum(row['mismatch'].values())} mismatching; next token "
              f"{nxt} vs {gen} ({row['seconds']} s)", flush=True)
    json.dump({"gpu": r["gpu"], "torch": r["torch"], "B": B, "lens": r["lens"], "texts": r["texts"], "tokens": report},
              open(os.path.join(out_dir, "report.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    phase, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    if phase == "gpu":
        gpu(out_dir, int(sys.argv[3]) if len(sys.argv) > 3 else 4, int(sys.argv[4]) if len(sys.argv) > 4 else 24)
    else:
        emu(out_dir)
