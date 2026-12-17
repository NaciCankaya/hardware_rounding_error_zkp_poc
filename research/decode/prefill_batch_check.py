"""The prompt half of a batched request: the prefill forward of a real batched greedy `generate` (Qwen3-4B, HF
transformers, FlashAttention 2.8.3, left padding: one forward over [B, P] tokens, FA2's variable-length causal path),
and the CPU emulator (poc/decode.column, prefill=True) recomputing chosen prompt positions from their inputs, bit for
bit: every intermediate value, and at the last position the logits and the first generated token.

What the emulator gets, as a verifier would: the token id and its position, the sequence's keys and values of the
earlier positions (the GPU's cache), RoPE's cos/sin, and the batch's shape (B sequences padded to P: every GEMM of the
layers has M = B * P rows and every norm reduces over B * P rows; the LM head runs on the last position, M = B).

    python research/decode/prefill_batch_check.py gpu OUT [B]     one GPU: generate one token, capture the prefill
    python research/decode/prefill_batch_check.py emu OUT         CPU: recompute and compare; writes OUT/report.json

Environment as decode_demo.py's.
"""
import json
import os
import pickle
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode_demo import MODEL, NAMES, prompts  # noqa: E402


def gpu(out_dir, B):
    import torch
    from torch.profiler import ProfilerActivity, profile
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    bits = lambda t: t.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    enc = tok(prompts(B), return_tensors="pt", padding=True)
    lens = enc["attention_mask"].sum(1).tolist()
    P = enc["input_ids"].shape[1]
    ids = [tuple(enc["input_ids"][b][enc["attention_mask"][b].bool()].tolist()) for b in range(B)]
    assert len(set(ids)) == B, "the batch's prompts must all tokenize differently"
    rows = sorted({int(np.argmax(lens)), int(np.argmin(lens))})
    sel = [(b, i) for b in rows for i in sorted({0, lens[b] // 2, lens[b] - 1})]           # real positions
    state, cap, meta = {"fwd": -1}, {}, {"fa2": []}

    def put(name, x, last=False):                                        # x: [B, P, ...] (or [B, 1, ...] if last)
        if state["fwd"] != 0:
            return
        for b, i in sel:
            if last and i != lens[b] - 1:
                continue
            row = x[b, -1] if last else x[b, P - lens[b] + i]
            cap.setdefault((b, i), {}).setdefault(name, []).append(bits(row.reshape(-1)))

    orig = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]

    def fa2(module, query, key, value, attention_mask, **kw):
        o = orig(module, query, key, value, attention_mask, **kw)
        if state["fwd"] == 0:
            meta["fa2"].append({"query": list(query.shape), "key": list(key.shape)})
            put("q_rope", query.transpose(1, 2))
            put("k_rope", key.transpose(1, 2))
            put("attn", o[0])
        return o
    AttentionInterface.register("flash_attention_2", fa2)

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    model = model.cuda().eval()
    base = model.model
    rng = {}

    def pre(m, a, kw):
        state["fwd"] += 1
        i_, pkv = kw.get("input_ids"), kw.get("past_key_values")
        meta.setdefault("forwards", {})[state["fwd"]] = {"input_ids": list(i_.shape),
                                                         "cache_len_before": int(pkv.get_seq_length()) if pkv is not None else 0}
        rng[state["fwd"]] = torch.profiler.record_function(f"forward {state['fwd']}")
        rng[state["fwd"]].__enter__()
    hs = [model.register_forward_pre_hook(pre, with_kwargs=True),
          model.register_forward_hook(lambda m, a, kw, o: rng[state["fwd"]].__exit__(None, None, None), with_kwargs=True)]
    out = lambda n, last=False: (lambda m, a, o: put(n, o[0] if isinstance(o, tuple) else o, last))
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
    hs.append(model.lm_head.register_forward_hook(out("logits", last=True)))

    def rot(m, a, o):                                                    # a hook that returns a value replaces the output
        put("cos", o[0])
        put("sin", o[1])
    hs.append(base.rotary_emb.register_forward_hook(rot))

    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        g = model.generate(enc["input_ids"].cuda(), attention_mask=enc["attention_mask"].cuda(), do_sample=False,
                           max_new_tokens=1, pad_token_id=tok.pad_token_id, return_dict_in_generate=True)
        torch.cuda.synchronize()
    for h in hs:
        h.remove()
    fd, tr = tempfile.mkstemp(suffix=".json", dir=out_dir)
    os.close(fd)
    prof.export_chrome_trace(tr)
    ev = json.load(open(tr))["traceEvents"]
    os.remove(tr)
    span = [e for e in ev if e.get("cat") == "gpu_user_annotation" and e.get("name") == "forward 0"]
    assert len(span) == 1
    a, b_ = span[0]["ts"], span[0]["ts"] + span[0]["dur"]
    short = lambda e: e["name"].replace("void ", "").split("<")[0].split("(")[0]
    ks = [e for e in ev if e.get("cat") == "kernel" and a <= e["ts"] <= b_]
    meta["kernels"] = len(ks)
    meta["flash"] = sorted({(short(e), tuple(e["args"].get("grid", []))) for e in ks if "flash" in e["name"]})
    meta["gemm_kernels"] = sorted({short(e) for e in ks if "nvjet" in e["name"] or "splitKreduce" in e["name"]})
    f0 = meta["forwards"][0]
    assert f0["input_ids"] == [B, P] and f0["cache_len_before"] == 0, f0
    assert len(meta["fa2"]) == len(base.layers) and all(c["query"][2] == P and c["key"][2] == P for c in meta["fa2"])
    print(f"forward 0 (the prefill): input_ids {f0['input_ids']}, empty cache before it, FlashAttention got {P} "
          f"query and key positions in all {len(meta['fa2'])} layers; {meta['kernels']} kernels; flash {meta['flash']}; "
          f"GEMM kernels {meta['gemm_kernels']}", flush=True)
    cache = g.past_key_values
    kv = {}
    for b in rows:
        pad = P - lens[b]
        kv[b] = tuple(np.stack([bits(getattr(cache.layers[l], w)[b].transpose(0, 1)[pad:]).reshape(-1, 8, 128)
                                for l in range(len(base.layers))]) for w in ("keys", "values"))
    p = torch.cuda.get_device_properties(0)
    rec = {"gpu": p.name, "torch": torch.__version__, "B": B, "P": P, "lens": lens, "rows": rows, "sel": sel,
           "meta": meta, "input_ids": enc["input_ids"].numpy(), "sequences": g.sequences.cpu().numpy(), "kv": kv,
           "cap": {k: {n: (v[0] if len(v) == 1 else np.stack(v)) for n, v in d.items()} for k, d in cap.items()}}
    pickle.dump(rec, open(os.path.join(out_dir, "gpu.pkl"), "wb"))
    print(f"B={B} prompts {min(lens)}..{max(lens)} tokens (padded to {P}); captured {len(cap)} positions", flush=True)


def emu(out_dir):
    from poc.emu import Emulator
    from poc.lg2 import Lg2
    from poc import decode as DC
    r = pickle.load(open(os.path.join(out_dir, "gpu.pkl"), "rb"))
    E, L, model, splitk = Emulator(), Lg2(), DC.Model(MODEL), DC.SplitK()
    lg2 = lambda x: L.lg2(np.array([x], np.float32))[0]
    B, P = r["B"], r["P"]
    assert not any("splitK" in k for k in r["meta"]["gemm_kernels"]), "a split-K GEMM in the prefill: not modelled here"
    splits = lambda proj, M: splitk.splits(proj, M) if M <= 256 else 1
    report = []
    for (b, i), cap in sorted(r["cap"].items()):
        t0 = time.time()
        last = i == r["lens"][b] - 1
        token = int(r["input_ids"][b][P - r["lens"][b] + i])
        K, V = r["kv"][b]
        vals, nxt = DC.column(E, model, token, i, [(K[l, :i], V[l, :i]) for l in range(model.d.layers)],
                              r["cap"][(b, i)]["cos"], r["cap"][(b, i)]["sin"], batch=B, T_max=None, splitk=splitk,
                              lg2=lg2, rows=B * P, prefill=True, gemm_splits=splits, lm_head=last)
        row = {"seq": b, "pos": i, "last": last, "rows": B * P, "values": {}, "mismatch": {}}
        names = ["embed"] + [f"L{l}/{n}" for l in range(model.d.layers) for n in NAMES] + ["final_norm"] + (["logits"] if last else [])
        for name in names:
            kind = name.split("/")[-1]
            gpu_v = cap[kind] if "/" not in name else cap[kind][int(name.split("/")[0][1:])]
            em = np.asarray(vals[name]).reshape(-1)
            assert em.size == gpu_v.size, (name, em.size, gpu_v.size)
            row["values"][kind] = row["values"].get(kind, 0) + int(em.size)
            row["mismatch"][kind] = row["mismatch"].get(kind, 0) + int((em != gpu_v.reshape(-1)).sum())
        if last:
            row["first_token_emulated"], row["first_token_generated"] = nxt, int(r["sequences"][b][P])
        row["seconds"] = round(time.time() - t0, 1)
        report.append(row)
        bad = {k: v for k, v in row["mismatch"].items() if v}
        print(f"seq {b} pos {i}{' (last)' if last else ''}: {sum(row['values'].values()):,} values, "
              f"{sum(row['mismatch'].values())} mismatching {bad if bad else ''}"
              f"{'; first token %d vs %d' % (nxt, row['first_token_generated']) if last else ''} ({row['seconds']} s)", flush=True)
    json.dump({"B": B, "P": P, "lens": r["lens"], "meta": r["meta"], "positions": report},
              open(os.path.join(out_dir, "report.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    phase, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    gpu(out_dir, int(sys.argv[3]) if len(sys.argv) > 3 else 4) if phase == "gpu" else emu(out_dir)
