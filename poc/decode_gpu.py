"""GPU side of the decode prover: a batch of prompts through HF transformers' greedy `generate` (Qwen3, FlashAttention
2.8.3 through transformers' own integration, which unpads a left-padded batch), with hooks that only read.

  serve    one generate: the tokens, and each sequence's round-one message (its token ids, its last-layer hidden
           states and its key/value rows, as poc/r1.py lays them out) hashed in place on the GPU (poc/b3gpu.py);
           per forward, which kernels ran (FlashAttention's grids, the GEMMs, split-K)
  replay   the same generate again, keeping every interior row of the challenged columns, the round-one arrays of
           their sequences, and the public RoPE tables

transformers only uses FlashAttention 2 if the package's metadata says 2.x: a FlashAttention built from source and
put on PYTHONPATH has none, so `load` adds research/decode/shim (metadata only) when it is missing.
End-of-sequence stopping is off (eos_token_id=None): every generated token is the argmax of its logits, which `serve`
checks on every forward.
"""
import importlib.metadata
import json
import os
import sys
import tempfile
import time

os.environ.setdefault("USE_HUB_KERNELS", "0")

import numpy as np
import torch

from . import config
from . import r1 as R1

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SHIM = os.path.join(config.ROOT, "research", "decode", "shim")


def _bits(t):
    return t.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def load(model_name):
    try:
        importlib.metadata.version("flash_attn")
    except importlib.metadata.PackageNotFoundError:
        sys.path.append(SHIM)
        importlib.invalidate_caches()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    return tok, model.to("cuda").eval()


def prompts(tok, text_file, offset, lens):
    """B passages of one text, back to back from `offset` (characters), of lens[b] tokens each: unique prompts."""
    with open(text_file, encoding="utf-8") as f:
        ids = tok(f.read()[offset:], add_special_tokens=False)["input_ids"]
    out, pos = [], 0
    for n in lens:
        assert pos + n <= len(ids), "text too short"
        out.append(ids[pos:pos + n])
        pos += n
    assert len({tuple(p) for p in out}) == len(out), "prompts must differ"
    return out


def batch(tok, prompt_ids):
    """Left-padded input ids and attention mask [B, P] on the GPU."""
    P = max(len(p) for p in prompt_ids)
    pad = tok.pad_token_id
    ids = torch.tensor([[pad] * (P - len(p)) + list(p) for p in prompt_ids], device="cuda")
    mask = torch.tensor([[0] * (P - len(p)) + [1] * len(p) for p in prompt_ids], device="cuda")
    return ids, mask


class _Forwards:
    """Counts the model's forward calls (0 = the prefill, j = decode step j) and names a profiler range per forward."""

    def __init__(self, model, profile_ranges=False):
        self.n, self.ranges, self.hs = -1, {}, []
        self.profile_ranges = profile_ranges

        def pre(m, a, kw):
            self.n += 1
            if self.profile_ranges:
                self.ranges[self.n] = torch.profiler.record_function(f"forward {self.n}")
                self.ranges[self.n].__enter__()

        def post(m, a, kw, o):
            if self.profile_ranges:
                self.ranges[self.n].__exit__(None, None, None)
        self.hs = [model.register_forward_pre_hook(pre, with_kwargs=True),
                   model.register_forward_hook(post, with_kwargs=True)]

    def remove(self):
        for h in self.hs:
            h.remove()


def _generate(model, ids, mask, new, pad_id):
    with torch.no_grad():
        g = model.generate(ids, attention_mask=mask, do_sample=False, max_new_tokens=new, eos_token_id=None,
                           pad_token_id=pad_id, return_dict_in_generate=True)
    torch.cuda.synchronize()
    return g


def _kernel_summary(prof_json, n_forwards):
    """Per forward: FlashAttention's kernels with their grids, and the GEMM kernels (split-K reductions included)."""
    ev = json.load(open(prof_json))["traceEvents"]
    short = lambda e: e["name"].replace("void ", "").split("<")[0].split("(")[0]
    spans = {int(e["name"].split()[1]): (e["ts"], e["ts"] + e["dur"]) for e in ev
             if e.get("cat") == "gpu_user_annotation" and e.get("name", "").startswith("forward ")}
    ks = [e for e in ev if e.get("cat") == "kernel"]
    out = {}
    for f in range(n_forwards):
        a, b = spans[f]
        inside = [e for e in ks if a <= e["ts"] <= b]
        out[f] = {"kernels": len(inside),
                  "flash": sorted({f"{short(e)} {tuple(e['args'].get('grid', []))}" for e in inside if "flash" in e["name"]}),
                  "gemm": sorted({short(e) for e in inside if "nvjet" in e["name"] or "gemm" in e["name"].lower()
                                  or "splitK" in e["name"]})}
    return out


def serve(model, ids, mask, new, keys, pad_id):
    """One generate with round one.  keys[b]: sequence b's R1 key.  Returns the round-one record: per sequence its
    root, token ids and message size; per forward the kernels; the GPU hash rate; and whether every generated token is
    the argmax of its logits."""
    from torch.profiler import ProfilerActivity, profile
    from . import b3gpu
    B, P = ids.shape
    lens = mask.sum(1).tolist()
    hidden, argmax = [], []
    hs = [model.model.layers[-1].register_forward_hook(lambda m, a, o: hidden.append(o[0] if isinstance(o, tuple) else o)),
          model.lm_head.register_forward_hook(lambda m, a, o: argmax.append(o[:, -1].float().argmax(-1)))]
    fw = _Forwards(model, profile_ranges=True)
    try:
        t0 = time.perf_counter()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            g = _generate(model, ids, mask, new, pad_id)
        t_gen = time.perf_counter() - t0
    finally:
        fw.remove()
        for h in hs:
            h.remove()
    fd, tr = tempfile.mkstemp(suffix=".json", dir=os.environ.get("TMPDIR") or None)
    os.close(fd)
    prof.export_chrome_trace(tr)
    kern = _kernel_summary(tr, new)
    os.remove(tr)
    seqs = g.sequences                                      # [B, P + new]
    gen = seqs[:, P:]
    greedy = all(bool(torch.equal(argmax[j].to(gen.dtype), gen[:, j])) for j in range(new))
    cache = g.past_key_values
    out, nbytes, t_hash = [], 0, 0.0
    for b in range(B):
        M = lens[b] + new - 1
        tok_ids = seqs[b, P - lens[b]:]                      # M + 1 ids
        hid = torch.cat([hidden[0][b, P - lens[b]:]] + [hidden[j][b] for j in range(1, new)]).contiguous()
        ks = [cache.layers[l].keys[b, :, P - lens[b]:].transpose(0, 1).contiguous() for l in range(len(cache.layers))]
        vs = [cache.layers[l].values[b, :, P - lens[b]:].transpose(0, 1).contiguous() for l in range(len(cache.layers))]
        assert hid.shape[0] == M and ks[0].shape[0] == M, (hid.shape, ks[0].shape, M)
        tensors = R1.gpu_tensors(tok_ids, hid, ks, vs)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        hsr = b3gpu.Hasher(tensors, keys[b], check=True)
        root, err = hsr.digest()
        torch.cuda.synchronize()
        t_hash += time.perf_counter() - t1
        size = sum(t.numel() * t.element_size() for t in tensors)
        nbytes += size
        out.append({"root": root, "kernel_error_flag": err, "positions": M, "token_ids": M + 1, "data_bytes": size,
                    "tokens": tok_ids.cpu().tolist()})
        del tensors, hsr, ks, vs, hid
    return {"sequences": out, "forwards": kern, "generate_seconds_profiled": t_gen, "hash_seconds": t_hash,
            "data_bytes": nbytes, "every_token_is_its_logits_argmax": greedy}


def replay(model, ids, mask, new, columns, pad_id):
    """The same generate, keeping the challenged columns' rows.  columns: [(b, i)].  Returns (rows {(b, i): {name:
    array}}, r1 {b: {"tokens", "hidden", "k", "v"}} of the challenged sequences, rope {"cos", "sin"} of positions
    0 .. P + new - 2, and the tokens generated)."""
    from transformers import AttentionInterface
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    B, P = ids.shape
    lens = mask.sum(1).tolist()
    want = {}                                               # forward -> [(b, row in that forward, i)]
    for b, i in columns:
        f = 0 if i < lens[b] else i - lens[b] + 1
        want.setdefault(f, []).append((b, (P - lens[b] + i) if f == 0 else 0, i))
    longest = int(np.argmax(lens))
    rows, rope, hidden = {}, {}, []
    fw = _Forwards(model)

    def put(name, x, last=False):                          # x: [B, S, ...] of the current forward
        for b, r, i in want.get(fw.n, []):
            if last and not (fw.n > 0 or i == lens[b] - 1):
                continue
            rows.setdefault((b, i), {}).setdefault(name, []).append(_bits(x[b, -1] if last else x[b, r]).reshape(-1))

    orig = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]

    def fa2(module, query, key, value, attention_mask, **kw):
        o = orig(module, query, key, value, attention_mask, **kw)
        put("q_rope", query.transpose(1, 2))
        put("fa2_out", o[0])
        return o
    AttentionInterface.register("flash_attention_2", fa2)
    base, hs = model.model, []
    out = lambda n, last=False: (lambda m, a, o: put(n, o[0] if isinstance(o, tuple) else o, last))
    inp = lambda n: (lambda m, a: put(n, a[0]))
    hs.append(base.embed_tokens.register_forward_hook(out("embed")))
    for l, layer in enumerate(base.layers):
        at, mlp = layer.self_attn, layer.mlp
        for mod, n in ((layer.input_layernorm, "rms1"), (at.q_proj, "q_proj"), (at.k_proj, "k_proj"),
                       (at.q_norm, "q_norm"), (at.k_norm, "k_norm"), (at.o_proj, "o_proj"),
                       (layer.post_attention_layernorm, "rms2"), (mlp.gate_proj, "gate"), (mlp.up_proj, "up"),
                       (mlp.act_fn, "silu"), (mlp.down_proj, "down"), (layer, "res2")):
            hs.append(mod.register_forward_hook(out(n)))
        hs.append(layer.post_attention_layernorm.register_forward_pre_hook(inp("res1")))
        hs.append(mlp.down_proj.register_forward_pre_hook(inp("mul")))
    hs.append(base.layers[-1].register_forward_hook(lambda m, a, o: hidden.append(o[0] if isinstance(o, tuple) else o)))
    hs.append(base.norm.register_forward_hook(out("final_norm")))
    hs.append(model.lm_head.register_forward_hook(out("logits", last=True)))

    def rot(m, a, o):
        cos, sin = o[0][longest], o[1][longest]              # the longest sequence: its real positions
        if fw.n == 0:
            rope["cos"], rope["sin"] = [_bits(cos)], [_bits(sin)]
        else:
            rope["cos"].append(_bits(cos[-1:]))
            rope["sin"].append(_bits(sin[-1:]))
    hs.append(base.rotary_emb.register_forward_hook(rot))
    try:
        g = _generate(model, ids, mask, new, pad_id)
    finally:
        fw.remove()
        for h in hs:
            h.remove()
        AttentionInterface.register("flash_attention_2", orig)
    seqs = g.sequences
    out_rows = {}
    for key, d in rows.items():
        out_rows[key] = {n: (v[0] if len(v) == 1 else np.stack(v)) for n, v in d.items()}
    r1 = {}
    cache = g.past_key_values
    for b in sorted({b for b, _ in columns}):
        pad = P - lens[b]
        r1[b] = {"tokens": seqs[b, pad:].cpu().numpy().astype(np.uint32),
                 "hidden": _bits(torch.cat([hidden[0][b, pad:]] + [hidden[j][b] for j in range(1, new)])),
                 "k": np.stack([_bits(cache.layers[l].keys[b, :, pad:].transpose(0, 1)) for l in range(len(cache.layers))]),
                 "v": np.stack([_bits(cache.layers[l].values[b, :, pad:].transpose(0, 1)) for l in range(len(cache.layers))])}
    rope = {k: np.concatenate(v)[:P + new - 1] for k, v in rope.items()}
    return out_rows, r1, rope, seqs.cpu().numpy()


def _round1(model, ids, mask, new, keys, pad_id, hash_=True):
    """generate keeping the last-layer hidden states; with hash_, then each sequence's round-one message gathered
    from the KV cache into R1's layout and hashed on the GPU (no bounds checks).  Returns the roots."""
    from . import b3gpu
    B, P = ids.shape
    lens = mask.sum(1).tolist()
    hidden = []
    h = model.model.layers[-1].register_forward_hook(lambda m, a, o: hidden.append(o[0] if isinstance(o, tuple) else o))
    try:
        g = _generate(model, ids, mask, new, pad_id)
    finally:
        h.remove()
    if not hash_:
        return None
    roots, cache, seqs = [], g.past_key_values, g.sequences
    for b in range(B):
        pad = P - lens[b]
        hid = torch.cat([hidden[0][b, pad:]] + [hidden[j][b] for j in range(1, new)]).contiguous()
        ks = [cache.layers[l].keys[b, :, pad:].transpose(0, 1).contiguous() for l in range(len(cache.layers))]
        vs = [cache.layers[l].values[b, :, pad:].transpose(0, 1).contiguous() for l in range(len(cache.layers))]
        roots.append(b3gpu.Hasher(R1.gpu_tensors(seqs[b, pad:], hid, ks, vs), keys[b], check=False).digest()[0])
    torch.cuda.synchronize()
    return roots


def time_round1(model, ids, mask, new, keys, pad_id, n=9, hash_repeats=20):
    """Serving-path timings, interleaved in rotating order (n rounds; medians): plain generate, generate keeping the
    hidden states, generate + round one end to end (gather into R1's layout and hash, every sequence); and the hashes
    alone (CUDA events) on the gathered tensors."""
    from . import b3gpu
    fns = {"plain": lambda: _generate(model, ids, mask, new, pad_id),
           "keep": lambda: _round1(model, ids, mask, new, keys, pad_id, hash_=False),
           "serve": lambda: _round1(model, ids, mask, new, keys, pad_id)}
    roots = [fns["serve"]()]
    for f in fns.values():
        f()
    times, order = {k: [] for k in fns}, list(fns)
    for i in range(n):
        for k in order[i % 3:] + order[:i % 3]:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = fns[k]()
            torch.cuda.synchronize()
            times[k].append(time.perf_counter() - t0)
            if k == "serve":
                roots.append(r)
    # the hashes alone: every sequence's message, gathered once, hashed repeatedly
    B, P = ids.shape
    lens = mask.sum(1).tolist()
    hidden = []
    h = model.model.layers[-1].register_forward_hook(lambda m, a, o: hidden.append(o[0] if isinstance(o, tuple) else o))
    try:
        g = _generate(model, ids, mask, new, pad_id)
    finally:
        h.remove()
    nbytes, per_seq = 0, []                                 # one sequence's message alive at a time, as serving has it
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for b in range(B):
        pad = P - lens[b]
        hid = torch.cat([hidden[0][b, pad:]] + [hidden[j][b] for j in range(1, new)]).contiguous()
        ks = [g.past_key_values.layers[l].keys[b, :, pad:].transpose(0, 1).contiguous() for l in range(len(g.past_key_values.layers))]
        vs = [g.past_key_values.layers[l].values[b, :, pad:].transpose(0, 1).contiguous() for l in range(len(g.past_key_values.layers))]
        t = R1.gpu_tensors(g.sequences[b, pad:], hid, ks, vs)
        nbytes += sum(x.numel() * x.element_size() for x in t)
        hs, tb = b3gpu.Hasher(t, keys[b], check=False), []
        for _ in range(hash_repeats):
            torch.cuda.synchronize()
            e0.record()
            hs.launch()
            e1.record()
            torch.cuda.synchronize()
            tb.append(e0.elapsed_time(e1) / 1e3)
        per_seq.append(sorted(tb)[len(tb) // 2])
        del hs, t, hid, ks, vs
    ts = [sum(per_seq)]
    med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
    return {"generate_seconds": med["plain"], "generate_keeping_hidden_seconds": med["keep"],
            "serve_with_round1_seconds": med["serve"], "overhead_fraction": med["serve"] / med["plain"] - 1,
            "hash_gpu_seconds_median": ts[len(ts) // 2], "round1_bytes": nbytes,
            "hash_gpu_bytes_per_second": nbytes / ts[len(ts) // 2],
            "repeat_roots_identical": all(r == roots[0] for r in roots), "timing_rounds": n, "timings_seconds": times}
