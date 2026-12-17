"""GPU side of the decode prover: a batch of prompts through HF transformers' greedy `generate` (Qwen3, FlashAttention
2.8.3 through transformers' own integration, which unpads a left-padded batch), with hooks that only read.

  serve    one generate: the tokens, and each sequence's round-one message (its token ids, its last-layer hidden
           states and its key/value rows, as poc/r1.py lays them out) hashed on the GPU, read in place from the
           last layer's output and HF's cache (poc/b3gpu.py)
  replay   the same generate again, keeping every interior row of the challenged columns, the round-one arrays of
           their sequences, and the public RoPE tables; per forward, which kernels ran (FlashAttention's grids, the
           GEMMs, split-K), the prover's own check

transformers only uses FlashAttention 2 if the package's metadata says 2.x: a FlashAttention built from source and
put on PYTHONPATH has none, so `load` adds poc/fa2_meta (metadata only) when it is missing.
End-of-sequence stopping is off (eos_token_id=None): every generated token is the argmax of its logits, which `serve`
checks on every forward.
"""
import json
import os
import tempfile
import time

os.environ.setdefault("USE_HUB_KERNELS", "0")

import numpy as np
import torch

from . import r1 as R1

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _bits(t):
    return t.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def load(model_name):
    from .gpu import prepare_fa2
    prepare_fa2()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    from . import b3gpu
    b3gpu.ext()                                          # the hasher's module, loaded with the model as a server would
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


def _cheat(P, cheat):
    """The dishonest prover's logits processor: at generated token `step` (0: the prefill's) sequence `sequence`
    emits `token` instead of the argmax; everything else, and every later step, is honest generation."""
    from transformers import LogitsProcessor, LogitsProcessorList

    class Force(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if input_ids.shape[1] - P == cheat["step"]:
                scores = scores.clone()
                scores[cheat["sequence"]] = -float("inf")
                scores[cheat["sequence"], cheat["token"]] = 0.0
            return scores
    return LogitsProcessorList([Force()])


def _generate(model, ids, mask, new, pad_id, cheat=None):
    kw = {"logits_processor": _cheat(ids.shape[1], cheat)} if cheat else {}
    with torch.no_grad():
        g = model.generate(ids, attention_mask=mask, do_sample=False, max_new_tokens=new, eos_token_id=None,
                           pad_token_id=pad_id, return_dict_in_generate=True, **kw)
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


def _r1_hash(model, g, hidden, b, pad, key, check=False, timing=False):
    """Sequence b's round-one message (R1's layout) hashed on the GPU with poc/b3gpu.Stream, read in place: the prompt
    positions' last-layer hidden states from the prompt forward's output, every layer's key and value rows from HF's
    cache; only the generated positions' hidden states (one row per step) and the token ids are gathered.  Returns
    (root, kernel error flag, message bytes, the stream: gpu_seconds() with timing)."""
    from . import b3gpu
    from .gpu import r1_dims
    ids = g.sequences[b, pad:]
    M = ids.shape[0] - 1                                  # the last generated token has no row
    tok = torch.zeros(R1.tokens_padded(M + 1), dtype=torch.int32, device=ids.device)
    tok[:M + 1] = ids.to(torch.int32)
    prompt = hidden[0][b, pad:]                           # [prompt length, hidden], in place
    gen = torch.cat([x[b] for x in hidden[1:]])           # [new - 1, hidden]
    assert prompt.shape[0] + gen.shape[0] == M and gen.shape[0] >= 1, (prompt.shape, gen.shape, M)
    parts = [tok, prompt, gen]
    for layer in g.past_key_values.layers:
        assert layer.keys.shape[2] - pad == M == layer.values.shape[2] - pad, (layer.keys.shape, pad, M)
        parts += [layer.keys[b, :, pad:].transpose(0, 1),            # [M, kv_heads, D], strided, in place
                  layer.values[b, :, pad:].transpose(0, 1)]
    root, err, size, st = b3gpu.hash_parts(parts, key, check, timing)
    assert size == R1.segments(r1_dims(model), M, True, M + 1)[1], size
    return root, err, size, st


def serve(model, ids, mask, new, keys, pad_id, cheat=None, timing=True):
    """Commit each sequence during one greedy generate. Hash last-layer outputs before the next
    forward, then finish the trees together from token IDs and the KV cache. The GPU hash time
    includes the hidden kernels that run within generate_seconds; timing=False: no CUDA events
    around the launches (hash_seconds None), as time_round1 times the serving path."""
    from . import b3gpu
    from .gpu import r1_dims
    P = ids.shape[1]
    lens = mask.sum(1).tolist()
    stream = b3gpu.DecodeStream(lens, new, keys, ids.device, timing=timing)
    argmax = []

    def last_out(m, a, o):
        stream.add(o[0] if isinstance(o, tuple) else o)

    hs = [model.model.layers[-1].register_forward_hook(last_out),
          model.lm_head.register_forward_hook(lambda m, a, o: argmax.append(o[:, -1].float().argmax(-1)))]
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g = _generate(model, ids, mask, new, pad_id, cheat)
        t_gen = time.perf_counter() - t0
    finally:
        for h in hs:
            h.remove()
    roots, errors = stream.digest(g.sequences, g.past_key_values)
    greedy = torch.equal(torch.stack(argmax, dim=1), g.sequences[:, P:])
    seqs = g.sequences.cpu().numpy()
    dims, out, nbytes = r1_dims(model), [], 0
    for b, length in enumerate(lens):
        M = length + new - 1
        size = R1.segments(dims, M, True, M + 1)[1]
        nbytes += size
        out.append({"root": roots[b], "kernel_error_flag": errors[b], "positions": M, "token_ids": M + 1,
                    "data_bytes": size, "tokens": seqs[b, P - length:].tolist()})
    return {"sequences": out, "generate_seconds": t_gen, "hash_seconds": stream.gpu_seconds() if timing else None, "data_bytes": nbytes,
            "every_token_is_its_logits_argmax": greedy}


def replay(model, ids, mask, new, columns, pad_id, cheat=None, sequences=None):
    """The same generate, keeping the challenged columns' rows, under the profiler: the prover's own check that the
    kernels the GPU ran are those the batch's shape implies (kernel dispatch is a function of the shapes, the libraries
    and the GPU model, so the replay runs the served request's kernels).  columns: [(b, i)].  Returns (rows {(b, i):
    {name: array}}, r1 {b: {"tokens", "hidden", "k", "v"}} of the challenged sequences, rope {"cos", "sin"} of positions
    0 .. P + new - 2, the tokens generated, and per forward the kernels that ran).  sequences: those to return r1 of
    (default: the challenged columns')."""
    from torch.profiler import ProfilerActivity, profile
    from transformers import AttentionInterface
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    B, P = ids.shape
    lens = mask.sum(1).tolist()
    want = {}                                               # forward -> [(b, row in that forward, i)]
    for b, i in columns:
        f = 0 if i < lens[b] else i - lens[b] + 1
        want.setdefault(f, []).append((b, (P - lens[b] + i) if f == 0 else 0, i))
    longest, last_layer = int(np.argmax(lens)), len(model.model.layers) - 1
    rows, rope, hidden = {}, {}, []
    fw = _Forwards(model, profile_ranges=True)

    def put(name, x, layer=None):                          # x: [B, S, ...] of the current forward
        if name == "res2" and layer == last_layer:
            hidden.append(x)                                # round one's hidden states
        last = name == "logits"                             # the LM head runs on the last position only
        for b, r, i in want.get(fw.n, []):
            if last and not (fw.n > 0 or i == lens[b] - 1):
                continue
            rows.setdefault((b, i), {}).setdefault(name, []).append(_bits(x[b, -1] if last else x[b, r]))

    orig = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]

    def fa2(module, query, key, value, attention_mask, **kw):
        o = orig(module, query, key, value, attention_mask, **kw)
        put("q_rope", query.transpose(1, 2))
        put("fa2_out", o[0])
        return o
    AttentionInterface.register("flash_attention_2", fa2)

    def rot(cos, sin):
        cos, sin = cos[longest], sin[longest]                # the longest sequence: its real positions
        if fw.n == 0:
            rope["cos"], rope["sin"] = [_bits(cos)], [_bits(sin)]
        else:
            rope["cos"].append(_bits(cos[-1:]))
            rope["sin"].append(_bits(sin[-1:]))
    from .gpu import module_hooks
    hs = module_hooks(model, put, rot)
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            g = _generate(model, ids, mask, new, pad_id, cheat)
    finally:
        fw.remove()
        for h in hs:
            h.remove()
        AttentionInterface.register("flash_attention_2", orig)
    fd, tr = tempfile.mkstemp(suffix=".json", dir=os.environ.get("TMPDIR") or None)
    os.close(fd)
    prof.export_chrome_trace(tr)
    kern = _kernel_summary(tr, new)
    os.remove(tr)
    seqs = g.sequences
    out_rows = {}
    for key, d in rows.items():
        out_rows[key] = {n: (v[0] if len(v) == 1 else np.stack(v)) for n, v in d.items()}
    r1 = {}
    cache = g.past_key_values
    for b in sequences if sequences is not None else sorted({b for b, _ in columns}):
        pad = P - lens[b]
        r1[b] = {"tokens": seqs[b, pad:].cpu().numpy().astype(np.uint32),
                 "hidden": _bits(torch.cat([hidden[0][b, pad:]] + [hidden[j][b] for j in range(1, new)])),
                 "k": np.stack([_bits(cache.layers[l].keys[b, :, pad:].transpose(0, 1)) for l in range(len(cache.layers))]),
                 "v": np.stack([_bits(cache.layers[l].values[b, :, pad:].transpose(0, 1)) for l in range(len(cache.layers))])}
    rope = {k: np.concatenate(v)[:P + new - 1] for k, v in rope.items()}
    return out_rows, r1, rope, seqs.cpu().numpy(), kern


def _round1(model, ids, mask, new, keys, pad_id, hash_=True):
    """Reference path for comparisons. Keep the hidden states, then hash one sequence at a time."""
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
    roots = [_r1_hash(model, g, hidden, b, P - lens[b], keys[b])[0] for b in range(B)]
    torch.cuda.synchronize()
    return roots


def time_round1(model, ids, mask, new, keys, pad_id, n=9, *, cheat=None, hash_repeats=3):
    """Median wall times of plain generation and the actual serving path, in rotating order, the
    serving path without CUDA events (they would time themselves too).  The hash launches' GPU time,
    those during generation included, from hash_repeats more served batches with CUDA events."""
    from .gpu import interleaved
    roots, hashes = [], []
    nbytes = 0

    def committed(timing=False):
        nonlocal nbytes
        rec = serve(model, ids, mask, new, keys, pad_id, cheat, timing=timing)
        if any(s["kernel_error_flag"] for s in rec["sequences"]):
            raise RuntimeError("decode round-one hash kernel reported an error")
        roots.append([s["root"] for s in rec["sequences"]])
        hashes.append(rec["hash_seconds"])
        nbytes = rec["data_bytes"]

    times = interleaved({"plain": lambda: _generate(model, ids, mask, new, pad_id, cheat), "serve": committed}, n)
    hashes.clear()
    for _ in range(hash_repeats):
        committed(timing=True)
    t_hash = sorted(hashes)[hash_repeats // 2]
    med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
    return {"generate_seconds": med["plain"], "serve_with_round1_seconds": med["serve"],
            "overhead_fraction": med["serve"] / med["plain"] - 1, "hash_gpu_seconds": t_hash,
            "round1_bytes": nbytes, "hash_gpu_bytes_per_second": nbytes / t_hash,
            "repeat_roots_identical": all(r == roots[0] for r in roots), "roots": roots[0], "timing_rounds": n,
            "timings_seconds": times}
