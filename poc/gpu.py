"""GPU side of the prover: stock HuggingFace Qwen3 prefill with FlashAttention-2, and hooks that
copy out what the commitments need.  Nothing here changes the computation: every hook only reads,
except the optional `cheat`, which is the PoC's dishonest prover."""
import os
import time

os.environ.setdefault("USE_HUB_KERNELS", "0")          # stock HF modules, no hub kernel swaps

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

ATTN = "poc_fa2"
LINEARS = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o", "gate_proj": "gate",
           "up_proj": "up", "down_proj": "down"}
_CAP = None


def _bits(t):
    return t.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


class Capture:
    """rows=None: round-one data only (hidden states, keys, values of every token).
    rows=[t, ...]: additionally every interior tensor's rows at those token positions."""

    def __init__(self, rows=None, keep_gpu=False):
        self.rows = None if rows is None else torch.as_tensor(list(rows), device="cuda")
        self.keep_gpu = keep_gpu                          # serving path: keep references to FA2's k/v, no copies
        self.k, self.v, self.rowdata = [], [], {}
        self.hidden = self.cos = self.sin = None

    def add(self, name, x):                               # x: [M, ...]
        if self.rows is not None:
            self.rowdata.setdefault(name, []).append(_bits(x[self.rows]))


def _fa2_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """flash_attn_func on contiguous [B, S, H, D] q/k/v, causal, default scale (= head_dim^-0.5)."""
    from flash_attn import flash_attn_func
    assert attention_mask is None and dropout == 0.0 and scaling == module.head_dim ** -0.5
    q, k, v = (x.transpose(1, 2).contiguous() for x in (query, key, value))
    out = flash_attn_func(q, k, v, causal=True)
    if _CAP is not None and _CAP.keep_gpu:
        _CAP.k.append(k)                                  # the tensors FA2 read, kept on the GPU as they are (no copy,
        _CAP.v.append(v)                                  # no indexing: [1, M, kv_heads, D], same bytes)
    elif _CAP is not None:
        _CAP.k.append(_bits(k[0]))                        # [M, kv_heads, D]: FA2's key rows
        _CAP.v.append(_bits(v[0]))
        _CAP.add("q_rope", q[0])
        _CAP.add("fa2_out", out[0])
    return out, None


def load(model_name):
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    AttentionInterface.register(ATTN, _fa2_attention)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation=ATTN).to("cuda").eval()
    return tok, model


def tokenize(tok, text_file, offset, seq_len):
    with open(text_file, encoding="utf-8") as f:
        ids = tok(f.read()[offset:], return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"]
    assert ids.shape[1] == seq_len, f"text has only {ids.shape[1]} tokens"
    return ids.to("cuda")


def forward(model, ids, past=None):
    """One prefill.  past: a KV cache of earlier tokens (DynamicCache); the new tokens attend to it, and
    the cache is cropped back afterwards so it can be reused."""
    with torch.no_grad():
        if past is None:
            model(ids, use_cache=False)
        else:
            C = past.get_seq_length()
            model(ids, past_key_values=past, use_cache=True)
            past.crop(C)
    torch.cuda.synchronize()


def prefill_cache(model, ids):
    """Prefill that keeps its KV cache (the context of a later request)."""
    with torch.no_grad():
        out = model(ids, use_cache=True)
    torch.cuda.synchronize()
    return out.past_key_values


def cheat_hooks(model, cheat):
    """Dishonest prover: flip one bit of one module output (no hooks if cheat is None)."""
    if not cheat:
        return []
    mod = dict(model.model.layers[cheat["layer"]].named_modules())[cheat["module"]]

    def flip(m, a, o):
        o = o.clone()
        o.view(torch.int16)[0, cheat["token"], cheat["index"]] ^= (1 << cheat["bit"])
        return o
    return [mod.register_forward_hook(flip)]


def module_hooks(model, put, rot=None):
    """Read-only hooks on every module whose output (or input) an element reads, shared by the prefill capture and the
    decode replay (poc/decode_gpu.py).  put(name, x, layer): x the module's output, or its input for res1 and mul,
    with its batch dimension; layer None for embed, final_norm and logits.  The layer's output is put as "res2" for
    every layer (the last one's is round one's hidden state).  rot(cos, sin): the rotary tables, if given."""
    base, hs = model.model, []
    first = lambda o: o[0] if isinstance(o, tuple) else o
    out = lambda name, l=None: (lambda m, a, o: put(name, first(o), l))
    inp = lambda name, l: (lambda m, a: put(name, a[0], l))
    hs.append(base.embed_tokens.register_forward_hook(out("embed")))
    for l, layer in enumerate(base.layers):
        at, mlp = layer.self_attn, layer.mlp
        hs += [layer.input_layernorm.register_forward_hook(out("rms1", l)),
               at.q_proj.register_forward_hook(out("q_proj", l)), at.k_proj.register_forward_hook(out("k_proj", l)),
               at.q_norm.register_forward_hook(out("q_norm", l)), at.k_norm.register_forward_hook(out("k_norm", l)),
               at.o_proj.register_forward_hook(out("o_proj", l)),
               layer.post_attention_layernorm.register_forward_pre_hook(inp("res1", l)),
               layer.post_attention_layernorm.register_forward_hook(out("rms2", l)),
               mlp.gate_proj.register_forward_hook(out("gate", l)), mlp.up_proj.register_forward_hook(out("up", l)),
               mlp.act_fn.register_forward_hook(out("silu", l)),
               mlp.down_proj.register_forward_pre_hook(inp("mul", l)), mlp.down_proj.register_forward_hook(out("down", l)),
               layer.register_forward_hook(out("res2", l))]
    hs.append(base.norm.register_forward_hook(out("final_norm")))
    hs.append(model.lm_head.register_forward_hook(out("logits")))
    if rot is not None:
        hs.append(base.rotary_emb.register_forward_hook(lambda m, a, o: rot(o[0], o[1])))
    return hs


def _install(model, cap, cheat=None):
    last = len(model.model.layers) - 1

    def put(name, x, l):
        if name == "res2" and l == last:
            cap.hidden = _bits(x[0])                          # last-layer hidden state of every token
        else:
            cap.add(name, x[0])

    def rot(cos, sin):
        cap.cos, cap.sin = _bits(cos[0]), _bits(sin[0])
    return cheat_hooks(model, cheat) + module_hooks(model, put, rot)


def run(model, ids, rows=None, cheat=None, past=None):
    """One prefill with capture.  Returns (round-one arrays, public RoPE tables, per-token rows)."""
    global _CAP
    _CAP = cap = Capture(rows)
    hs = _install(model, cap, cheat)
    try:
        forward(model, ids, past)
    finally:
        for h in hs:
            h.remove()
        _CAP = None
    r1 = {"tokens": ids[0].cpu().numpy().astype(np.uint32), "hidden": cap.hidden,
          "k": np.stack(cap.k), "v": np.stack(cap.v)}                         # k, v: [L, M, kv_heads, D]
    rope = {"cos": cap.cos, "sin": cap.sin}                                    # [M, D] each
    rowdata = {}
    for name, parts in cap.rowdata.items():                                    # [T, ...] or [L, T, ...] -> token first
        rowdata[name] = parts[0] if len(parts) == 1 else np.stack(parts, 1)
    return r1, rope, rowdata


def commit_round1(model, ids, key, check=False, commit_ids=None, kv=True, hidden_patch=None, past=None, kv_from=0,
                  stats=None):
    """The serving path: one prefill that keeps FA2's key/value inputs and the last-layer hidden state
    on the GPU, then the keyed BLAKE3 of the round-one message over them in place (poc/r1.py).
    kv=False: the variant without key/value rows in round one.  hidden_patch: a dishonest prover's
    edit of the committed hidden states (a function of the GPU tensor).  past: KV cache of a context
    committed by an earlier request; kv_from: first position whose key/value rows this request commits.
    stats: a dict that gets the hash's time on the GPU (CUDA events around its launch).
    Returns (root hex, kernel error flag, message bytes, the hasher: it holds the tensors, release it)."""
    global _CAP
    from . import b3gpu
    from . import r1 as R1
    _CAP = cap = Capture(keep_gpu=True)

    def last_out(m, a, o):
        cap.hidden = (o[0] if isinstance(o, tuple) else o)[0]     # [M, hidden]
    h = model.model.layers[-1].register_forward_hook(last_out)
    try:
        forward(model, ids, past)
    finally:
        h.remove()
        _CAP = None
    if kv_from:                                           # this request's own rows only (contiguous slices)
        cap.k, cap.v = [x[0, kv_from:] for x in cap.k], [x[0, kv_from:] for x in cap.v]
    hidden = cap.hidden if hidden_patch is None else hidden_patch(cap.hidden)
    tensors = R1.gpu_tensors(ids if commit_ids is None else commit_ids, hidden, cap.k if kv else [], cap.v if kv else [])
    hs = b3gpu.Hasher(tensors, key, check)
    if stats is not None:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
    root, err = hs.digest()
    if stats is not None:
        e1.record()
        torch.cuda.synchronize()
        stats["hash_gpu_seconds"] = e0.elapsed_time(e1) / 1e3
    return root, err, sum(t.numel() * t.element_size() for t in tensors), hs


def serve_round1(model, ids, key, **kw):
    """The serving path and nothing else: one prefill with the round-one commitment (commit_round1).  No profiler
    (`kernels` is the replay's), no timing harness (`time_round1` is the benchmark's); the hasher, which holds the
    round's key/value rows, is released before returning."""
    st = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    root, err, nbytes, hs = commit_round1(model, ids, key, stats=st, **kw)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    del hs
    return {"root": root, "kernel_error_flag": err, "data_bytes": nbytes, "serve_seconds_once": seconds,
            "hash_gpu_seconds": st["hash_gpu_seconds"], "hash_gpu_bytes_per_second": nbytes / st["hash_gpu_seconds"]}


def last_hidden(model, ids, past=None):
    """Last-layer hidden states [M, hidden] of one prefill, left on the GPU."""
    out = {}
    h = model.model.layers[-1].register_forward_hook(
        lambda m, a, o: out.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0]))
    try:
        forward(model, ids, past)
    finally:
        h.remove()
    return out["h"]


def _keep_only(model, ids, past=None):
    """The prefill with the serving path's capture (references kept, no hash): isolates its cost."""
    global _CAP
    _CAP = cap = Capture(keep_gpu=True)
    h = model.model.layers[-1].register_forward_hook(
        lambda m, a, o: setattr(cap, "hidden", (o[0] if isinstance(o, tuple) else o)[0]))
    try:
        forward(model, ids, past)
    finally:
        h.remove()
        _CAP = None


def time_round1(model, ids, key, n=15, hash_repeats=20, commit_ids=None, kv=True, hidden_patch=None, past=None,
                kv_from=0):
    """Serving-path timings, interleaved in rotating order (n rounds; medians reported): plain prefill,
    prefill keeping the tensors, prefill + GPU commitment end to end; and the hash alone (CUDA events),
    before them, on the second commitment's tensors.  Also checks the bounds-checked kernel gives the same
    root.  One round's tensors are alive at a time (a second set of key/value rows does not fit beside
    Qwen3-32B at 16,000 tokens)."""
    kw = dict(commit_ids=commit_ids, kv=kv, hidden_patch=hidden_patch, past=past, kv_from=kv_from)
    root_chk, err_chk, nbytes, hs = commit_round1(model, ids, key, check=True, **kw)
    del hs                                                 # a hasher holds its round's key/value rows: one round's at a time
    root, err, _, hs = commit_round1(model, ids, key, **kw)
    for _ in range(3):                                     # the hash alone, before the next prefill
        hs.launch()
    e0, e1, ts = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), []
    for _ in range(hash_repeats):
        torch.cuda.synchronize()
        e0.record()
        hs.launch()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / 1e3)
    ts.sort()
    del hs
    roots = []
    fns = {"plain": lambda: forward(model, ids, past), "keep": lambda: _keep_only(model, ids, past),
           "serve": lambda: roots.append(commit_round1(model, ids, key, **kw)[0])}
    times = interleaved(fns, n)
    med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
    return {"root": root, "kernel_error_flag": err | err_chk, "bounds_checked_kernel_same_root": root_chk == root,
            "repeat_roots_identical": all(r == root for r in roots), "data_bytes": nbytes,
            "forward_seconds": med["plain"], "forward_keeping_tensors_seconds": med["keep"], "serve_seconds": med["serve"],
            "timing_rounds": n, "timings_seconds": times,
            "hash_gpu_seconds_median": ts[len(ts) // 2], "hash_gpu_seconds_min": ts[0],
            "hash_gpu_bytes_per_second": nbytes / ts[len(ts) // 2]}


def interleaved(fns, n):
    """Wall times of each function, n rounds in rotating order after one warm-up call each: {name: [seconds]}."""
    for f in fns.values():
        f()
    times, order = {k: [] for k in fns}, list(fns)
    for i in range(n):
        for k in order[i % len(order):] + order[:i % len(order)]:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fns[k]()
            torch.cuda.synchronize()
            times[k].append(time.perf_counter() - t0)
    return times


def kernels(model, ids, past=None):
    """Which CUDA kernels the prefill launches, per projection kind and for attention.  The emulator
    models single-K-walk GEMMs and FA2's standard kernel; split-K / split-KV are outside it."""
    from torch.profiler import ProfilerActivity, profile, record_function
    stack, hs = [], []

    def pre(kind):
        def hook(m, a):
            stack.append(record_function(f"lin#{kind}"))
            stack[-1].__enter__()
        return hook

    def post(m, a, o):
        stack.pop().__exit__(None, None, None)
    for name, m in model.named_modules():
        kind = name.split(".")[-1]
        if kind in LINEARS or kind == "lm_head":
            hs += [m.register_forward_pre_hook(pre(kind)), m.register_forward_hook(post)]
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        forward(model, ids, past)
    for h in hs:
        h.remove()
    short = lambda n: n.replace("void ", "").replace("cublasLt::", "").split("<")[0].split("(")[0]
    found = {}
    for fe in prof.events():
        if fe.device_type == torch.autograd.DeviceType.CPU and fe.name.startswith("lin#"):
            seen, names = set(), []

            def walk(e):
                if e.id not in seen:
                    seen.add(e.id)
                    names.extend(short(k.name) for k in e.kernels)
                for c in e.cpu_children:
                    walk(c)
            walk(fe)
            found.setdefault(fe.name[4:], set()).add("+".join(names))
    fa2 = sorted({short(e.name) for e in prof.events()
                  if e.device_type == torch.autograd.DeviceType.CUDA and "flash" in e.name})
    report = {k: sorted(v) for k, v in sorted(found.items())}
    report["fa2"] = fa2
    report["in_emulator_domain"] = not any("splitK" in n or "splitkv" in n for v in report.values() for n in v)
    return report
