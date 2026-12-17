"""GPU side of the prover: stock HuggingFace Qwen3 prefill with FlashAttention-2, and hooks that
read what the commitments need (round one hashes it on the GPU as it is produced, R1Stream; the
replay copies out the challenged rows).  Nothing here changes the computation: every hook only reads,
except the optional `cheat`, which is the PoC's dishonest prover."""
from contextvars import ContextVar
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
_CAP = ContextVar("poc_capture", default=None)


def _bits(t):
    return t.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


class Capture:
    """rows=None: round-one data only (hidden states, keys, values of every token).
    rows=[t, ...]: additionally every interior tensor's rows at those token positions."""

    def __init__(self, rows=None):
        self.rows = None if rows is None else torch.as_tensor(list(rows), device="cuda")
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
    cap = _CAP.get()
    if isinstance(cap, R1Stream):
        cap.kv_rows(k, v)                                # the serving path: hashed here, the tensors FA2 read
    elif cap is not None:
        cap.k.append(_bits(k[0]))                        # [M, kv_heads, D]: FA2's key rows
        cap.v.append(_bits(v[0]))
        cap.add("q_rope", q[0])
        cap.add("fa2_out", out[0])
    return out, None


def prepare_fa2():
    """Expose the bundled metadata for the FlashAttention source build before Transformers scans packages."""
    import importlib.metadata
    import importlib.util
    import sys
    try:
        importlib.metadata.version("flash_attn")
    except importlib.metadata.PackageNotFoundError:
        if importlib.util.find_spec("flash_attn") is None:
            return
        sys.path.append(os.path.join(os.path.dirname(__file__), "fa2_meta"))
        importlib.invalidate_caches()
        # A worker may already have loaded Transformers, e.g. for its tokenizer.
        utils = sys.modules.get("transformers.utils.import_utils")
        mapping = getattr(utils, "PACKAGE_DISTRIBUTION_MAPPING", None)
        if mapping is not None:
            mapping["flash_attn"] = ["flash-attn"]
            utils.is_flash_attn_2_available.cache_clear()


def load(model_name):
    prepare_fa2()
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    AttentionInterface.register(ATTN, _fa2_attention)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation=ATTN).to("cuda").eval()
    from . import b3gpu
    b3gpu.ext()                                          # the hasher's module, loaded with the model as a server would
    return tok, model


def tokenize(tok, text_file, offset, seq_len):
    with open(text_file, encoding="utf-8") as f:
        ids = tok(f.read()[offset:], return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"]
    assert ids.shape[1] == seq_len, f"text has only {ids.shape[1]} tokens"
    return ids.to("cuda")


def forward(model, ids, past=None, keep_cache=False, grow=False):
    """One prefill.  past: a KV cache of earlier tokens (DynamicCache); the new tokens attend to it, and
    the cache is cropped back afterwards so it can be reused, or keeps the new rows (grow: the next chunk
    of a request prefilled in chunks).  keep_cache (no past): return this prefill's cache, for a later
    request or chunk that reads it."""
    kept = None
    with torch.no_grad():
        if past is None:
            out = model(ids, use_cache=keep_cache)
            kept = out.past_key_values if keep_cache else None
        else:
            C = past.get_seq_length()
            model(ids, past_key_values=past, use_cache=True)
            if not grow:
                past.crop(C)
    torch.cuda.synchronize()
    return kept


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
    cap = Capture(rows)
    hs = _install(model, cap, cheat)
    capture_token = _CAP.set(cap)
    try:
        forward(model, ids, past)
    finally:
        for h in hs:
            h.remove()
        _CAP.reset(capture_token)
    r1 = {"tokens": ids[0].cpu().numpy().astype(np.uint32), "hidden": cap.hidden,
          "k": np.stack(cap.k), "v": np.stack(cap.v)}                         # k, v: [L, M, kv_heads, D]
    rope = {"cos": cap.cos, "sin": cap.sin}                                    # [M, D] each
    rowdata = {}
    for name, parts in cap.rowdata.items():                                    # [T, ...] or [L, T, ...] -> token first
        rowdata[name] = parts[0] if len(parts) == 1 else np.stack(parts, 1)
    return r1, rope, rowdata


R1_FLUSH_BYTES = 64 << 20


class R1Stream:
    """Round one hashed as the prefill produces it (poc/r1.py's message, keyed BLAKE3 on the GPU, poc/b3gpu.Stream).
    Key and value rows are hashed by groups of consecutive layers, each group once its last layer's attention has run:
    as many layers as fit in flush_bytes (R1_FLUSH_BYTES; at least one).  A launch costs about the same at any size, so
    a prompt of up to about 450 tokens (Qwen3-4B) is one launch at the end (token ids, hidden states and every layer's
    rows, in message order), 500 tokens three, and from about 16,000 tokens every layer is its own.  At most flush_bytes
    plus one layer's key/value storage is kept beyond the forward's own tensors; a layer counts all the rows
    FlashAttention read, an earlier request's context included, since our rows are a view of them.  The grouping
    depends only on the shapes, so every launch's first chunk is known up front."""

    def __init__(self, d, M, key, kv=True, kv_from=0, n_tokens=None, check=False, timing=False, flush_bytes=None):
        from . import b3gpu
        from . import r1 as R1
        off, size = R1.segments(d, M, kv, n_tokens)
        assert size % 1024 == 0 and all(o % 1024 == 0 for o in off.values()), off
        self.off = {k: o // 1024 for k, o in off.items()}
        layer_bytes = 2 * 2 * d.kv_dim * (kv_from + M)    # what a held layer keeps alive: our rows are a view of all
        flush_bytes = R1_FLUSH_BYTES if flush_bytes is None else flush_bytes
        self.per = max(1, min(flush_bytes // layer_bytes, (b3gpu.MAXP - 2) // 2)) if kv else d.layers
        self.one = not kv or self.per >= d.layers           # the whole message in one launch, at the end
        starts = [0] if self.one else [0] + [self.off[f"K/{l}"] for l in range(0, d.layers, self.per)]
        self.stream = b3gpu.Stream(size // 1024, key, starts, check, timing)
        self.kv, self.kv_from, self.layer, self.nbytes, self.layers = kv, kv_from, 0, size, d.layers
        self.pending = []

    def kv_rows(self, k, v):                              # [1, S, kv_heads, D], contiguous: rows kv_from.. are ours
        if self.kv:
            self.pending += [k[0, self.kv_from:], v[0, self.kv_from:]]
            if not self.one and ((self.layer + 1) % self.per == 0 or self.layer + 1 == self.layers):
                self.stream.add(self.off[f"K/{self.layer + 1 - len(self.pending) // 2}"], *self.pending)
                self.pending = []
        self.layer += 1

    def head(self, tok, hidden):                          # token ids and hidden states, after the last layer
        self.stream.add(0, tok, hidden, *self.pending)
        self.pending = []


def r1_dims(model):
    """The round-one layout's dimensions from the model's config."""
    from . import slices as S
    c = model.config
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return S.Dims(layers=c.num_hidden_layers, hidden=c.hidden_size, ffn=c.intermediate_size, heads=c.num_attention_heads,
                  kv_heads=c.num_key_value_heads, head_dim=head_dim, vocab=c.vocab_size, eps=c.rms_norm_eps,
                  tied=bool(c.tie_word_embeddings))


def commit_round1(model, ids, key, check=False, commit_ids=None, kv=True, hidden_patch=None, past=None, kv_from=0,
                  stats=None, keep_cache=None, grow=False):
    """The serving path: one prefill hashing the round-one message as it is produced (R1Stream).  kv=False: the
    variant without key/value rows in round one.  hidden_patch: a dishonest prover's edit of the committed hidden
    states (a function of the GPU tensor).  past: KV cache of a context committed by an earlier request; kv_from: first
    position whose key/value rows this request commits.  stats: a dict that gets the hash kernels' GPU time, summed
    over their launches (CUDA events around each).  keep_cache: a dict that gets this prefill's KV cache ("past"), as
    a server keeps it for a later request.  grow: past keeps this prefill's rows (`forward`), for the next chunk of a
    request prefilled in chunks.  Returns (root hex, kernel error flag, message bytes)."""
    from . import r1 as R1
    cids = ids if commit_ids is None else commit_ids
    M = ids.shape[-1]
    assert cids.shape[-1] == M, (cids.shape, ids.shape)
    cap = R1Stream(r1_dims(model), M, key, kv, kv_from, check=check, timing=stats is not None)
    tok = torch.zeros(R1.tokens_padded(M), dtype=torch.int32, device=ids.device)
    tok[:M] = cids.reshape(-1).to(torch.int32)

    def last_out(m, a, o):
        if _CAP.get() is not cap:
            return
        h = (o[0] if isinstance(o, tuple) else o)[0]      # [M, hidden]
        cap.head(tok, (h if hidden_patch is None else hidden_patch(h)).contiguous())
    h = model.model.layers[-1].register_forward_hook(last_out)
    capture_token = _CAP.set(cap)
    try:
        kept = forward(model, ids, past, keep_cache=keep_cache is not None, grow=grow)
    finally:
        h.remove()
        _CAP.reset(capture_token)
    if keep_cache is not None:
        keep_cache["past"] = kept
    assert cap.layer == model.config.num_hidden_layers, cap.layer
    root, err = cap.stream.digest()
    if stats is not None:
        stats["hash_gpu_seconds"] = cap.stream.gpu_seconds()
    return root, err, cap.nbytes


def serve_round1(model, ids, key, **kw):
    """The serving path and nothing else: one prefill with the round-one commitment (commit_round1).  No profiler
    (`kernels` is the replay's), no timing harness (`time_round1` is the benchmark's); CUDA events around the hash
    kernels give their GPU time."""
    st = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    root, err, nbytes = commit_round1(model, ids, key, stats=st, **kw)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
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


def time_round1(model, ids, key, n=15, hash_repeats=5, commit_ids=None, kv=True, hidden_patch=None, past=None,
                kv_from=0, keep_cache=False):
    """Serving-path timings, interleaved in rotating order (n rounds; medians reported): plain prefill and prefill +
    round one end to end, as served (commit_round1 without CUDA events, which would time themselves too).  The hash
    kernels' own GPU time (CUDA events around each launch, summed) from hash_repeats more committed prefills.  Also
    checks the device-checked kernels give the same root."""
    kw = dict(commit_ids=commit_ids, kv=kv, hidden_patch=hidden_patch, past=past, kv_from=kv_from)
    root_chk, err, nbytes = commit_round1(model, ids, key, check=True, keep_cache={} if keep_cache else None, **kw)
    roots = []

    def request():
        nonlocal err
        rec = serve_round1(model, ids, key, keep_cache={} if keep_cache else None, **kw)
        err |= rec["kernel_error_flag"]
        roots.append(rec["root"])
        return rec["hash_gpu_seconds"]

    def served():
        nonlocal err
        root, e, _ = commit_round1(model, ids, key, keep_cache={} if keep_cache else None, **kw)
        err |= e
        roots.append(root)

    ts = sorted(request() for _ in range(hash_repeats))
    fns = {"plain": lambda: forward(model, ids, past, keep_cache=keep_cache), "serve": served}
    times = interleaved(fns, n)
    med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
    root = roots[0]
    return {"root": root, "kernel_error_flag": err, "bounds_checked_kernel_same_root": root_chk == root,
            "repeat_roots_identical": all(r == root for r in roots), "data_bytes": nbytes,
            "forward_seconds": med["plain"], "serve_seconds": med["serve"], "timing_rounds": n, "timings_seconds": times,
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
