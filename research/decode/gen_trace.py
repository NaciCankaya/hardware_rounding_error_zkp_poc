"""What HF transformers' greedy generate does per decode step (Qwen3-4B, attn_implementation=
"flash_attention_2", FlashAttention 2.8.3, left padding), from profiler traces.  Nothing is patched in the computation:
the model gets forward hooks that only open/close profiler ranges (one per forward call and per linear module), and
FA2's varlen entry is wrapped to copy its inputs and outputs to the CPU in one decode step.

    python gen_trace.py OUT_DIR select     ops from the logits to the next token id (B = 4, unequal lengths),
                                           and argmax vs numpy's first-index argmax on every step of a longer run
    python gen_trace.py OUT_DIR unequal    kernels of a decode step, B in {1, 4, 16, 32, 64}, unequal and
                                           equal prompt lengths; per projection, FA2 entry and grid; captures FA2
                                           varlen inputs/outputs (B = 32, 64) for fa2_varlen_check.py

Prompts: token ids of data/moby_dick.txt (the PoC's prompt text) at different offsets; unequal lengths drawn from
24 .. 700 tokens (seeded), left-padded with the pad token 151643, attention_mask 0 on the pads.
"""
import functools
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bits, env_info, gpu_guard, short, TMP  # noqa: E402

OUT, PHASE = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAD = 151643
GEMM_SURVEY = os.environ.get("GEMM_SURVEY", "")      # survey.py's OUT_DIR/gemm.json, for phase unequal
LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head")


def load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import is_flash_attn_2_available
    assert is_flash_attn_2_available()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=torch.bfloat16,
                                                 attn_implementation="flash_attention_2").cuda().eval()
    ids = tok(open(os.path.join(REPO, "data/moby_dick.txt"), encoding="utf-8").read()[:400000],
              return_tensors="pt")["input_ids"][0]
    return tok, model, ids


def prompts(all_ids, B, equal, seed):
    import torch
    rng = np.random.default_rng(seed)
    lens = [300] * B if equal else (rng.choice(np.arange(24, 701), B, replace=False).tolist() if B > 1 else [300])
    offs = rng.integers(0, len(all_ids) - 800, B)
    S = max(lens)
    inp = torch.full((B, S), PAD, dtype=torch.long)
    mask = torch.zeros((B, S), dtype=torch.long)
    for b in range(B):
        inp[b, S - lens[b]:] = all_ids[offs[b]:offs[b] + lens[b]]
        mask[b, S - lens[b]:] = 1
    return inp.cuda(), mask.cuda(), lens


def install_ranges(model):
    """Profiler ranges only: 'fwd#i' around each forward call, 'lin#<name>' around each linear module."""
    from torch.profiler import record_function
    st, hs, n = [], [], [0]

    def pre_f(m, a, kw=None):
        st.append(record_function(f"fwd#{n[0]}"))
        n[0] += 1
        st[-1].__enter__()

    def post(m, a, o, *x):
        st.pop().__exit__(None, None, None)
    hs.append(model.register_forward_pre_hook(pre_f, with_kwargs=True))
    hs.append(model.register_forward_hook(post, with_kwargs=True))
    for name, mod in model.named_modules():
        kind = name.split(".")[-1]
        if kind in LINEARS:
            def pre_l(m, a, kind=kind):
                st.append(record_function(f"lin#{kind}"))
                st[-1].__enter__()
            hs += [mod.register_forward_pre_hook(pre_l), mod.register_forward_hook(lambda m, a, o: post(m, a, o))]
    return hs


def profiled(fn, record_shapes=False):
    import torch
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=record_shapes) as prof:
        res = fn()
        torch.cuda.synchronize()
    path = os.path.join(TMP, f"trace_{os.getpid()}_{time.time_ns()}.json")
    prof.export_chrome_trace(path)
    ev = json.load(open(path))["traceEvents"]
    os.remove(path)
    return ev, res


class Trace:
    """Kernels with their launch time (from the runtime call with the same correlation id), annotations, cpu ops."""

    def __init__(self, ev):
        self.ann = [e for e in ev if e.get("cat") == "user_annotation"]
        self.ops = [e for e in ev if e.get("cat") == "cpu_op"]
        rt = {e["args"]["correlation"]: e for e in ev if e.get("cat") in ("cuda_runtime", "cuda_driver")
              and "correlation" in e.get("args", {})}     # cuBLAS nvjet kernels are launched through the driver API
        self.kern = []
        for e in ev:
            if e.get("cat") == "kernel":
                r = rt.get(e["args"].get("correlation"))
                self.kern.append({"name": e["name"], "short": short(e["name"]), "grid": e["args"].get("grid"),
                                  "block": e["args"].get("block"), "launch_ts": r["ts"] if r else None, "ts": e["ts"]})
        self.kern.sort(key=lambda k: k["ts"])

    def fwd(self, i):
        """The i-th forward call in this trace (0: prefill)."""
        a = sorted((x for x in self.ann if x["name"].startswith("fwd#")), key=lambda x: x["ts"])
        return a[i] if i < len(a) else None

    @staticmethod
    def inside(t, a):
        return t is not None and a["ts"] <= t <= a["ts"] + a["dur"]

    def kernels_in(self, a):
        return [k for k in self.kern if self.inside(k["launch_ts"], a)]

    def per_linear(self, a):
        """{linear name: set of '+'-joined kernel sequences} inside annotation a."""
        res = {}
        for x in self.ann:
            if x["name"].startswith("lin#") and a["ts"] <= x["ts"] and x["ts"] + x["dur"] <= a["ts"] + a["dur"]:
                res.setdefault(x["name"][4:], set()).add("+".join(k["short"] for k in self.kernels_in(x)))
        return {k: sorted(v) for k, v in res.items()}

    def top_ops_between(self, t0, t1):
        """Top-level cpu ops in (t0, t1), each with dims, dtypes and the kernels launched inside it."""
        ops = sorted((o for o in self.ops if t0 < o["ts"] and o["ts"] + o["dur"] < t1), key=lambda o: (o["ts"], -o["dur"]))
        top, end = [], -1
        for o in ops:
            if o["ts"] >= end:
                top.append(o)
                end = o["ts"] + o["dur"]
        out = []
        for o in top:
            ks = self.kernels_in(o)
            out.append({"op": o["name"], "dims": o["args"].get("Input Dims"), "types": o["args"].get("Input type"),
                        "concrete": o["args"].get("Concrete Inputs"),
                        "kernels": [k["name"] for k in ks], "grids": [k["grid"] for k in ks]})
        return out


def phase_select():
    import torch
    import transformers.generation.utils as gu
    tok, model, all_ids = load()
    gen_cfg = model.generation_config
    seen = {}
    orig_call = gu.LogitsProcessorList.__call__

    def lp_call(self, input_ids, scores, **kw):          # records the list; same call
        seen["processors"] = [type(p).__name__ for p in self]
        seen["scores_dtype"] = str(scores.dtype)
        return orig_call(self, input_ids, scores, **kw)
    gu.LogitsProcessorList.__call__ = lp_call
    inp, mask, lens = prompts(all_ids, 4, False, 11)
    hs = install_ranges(model)
    with torch.no_grad():
        model.generate(inp, attention_mask=mask, do_sample=False, max_new_tokens=2, pad_token_id=PAD)    # warm-up
        ev, out = profiled(lambda: model.generate(inp, attention_mask=mask, do_sample=False, max_new_tokens=4,
                                                  pad_token_id=PAD), record_shapes=True)
    for h in hs:
        h.remove()
    T = Trace(ev)
    steps = []
    for i in range(1, 4):                                  # between forward i (decode) and forward i + 1
        a, b = T.fwd(i), T.fwd(i + 1)
        t1 = b["ts"] if b else max(o["ts"] + o["dur"] for o in T.ops)
        steps.append({"after_forward": i, "ops": T.top_ops_between(a["ts"] + a["dur"], t1)})
    lm = [o for o in T.ops if o["name"] == "aten::linear" and T.inside(o["ts"], T.fwd(2))
          and [151936, 2560] in (o["args"].get("Input Dims") or [])]
    # A longer greedy run: argmax vs numpy's first-index argmax on every step's float32 logits, and ties at the top.
    inp, mask, lens2 = prompts(all_ids, 64, False, 12)
    with torch.no_grad():
        g = model.generate(inp, attention_mask=mask, do_sample=False, max_new_tokens=64, pad_token_id=PAD,
                           output_logits=True, return_dict_in_generate=True)
    seqs = g.sequences[:, inp.shape[1]:].cpu().numpy()
    n, agree, ties, ex, finished = 0, 0, 0, [], 0
    for t, lg in enumerate(g.logits):
        x = lg.cpu().numpy()                                 # float32 [B, V], as argmax saw it
        for b in range(x.shape[0]):
            if np.isin(seqs[b, :t], (151645, 151643)).any():
                finished += 1                                 # after EOS: HF writes the pad id instead
                continue
            n += 1
            mx = x[b].max()
            top = np.flatnonzero(x[b] == mx)
            agree += int(np.argmax(x[b]) == seqs[b, t])
            if top.size > 1:
                ties += 1
                if len(ex) < 5:
                    ex.append({"step": t, "b": b, "tied_ids": top[:5].tolist(), "chosen": int(seqs[b, t]),
                               "value": float(mx)})
    is_bf16 = all(((lg.cpu().numpy().view(np.uint32) & 0xFFFF) == 0).all() for lg in g.logits)
    # Tie rule on the GPU, directly: torch.argmax over float32 rows with planted ties and NaNs.
    V = 151936
    tie_tests = {}
    for name, pos in (("tie_2", [100000, 7]), ("tie_3", [150000, 70000, 3]), ("tie_last_first", [V - 1, 0])):
        x = torch.randn(8, V, device="cuda")
        x[:, pos] = 50.0
        tie_tests[name] = {"planted": pos, "argmax": torch.argmax(x, dim=-1).tolist()}
    x = torch.randn(8, V, device="cuda")
    x[:, 9000] = float("nan")
    x[:, 5] = float("inf")
    tie_tests["nan_vs_inf"] = {"nan_at": 9000, "inf_at": 5, "argmax": torch.argmax(x, dim=-1).tolist()}
    x = torch.zeros(4, V, device="cuda")
    x[:, 10] = -0.0
    tie_tests["all_zero_with_neg_zero"] = {"argmax": torch.argmax(x, dim=-1).tolist()}
    res = {"env": env_info(), "generation_config": gen_cfg.to_dict(), "logits_processor": seen, "lens": lens,
           "lm_head_ops_in_decode_forward": [{"dims": o["args"].get("Input Dims"), "types": o["args"].get("Input type")}
                                             for o in lm],
           "steps": steps,
           "greedy_64x64": {"compared": n, "argmax_first_index_agrees": agree, "rows_with_tie_at_max": ties,
                            "skipped_after_eos": finished, "logits_are_bf16_values": bool(is_bf16), "tie_examples": ex},
           "gpu_argmax_tests": tie_tests}
    json.dump(res, open(os.path.join(OUT, "select.json"), "w"), indent=1, default=str)
    print(json.dumps(res["greedy_64x64"]), json.dumps(seen), json.dumps(tie_tests)[:600], flush=True)


def phase_unequal():
    import torch
    import flash_attn
    import transformers.modeling_flash_attention_utils as mfu
    survey = {(r["op"], r["M"]): r["kernels"] for r in json.load(open(GEMM_SURVEY))["rows"]}
    cap = {"on": False, "calls": [], "fn_calls": 0}
    orig_varlen, orig_func = flash_attn.flash_attn_varlen_func, flash_attn.flash_attn_func

    @functools.wraps(orig_varlen)                      # HF inspects the signature for supported kwargs
    def varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *a, **kw):
        out = orig_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *a, **kw)
        if cap["on"] and len(cap["calls"]) in cap["layers"]:
            o = out[0] if isinstance(out, tuple) else out
            cap["calls"].append({"q": bits(q), "k": bits(k), "v": bits(v), "cu_q": cu_seqlens_q.cpu().numpy(),
                                 "cu_k": cu_seqlens_k.cpu().numpy(), "max_q": int(max_seqlen_q), "max_k": int(max_seqlen_k),
                                 "kw": {x: (y if isinstance(y, (int, float, bool, tuple, type(None))) else str(y))
                                        for x, y in kw.items()}, "out": bits(o)})
        elif cap["on"]:
            cap["calls"].append(None)
        return out

    @functools.wraps(orig_func)
    def func(*a, **kw):
        cap["fn_calls"] += 1
        return orig_func(*a, **kw)
    flash_attn.flash_attn_varlen_func, flash_attn.flash_attn_func = varlen, func     # before HF's lazy import
    tok, model, all_ids = load()
    if mfu._flash_varlen_fn is not None and mfu._flash_varlen_fn is not varlen:   # imported at load time: rewire
        print("rewiring HF's preloaded flash functions", flush=True)
        mfu._flash_varlen_fn, mfu._flash_fn = varlen, func
    hs = install_ranges(model)
    rows = []
    for B in (1, 4, 16, 32, 64):
        for equal in (False, True):
            if B == 1 and equal:
                continue
            inp, mask, lens = prompts(all_ids, B, equal, 100 + B)
            with torch.no_grad():
                model.generate(inp, attention_mask=mask, do_sample=False, max_new_tokens=2, pad_token_id=PAD)
                ev, g = profiled(lambda: model.generate(inp, attention_mask=mask, do_sample=False, max_new_tokens=4,
                                                        pad_token_id=PAD), record_shapes=True)
            T = Trace(ev)
            a = T.fwd(2)                                      # the second decode step
            ks = T.kernels_in(a)
            fa = [k for k in ks if "flash" in k["name"]]
            fa_ops = sorted({o["name"] for o in T.ops if T.inside(o["ts"], a) and "flash" in o["name"].lower()})
            per = T.per_linear(a)
            agree = {op: (per.get(op) == ["+".join(survey[(op, B)])]) for op in LINEARS if (op, B) in survey}
            ctx = [l + 2 for l in lens]                       # keys at the second decode step: prompt + 2 tokens
            row = {"B": B, "equal": equal, "prompt_lens": lens, "context_at_step": ctx,
                   "fa2_ops": fa_ops, "fa2_kernels": sorted({k["short"] for k in fa}),
                   "fa2_kernel_full": sorted({k["name"] for k in fa}),
                   "fa2_grids": sorted({json.dumps([k["short"], k["grid"]]) for k in fa}),
                   "per_linear": per, "gemm_same_as_survey": agree,
                   "all_kernels_count": len(ks),
                   "kernel_multiset": sorted({k["short"]: sum(1 for x in ks if x["short"] == k["short"]) for k in ks}.items()),
                   "step_ops": sorted({o["name"] for o in T.ops if T.inside(o["ts"], a)})}
            rows.append(row)
            print(f"B={B} equal={equal}: fa2 ops {fa_ops} kernels {row['fa2_grids']} gemm agrees "
                  f"{all(agree.values())} ({len(agree)} linears) kernels {len(ks)}", flush=True)
            gpu_guard()
            if B in (32, 64) and not equal:
                # Capture FA2 varlen in/out of the 2nd decode step, layers 0, 18, 35 (calls are in layer order).
                cap.update(on=False, calls=[], layers={0, 18, 35})
                n_fwd = [0]

                def pre(m, a_, kw=None):
                    n_fwd[0] += 1
                    cap["on"] = n_fwd[0] == 3              # forward 0: prefill, 1: decode 1, 2: decode 2
                    cap["calls"] = [] if cap["on"] else cap["calls"]
                h = model.register_forward_pre_hook(pre, with_kwargs=True)
                saved = {}

                def post(m, a_, o, *x):
                    if cap["on"]:
                        saved["calls"] = list(cap["calls"])
                    cap["on"] = False
                h2 = model.register_forward_hook(post, with_kwargs=True)
                with torch.no_grad():
                    model.generate(inp, attention_mask=mask, do_sample=False, max_new_tokens=4, pad_token_id=PAD)
                h.remove()
                h2.remove()
                calls = {l: c for l, c in enumerate(saved["calls"]) if c is not None}
                pickle.dump({"B": B, "lens": lens, "layers": calls}, open(os.path.join(OUT, f"varlen_B{B}.pkl"), "wb"))
                print(f"  captured layers {sorted(calls)} of {len(saved['calls'])} varlen calls", flush=True)
            del inp, mask
            torch.cuda.empty_cache()
    for h in hs:
        h.remove()
    # Extra kernels padding adds: unequal minus equal at the same B.
    for r in rows:
        if not r["equal"]:
            e = next((x for x in rows if x["B"] == r["B"] and x["equal"]), None)
            if e:
                ce, cu = dict(e["kernel_multiset"]), dict(r["kernel_multiset"])
                r["extra_vs_equal"] = {k: cu.get(k, 0) - ce.get(k, 0) for k in sorted(set(ce) | set(cu))
                                       if cu.get(k, 0) != ce.get(k, 0)}
                r["ops_only_unequal"] = sorted(set(r["step_ops"]) - set(e["step_ops"]))
                r["ops_only_equal"] = sorted(set(e["step_ops"]) - set(r["step_ops"]))
    json.dump({"env": env_info(), "rows": rows}, open(os.path.join(OUT, "unequal.json"), "w"), indent=1, default=str)
    print("done", flush=True)


if __name__ == "__main__":
    print(json.dumps({"guard": gpu_guard()}), flush=True)
    {"select": phase_select, "unequal": phase_unequal}[PHASE]()
