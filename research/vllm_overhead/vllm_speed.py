"""vLLM's inference time for batches of B prompts of L tokens generating N tokens each: the denominator of round
one's relative cost in a production serving engine.  Offline engine (vllm.LLM), CUDA graphs on (vLLM's default),
prefix caching off and fresh random prompts every run, so no run reuses an earlier one's work; greedy, no
end-of-sequence stop, no detokenization.  Medians of --iters runs after one warm-up.  A configuration whose
keys and values do not all fit in vLLM's cache at once is skipped (it would measure queueing, not inference).

Runs in an environment with vLLM (see research/vllm_overhead/README.md), not the PoC's.

    python research/vllm_overhead/vllm_speed.py OUT.json MODEL [--revision REV] [--tp N] [--max-model-len 4096] [--iters 3]
           [--grid B:L:N ...]          (default grid: B 1, 8, 64, 256 x L 512, 2048 x N 1, 256)
"""
import argparse
import json
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("model")
    ap.add_argument("--revision", help="the model's revision (commit) in the Hugging Face cache")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--grid", nargs="*", default=[f"{b}:{l}:{n}" for b in (1, 8, 64, 256) for l in (512, 2048)
                                                   for n in (1, 256)])
    a = ap.parse_args()
    grid = [tuple(int(x) for x in g.split(":")) for g in a.grid]

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=a.model, revision=a.revision, tensor_parallel_size=a.tp, max_model_len=a.max_model_len, dtype="bfloat16",
              gpu_memory_utilization=a.gpu_memory_utilization, enable_prefix_caching=False, seed=0,
              max_num_seqs=max(b for b, _, _ in grid))
    cfg = llm.llm_engine.vllm_config
    blocks = cfg.cache_config.num_gpu_blocks
    kv_tokens = blocks * cfg.cache_config.block_size if blocks else None
    meta = {"model": a.model, "model_path": cfg.model_config.model, "tensor_parallel": a.tp, "vllm": vllm.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "max_model_len": a.max_model_len, "kv_cache_tokens": kv_tokens,
            "max_num_batched_tokens": cfg.scheduler_config.max_num_batched_tokens,
            "max_num_seqs": cfg.scheduler_config.max_num_seqs, "cuda_graph_mode": str(cfg.compilation_config.cudagraph_mode),
            "iters": a.iters}
    print(json.dumps(meta), flush=True)
    rng = np.random.default_rng(0)

    def run(B, L, N):
        prompts = [TokensPrompt(prompt_token_ids=rng.integers(1000, 100000, L).tolist()) for _ in range(B)]
        sp = SamplingParams(max_tokens=N, ignore_eos=True, temperature=0, detokenize=False)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        assert all(len(o.outputs[0].token_ids) == N for o in outs)
        return dt

    res = []
    for B, L, N in grid:
        rec = {"B": B, "L": L, "N": N}
        if kv_tokens is not None and B * (L + N) > kv_tokens:
            rec["skipped"] = f"{B * (L + N):,} tokens of keys and values, the cache holds {kv_tokens:,}"
        else:
            run(B, L, N)
            ts = [run(B, L, N) for _ in range(a.iters)]
            rec.update(seconds=sorted(ts)[len(ts) // 2], all_seconds=ts)
        res.append(rec)
        print(json.dumps(rec), flush=True)
        with open(a.out, "w") as f:
            json.dump({"meta": meta, "runs": res}, f, indent=1)


if __name__ == "__main__":
    main()
