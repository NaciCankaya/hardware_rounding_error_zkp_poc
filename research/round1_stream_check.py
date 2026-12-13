"""Round one hashed as it is produced (poc/b3gpu.Stream) against the earlier path (every tensor kept, then the bulk
hasher over them), on Qwen3-4B: the same roots, and the extra peak GPU memory each adds to inference.

Prefill (poc/gpu.commit_round1): 385 to 16,000 tokens; key/value rows in round one or not; a request reading an
earlier request's cache (kv_from); the dishonest prover's hidden-state patch; device-checked kernels.  Decode
(poc/decode_gpu.serve): peak over the full generate, including hidden outputs and the batched hash.

Extra peak: max_memory_allocated during the call minus at entry, less the same for plain inference.

    python research/round1_stream_check.py OUT.json      (one GPU; POC_WEIGHTS / HF cache for Qwen/Qwen3-4B)
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poc import b3gpu, decode_gpu as DG, gpu as G, r1 as R1  # noqa: E402

KEY = bytes(range(32))


class _Keep(G.R1Stream):
    """The earlier serving path's capture: references to FlashAttention's key and value inputs, kept."""

    def __init__(self):
        self.k, self.v, self.layer = [], [], 0

    def kv_rows(self, k, v):
        self.k.append(k)
        self.v.append(v)
        self.layer += 1


def old_prefill(model, ids, key, commit_ids=None, kv=True, hidden_patch=None, past=None, kv_from=0, check=False):
    cap = _Keep()
    out = {}
    h = model.model.layers[-1].register_forward_hook(
        lambda m, a, o: out.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0]))
    capture_token = G._CAP.set(cap)
    try:
        G.forward(model, ids, past)
    finally:
        h.remove()
        G._CAP.reset(capture_token)
    hid = out["h"] if hidden_patch is None else hidden_patch(out["h"])
    cids = ids if commit_ids is None else commit_ids
    M = ids.shape[-1]
    tok = torch.zeros(R1.tokens_padded(M), dtype=torch.int32, device="cuda")
    tok[:M] = cids.reshape(-1).to(torch.int32)
    ts = [tok, hid.contiguous()]
    if kv:
        for k, v in zip(cap.k, cap.v):
            ts += [k[0, kv_from:], v[0, kv_from:]]
    return b3gpu.Hasher(ts, key, check).digest()[0]


def old_decode(model, g, hidden, b, pad, key):
    hid = torch.cat([hidden[0][b, pad:]] + [x[b] for x in hidden[1:]]).contiguous()
    ids = g.sequences[b, pad:]
    tok = torch.zeros(R1.tokens_padded(ids.shape[0]), dtype=torch.int32, device="cuda")
    tok[:ids.shape[0]] = ids.to(torch.int32)
    ts = [tok, hid]
    for layer in g.past_key_values.layers:
        ts += [layer.keys[b, :, pad:].transpose(0, 1).contiguous(), layer.values[b, :, pad:].transpose(0, 1).contiguous()]
    return b3gpu.Hasher(ts, key, check=False).digest()[0]


def peak(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    a0 = torch.cuda.memory_allocated()
    r = fn()
    torch.cuda.synchronize()
    return r, (torch.cuda.max_memory_allocated() - a0) / 2 ** 20


def main(out):
    gen = torch.Generator().manual_seed(0)
    ids_of = lambda n: torch.randint(1000, 100000, (1, n), generator=gen).cuda()
    res = {"prefill": [], "decode": []}

    def record(kind, case, new, old, mem=None):
        r = {"case": case, "same_root": new == old, **(mem or {})}
        res[kind].append(r)
        print(kind, json.dumps(r), flush=True)

    tok, model = DG.load("Qwen/Qwen3-4B")
    pad_id = tok.pad_token_id
    for lens, new in (((520,), 24), ((520, 962, 1379, 1851), 24), ((63, 64), 2), ((16000,), 4)):
        P = max(lens)
        ids = torch.full((len(lens), P), pad_id, dtype=torch.long)
        mask = torch.zeros((len(lens), P), dtype=torch.long)
        for b, p in enumerate(lens):
            ids[b, P - p:] = torch.randint(1000, 100000, (p,), generator=gen)
            mask[b, P - p:] = 1
        ids, mask = ids.cuda(), mask.cuda()
        keys = [bytes([b]) * 32 for b in range(len(lens))]

        def plain():
            DG._generate(model, ids, mask, new, pad_id)

        def gathered():
            hidden = []
            h = model.model.layers[-1].register_forward_hook(lambda m, a, o: hidden.append(o[0] if isinstance(o, tuple) else o))
            try:
                g = DG._generate(model, ids, mask, new, pad_id)
            finally:
                h.remove()
            return [old_decode(model, g, hidden, b, P - p, keys[b]) for b, p in enumerate(lens)]

        plain()                          # warm up the model before measuring peak allocations
        _, m_plain = peak(plain)
        old, m_old = peak(gathered)
        batch, m_new = peak(lambda: DG.serve(model, ids, mask, new, keys, pad_id))
        seqs = batch["sequences"]
        record("decode", f"prompts {list(lens)}, {new} new tokens", [s["root"] for s in seqs], old,
               {"error_flag": max(s["kernel_error_flag"] for s in seqs), "bytes": batch["data_bytes"],
                "plain_peak_mib": round(m_plain, 2), "extra_mib_gathered_then_hashed": round(m_old - m_plain, 2),
                "extra_mib_streamed": round(m_new - m_plain, 2)})
    del model
    torch.cuda.empty_cache()
    tok, model = G.load("Qwen/Qwen3-4B")
    for M in (385, 500, 4096, 16000):
        ids = ids_of(M)
        old, m_old = peak(lambda: old_prefill(model, ids, KEY))
        (new, err, _), m_new = peak(lambda: G.commit_round1(model, ids, KEY))
        _, m_plain = peak(lambda: G.forward(model, ids))
        record("prefill", f"{M} tokens", new, old, {"error_flag": err, "plain_peak_mib": round(m_plain, 2),
               "extra_mib_kept_then_hashed": round(m_old - m_plain, 2), "extra_mib_streamed": round(m_new - m_plain, 2)})
    ids = ids_of(500)
    record("prefill", "500 tokens, without key/value rows", G.commit_round1(model, ids, KEY, kv=False)[0],
           old_prefill(model, ids, KEY, kv=False))
    record("prefill", "500 tokens, device-checked kernels", G.commit_round1(model, ids, KEY, check=True)[0],
           old_prefill(model, ids, KEY, check=True))
    other = ids_of(500)
    patch = lambda h: torch.cat([h[:100] * 0, h[100:]])
    record("prefill", "500 tokens, other ids committed and the hidden states patched",
           G.commit_round1(model, ids, KEY, commit_ids=other, hidden_patch=patch)[0],
           old_prefill(model, ids, KEY, commit_ids=other, hidden_patch=patch))
    for C, M in ((512, 500), (8000, 500)):
        past = G.prefill_cache(model, ids_of(C))
        ids = ids_of(M)
        old, m_old = peak(lambda: old_prefill(model, ids, KEY, past=past, kv_from=C))
        (new, err, _), m_new = peak(lambda: G.commit_round1(model, ids, KEY, past=past, kv_from=C))
        _, m_plain = peak(lambda: G.forward(model, ids, past))
        record("prefill", f"{M} tokens after a context of {C}", new, old, {"error_flag": err,
               "plain_peak_mib": round(m_plain, 2), "extra_mib_kept_then_hashed": round(m_old - m_plain, 2),
               "extra_mib_streamed": round(m_new - m_plain, 2)})
        del past

    res["all_same"] = all(r["same_root"] and not r.get("error_flag") for k in ("prefill", "decode") for r in res[k])
    json.dump(res, open(out, "w"), indent=1)
    print("ALL SAME:", res["all_same"])


if __name__ == "__main__":
    main(sys.argv[1])
