"""The decode column's elements (poc/decode_column.py) against a real generate: every kind of element's relation,
recomputed from the leaves it reads, must give the leaf it writes, on values the H100 computed (decode_demo.py's
capture), with FlashAttention's interiors from the emulator as round two commits them.

    python research/decode/column_check.py DEMO_DIR [per_family]     (CPU; DEMO_DIR: decode_demo.py's gpu.pkl)

Per captured column: the interiors of a few (layer, head) rows (their outputs must be the GPU's), then for every
element kind a sample of elements across layers 0, 17 and 35 (all of a sampled head row's split ends, weights and
combine).  Prints mismatches per kind; all must be 0.
"""
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from poc import decode_column as DCOL  # noqa: E402
from poc import slices as S  # noqa: E402
from poc.emu import Emulator  # noqa: E402
from poc.weights import Checkpoint  # noqa: E402

R2_NAME = {"rms1": "in_norm", "q_proj": "q", "k_proj": "k", "q_norm": "q_norm", "k_norm": "k_norm", "q_rope": "q_rope",
           "fa2_out": "attn", "o_proj": "o", "res1": "res1", "rms2": "post_norm", "gate": "gate", "up": "up",
           "silu": "silu", "mul": "mul", "down": "down", "res2": "res2"}
LAYERS, HEADS = (0, 17, 35), (0, 13, 31)


def views(col, cap, kv, tokens, ck, E):
    """getter(tree, group, start, count) -> leaves as the openings give them; and the interiors computed."""
    d = col.d
    K, V = kv
    fa2 = {}
    for l in LAYERS:
        for h in HEADS:
            g = h // (d.heads // d.kv_heads)
            q = cap["q_rope"][l].reshape(d.heads, d.head_dim)[h]
            k, v = K[l, :col.m, g], V[l, :col.m, g]
            if col.sp is None:
                r = S.fa2_row(E, q, k, v, col.c)
            else:
                r = DCOL.split_row_interiors(E, q, k, v, col.c, col.scale, col.sp)
            assert np.array_equal(r["out"], cap["attn"][l].reshape(d.heads, d.head_dim)[h]), ("interiors' output", l, h)
            fa2[(l, h)] = r

    def r2(group):
        if group in ("embed", "final_norm", "logits"):
            return cap[group]
        l, rest = group[1:].split("/", 1)
        l = int(l)
        if rest.startswith("fa2/"):
            _, h, kind = rest.split("/")
            return fa2[(l, int(h))][kind]
        return cap[R2_NAME[rest]][l]

    def get(tree, group, start, count):
        n, dt, size = col.groups[tree][group]
        if tree == "W":
            a = ck.group(group)
            a = a[start:start + count] if a.ndim == 2 and a.shape[0] == n and n > 1 else a
        elif tree == "R1":
            if group == "tokens":
                a = np.asarray(tokens, np.uint32)[start:start + count]
            elif group == "hidden":
                assert start == col.i and count == 1
                a = cap["res2"][d.layers - 1]
            else:
                kind, l, g = group.split("/")
                a = (K if kind == "k" else V)[int(l), start:start + count, int(g)]
        else:
            a = np.asarray(r2(group))
            if dt is S.SOFT:
                return a.reshape(-1)[start:start + count]
            a = a.reshape(-1)[start * size:(start + count) * size]
        return np.ascontiguousarray(a).view(dt) if dt is not S.SOFT else a
    return get, fa2


def check(col, cap, kv, tokens, ck, E, rng, per_family):
    get, _ = views(col, cap, kv, tokens, ck, E)
    d = col.d
    tally = {}
    fams = col.families()
    for prefix, count, _, _ in fams:
        k = prefix[0]
        if len(prefix) > 1 and isinstance(prefix[1], int) and prefix[1] not in LAYERS:
            continue
        if k.startswith("fa2") and prefix[2] not in HEADS:
            continue
        if k in ("fa2_end", "fa2_lse"):
            idx = range(count)
        else:
            idx = sorted(set(rng.choice(count, size=min(count, per_family), replace=False).tolist()))
        for i in idx:
            s = col.spec(prefix, i, count)
            aux = {"token_id": int(tokens[col.i])} if k == "embed" else None
            ins = [get(*r) for r in col.inputs(s, aux)]
            if k == "embed":
                ins = [ins[0], ins[1]]
            out = col.output(s)
            got = get(out[0], out[1], out[2], 1).reshape(-1)[out[3]:out[3] + out[4]]
            want = col.compute(E, s, [np.asarray(x) for x in ins], aux)
            t = tally.setdefault(k, [0, 0])
            t[0] += 1
            t[1] += int(np.ascontiguousarray(want).tobytes() != np.ascontiguousarray(got).tobytes())
    return tally


def main(demo_dir, per_family=2):
    r = pickle.load(open(os.path.join(demo_dir, "gpu.pkl"), "rb"))
    E, ck, rng = Emulator(), Checkpoint("Qwen/Qwen3-4B"), np.random.default_rng(0)
    shape = DCOL.Shape(tuple(int(x) for x in r["lens"]), int(r["steps"]))
    total = {}
    for (j, b), cap in sorted(r["cap"].items()):
        t0 = time.time()
        i = shape.lens[b] + j - 1
        tokens = np.asarray(r["sequences"][b][r["P"] - shape.lens[b]:], np.uint32)
        col = DCOL.Column(S.Dims(), shape, b, i, cap["cos"], cap["sin"])
        tally = check(col, cap, r["kv"][b], tokens, ck, E, rng, per_family)
        for k, (n, bad) in tally.items():
            total.setdefault(k, [0, 0])
            total[k][0] += n
            total[k][1] += bad
        bad = {k: v for k, v in tally.items() if v[1]}
        print(f"seq {b} position {i} ({col.describe()}): {sum(v[0] for v in tally.values())} elements, "
              f"mismatching {bad or 0} ({time.time() - t0:.0f} s)", flush=True)
    print("per kind (elements, mismatching):", {k: tuple(v) for k, v in sorted(total.items())})


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
