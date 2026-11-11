"""PLACEHOLDER for the zero-knowledge proof.

A statement is public:   {"token", "M", "element",
                          "roots": {"W", "Wkey", "R1", "R1key", "R2", "R2key"} (+ "R0", "R0key")}
A witness is private:    the opened input leaves and the opened output leaf of the element: for
                         each, the commitment's key and (poc/b3commit.py) the BLAKE3 chunks holding
                         the leaves with their paths; for W rows, the rows themselves, the chunk of
                         the tensor's row digests and the chunk of the model's tensor digests, with
                         paths; for R2, also the chunk of the token's tensor digests.  Plus aux data
                         (the token id for "embed").

The real proof shows, without revealing the witness, that
  1. every opening hashes up to the stated root as keyed BLAKE3, with a key whose unkeyed BLAKE3
     hash is the stated key commitment (Wkey, R1key, R2key, R0key), and
  2. the output equals the element's relation applied to the inputs.

This placeholder "proves" by handing over the witness in plaintext and "verifies" by checking 1 and
2 directly, recomputing the relation with the bit-exact emulator.  Replace `prove` and `verify`;
nothing else in the protocol depends on how they work.
"""
import numpy as np

from . import b3commit as BC
from . import layer0 as L0
from .slices import SOFT


def prove(statement, witness):
    return {"system": "placeholder-plaintext", "witness": witness}


def open_values(refs, opened, tok, roots_hex):
    """Check every opening against its commitment root and key commitment; returns (ok, reason, values
    per opening)."""
    if len(refs) != len(opened):
        return False, "wrong number of openings", None
    vals = []
    for (tree, group, start, count), o in zip(refs, opened):
        if tree not in tok.layouts or tree not in roots_hex:
            return False, f"no commitment {tree}", None
        n, dt, size = tok.groups[tree][group]
        fn = BC.read_hier if tree in ("W", "R2") else BC.read_leaves
        ok, reason, buf = fn(o, tok.layouts[tree], tree, group, start, count, roots_hex[tree], roots_hex[tree + "key"])
        if not ok:
            return False, reason, None
        vals.append(np.frombuffer(buf, dtype=dt) if dt is SOFT else np.frombuffer(buf, dtype=dt).reshape(-1, size))
    return True, "", vals


def verify(statement, proof, tok, E):
    """Returns (ok, reason).  tok: the public slices.Token of the challenged token."""
    w = proof["witness"]
    spec, aux = tuple(statement["element"]), w.get("aux")
    out = tok.output(spec)
    refs = tok.inputs(spec, aux) + [(out[0], out[1], out[2], 1)]
    ok, reason, vals = open_values(refs, w["inputs"] + [w["output"]], tok, statement["roots"])
    if not ok:
        return False, reason
    try:
        expected = tok.compute(E, spec, vals[:-1], aux)
    except AssertionError as e:
        return False, str(e)
    got = vals[-1].reshape(-1)[out[3]:out[3] + out[4]]
    if np.ascontiguousarray(expected).tobytes() != np.ascontiguousarray(got).tobytes():
        return False, "relation does not hold: committed output differs from the recomputed one"
    return True, ""


def verify_layer0(statement, proof, tok, E, cos_j, sin_j):
    """Layer-0 spot check (poc/layer0.py): the committed K_0 / V_0 rows of token j follow from its token id.
    tok: any public slices.Token of this sequence (only its W and R1 group tables are used)."""
    w, j, d = proof["witness"], statement["token"], tok.d
    tid = int(w["token_id"])
    refs = L0.input_refs(d, j, tid) + L0.output_refs(d, j)
    ok, reason, vals = open_values(refs, w["inputs"] + w["outputs"], tok, statement["roots"])
    if not ok:
        return False, reason
    n_in = len(L0.input_refs(d, j, tid))
    try:
        k, v = L0.compute(E, d, tok.M, tid, vals[:n_in], cos_j, sin_j)
    except AssertionError as e:
        return False, str(e)
    got = np.stack([x.reshape(-1) for x in vals[n_in:]])
    if not (np.array_equal(got[:d.kv_heads], k) and np.array_equal(got[d.kv_heads:], v)):
        bad_k = int((got[:d.kv_heads] != k).sum())
        bad_v = int((got[d.kv_heads:] != v).sum())
        return False, f"committed layer-0 rows do not follow from the token id ({bad_k} key and {bad_v} value entries differ)"
    return True, ""
