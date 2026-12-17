"""T: the client's commitment of a sequence's token ids, and its binding to round one (zk/src/bind.rs).

Round one commits a sequence's token ids in R1, under the prover's key, which nobody else holds: from R1's root alone a
client cannot tell whether the ids the proofs are about are the ones it sent and received.  So round one also
publishes T: the same bytes as R1's token section (the ids as uint32, padded with zeros to whole chunks: the first part
of r1.message) in a flat keyed BLAKE3 commitment under a fresh key of its own, which the prover gives the client with
the response (the run's private/client.json stands for what the client received).  The client checks T against its
tokens (`client_check`); the verifier, who sees neither the tokens nor the key, checks a zero-knowledge proof that R1's
token section is T's word for word (`Binding`, the statement ("tokens",)).  Together: the ids every other proof is
about are the client's.  A client sees no other client's T key, so a batch's sequences stay private to one another.
"""
import os

import numpy as np

from . import b3commit as BC
from . import blake3 as B3
from . import r1 as R1

CH = BC.CH


def message(ids, n_ids=None):
    """R1's token section of a sequence with these ids: uint32 each, zeros up to whole chunks."""
    n = n_ids or len(ids)
    tok = np.zeros(R1.tokens_padded(n), "<u4")
    tok[:len(ids)] = np.asarray(ids, np.uint32)
    return tok.view(np.uint8)


def fresh_key():
    """A key for T, drawn when the response is: the client gets it, the verifier only its commitment."""
    return os.urandom(32)


def commit(ids, key):
    """(tree, the public record: root and key commitment) of T."""
    tree = B3.Tree(message(ids), key, BC.KEEP_FROM)
    return tree, {"root": tree.root, "key_commitment": BC.key_commitment(key)}


def client_check(ids, key_hex, published):
    """The client's check: T, as round one publishes it, commits exactly these token ids under the key it received."""
    _, mine = commit(ids, bytes.fromhex(key_hex))
    return mine == {"root": published["root"], "key_commitment": published["key_commitment"]}


class Layout:
    """T's message seen as R1's token section (a flat commitment: poc/b3commit.py)."""

    def __init__(self, n_ids):
        self.n_tokens, self.size = n_ids, 4 * R1.tokens_padded(n_ids)

    def n(self, group):
        assert group == "tokens"
        return self.n_tokens

    def leaf(self, group, i):
        assert group == "tokens"
        return 4 * i, 4

    def chunks(self, group, start, end):
        return sorted({o // CH for o in range(4 * start, 4 * end, 4)})


class Binding:
    """The binding statement of one sequence, as poc/zk.py proves it: `base` is a token (prefill) or a column (decode)
    of the sequence, which gives the dimensions and R1's layout.  It reads R1's token ids and T's, no R2 and no W."""

    SPEC = ("tokens",)

    def __init__(self, base, name):
        self.base, self.proof_name = base, name
        n = base.layouts["R1"].n_tokens
        self.layouts = {**base.layouts, "T": Layout(n), "R2": BC.Hier({})}
        if hasattr(base, "zk_column"):           # a decode column's, without FlashAttention's schedule: none is read
            self.zk_column = lambda: {**base.zk_column(), "fa2": None}

    def __getattr__(self, name):
        return getattr(self.base, name)

    def inputs(self, s, aux=None):
        assert tuple(s) == self.SPEC
        return [("R1", "tokens", 0, self.layouts["R1"].n_tokens)]

    def output(self, s):
        assert tuple(s) == self.SPEC
        return ("T", "tokens", 0, 0, self.layouts["T"].n_tokens)

    def witness(self, open_r1, ids, t_key):
        """The openings: R1's token ids (open_r1((tree, group, start, count)), the prover's) and T's, of these ids
        under T's key."""
        n = self.layouts["T"].n_tokens
        assert len(ids) == n, (len(ids), n)
        msg = message(ids)
        tree = B3.Tree(msg, t_key, BC.KEEP_FROM)
        t = BC.open_leaves(tree, lambda lo, hi: msg[lo:hi], t_key, self.layouts["T"], "T", "tokens", 0, n)
        return {"inputs": [open_r1(("R1", "tokens", 0, n))], "output": t, "aux": None}
