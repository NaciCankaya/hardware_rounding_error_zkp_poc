"""The weights commitment W, read straight from the checkpoint: three levels of keyed BLAKE3 (see
poc/b3commit.py), row digest = BLAKE3_K(row), tensor digest = BLAKE3_K(row digests) (a norm
vector: BLAKE3_K(vector)), model root = BLAKE3_K(tensor digests in slices.w_groups order).  Built
once per model, before any request."""
import json
import os
import pickle
import struct
import time

import numpy as np

from . import b3commit as BC
from .slices import w_groups, w_param_name


class Checkpoint:
    """Lazy row access to a BF16 safetensors checkpoint (rows as uint16 bit patterns)."""

    def __init__(self, model_name):
        from huggingface_hub import snapshot_download
        self.dir = snapshot_download(model_name, local_files_only=True)
        self.map = json.load(open(os.path.join(self.dir, "model.safetensors.index.json")))["weight_map"]
        self._hdr = {}

    def tensor(self, name):
        path = os.path.join(self.dir, self.map[name])
        if path not in self._hdr:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self._hdr[path] = (8 + n, json.loads(f.read(n)))
        base, hdr = self._hdr[path]
        meta = hdr[name]
        assert meta["dtype"] == "BF16", (name, meta["dtype"])
        return np.memmap(path, dtype="<u2", mode="r", offset=base + meta["data_offsets"][0], shape=tuple(meta["shape"]))

    def group(self, group):
        """Leaves of a W group as [n_leaves, values_per_leaf]."""
        t = self.tensor(w_param_name(group))
        return t if t.ndim == 2 else t[None, :]


def commit(model_name, dims, secret, out_path):
    """Hash the weights.  Writes the prover's tree (row digests, per-tensor trees from b3commit.KEEP_FROM
    up, the tree of tensor digests) and returns the root and key commitment."""
    ck, t0 = Checkpoint(model_name), time.time()
    lay = BC.groups_layout("W", dims)
    for name, (n, dt, size) in lay.groups.items():
        assert ck.group(name).shape == (n, size), (name, ck.group(name).shape)
    k = BC.key(secret, "W")
    tree = BC.HierTree(lay, ck.group, k)
    with open(out_path, "wb") as f:
        pickle.dump(tree, f)
    rows = sum(n for name, (n, _, _) in lay.groups.items() if lay.row_mode(name))
    return {"root": tree.root, "key_commitment": BC.key_commitment(k), "tensors": len(lay.names),
            "row_commitments": rows, "bytes": lay.data_bytes, "tree_bytes_kept": tree.stored_bytes(),
            "seconds": time.time() - t0}
