"""Keyed BLAKE3 commitments.  Every hash in the protocol is standard keyed BLAKE3 (1024-byte chunks,
BLAKE3's own tree); an opening of a hashed message is the chunks that hold the requested bytes, each
with its BLAKE3 path to the message's hash.

Two shapes:

  Flat (R1, R0; poc/r1.py `Layout`): one message, hashed in place on the GPU.
  Hierarchical (W, R2; `Hier` here): one message per *group* (tensor), then one message of the group
    digests in group order:
        group digest = BLAKE3_K(the group's values)                 R2, and W's vectors (norm weights)
                     = BLAKE3_K(row digests in row order),
                       row digest = BLAKE3_K(row)                   W's matrices: one commitment per row
        root         = BLAKE3_K(group digests)
    W is three levels (row -> tensor -> model), R2 two (tensor -> token).  Opening a W row hands over
    the row itself; opening R2 values hands over the chunks of that tensor's message that hold them.

Groups (slices.w_groups, r1_groups, r2_groups) are named tensors of fixed-size leaves, the logical view
the elements read ("one element", "one head's 128 values", "one row").

Keys: key = SHAKE-256(prover secret | tag | "blake3-key"), 32 bytes, one per commitment (tag "W", "R1",
"R0", "R2/<token>"), used at every level.  The key hides the committed values; its unkeyed BLAKE3
hash, the key commitment, is published next to the root.  The verifier checks an opening against both.
"""
import functools
import hashlib

import numpy as np

from . import blake3 as B3

CH = B3.CHUNK
KEEP_FROM = 3          # prover trees keep one chaining value per 2^3 chunks (8 KiB of message) and above


def key(secret, tag):
    return hashlib.shake_256(secret + b"|" + tag.encode() + b"|blake3-key").digest(32)


def key_commitment(k):
    return B3.blake3(k)


class Hier:
    """Layout of a hierarchical commitment (W with rows=True, R2 with rows=False)."""

    def __init__(self, groups, rows=False):
        self.groups, self.names, self.rows = groups, list(groups), rows
        self.index = {name: i for i, name in enumerate(self.names)}
        self.top_len = 32 * len(self.names)
        self.data_bytes = sum(n * size * dt.itemsize for n, dt, size in groups.values())

    def n(self, group):
        return self.groups[group][0]

    def row_mode(self, group):
        """True: the group's message is its rows' digests (W matrices)."""
        return self.rows and self.groups[group][0] > 1

    def leaf_bytes(self, group):
        n, dt, size = self.groups[group]
        return size * dt.itemsize

    def msg_len(self, group):
        return (32 if self.row_mode(group) else self.leaf_bytes(group)) * self.n(group)

    def leaf(self, group, i):
        """(byte offset, size) of leaf i inside its group's message (row mode: its digest)."""
        b = 32 if self.row_mode(group) else self.leaf_bytes(group)
        return i * b, b

    def chunks(self, group, start, end):
        if end <= start:
            return []
        lo, (o, s) = self.leaf(group, start)[0], self.leaf(group, end - 1)
        return list(range(lo // CH, (o + s - 1) // CH + 1))

    def values(self, group, get, start=0, end=None):
        """Leaves [start, end) of the group as uint8 [end - start, leaf bytes] (get(name) -> array of any
        shape; an [n, size] array, such as a checkpoint memmap, is sliced without reading the rest)."""
        n, dt, size = self.groups[group]
        end = n if end is None else end
        a = np.asarray(get(group))
        a = a[start:end] if a.shape == (n, size) else a.reshape(-1)[start * size:end * size]
        a = np.ascontiguousarray(a, dtype=dt).reshape(-1)
        assert a.size == (end - start) * size, (group, a.size, n, size)
        return a.view(np.uint8).reshape(end - start, size * dt.itemsize)


@functools.lru_cache(maxsize=4)
def groups_layout(kind, d, t=None, kv_rows=False):
    """kind: "W", "R2", or "L0", a layer-0 spot check's commitment."""
    from . import slices as S
    if kind == "W":
        return Hier(S.w_groups(d), rows=True)
    return Hier(S.l0_groups(d) if kind == "L0" else S.r2_groups(d, t, kv_rows))


def row_digests(rows, k, batch=1 << 14):
    """Keyed BLAKE3 of every row (uint8 [n, L]) -> uint8 [n * 32], in batches."""
    return np.concatenate([B3.hash_many(np.asarray(rows[i:i + batch]), k).reshape(-1) for i in range(0, len(rows), batch)])


class HierTree:
    """Prover side of a hierarchical commitment: one BLAKE3 tree per group message (levels from keep_from
    up; W also keeps its row digests, the messages of its matrices), and the tree of the group digests."""

    def __init__(self, layout, get, k, keep_from=KEEP_FROM):
        self.trees, self.digest_msgs, digests = {}, {}, []
        for name in layout.names:
            rows = layout.values(name, get)
            if layout.row_mode(name):
                msg = self.digest_msgs[name] = row_digests(rows, k)
            else:
                msg = rows.reshape(-1)
            t = self.trees[name] = B3.Tree(msg, k, keep_from)
            digests.append(bytes.fromhex(t.root))
        self.top_msg = np.frombuffer(b"".join(digests), np.uint8)
        self.top = B3.Tree(self.top_msg, k)
        self.root = self.top.root

    def stored_bytes(self):
        return (sum(t.stored_bytes() for t in self.trees.values()) + sum(m.nbytes for m in self.digest_msgs.values())
                + self.top.stored_bytes() + self.top_msg.nbytes)

    def n_chunks(self):
        return sum(t.n_chunks for t in self.trees.values())


# ---------------- prover ----------------
def open_leaves(tree, read, k, layout, name, group, start, count):
    """Flat commitment: leaves [start, start+count) of a group as the chunks that hold them, their paths,
    the key.  read(lo, hi): message bytes (also used to rehash blocks of a truncated tree)."""
    end = min(start + count, layout.n(group))
    chunks = []
    for c in layout.chunks(group, start, end):
        chunks.append((c, bytes(read(c * CH, (c + 1) * CH)), tree.path(c, read)))
    return {"tree": name, "group": group, "start": start, "count": count, "key": k, "chunks": chunks}


def open_hier(ht, get, k, layout, name, group, start, count):
    """Hierarchical commitment: leaves [start, start+count) of a group.  Row mode: the rows themselves and
    the chunks of the group's digest message holding their digests; otherwise the chunks of the group's
    message holding the leaves.  Either way with paths, plus the chunk of the top message holding the
    group's digest, with its path."""
    end = min(start + count, layout.n(group))
    t = ht.trees[group]
    if layout.row_mode(group):
        msg = ht.digest_msgs[group]
        read = lambda lo, hi: msg[lo:hi]
        rows = [r.tobytes() for r in layout.values(group, get, start, end)]
    else:
        vals = layout.values(group, get).reshape(-1)
        read = lambda lo, hi: vals[lo:hi]
        rows = None
    chunks = [(c, bytes(read(c * CH, (c + 1) * CH)), t.path(c, read)) for c in layout.chunks(group, start, end)]
    gi = layout.index[group]
    c = 32 * gi // CH
    top = (c, ht.top_msg[c * CH:(c + 1) * CH].tobytes(), ht.top.path(c))
    return {"tree": name, "group": group, "start": start, "count": count, "key": k, "rows": rows,
            "chunks": chunks, "top": top}


# ---------------- verifier ----------------
def _header(o, name, group, start, count, key_commitment_hex):
    if (o.get("tree"), o.get("group"), o.get("start"), o.get("count")) != (name, group, start, count):
        return f"opened {o.get('tree')}:{o.get('group')}[{o.get('start')}:+{o.get('count')}], expected {name}:{group}[{start}:+{count}]"
    if _kc(o["key"]) != key_commitment_hex:
        return f"{name} key does not match its commitment"
    return ""


@functools.lru_cache(maxsize=64)
def _kc(k):
    return B3.blake3(k)


def _chunks_to_root(o_chunks, want, n_chunks, msg_len, k):
    """Every opened chunk must hash up to the same root; returns (root hex or None, {index: bytes})."""
    if [c for c, _, _ in o_chunks] != want:
        return None, None
    data, root = {}, None
    for c, chunk, path in o_chunks:
        r = B3.opening_root(k, chunk, c, n_chunks, path, msg_len)
        if r is None or (root is not None and r != root):
            return None, None
        root, data[c] = r, chunk
    return root, data


def _extract(data, layout, group, start, end):
    out = []
    for i in range(start, end):
        off, size = layout.leaf(group, i)
        buf = b"".join(data[c] for c in range(off // CH, (off + size - 1) // CH + 1))
        a = off - (off // CH) * CH
        out.append(buf[a:a + size])
    return out


def read_leaves(o, layout, name, group, start, count, root_hex, key_commitment_hex):
    """Flat commitment: check an opening against the root and key commitment and return
    (ok, reason, payload bytes of leaves [start, min(start+count, n)))."""
    why = _header(o, name, group, start, count, key_commitment_hex)
    if why:
        return False, why, None
    end = min(start + count, layout.n(group))
    n_chunks = layout.size // CH
    root, data = _chunks_to_root(o["chunks"], layout.chunks(group, start, end), n_chunks, layout.size, o["key"])
    if root != root_hex:
        return False, f"{name}:{group} opening does not match the commitment", None
    return True, "", b"".join(_extract(data, layout, group, start, end))


def read_hier(o, layout, name, group, start, count, root_hex, key_commitment_hex):
    """Hierarchical commitment: check an opening (see open_hier) and return (ok, reason, payload bytes)."""
    why = _header(o, name, group, start, count, key_commitment_hex)
    if why:
        return False, why, None
    k, end = o["key"], min(start + count, layout.n(group))
    L = layout.msg_len(group)
    gd, data = _chunks_to_root(o["chunks"], layout.chunks(group, start, end), -(-L // CH), L, k)
    if gd is None:
        return False, f"{name}:{group} opening does not hash to one group digest", None
    leaves = _extract(data, layout, group, start, end)
    if layout.row_mode(group):
        rows = o.get("rows") or []
        if len(rows) != end - start or any(len(r) != layout.leaf_bytes(group) for r in rows):
            return False, f"{name}:{group} opening has the wrong rows", None
        dig = B3.hash_many(np.frombuffer(b"".join(rows), np.uint8).reshape(len(rows), -1), k)
        if b"".join(leaves) != dig.tobytes():
            return False, f"{name}:{group} rows do not match their committed digests", None
        payload = b"".join(rows)
    else:
        payload = b"".join(leaves)
    gi = layout.index[group]
    c, chunk, path = o["top"]
    if c != 32 * gi // CH or chunk[32 * gi - c * CH:32 * gi - c * CH + 32] != bytes.fromhex(gd):
        return False, f"{name}:{group} digest is not the one in the commitment", None
    if B3.opening_root(k, chunk, c, -(-layout.top_len // CH), path, layout.top_len) != root_hex:
        return False, f"{name}:{group} does not match the commitment root", None
    return True, "", payload
