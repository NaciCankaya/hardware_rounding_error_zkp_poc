"""Standard BLAKE3 on the CPU (numpy), with chunk-level openings.

The compression function uses the round order and message permutation of Pearl Research Labs'
CUDA implementation (ISC License; see THIRD_PARTY_NOTICES.md), the same as the GPU kernel
(poc/b3gpu.py).  `selftest()` checks every official BLAKE3 test vector (data/).

BLAKE3 is itself a Merkle tree: 1024-byte chunks (16 compressions each, counter = chunk index) are
the leaves, parents merge adjacent pairs level by level, and an odd last node is carried up
unchanged (= BLAKE3's left-balanced tree).  The final compression carries the ROOT flag.  An
opening of one chunk is the chunk's bytes plus the sibling chaining values on its way up.
"""
import json
import os

import numpy as np

M32 = 0xFFFFFFFF
IV = np.array([0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19], np.uint32)
PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
CHUNK_START, CHUNK_END, PARENT, ROOT, KEYED = 1, 2, 4, 8, 16
CHUNK = 1024
VECTORS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "blake3_test_vectors.json")


def _rot(x, n):
    return (x >> np.uint32(n)) | (x << np.uint32(32 - n))


def _g(v, a, b, c, d, mx, my):
    v[a] = v[a] + v[b] + mx; v[d] = _rot(v[d] ^ v[a], 16); v[c] = v[c] + v[d]; v[b] = _rot(v[b] ^ v[c], 12)
    v[a] = v[a] + v[b] + my; v[d] = _rot(v[d] ^ v[a], 8); v[c] = v[c] + v[d]; v[b] = _rot(v[b] ^ v[c], 7)


def compress(cv, m, counter, block_len, flags):
    """BLAKE3 compression vectorised over n columns: cv [8, n], m [16, n] uint32 -> new chaining value [8, n]."""
    n = m.shape[1]
    counter = np.broadcast_to(np.asarray(counter, dtype=np.uint64), (n,))
    v = [cv[i].astype(np.uint32).copy() for i in range(8)] + [np.full(n, IV[i], np.uint32) for i in range(4)]
    v += [(counter & np.uint64(M32)).astype(np.uint32), (counter >> np.uint64(32)).astype(np.uint32),
          np.broadcast_to(np.asarray(block_len, np.uint32), (n,)).copy(),
          np.broadcast_to(np.asarray(flags, np.uint32), (n,)).copy()]
    mm = [m[i].astype(np.uint32) for i in range(16)]
    with np.errstate(over="ignore"):
        for r in range(7):
            _g(v, 0, 4, 8, 12, mm[0], mm[1]); _g(v, 1, 5, 9, 13, mm[2], mm[3])
            _g(v, 2, 6, 10, 14, mm[4], mm[5]); _g(v, 3, 7, 11, 15, mm[6], mm[7])
            _g(v, 0, 5, 10, 15, mm[8], mm[9]); _g(v, 1, 6, 11, 12, mm[10], mm[11])
            _g(v, 2, 7, 8, 13, mm[12], mm[13]); _g(v, 3, 4, 9, 14, mm[14], mm[15])
            if r < 6:
                mm = [mm[p] for p in PERM]
    return np.stack([v[i] ^ v[i + 8] for i in range(8)])


def key_words(key):
    """32 key bytes -> 8 little-endian words; None -> the unkeyed IV."""
    if key is None:
        return IV.copy()
    assert len(key) == 32
    return np.frombuffer(bytes(key), "<u4").astype(np.uint32)


def _base_flags(key):
    return KEYED if key is not None else 0


def chunk_cvs(kw, msg, base_flags, first_chunk=0, total_chunks=None, batch=1 << 18):
    """Chaining values [8, n] of the chunks of msg (uint8), numbered from first_chunk.  ROOT is applied
    only if the whole message is a single chunk (total_chunks == 1)."""
    L = int(msg.size)
    nch = max(1, -(-L // CHUNK))
    total = nch if total_chunks is None else total_chunks
    if _nb is not None and FAST:
        buf = np.zeros(nch * CHUNK, np.uint8)
        buf[:L] = msg
        clen = np.minimum(CHUNK, L - np.arange(nch, dtype=np.int64) * CHUNK)
        with _threads(nch):
            return _chunk_cvs_nb(np.asarray(kw, np.uint32), buf.view("<u4").reshape(nch, 256), clen, first_chunk, total,
                                 base_flags)
    out = []
    for c0 in range(0, nch, batch):
        c1 = min(nch, c0 + batch)
        n = c1 - c0
        buf = np.zeros(n * CHUNK, np.uint8)
        seg = msg[c0 * CHUNK:min(L, c1 * CHUNK)]
        buf[:seg.size] = seg
        W = buf.view("<u4").astype(np.uint32).reshape(n, 256)
        clen = np.minimum(CHUNK, L - np.arange(c0, c1, dtype=np.int64) * CHUNK)
        nb = np.maximum(1, -(-clen // 64))
        cv = np.repeat(kw[:, None], n, axis=1)
        ctr = np.arange(first_chunk + c0, first_chunk + c1, dtype=np.uint64)
        for j in range(16):
            idx = np.nonzero(j < nb)[0]
            if not idx.size:
                break
            bl = np.clip(clen[idx] - 64 * j, 0, 64).astype(np.uint32)
            fl = np.full(idx.size, base_flags, np.uint32)
            if j == 0:
                fl |= CHUNK_START
            last = (nb[idx] - 1) == j
            fl[last] |= CHUNK_END | (ROOT if total == 1 else 0)
            cv[:, idx] = compress(cv[:, idx], W[idx, 16 * j:16 * j + 16].T, ctr[idx], bl, fl)
        out.append(cv)
    return np.concatenate(out, axis=1)


def parent(kw, left, right, base_flags, root):
    """Parent chaining values: left, right [8, n] -> [8, n]."""
    n = left.shape[1]
    if _nb is not None and FAST:
        with _threads(n):
            return _parents_nb(np.asarray(kw, np.uint32), np.ascontiguousarray(left, np.uint32),
                               np.ascontiguousarray(right, np.uint32), base_flags | PARENT | (ROOT if root else 0))
    return compress(np.repeat(kw[:, None], n, axis=1), np.concatenate([left, right], axis=0), 0, 64,
                    base_flags | PARENT | (ROOT if root else 0))


def levels(kw, cvs, base_flags, root=True):
    """All tree levels above the chunk chaining values; levels[-1] is [8, 1], the hash (ROOT applied
    unless root=False: a subtree of a larger tree)."""
    lv = [cvs]
    while lv[-1].shape[1] > 1:
        cur = lv[-1]
        n, half = cur.shape[1], cur.shape[1] // 2
        p = parent(kw, cur[:, 0:2 * half:2], cur[:, 1:2 * half:2], base_flags, root and (n + 1) // 2 == 1)
        lv.append(np.concatenate([p, cur[:, n - 1:n]], axis=1) if n % 2 else p)
    return lv


def words_hex(w):
    return b"".join(int(x).to_bytes(4, "little") for x in w).hex()


def blake3(msg, key=None):
    """Standard BLAKE3 (32-byte output, hex) of msg (bytes or uint8 array); keyed if key (32 bytes) is given."""
    msg = np.frombuffer(bytes(msg), np.uint8) if not isinstance(msg, np.ndarray) else msg
    kw, bf = key_words(key), _base_flags(key)
    return words_hex(levels(kw, chunk_cvs(kw, msg, bf), bf)[-1][:, 0])


class Tree:
    """Prover side: one message's BLAKE3 tree, for chunk openings.  The message (any non-zero length; the
    last chunk may be partial) is given whole (`msg`, uint8) or as `read(lo, hi)` -> bytes of [lo, hi)
    plus its `size`; it is hashed in batches of chunks either way.

    keep_from=k keeps only the levels from k up (one chaining value per 2^k chunks and above); a path
    then rehashes its 2^k-chunk block from the message (`read`) and checks the block against the stored
    node.  Roots, paths and openings are the same as with every level kept (keep_from=None)."""

    def __init__(self, msg=None, key=None, keep_from=None, read=None, size=None, batch=1 << 16):
        if msg is not None:
            read, size = (lambda lo, hi: msg[lo:hi]), msg.size
        assert size > 0, size
        self.key, self.kw, self.bf, self.size = key, key_words(key), _base_flags(key), size
        n = self.n_chunks = -(-size // CHUNK)
        cvs = np.concatenate([chunk_cvs(self.kw, _u8(read(c * CHUNK, min(size, (c + batch) * CHUNK))), self.bf, c, n)
                              for c in range(0, n, batch)], axis=1)
        lv = levels(self.kw, cvs, self.bf)
        self.root = words_hex(lv[-1][:, 0])
        self.sizes = level_sizes(n)
        self.k = 0 if keep_from is None else min(keep_from, len(lv) - 1)
        self.levels = lv[self.k:]                     # self.levels[i] is level k + i

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_bcache"}

    def stored_bytes(self):
        return 32 * sum(lv.shape[1] for lv in self.levels)

    def _block(self, b, read):
        """Levels 0..k of block b (chunks b*2^k ..), rehashed from the message and checked (cached)."""
        cache = self.__dict__.setdefault("_bcache", {})
        if b not in cache:
            if len(cache) >= 64:
                cache.pop(next(iter(cache)))
            if read is None:
                raise ValueError("this tree keeps levels from %d up: opening a chunk needs the message" % self.k)
            lo, hi = b << self.k, min((b + 1) << self.k, self.n_chunks)
            cvs = chunk_cvs(self.kw, _u8(read(lo * CHUNK, min(self.size, hi * CHUNK))), self.bf, lo, self.n_chunks)
            lv = levels(self.kw, cvs, self.bf, root=self.k == len(self.sizes) - 1)
            if not np.array_equal(lv[-1][:, 0], self.levels[0][:, b]):
                raise ValueError(f"block {b}: rehashed message does not match the committed tree")
            cache[b] = lv
        return cache[b]

    def path(self, i, read=None):
        """Sibling chaining values (8 words, or None where the node is carried up) from chunk i to the root."""
        out, b = [], i >> self.k
        for L in range(len(self.sizes) - 1):
            j = (i >> L) ^ 1
            if j >= self.sizes[L]:
                out.append(None)
            elif L < self.k:
                out.append(self._block(b, read)[L][:, j - (b << (self.k - L))].copy())
            else:
                out.append(self.levels[L - self.k][:, j].copy())
        return out


def _u8(x):
    return x if isinstance(x, np.ndarray) and x.dtype == np.uint8 else np.frombuffer(bytes(x), np.uint8)


def level_sizes(n_chunks):
    s = [n_chunks]
    while s[-1] > 1:
        s.append((s[-1] + 1) // 2)
    return s


# ---------------- scalar compression (pure Python ints): fast for the verifier's few chunks ----------------
_IV = [int(x) for x in IV]
_ROUND = [(0, 4, 8, 12, 0, 1), (1, 5, 9, 13, 2, 3), (2, 6, 10, 14, 4, 5), (3, 7, 11, 15, 6, 7),
          (0, 5, 10, 15, 8, 9), (1, 6, 11, 12, 10, 11), (2, 7, 8, 13, 12, 13), (3, 4, 9, 14, 14, 15)]


def compress1(cv, m, counter, block_len, flags):
    """The same compression as `compress`, for one block: cv 8 ints, m 16 ints -> 8 ints."""
    v = list(cv) + _IV[:4] + [counter & M32, (counter >> 32) & M32, block_len, flags]
    mm = list(m)
    for r in range(7):
        for a, b, c, d, x, y in _ROUND:
            va = (v[a] + v[b] + mm[x]) & M32
            vd = v[d] ^ va
            vd = ((vd >> 16) | (vd << 16)) & M32
            vc = (v[c] + vd) & M32
            vb = v[b] ^ vc
            vb = ((vb >> 12) | (vb << 20)) & M32
            va = (va + vb + mm[y]) & M32
            vd ^= va
            vd = ((vd >> 8) | (vd << 24)) & M32
            vc = (vc + vd) & M32
            vb ^= vc
            vb = ((vb >> 7) | (vb << 25)) & M32
            v[a], v[b], v[c], v[d] = va, vb, vc, vd
        if r < 6:
            mm = [mm[p] for p in PERM]
    return [v[i] ^ v[i + 8] for i in range(8)]


def opening_root(key, chunk, index, n_chunks, path, msg_len=None):
    """Verifier side: the BLAKE3 hash (hex) implied by one opened chunk and its path (None if the
    opening is malformed).  msg_len: the message's length (default n_chunks whole chunks); the chunk
    must have its exact length, 1024 bytes except possibly the last."""
    kw, bf = [int(x) for x in key_words(key)], _base_flags(key)
    sizes = level_sizes(n_chunks)
    msg_len = n_chunks * CHUNK if msg_len is None else msg_len
    if -(-msg_len // CHUNK) != n_chunks or not 0 <= index < n_chunks:
        return None
    clen = min(CHUNK, msg_len - CHUNK * index)
    if len(path) != len(sizes) - 1 or len(chunk) != clen:
        return None
    padded = bytes(chunk) + bytes(CHUNK - clen)
    if _nb is not None and FAST:
        has = np.array([sib is not None for sib in path], np.bool_)
        if any(h != ((((index >> L) ^ 1) < sizes[L])) for L, h in enumerate(has)):
            return None
        sib = np.zeros((len(path), 8), np.uint32)
        for L, x in enumerate(path):
            if x is not None:
                sib[L] = np.asarray(x, np.uint32)
        node = _opening_root_nb(np.asarray(kw, np.uint32), np.frombuffer(padded, "<u4"), clen, index,
                                np.array(sizes, np.int64), sib, has, bf)
        return words_hex(node)
    w = [int(x) for x in np.frombuffer(padded, "<u4")]
    node = kw
    nblk = max(1, -(-clen // 64))
    for j in range(nblk):
        fl = bf | (CHUNK_START if j == 0 else 0) | ((CHUNK_END | (ROOT if n_chunks == 1 else 0)) if j == nblk - 1 else 0)
        node = compress1(node, w[16 * j:16 * j + 16], index, min(64, max(0, clen - 64 * j)), fl)
    i = index
    for level, sib in enumerate(path):
        top = sizes[level + 1] == 1
        if (i ^ 1) < sizes[level]:
            if sib is None:
                return None
            sib = [int(x) for x in sib]
            node = compress1(kw, (sib + node) if i & 1 else (node + sib), 0, 64, bf | PARENT | (ROOT if top else 0))
        elif sib is not None:
            return None
        i >>= 1
    return words_hex(node)


# ---------------- numba versions of the above (same results; `selftest` checks both) ----------------
FAST = True                                    # False: use the numpy / pure-Python reference code
try:
    import numba as _nb
except ImportError:                            # pragma: no cover
    _nb = None
else:
    # numba starts one thread per core of the machine; a Slurm job may use only a few of them, and the
    # many small parallel calls (8-chunk blocks) then cost milliseconds each.  Use the allowed CPUs.
    import os as _os
    _nb.set_num_threads(max(1, min(_nb.config.NUMBA_NUM_THREADS, len(_os.sched_getaffinity(0)))))


# Work below this many chunks (or parents, or the rows' chunks of hash_many) runs on the calling thread: a parallel
# call wakes every thread of the pool, which costs up to milliseconds with many cores (6 ms for the 32-byte key
# commitment, 12 ms for a 2-chunk tree, and 6 ms for 79 chunks on 160 cores), more than one thread takes for a few
# hundred chunks (about 15 us a chunk).
SERIAL_BELOW = 256


class _threads:
    """numba's threads for `units` of work: one below SERIAL_BELOW, else the pool (set_num_threads is per thread)."""

    def __init__(self, units):
        self.serial = units < SERIAL_BELOW

    def __enter__(self):
        if self.serial:
            self.n = _nb.get_num_threads()
            _nb.set_num_threads(1)

    def __exit__(self, *exc):
        if self.serial:
            _nb.set_num_threads(self.n)

if _nb is not None:
    _SCHED = np.zeros((7, 16), np.int64)
    _s = list(range(16))
    for _r in range(7):
        _SCHED[_r] = _s
        _s = [_s[p] for p in PERM]
    _GIDX = np.array([r[:4] for r in _ROUND], np.int64)
    _IV64 = IV.astype(np.uint64)

    @_nb.njit(cache=True, inline="always")
    def _rotr(x, n):
        return ((x >> np.uint64(n)) | (x << np.uint64(32 - n))) & np.uint64(M32)

    @_nb.njit(cache=True)
    def _compress_nb(cv, m, counter, block_len, flags, out):
        """cv[8], m[16] (uint32) -> out[8]; out may be cv."""
        v = np.empty(16, np.uint64)
        mm = np.empty(16, np.uint64)
        for i in range(8):
            v[i] = cv[i]
        for i in range(4):
            v[8 + i] = _IV64[i]
        v[12] = np.uint64(counter) & np.uint64(M32)
        v[13] = (np.uint64(counter) >> np.uint64(32)) & np.uint64(M32)
        v[14] = np.uint64(block_len)
        v[15] = np.uint64(flags)
        msk = np.uint64(M32)
        for r in range(7):
            for i in range(16):
                mm[i] = m[_SCHED[r, i]]
            for g in range(8):
                a, b, c, d = _GIDX[g, 0], _GIDX[g, 1], _GIDX[g, 2], _GIDX[g, 3]
                v[a] = (v[a] + v[b] + mm[2 * g]) & msk
                v[d] = _rotr(v[d] ^ v[a], 16)
                v[c] = (v[c] + v[d]) & msk
                v[b] = _rotr(v[b] ^ v[c], 12)
                v[a] = (v[a] + v[b] + mm[2 * g + 1]) & msk
                v[d] = _rotr(v[d] ^ v[a], 8)
                v[c] = (v[c] + v[d]) & msk
                v[b] = _rotr(v[b] ^ v[c], 7)
        for i in range(8):
            out[i] = np.uint32(v[i] ^ v[i + 8])

    @_nb.njit(cache=True, parallel=True)
    def _chunk_cvs_nb(kw, words, clen, first, total, bf):
        n = words.shape[0]
        out = np.empty((8, n), np.uint32)
        for i in _nb.prange(n):
            cv = kw.copy()
            nblk = max(1, (clen[i] + 63) // 64)
            for j in range(nblk):
                bl = min(64, max(0, clen[i] - 64 * j))
                fl = bf
                if j == 0:
                    fl |= CHUNK_START
                if j == nblk - 1:
                    fl |= CHUNK_END
                    if total == 1:
                        fl |= ROOT
                _compress_nb(cv, words[i, 16 * j:16 * j + 16], first + i, bl, fl, cv)
            for k in range(8):
                out[k, i] = cv[k]
        return out

    @_nb.njit(cache=True, parallel=True)
    def _parents_nb(kw, left, right, flags):
        n = left.shape[1]
        out = np.empty((8, n), np.uint32)
        for i in _nb.prange(n):
            m = np.empty(16, np.uint32)
            for k in range(8):
                m[k] = left[k, i]
                m[8 + k] = right[k, i]
            cv = np.empty(8, np.uint32)
            _compress_nb(kw, m, 0, 64, flags, cv)
            for k in range(8):
                out[k, i] = cv[k]
        return out

    @_nb.njit(cache=True)
    def _opening_root_nb(kw, w, clen, index, sizes, sib, has, bf):
        node = kw.copy()
        n_chunks = sizes[0]
        nblk = max(1, (clen + 63) // 64)
        for j in range(nblk):
            fl = bf
            if j == 0:
                fl |= CHUNK_START
            if j == nblk - 1:
                fl |= CHUNK_END
                if n_chunks == 1:
                    fl |= ROOT
            _compress_nb(node, w[16 * j:16 * j + 16], index, min(64, max(0, clen - 64 * j)), fl, node)
        i = index
        m = np.empty(16, np.uint32)
        for L in range(sib.shape[0]):
            if has[L]:
                for k in range(8):
                    if i & 1:
                        m[k], m[8 + k] = sib[L, k], node[k]
                    else:
                        m[k], m[8 + k] = node[k], sib[L, k]
                fl = bf | PARENT
                if sizes[L + 1] == 1:
                    fl |= ROOT
                _compress_nb(kw, m, 0, 64, fl, node)
            i >>= 1
        return node


    @_nb.njit(cache=True, parallel=True)
    def _hash_many_nb(kw, words, L, bf):
        """Standard BLAKE3 of each row of words [n, nch*256] (rows of L bytes, zero-padded) -> [n, 8] words."""
        n = words.shape[0]
        nch = max(1, (L + CHUNK - 1) // CHUNK)
        out = np.empty((n, 8), np.uint32)
        for i in _nb.prange(n):
            cvs = np.empty((nch, 8), np.uint32)
            m = np.empty(16, np.uint32)
            for c in range(nch):
                cv = kw.copy()
                clen = min(CHUNK, L - CHUNK * c)
                nblk = max(1, (clen + 63) // 64)
                for j in range(nblk):
                    bl = min(64, max(0, clen - 64 * j))
                    fl = bf
                    if j == 0:
                        fl |= CHUNK_START
                    if j == nblk - 1:
                        fl |= CHUNK_END
                        if nch == 1:
                            fl |= ROOT
                    _compress_nb(cv, words[i, 256 * c + 16 * j:256 * c + 16 * j + 16], c, bl, fl, cv)
                cvs[c] = cv
            cnt = nch
            while cnt > 1:                         # level by level, odd node carried up (= BLAKE3's tree)
                half = cnt // 2
                for q in range(half):
                    for k in range(8):
                        m[k], m[8 + k] = cvs[2 * q, k], cvs[2 * q + 1, k]
                    fl = bf | PARENT
                    if cnt == 2:
                        fl |= ROOT
                    _compress_nb(kw, m, 0, 64, fl, cvs[q])
                if cnt % 2:
                    cvs[half] = cvs[cnt - 1]
                cnt = (cnt + 1) // 2
            out[i] = cvs[0]
        return out


def hash_many(rows, key=None):
    """Standard (keyed) BLAKE3 of every row of rows (uint8 [n, L], each row its own message) -> uint8 [n, 32]."""
    rows = np.ascontiguousarray(rows, np.uint8)
    n, L = rows.shape
    if _nb is not None and FAST:
        nch = max(1, -(-L // CHUNK))
        buf = np.zeros((n, nch * CHUNK), np.uint8)
        buf[:, :L] = rows
        with _threads(n * nch):
            w = _hash_many_nb(key_words(key).astype(np.uint32), buf.view("<u4"), L, _base_flags(key))
        return np.ascontiguousarray(w.astype("<u4")).view(np.uint8).reshape(n, 32)
    return np.stack([np.frombuffer(bytes.fromhex(blake3(r, key)), np.uint8) for r in rows]) if n else np.zeros((0, 32), np.uint8)


def _same_path(a, b):
    return len(a) == len(b) and all((x is None and y is None) or (x is not None and y is not None and np.array_equal(x, y))
                                    for x, y in zip(a, b))


def selftest():
    """Every official test vector (hash and keyed_hash), plus openings of every chunk of a few messages,
    with the numba code and with the numpy / pure-Python reference."""
    global FAST
    out, fast = {}, FAST
    try:
        for FAST in ([True, False] if _nb is not None else [False]):
            out["numba" if FAST else "reference"] = _selftest()
    finally:
        FAST = fast
    return out


def _selftest():
    d = json.load(open(VECTORS))
    key = d["key"].encode()
    bad = 0
    for c in d["cases"]:
        msg = (np.arange(c["input_len"]) % 251).astype(np.uint8)
        bad += blake3(msg) != c["hash"][:64]
        bad += blake3(msg, key) != c["keyed_hash"][:64]
    rng = np.random.default_rng(0)
    for nch in (2, 3, 5, 16, 17, 100):
        msg = rng.integers(0, 256, nch * CHUNK, dtype=np.uint8)
        t = Tree(msg, key)
        bad += t.root != blake3(msg, key)
        read = lambda lo, hi: msg[lo:hi]
        for keep in (1, 2, 3, 10):                     # truncated trees: same root and paths, small batches too
            tk = Tree(read=read, size=msg.size, key=key, keep_from=keep, batch=3)
            bad += tk.root != t.root
            bad += any(not _same_path(tk.path(i, read), t.path(i)) for i in range(nch))
        for i in range(nch):
            bad += opening_root(key, msg[i * CHUNK:(i + 1) * CHUNK].tobytes(), i, nch, t.path(i)) != t.root
        wrong = msg[:CHUNK].copy()
        wrong[7] ^= 1
        bad += opening_root(key, wrong.tobytes(), 0, nch, t.path(0)) == t.root
    for L in (1, 32, 700, 1024, 1056, 2048 + 640, 17 * 1024 + 5, 100 * 1024 - 1):   # any length, partial last chunk
        msg = rng.integers(0, 256, L, dtype=np.uint8)
        nch = -(-L // CHUNK)
        t = Tree(msg, key)
        bad += t.root != blake3(msg, key)
        read = lambda lo, hi: msg[lo:hi]
        tk = Tree(read=read, size=L, key=key, keep_from=2, batch=3)
        bad += tk.root != t.root
        for i in range(nch):
            ch = msg[i * CHUNK:(i + 1) * CHUNK].tobytes()
            bad += not _same_path(tk.path(i, read), t.path(i))
            bad += opening_root(key, ch, i, nch, t.path(i), L) != t.root
            bad += opening_root(key, ch + b"\0", i, nch, t.path(i), L) is not None      # wrong length
    for L in (1, 64, 65, 256, 1024, 1025, 3000, 5120, 8192, 19456):   # many messages at once
        rows = rng.integers(0, 256, (5, L), dtype=np.uint8)
        got = hash_many(rows, key)
        bad += any(got[i].tobytes().hex() != blake3(rows[i], key) for i in range(5))
    return {"vectors": len(d["cases"]), "failures": int(bad)}


if __name__ == "__main__":
    print(selftest())
