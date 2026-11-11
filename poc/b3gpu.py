"""Standard keyed BLAKE3 of a list of GPU tensors (concatenated in order), on the GPU.

A bulk kernel: each thread hashes 16 consecutive chunks (leaf_kernel), and reduce_kernel merges the
chaining values level by level up to the root (configuration K 16, block 128, min blocks 4).  The 8
key words come from a device buffer (a full 256-bit key).  check=True selects a bounds-checked
variant that sets an error flag instead of reading out of bounds.

The BLAKE3 G function, round order and message permutation follow Pearl Research Labs' CUDA
implementation (https://github.com/pearl-research-labs/pearl, miner/pearl-gemm/csrc/blake3/blake3.cuh,
commit d7c517d; ISC License, Copyright (c) 2025-2026 Pearl Research Labs; notice in
THIRD_PARTY_NOTICES.md).

Memory safety: chunk c of tensor m is read at
mbase[m] + (c - fchunk[m]) * 1024 + [0, 1024), inside the tensor because fchunk[m] <= c < fchunk[m+1]
and (fchunk[m+1] - fchunk[m]) * 1024 is the tensor's byte size (host-checked, with 16-byte aligned,
contiguous tensors).  The key buffer is read at indices 0..7 of an 8-word device tensor.
"""
import hashlib
import os

import numpy as np
import torch

BUILD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "b3gpu")
PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
GIDX = [(0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15), (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13),
        (3, 4, 9, 14)]
K, LOGK, BLK, MINB = 16, 4, 128, 4


def _rounds_src():
    s = [list(range(16))]
    for _ in range(6):
        s.append([s[-1][PERM[i]] for i in range(16)])
    return " \\\n  ".join(f"G(s{a}, s{b}, s{c}, s{d}, m[{sg[2 * g]}], m[{sg[2 * g + 1]}], {g});"
                          for sg in s for g, (a, b, c, d) in enumerate(GIDX))


DEV_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
typedef unsigned long long u64; typedef unsigned int u32;
#define F_CHUNK_START 1u
#define F_CHUNK_END 2u
#define F_PARENT 4u
#define F_ROOT 8u
#define F_KEYED 16u

__device__ __forceinline__ u32 madd(u32 x, u32 y, u32 one) {
  u32 r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(one), "r"(y)); return r;
}
__device__ __forceinline__ u32 rotr(u32 x, int n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ u32 rotr16p(u32 x) { u32 r; asm("prmt.b32 %0, %1, 0, 0x1032;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ u32 rotr8p(u32 x) { u32 r; asm("prmt.b32 %0, %1, 0, 0x0321;" : "=r"(r) : "r"(x)); return r; }

// BLAKE3's G (Pearl Research Labs' round order, ISC License; see THIRD_PARTY_NOTICES.md)
__device__ __forceinline__ void gfun(u32& a, u32& b, u32& c, u32& d, u32 x, u32 y, u32 one) {
  a = madd(a, x, one) + b; d = rotr16p(d ^ a); c = c + d; b = rotr(b ^ c, 12);
  a = madd(a, y, one) + b; d = rotr8p(d ^ a);  c = c + d; b = rotr(b ^ c, 7);
}
#define B3_ROUNDS \
  @ROUNDS@

__device__ __forceinline__ void compress(const u32 (&m)[16], u32 (&cv)[8], u32 ctr, u32 flags, u32 one) {
  u32 s0 = cv[0], s1 = cv[1], s2 = cv[2], s3 = cv[3], s4 = cv[4], s5 = cv[5], s6 = cv[6], s7 = cv[7];
  u32 s8 = 0x6A09E667u, s9 = 0xBB67AE85u, s10 = 0x3C6EF372u, s11 = 0xA54FF53Au;
  u32 s12 = ctr, s13 = 0u, s14 = 64u, s15 = flags;
#define G(a, b, c, d, x, y, gi) gfun(a, b, c, d, x, y, one)
  B3_ROUNDS
#undef G
  cv[0] = s0 ^ s8; cv[1] = s1 ^ s9; cv[2] = s2 ^ s10; cv[3] = s3 ^ s11;
  cv[4] = s4 ^ s12; cv[5] = s5 ^ s13; cv[6] = s6 ^ s14; cv[7] = s7 ^ s15;
}

__device__ __forceinline__ void ld16(const char* p, u32& a, u32& b, u32& c, u32& d) {
  asm volatile("ld.global.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p));
}
template <bool CHECK> __device__ __forceinline__ void ld_block(const char* p, u32 (&w)[16]) {
  if (CHECK && p == nullptr) {
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = 0u;
    return;
  }
  #pragma unroll
  for (int i = 0; i < 4; i++) ld16(p + 16 * i, w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
}
__device__ __forceinline__ int find_mat(const u32* __restrict__ fchunk, int M, u32 c) {
  int lo = 0, hi = M;
  while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (__ldg(fchunk + mid) <= c) lo = mid; else hi = mid; }
  return lo;
}
template <bool CHECK> __device__ __forceinline__ const char* chunk_ptr(const u64* __restrict__ mbase,
    const u32* __restrict__ fchunk, int M, int m, u32 c, u32* err) {
  if (CHECK && ((m < 0) | (m >= M))) { atomicOr(err, 2u); return nullptr; }
  const u32 f0 = __ldg(fchunk + m);
  if (CHECK && ((c < f0) | (c >= __ldg(fchunk + m + 1)))) { atomicOr(err, 2u); return nullptr; }
  return (const char*)__ldg(mbase + m) + (u64)(c - f0) * 1024ull;
}

__device__ __forceinline__ void parent_cv(const u32* l, const u32* r, const u32 (&kw)[8], u32 (&o)[8], bool root, u32 one) {
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = l[i]; m[8 + i] = r[i]; o[i] = kw[i]; }
  compress(m, o, 0u, F_KEYED | F_PARENT | (root ? F_ROOT : 0u), one);
}
__device__ __forceinline__ void tree_reduce(u32* tree, u32 v, const u32 (&kw)[8], bool top, u32* dst, u32 one) {
  u32 n = v;
  while (n > 1) {
    const u32 half = n >> 1, nn = (n + 1) >> 1;
    u32 l[8], r[8], o[8];
    const bool act = threadIdx.x < half, carry = (n & 1u) && threadIdx.x == half;
    if (act) {
      #pragma unroll
      for (int i = 0; i < 8; i++) { l[i] = tree[(2 * threadIdx.x) * 9 + i]; r[i] = tree[(2 * threadIdx.x + 1) * 9 + i]; }
    }
    if (carry) {
      #pragma unroll
      for (int i = 0; i < 8; i++) o[i] = tree[(n - 1) * 9 + i];
    }
    __syncthreads();
    if (act) parent_cv(l, r, kw, o, top && nn == 1u, one);
    if (act || carry) {
      #pragma unroll
      for (int i = 0; i < 8; i++) tree[threadIdx.x * 9 + i] = o[i];
    }
    __syncthreads();
    n = nn;
  }
  if (threadIdx.x == 0) {
    #pragma unroll
    for (int i = 0; i < 8; i++) dst[i] = tree[i];
  }
  __syncthreads();
}

// leaf kernel: thread u hashes chunks [u K, min(u K + K, nchunks)) into one chaining value (BLAKE3's
// left-balanced subtree, CV stack in shared memory [LOGK][8][BLK]); gout[u], or out if nunits == 1 (ROOT)
template <int K, int LOGK, int BLK, int MINB, bool CHECK>
__global__ void __launch_bounds__(BLK, MINB) leaf_kernel(const u64* __restrict__ mbase, const u32* __restrict__ fchunk,
    int M, u32 nchunks, u32 nunits, const u32* __restrict__ kwp, u32 one, u32* __restrict__ gout, u32* __restrict__ out,
    u32* err) {
  extern __shared__ u32 stk[];
  __shared__ u32 skw[8];
  if (threadIdx.x < 8) skw[threadIdx.x] = __ldg(kwp + threadIdx.x);
  __syncthreads();
  const u32 u = blockIdx.x * BLK + threadIdx.x;
  if (u >= nunits) return;
  const bool single = nunits == 1u;
  u32 cv[8];
  const u32 c0 = u * (u32)K;
  const u32 n = min((u32)K, nchunks - c0);
  int m = find_mat(fchunk, M, c0);
  const char* p = chunk_ptr<CHECK>(mbase, fchunk, M, m, c0, err);
  u32 A[16], B[16];
  ld_block<CHECK>(p, A);
  int sp = 0;
  for (u32 i = 0; i < n; i++) {
    const u32 c = c0 + i;
    const char* pn = nullptr;
    if (i + 1 < n) {
      const u32 cn = c + 1;
      while (m + 1 < M && cn >= __ldg(fchunk + m + 1)) m++;
      pn = chunk_ptr<CHECK>(mbase, fchunk, M, m, cn, err);
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) cv[k] = skw[k];
    const u32 rootc = (single && n == 1u) ? F_ROOT : 0u;
    #pragma unroll 1
    for (u32 jj = 0; jj < 8; jj++) {
      ld_block<CHECK>((CHECK && p == nullptr) ? nullptr : p + 128 * jj + 64, B);
      compress(A, cv, c, F_KEYED | (jj == 0 ? F_CHUNK_START : 0u), one);
      const char* q = jj < 7 ? ((CHECK && p == nullptr) ? nullptr : p + 128 * jj + 128) : (pn != nullptr ? pn : p);
      ld_block<CHECK>(q, A);
      compress(B, cv, c, F_KEYED | (jj == 7 ? (F_CHUNK_END | rootc) : 0u), one);
    }
    p = pn;
    u32 done = i + 1;
    while ((done & 1u) == 0u) {
      if (CHECK && sp <= 0) { atomicOr(err, 4u); break; }
      sp--;
      u32 msg[16];
      #pragma unroll
      for (int k = 0; k < 8; k++) { msg[k] = stk[(sp * 8 + k) * BLK + threadIdx.x]; msg[8 + k] = cv[k]; cv[k] = skw[k]; }
      const bool root = single && (i + 1 == n) && sp == 0;
      compress(msg, cv, 0u, F_KEYED | F_PARENT | (root ? F_ROOT : 0u), one);
      done >>= 1;
    }
    if (i + 1 < n) {
      if (CHECK && sp >= LOGK) { atomicOr(err, 4u); }
      else {
        #pragma unroll
        for (int k = 0; k < 8; k++) stk[(sp * 8 + k) * BLK + threadIdx.x] = cv[k];
        sp++;
      }
    }
  }
  while (sp > 0) {
    sp--;
    u32 msg[16];
    #pragma unroll
    for (int k = 0; k < 8; k++) { msg[k] = stk[(sp * 8 + k) * BLK + threadIdx.x]; msg[8 + k] = cv[k]; cv[k] = skw[k]; }
    compress(msg, cv, 0u, F_KEYED | F_PARENT | ((single && sp == 0) ? F_ROOT : 0u), one);
  }
  u32* dst = single ? out : gout + (u64)u * 8;
  #pragma unroll
  for (int k = 0; k < 8; k++) dst[k] = cv[k];
}

// one tree level of groups of 2 blockDim.x chaining values per CTA, then the in-CTA levels
__global__ void __launch_bounds__(1024) reduce_kernel(const u32* __restrict__ in, u32 n, const u32* __restrict__ kwp,
    u32 one, u32* gout, u32* out) {
  extern __shared__ u32 tree[];
  u32 kw[8];
  #pragma unroll
  for (int j = 0; j < 8; j++) kw[j] = __ldg(kwp + j);
  const u32 GS = 2 * blockDim.x, base = blockIdx.x * GS, v = min(GS, n - base), n1 = (v + 1) >> 1;
  const bool top = gridDim.x == 1;
  const u32 t = threadIdx.x;
  if (t < (v >> 1)) {
    u32 o[8];
    parent_cv(in + (u64)(base + 2 * t) * 8, in + (u64)(base + 2 * t + 1) * 8, kw, o, top && n1 == 1u, one);
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[t * 9 + i] = o[i];
  } else if ((v & 1u) && t == (v >> 1)) {
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[t * 9 + i] = in[(u64)(base + v - 1) * 8 + i];
  }
  __syncthreads();
  tree_reduce(tree, n1, kw, top, top ? out : gout + (u64)blockIdx.x * 8, one);
}
"""

HOST_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
typedef void (*LFn)(const u64*, const u32*, int, u32, u32, const u32*, u32, u32*, u32*, u32*);
struct Cfg { LFn fn; const u64* mbase; const u32* fchunk; int M; u32 nchunks, nunits; const u32* kw; u32 *b0, *b1, *out, *err;
             int grid, block, smem; };
static std::vector<Cfg> cfgs;
int64_t make_cfg(int64_t check, int64_t mbase, int64_t fchunk, int64_t M, int64_t nchunks, int64_t nunits, int64_t kw,
                 int64_t b0, int64_t b1, int64_t outp, int64_t errp, int64_t grid, int64_t block, int64_t smem) {
  LFn fn = check ? leaf_kernel<@TARGS@, true> : leaf_kernel<@TARGS@, false>;
  TORCH_CHECK(grid >= 1 && grid < (1ll << 31) && nunits >= 1 && nchunks >= 1 && nchunks < (1ll << 32), "b3gpu: grid / chunks");
  TORCH_CHECK(smem >= 0 && smem <= 48 * 1024, "b3gpu: shared memory");
  Cfg c{fn, (const u64*)mbase, (const u32*)fchunk, (int)M, (u32)nchunks, (u32)nunits, (const u32*)kw, (u32*)b0, (u32*)b1,
        (u32*)outp, (u32*)errp, (int)grid, (int)block, (int)smem};
  cfgs.push_back(c);
  return (int64_t)cfgs.size() - 1;
}
void launch(int64_t h) {
  const Cfg& c = cfgs[h];
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  c.fn<<<c.grid, c.block, c.smem, st>>>(c.mbase, c.fchunk, c.M, c.nchunks, c.nunits, c.kw, 1u, c.b0, c.out, c.err);
  u32 n = c.nunits;
  u32 *in = c.b0, *nxt = c.b1;
  const u32 rblock = 1024;
  while (n > 1) {
    const u32 G = 2u * rblock, ng = (n + G - 1) / G;
    reduce_kernel<<<ng, rblock, rblock * 9 * 4, st>>>(in, n, c.kw, 1u, nxt, c.out);
    u32* tmp = in; in = nxt; nxt = tmp; n = ng;
  }
}
"""

CPP_DECL = r"""
int64_t make_cfg(int64_t check, int64_t mbase, int64_t fchunk, int64_t M, int64_t nchunks, int64_t nunits, int64_t kw,
                 int64_t b0, int64_t b1, int64_t outp, int64_t errp, int64_t grid, int64_t block, int64_t smem);
void launch(int64_t h);
"""

_ext = None


def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        src = DEV_SRC.replace("@ROUNDS@", _rounds_src()) + HOST_SRC.replace("@TARGS@", f"{K}, {LOGK}, {BLK}, {MINB}")
        tag = hashlib.sha1((src + CPP_DECL).encode()).hexdigest()[:10]
        bdir = os.path.join(BUILD, tag)
        os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"b3gpu_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=src,
                           functions=["make_cfg", "launch"], extra_cuda_cflags=["-O3", "-std=c++20"],
                           build_directory=bdir, verbose=False)
    return _ext


class Hasher:
    """Keyed BLAKE3 of tensors[0] || tensors[1] || ... (their bytes, in memory order).  Every tensor must
    be a contiguous CUDA tensor, 16-byte aligned, and a whole number of 1024-byte chunks.  The tensors
    are read in place; set up once per set of tensors, launch any number of times."""

    def __init__(self, tensors, key, check=True):
        assert len(key) == 32
        sizes = []
        for i, t in enumerate(tensors):
            nb = t.numel() * t.element_size()
            assert t.is_cuda and t.is_contiguous() and t.data_ptr() % 16 == 0 and t.data_ptr() > 0, i
            assert nb > 0 and nb % 1024 == 0, (i, nb)
            sizes.append(nb // 1024)
        fc = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        nchunks = int(fc[-1])
        assert 1 <= nchunks and nchunks + K < 2 ** 32
        nunits = -(-nchunks // K)
        grid = -(-nunits // BLK)
        smem = LOGK * 8 * BLK * 4
        self.tensors, self.check, self.nchunks = list(tensors), check, nchunks
        self.mbase = torch.tensor(np.array([t.data_ptr() for t in tensors], np.uint64).view(np.int64), device="cuda")
        self.fchunk = torch.from_numpy(fc.astype(np.uint32).view(np.int32)).to("cuda")
        self.kw = torch.from_numpy(np.frombuffer(bytes(key), "<u4").astype(np.uint32).view(np.int32).copy()).to("cuda")
        self.b0 = torch.zeros(nunits * 8, dtype=torch.int32, device="cuda")
        self.b1 = torch.zeros(max(1, -(-nunits // 2048)) * 8, dtype=torch.int32, device="cuda")
        self.misc = torch.zeros(64, dtype=torch.int32, device="cuda")              # out [0, 8), err [32]
        self.h = ext().make_cfg(int(check), self.mbase.data_ptr(), self.fchunk.data_ptr(), len(tensors), nchunks, nunits,
                                self.kw.data_ptr(), self.b0.data_ptr(), self.b1.data_ptr(), self.misc.data_ptr(),
                                self.misc[32:].data_ptr(), grid, BLK, smem)

    def launch(self):
        ext().launch(self.h)

    def digest(self):
        """Run once and return (hash hex, error flag)."""
        self.launch()
        w = self.misc[:8].cpu().numpy().view(np.uint32)
        return b"".join(int(x).to_bytes(4, "little") for x in w).hex(), int(self.misc[32].item()) & 0xFFFFFFFF


def selftest():
    """Official keyed test vectors (whole-chunk lengths) and random multi-tensor messages against the
    CPU reference, with and without bounds checks.  Small inputs only: this is the bring-up."""
    import json
    from . import blake3 as B
    d = json.load(open(B.VECTORS))
    vkey = d["key"].encode()
    rng = np.random.default_rng(1)
    bad, n = 0, 0
    for check in (True, False):
        for c in d["cases"]:
            L = c["input_len"]
            if L == 0 or L % 1024:
                continue
            msg = (np.arange(L) % 251).astype(np.uint8)
            got, err = Hasher([torch.from_numpy(msg).cuda()], vkey, check).digest()
            n += 1
            bad += (got != c["keyed_hash"][:64]) or err != 0
        for shape in ([1], [2], [16], [17], [1, 1], [3, 5, 7], [37], [300], [1000, 24, 5], [2049], [16 * 128 + 1],
                      [1000] * 72):
            key = rng.integers(0, 256, 32, dtype=np.uint8).tobytes()
            parts = [rng.integers(0, 256, s * 1024, dtype=np.uint8) for s in shape]
            got, err = Hasher([torch.from_numpy(p).cuda() for p in parts], key, check).digest()
            want = B.blake3(np.concatenate(parts), key)
            n += 1
            bad += (got != want) or err != 0
    return {"cases": n, "failures": int(bad)}


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["selftest"]:
        r = selftest()
        print("B3GPU_SELFTEST", r, flush=True)
        sys.exit(0 if r["failures"] == 0 else 1)
    if sys.argv[1:] == ["build"]:
        ext()
        print("built", flush=True)
