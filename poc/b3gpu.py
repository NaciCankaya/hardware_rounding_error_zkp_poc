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

`Stream` hashes the same message fed as spans at known chunk offsets, in any order, so its tensors need not be alive
together (round one hashes each layer's key and value rows as the forward produces them).  A span is one launch over
up to MAXP consecutive parts of the message (tensors), one chunk per thread.  Aligned groups of 128 chunks are complete
BLAKE3 subtrees: span_kernel reduces each group that lies inside one span to its chaining value at once, and keeps the
chunk chaining values of the groups a span boundary cuts (one slot of 128 per such group, the boundaries declared up
front); finish joins those groups and runs reduce_kernel over the group values.  A part reads its chunk j as four
256-byte pieces, piece k at ptr + (j / cpr) * row + (4 (j % cpr) + k) * head: a contiguous tensor (cpr 1, row 1024,
head 256) or [rows, heads, 128] 2-byte rows of any strides (cpr = heads / 4; a KV cache read in place).  The host
builds parts from tensor views and checks that the pieces read are exactly the view's elements, that every span starts
at a declared boundary, and that the spans tile the message before the root is read.  Device writes: gcv[g] for
g < ngroups and edges[slot][t] for slot < nslots (checked on the device with check=True).  A launch costs about 30 us
of GPU time and 13 us of CPU time whatever its size (a thread's 16 chained compressions, then 7 tree levels), so a
caller groups small parts into few launches (poc/gpu.R1Stream).
"""
import hashlib
import os
from pathlib import Path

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
// ---- streaming (Stream): spans of the message at known chunk offsets ----
#define GROUP 128u
// one chunk's chaining value (never the root: a streamed message has at least 2 chunks); its 16 blocks are
// 64-byte pieces of four 256-byte pieces, piece k at x + k * head
__device__ __forceinline__ void chunk_cv(const char* x, u64 head, u32 ctr, const u32 (&kw)[8], u32 (&cv)[8], u32 one) {
  u32 A[16], B[16];
  #pragma unroll
  for (int k = 0; k < 8; k++) cv[k] = kw[k];
  ld_block<false>(x, A);
  #pragma unroll 1
  for (u32 j = 0; j < 8; j++) {                // blocks 2j (A) and 2j+1 (B): piece j/2, at 128 (j % 2) and + 64
    ld_block<false>(x + (u64)(j >> 1) * head + (j & 1u) * 128u + 64u, B);
    compress(A, cv, ctr, F_KEYED | (j == 0 ? F_CHUNK_START : 0u), one);
    if (j < 7) ld_block<false>(x + (u64)((j + 1) >> 1) * head + ((j + 1) & 1u) * 128u, A);
    compress(B, cv, ctr, F_KEYED | (j == 7 ? F_CHUNK_END : 0u), one);
  }
}
#define MAXP 80
struct Parts {                                 // a span's parts, by value (2,568 bytes of kernel parameters)
  u64 ptr[MAXP], row[MAXP], head[MAXP];
  u32 start[MAXP + 1], cpr[MAXP];            // part p: the span's chunks [start[p], start[p + 1])
  int np;
};
// block b: group first / GROUP + b; thread t: chunk group * GROUP + t, if inside the span [first, first + n)
template <bool CHECK>
__global__ void __launch_bounds__(GROUP) span_kernel(const Parts P, u32 n,
    u32 first, u32 nchunks, const int* __restrict__ slot_of, u32 ngroups, u32 nslots, const u32* __restrict__ kwp,
    u32 one, u32* __restrict__ gcv, u32* __restrict__ edges, u32* err) {
  __shared__ u32 tree[GROUP * 9];
  u32 kw[8], cv[8];
  #pragma unroll
  for (int j = 0; j < 8; j++) { kw[j] = __ldg(kwp + j); cv[j] = 0u; }
  const u32 g = first / GROUP + blockIdx.x, c = g * GROUP + threadIdx.x;
  if (CHECK && g >= ngroups) { if (threadIdx.x == 0) atomicOr(err, 8u); return; }        // uniform in the block
  const bool mine = c >= first && c - first < n;
  if (mine) {
    const u32 i = c - first;
    int lo = 0, hi = P.np;                     // the part p with start[p] <= i < start[p + 1]
    while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (P.start[mid] <= i) lo = mid; else hi = mid; }
    const u32 j = i - P.start[lo], cpr = P.cpr[lo];
    chunk_cv((const char*)P.ptr[lo] + (u64)(j / cpr) * P.row[lo] + (u64)(4u * (j % cpr)) * P.head[lo], P.head[lo], c,
             kw, cv, one);
  }
  const int s = __ldg(slot_of + g);
  if (s < 0) {                                 // the group lies inside this span: reduce it now
    const u32 v = min(GROUP, nchunks - g * GROUP);
    if (CHECK && (g * GROUP < first || g * GROUP + v > first + n)) { if (threadIdx.x == 0) atomicOr(err, 16u); return; }
    if (threadIdx.x < v) {
      #pragma unroll
      for (int j = 0; j < 8; j++) tree[threadIdx.x * 9 + j] = cv[j];
    }
    __syncthreads();
    tree_reduce(tree, v, kw, false, gcv + (u64)g * 8, one);
  } else if (mine) {                           // cut by a span boundary: keep the chunk's value for finish
    if (CHECK && (u32)s >= nslots) { atomicOr(err, 32u); return; }
    #pragma unroll
    for (int j = 0; j < 8; j++) edges[((u64)s * GROUP + threadIdx.x) * 8 + j] = cv[j];
  }
}
// block s: the cut group group_of[s], from its chunk values; the root itself if it is the only group
__global__ void __launch_bounds__(GROUP) edge_kernel(const u32* __restrict__ edges, const int* __restrict__ group_of,
    u32 nchunks, u32 ngroups, const u32* __restrict__ kwp, u32 one, u32* __restrict__ gcv, u32* __restrict__ out) {
  __shared__ u32 tree[GROUP * 9];
  u32 kw[8];
  #pragma unroll
  for (int j = 0; j < 8; j++) kw[j] = __ldg(kwp + j);
  const u32 s = blockIdx.x, g = (u32)__ldg(group_of + s), v = min(GROUP, nchunks - g * GROUP);
  if (threadIdx.x < v) {
    #pragma unroll
    for (int j = 0; j < 8; j++) tree[threadIdx.x * 9 + j] = edges[((u64)s * GROUP + threadIdx.x) * 8 + j];
  }
  __syncthreads();
  const bool top = ngroups == 1u;
  tree_reduce(tree, v, kw, top, top ? out : gcv + (u64)g * 8, one);
}
"""

HOST_SRC = r"""
#include <vector>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
typedef void (*LFn)(const u64*, const u32*, int, u32, u32, const u32*, u32, u32*, u32*, u32*);
static void reduce_levels(u32* in, u32* nxt, u32 n, const u32* kw, u32* out, cudaStream_t st) {
  const u32 rblock = 1024;
  while (n > 1) {
    const u32 G = 2u * rblock, ng = (n + G - 1) / G;
    reduce_kernel<<<ng, rblock, rblock * 9 * 4, st>>>(in, n, kw, 1u, nxt, out);
    u32* tmp = in; in = nxt; nxt = tmp; n = ng;
  }
}
void launch(int64_t check, int64_t mbase, int64_t fchunk, int64_t M, int64_t nchunks, int64_t nunits, int64_t kw,
            int64_t b0, int64_t b1, int64_t outp, int64_t errp, int64_t grid, int64_t block, int64_t smem) {
  LFn fn = check ? leaf_kernel<@TARGS@, true> : leaf_kernel<@TARGS@, false>;
  TORCH_CHECK(grid >= 1 && grid < (1ll << 31) && nunits >= 1 && nchunks >= 1 && nchunks < (1ll << 32), "b3gpu: grid / chunks");
  TORCH_CHECK(smem >= 0 && smem <= 48 * 1024, "b3gpu: shared memory");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  fn<<<(int)grid, (int)block, (int)smem, st>>>((const u64*)mbase, (const u32*)fchunk, (int)M, (u32)nchunks, (u32)nunits,
                                              (const u32*)kw, 1u, (u32*)b0, (u32*)outp, (u32*)errp);
  reduce_levels((u32*)b0, (u32*)b1, (u32)nunits, (const u32*)kw, (u32*)outp, st);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// one part of a span (the host-side checks of the module docstring): a contiguous tensor's bytes, or the rows of a
// [rows, heads, 128] view of 2-byte values with any strides but the last (1)
static int64_t part_of(const torch::Tensor& t, int dev, Parts& P, int p, int64_t start) {
  TORCH_CHECK(t.is_cuda() && t.get_device() == dev && t.data_ptr() != nullptr &&
              (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16) == 0, "b3gpu: part ", p, " not a 16-byte aligned CUDA tensor");
  const int64_t nb = t.numel() * (int64_t)t.element_size();
  int64_t n, cpr, row, head;
  if (t.is_contiguous()) {
    TORCH_CHECK(nb > 0 && nb % 1024 == 0, "b3gpu: part ", p, ": not whole chunks");
    n = nb / 1024; cpr = 1; row = 1024; head = 256;
  } else {
    TORCH_CHECK(t.dim() == 3 && t.element_size() == 2 && t.size(2) == 128 && t.stride(2) == 1 && t.size(0) >= 1 &&
                t.size(1) >= 4 && t.size(1) % 4 == 0 && t.stride(0) >= 0 && t.stride(1) >= 128 &&
                (2 * t.stride(0)) % 16 == 0 && (2 * t.stride(1)) % 16 == 0, "b3gpu: part ", p, ": strided, not rows");
    n = t.size(0) * t.size(1) / 4; cpr = t.size(1) / 4; row = 2 * t.stride(0); head = 2 * t.stride(1);
  }
  P.ptr[p] = reinterpret_cast<u64>(t.data_ptr()); P.row[p] = (u64)row; P.head[p] = (u64)head; P.cpr[p] = (u32)cpr;
  P.start[p] = (u32)start;
  return n;
}
// one launch over the parts, on the caller's CUDA stream.  Returns the span's chunks.
int64_t span(int64_t check, std::vector<torch::Tensor> ts, int64_t first, int64_t nchunks, int64_t slot_of,
             int64_t ngroups, int64_t nslots, int64_t kw, int64_t gcv, int64_t edges, int64_t errp) {
  const size_t np = ts.size();
  TORCH_CHECK(np >= 1 && np <= MAXP, "b3gpu: span parts");
  const int dev = ts[0].get_device();
  Parts P;
  P.np = (int)np;
  int64_t total = 0;
  for (size_t p = 0; p < np; p++) total += part_of(ts[p], dev, P, (int)p, total);
  P.start[np] = (u32)total;
  TORCH_CHECK(first >= 0 && first + total <= nchunks && nchunks >= 2 && nchunks < (1ll << 31) &&
              ngroups == (nchunks + GROUP - 1) / GROUP, "b3gpu: span");
  const int64_t grid = (first + total - 1) / GROUP - first / GROUP + 1;
  auto fn = check ? span_kernel<true> : span_kernel<false>;
  fn<<<(int)grid, GROUP, 0, at::cuda::getCurrentCUDAStream(dev).stream()>>>(P, (u32)total, (u32)first, (u32)nchunks,
      (const int*)slot_of, (u32)ngroups, (u32)nslots, (const u32*)kw, 1u, (u32*)gcv, (u32*)edges, (u32*)errp);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return total;
}
void finish(int64_t edges, int64_t group_of, int64_t nslots, int64_t nchunks, int64_t ngroups, int64_t kw, int64_t gcv,
            int64_t b1, int64_t outp) {
  TORCH_CHECK(nchunks >= 2 && ngroups == (nchunks + GROUP - 1) / GROUP && nslots >= 0 && nslots <= ngroups &&
              (ngroups > 1 || nslots == 1), "b3gpu: finish");
  cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
  if (nslots > 0)
    edge_kernel<<<(int)nslots, GROUP, 0, st>>>((const u32*)edges, (const int*)group_of, (u32)nchunks, (u32)ngroups,
                                               (const u32*)kw, 1u, (u32*)gcv, (u32*)outp);
  reduce_levels((u32*)gcv, (u32*)b1, (u32)ngroups, (const u32*)kw, (u32*)outp, st);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

CPP_DECL = r"""
#include <vector>
#include <torch/extension.h>
void launch(int64_t check, int64_t mbase, int64_t fchunk, int64_t M, int64_t nchunks, int64_t nunits, int64_t kw,
            int64_t b0, int64_t b1, int64_t outp, int64_t errp, int64_t grid, int64_t block, int64_t smem);
int64_t span(int64_t check, std::vector<torch::Tensor> ts, int64_t first, int64_t nchunks, int64_t slot_of,
             int64_t ngroups, int64_t nslots, int64_t kw, int64_t gcv, int64_t edges, int64_t errp);
void finish(int64_t edges, int64_t group_of, int64_t nslots, int64_t nchunks, int64_t ngroups, int64_t kw, int64_t gcv,
            int64_t b1, int64_t outp);
void decode_hidden(torch::Tensor, std::vector<int64_t>, int64_t, int64_t, torch::Tensor, torch::Tensor, torch::Tensor);
torch::Tensor decode_finish(torch::Tensor, std::vector<int64_t>, int64_t, std::vector<torch::Tensor>,
                            torch::Tensor, torch::Tensor, torch::Tensor);
"""

_ext = None


def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        src = DEV_SRC.replace("@ROUNDS@", _rounds_src()) + HOST_SRC.replace("@TARGS@", f"{K}, {LOGK}, {BLK}, {MINB}")
        src += Path(__file__).with_name("decode_hash.cu").read_text()
        tag = hashlib.sha1((src + CPP_DECL).encode()).hexdigest()[:10]
        bdir = os.path.join(BUILD, tag)
        os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"b3gpu_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=src,
                           functions=["launch", "span", "finish", "decode_hidden", "decode_finish"],
                           extra_cuda_cflags=["-O3", "-std=c++20"],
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
        self.args = (int(check), self.mbase.data_ptr(), self.fchunk.data_ptr(), len(tensors), nchunks, nunits,
                     self.kw.data_ptr(), self.b0.data_ptr(), self.b1.data_ptr(), self.misc.data_ptr(),
                     self.misc[32:].data_ptr(), grid, BLK, smem)

    def launch(self):
        ext().launch(*self.args)

    def digest(self):
        """Run once and return (hash hex, error flag)."""
        self.launch()
        return _root(self.misc)


def _root(misc):
    w = misc[:8].cpu().numpy().view(np.uint32)
    return b"".join(int(x).to_bytes(4, "little") for x in w).hex(), int(misc[32].item()) & 0xFFFFFFFF


GROUP, MAXP = 128, 80


class _Timed:
    def _timed(self, fn):
        if self.events is None:
            return fn()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        r = fn()
        e1.record()
        self.events.append((e0, e1))
        return r

    def gpu_seconds(self):
        torch.cuda.synchronize()
        return sum(a.elapsed_time(b) for a, b in self.events) / 1e3


class Stream(_Timed):
    """Keyed BLAKE3 of a message of `nchunks` 1024-byte chunks, fed as spans at known chunk offsets in any order, each
    hashed when added: the tensors need not be alive together, and the stream keeps 32 bytes per 128 chunks plus 4 KB
    per span boundary inside a group.  starts: every span's first chunk, declared up front (a span may start only
    there).  One use: add every span once (they must tile the message), then digest.  timing: record each launch's GPU
    time (CUDA events; gpu_seconds() after digest)."""

    def __init__(self, nchunks, key, starts, check=True, timing=False):
        assert len(key) == 32 and 2 <= nchunks < 2 ** 31 - GROUP, nchunks
        self.nchunks, self.ngroups, self.check = nchunks, -(-nchunks // GROUP), check
        self.starts = {0} | {int(x) for x in starts}
        assert all(0 <= x < nchunks for x in self.starts), starts
        cut = sorted({x // GROUP for x in self.starts if x % GROUP}) if self.ngroups > 1 else [0]
        self.nslots, ng = len(cut), self.ngroups
        tables = np.full(ng + max(1, len(cut)) + 8, -1, np.int32)               # slot_of | group_of | key: one copy
        tables[cut] = np.arange(len(cut), dtype=np.int32)
        tables[ng:ng + len(cut)] = cut
        tables[-8:] = np.frombuffer(bytes(key), "<u4").view(np.int32)
        self.tables = torch.from_numpy(tables).to("cuda")
        ns = max(1, self.nslots) * GROUP * 8
        self.work = torch.empty(ng * 8 + ns + max(1, -(-ng // 2048)) * 8, dtype=torch.int32, device="cuda")
        self.misc = torch.zeros(64, dtype=torch.int32, device="cuda")          # out [0, 8), err [32]
        # every word of work is written before it is read: gcv (every group), edges (the cut groups' chunks, all
        # covered once the spans tile the message, which digest checks first), b1 (by reduce_kernel)
        p, w = self.tables.data_ptr(), self.work.data_ptr()
        self._slot_of, self._group_of, self._kw = p, p + 4 * ng, p + 4 * (len(tables) - 8)
        self._gcv, self._edges, self._b1 = w, w + 4 * ng * 8, w + 4 * (ng * 8 + ns)
        self.spans, self.events = [], [] if timing else None

    def add(self, first, *tensors):
        """One launch over consecutive parts of the message from chunk `first`: at most MAXP tensors, each contiguous
        (its bytes, whole chunks) or the rows of a [rows, heads, 128] view of 2-byte values with any strides but the
        last (row r's heads in order, as if contiguous: a KV cache's [heads, positions, 128] slice transposed, read in
        place).  The kernel reads exactly the tensors' elements (checked on the host, in `span`)."""
        assert self.spans is not None, "Stream: one use"
        assert first in self.starts, first
        args = (int(self.check), list(tensors), first, self.nchunks, self._slot_of, self.ngroups, self.nslots, self._kw,
                self._gcv, self._edges, self.misc.data_ptr() + 128)
        self.spans.append((first, self._timed(lambda: ext().span(*args))))

    def digest(self):
        """(root hex, error flag), after checking the spans tile the message."""
        spans, self.spans = sorted(self.spans), None
        end = 0
        for first, n in spans:
            assert first == end, ("Stream: spans must tile the message", first, end)
            end = first + n
        assert end == self.nchunks and {f for f, _ in spans} == self.starts, (end, self.nchunks)
        self._timed(lambda: ext().finish(self._edges, self._group_of, self.nslots, self.nchunks, self.ngroups, self._kw,
                                         self._gcv, self._b1, self.misc.data_ptr()))
        return _root(self.misc)


class DecodeStream(_Timed):
    """Qwen3-4B's per-sequence R1 trees. Consume hidden rows at each forward, then finish the
    batch from the generated IDs and HF cache. The GPU keeps three boundary groups and one
    chaining value per complete group of hidden chunks per sequence (decode_hash.cu)."""

    def __init__(self, lens, new, keys, device, timing=False):
        if len(lens) != len(keys) or not all(len(k) == 32 for k in keys):
            raise ValueError("decode needs one 32-byte key per sequence")
        self.lens, self.new, self.step = list(lens), new, 0
        self.keys = torch.from_numpy(np.frombuffer(b"".join(keys), "<i4").copy()).to(device)
        self.err = torch.zeros(len(lens), device=device, dtype=torch.int32)
        self.events = [] if timing else None

    def add(self, hidden):
        if self.step == 0:                   # allocate after the prompt's peak, when its last layer returns
            m = max(self.lens) + self.new - 1
            groups = (5 * m + (m + 256) // 256 + GROUP - 1) // GROUP
            self.table = self.keys.new_empty((len(self.lens), 3 * GROUP + groups, 8))
        self._timed(lambda: ext().decode_hidden(hidden, self.lens, self.new, self.step, self.keys, self.table, self.err))
        self.step += 1

    def digest(self, sequences, cache):
        if self.step != self.new:
            raise ValueError(f"expected {self.new} hidden outputs, got {self.step}")
        kv = [t for layer in cache.layers for t in (layer.keys, layer.values)]
        roots = self._timed(lambda: ext().decode_finish(sequences, self.lens, self.new, kv, self.keys, self.table, self.err))
        return [r.tobytes().hex() for r in roots.cpu().numpy()], self.err.tolist()


def hash_parts(tensors, key, check=True, timing=False):
    """Keyed BLAKE3 of tensors[0] || tensors[1] || ... (parts as in Stream.add: contiguous, or strided rows read in place),
    in spans of at most MAXP parts.  Returns (root hex, error flag, message bytes, the stream)."""
    sizes = [t.numel() * t.element_size() // 1024 for t in tensors]       # contiguous or rows: 2 bytes x elements
    firsts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    groups = [list(range(i, min(i + MAXP, len(tensors)))) for i in range(0, len(tensors), MAXP)]
    st = Stream(int(firsts[-1]), key, [int(firsts[g[0]]) for g in groups], check, timing)
    for g in groups:
        st.add(int(firsts[g[0]]), *[tensors[i] for i in g])
    root, err = st.digest()
    return root, err, int(firsts[-1]) * 1024, st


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


def selftest_stream(seed=2):
    """Stream against the CPU reference: official keyed vectors (whole chunks, at least 2); random messages of 2 to
    20,000 chunks cut at random boundaries into pieces, runs of 1 to 5 consecutive pieces making one span (spans shorter
    than a group, groups cut more than once, cuts on group boundaries), spans added in random order, each piece
    contiguous or a strided [rows, heads, 128] view inside a larger
    [batch, heads, positions, 128] tensor (heads 4, 8, 16), with and without device checks.  Plus one span of 80
    parts."""
    import json
    from . import blake3 as B
    d = json.load(open(B.VECTORS))
    vkey = d["key"].encode()
    rng = np.random.default_rng(seed)
    bad, n = [], 0

    def tensor(part, strided):
        """The bytes as a contiguous tensor, or as a strided [rows, heads, 128] view inside a larger tensor."""
        heads = int(rng.choice([4, 8, 16]))
        nch = part.size // 1024
        if strided and nch % (heads // 4) == 0 and rng.random() < 0.7:
            rows = nch // (heads // 4)
            a = part.view(np.int16).reshape(rows, heads, 128)
            pad, b = int(rng.integers(0, 5)), int(rng.integers(0, 2))
            big = torch.zeros((2, heads, pad + rows + 3, 128), dtype=torch.int16)
            big[b, :, pad:pad + rows] = torch.from_numpy(np.ascontiguousarray(a.transpose(1, 0, 2)))
            return big.cuda()[b, :, pad:pad + rows].transpose(0, 1)
        return torch.from_numpy(part.copy()).cuda()

    def run(msg, key, cuts, check, strided):
        nch = msg.size // 1024
        bounds = [0] + sorted(cuts) + [nch]
        # spans: runs of consecutive pieces, up to 5 parts each, some at the bounds of a span; the rest are part bounds
        spans, i = [], 0
        while i < len(bounds) - 1:
            k = int(rng.integers(1, 6))
            spans.append(bounds[i:min(i + k, len(bounds) - 1) + 1])
            i += k
        st = Stream(nch, key, [sp[0] for sp in spans], check)
        keep = []
        for j in rng.permutation(len(spans)):
            sp = spans[j]
            ts = [tensor(msg[a * 1024:b * 1024], strided) for a, b in zip(sp[:-1], sp[1:])]
            st.add(sp[0], *ts)
            keep += ts
        return st.digest()

    for check in (True, False):
        for c in d["cases"]:
            L = c["input_len"]
            if L < 2048 or L % 1024:
                continue
            msg = (np.arange(L) % 251).astype(np.uint8)
            for cuts in ([], list(range(1, L // 1024))):
                got, err = run(msg, vkey, cuts, check, False)
                n += 1
                if got != c["keyed_hash"][:64] or err:
                    bad.append(("vector", L, len(cuts), check))
        for nch in (2, 3, 127, 128, 129, 255, 256, 257, 300, 1000, 5000, 20000):
            for trial in range(3):
                key = rng.integers(0, 256, 32, dtype=np.uint8).tobytes()
                msg = rng.integers(0, 256, nch * 1024, dtype=np.uint8)
                k = int(rng.integers(0, min(nch - 1, 80) + 1))
                cuts = sorted(set(rng.choice(np.arange(1, nch), size=k, replace=False).tolist())) if k else []
                if trial == 2 and nch > 256:
                    cuts = sorted(set(cuts) | {128, 256})                  # cuts on group boundaries
                got, err = run(msg, key, cuts, check, True)
                n += 1
                if got != B.blake3(msg, key) or err:
                    bad.append(("random", nch, len(cuts), check, err))
        key = rng.integers(0, 256, 32, dtype=np.uint8).tobytes()            # one span of MAXP parts
        msg = rng.integers(0, 256, 3 * MAXP * 1024, dtype=np.uint8)
        st = Stream(3 * MAXP, key, [0], check)
        ts = [tensor(msg[3 * i * 1024:3 * (i + 1) * 1024], False) for i in range(MAXP)]
        st.add(0, *ts)
        got, err = st.digest()
        n += 1
        if got != B.blake3(msg, key) or err:
            bad.append(("80 parts", check, err))
    return {"cases": n, "failures": len(bad), "failed": bad[:10]}


def selftest_decode(seed=3):
    """DecodeStream (decode_hash.cu) against the CPU reference (r1.message, keyed BLAKE3) on random Qwen3-4B-shaped
    batches: the shortest sequence (1 prompt token, 2 generated), unequal prompts in one batch, token ids across a
    256-id chunk, a prompt whose hidden rows end exactly on a 128-chunk group, generated rows crossing groups inside
    a step, and trees of two reduction levels."""
    from types import SimpleNamespace
    from . import blake3 as B
    from . import r1 as R1
    from . import slices
    d = slices.Dims()
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def bits(t):
        return t.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)

    def on_group(new):
        """A prompt length whose hidden rows end on a group boundary (after the token ids' chunks)."""
        return next(p for p in range(1, 4000) if (R1.tokens_padded(p + new) // 256 + 5 * p) % GROUP == 0)

    bad, n = [], 0
    for lens, new in (([1], 2), ([3, 1], 2), ([1, 25, 106, 250, 251], 6), ([255, 256, 257], 3), ([on_group(40)], 40),
                      ([20, 7, 1], 60)):
        nb, P = len(lens), max(lens)
        T = P + new - 1                                    # hidden rows and cache positions per sequence, padding included
        keys = [hashlib.sha256(bytes([seed, b])).digest() for b in range(nb)]
        ids = torch.randint(0, d.vocab, (nb, P + new), device="cuda", generator=gen)
        hidden = torch.randn(nb, T, d.hidden, dtype=torch.bfloat16, device="cuda", generator=gen)
        kv = torch.randn(d.layers, 2, nb, d.kv_heads, T, d.head_dim, dtype=torch.bfloat16, device="cuda", generator=gen)
        cache = SimpleNamespace(layers=[SimpleNamespace(keys=k, values=v) for k, v in kv])   # HF's cache layout
        st = DecodeStream(lens, new, keys, ids.device)
        st.add(hidden[:, :P].contiguous())                 # the prompt forward's last layer
        for i in range(P, T):
            st.add(hidden[:, i:i + 1].contiguous())        # one row per generated token
        roots, errs = st.digest(ids, cache)
        for b, length in enumerate(lens):
            pad, m = P - length, length + new - 1
            k, v = (bits(kv[:, j, b, :, pad:].transpose(1, 2)) for j in (0, 1))       # [layers, m, kv_heads, head_dim]
            msg = R1.message({"tokens": ids[b, pad:].cpu().numpy(), "hidden": bits(hidden[b, pad:]), "k": k, "v": v},
                             d, m, n_tokens=m + 1)
            n += 1
            if roots[b] != B.blake3(msg, keys[b]) or errs[b]:
                bad.append((lens, new, b, errs[b]))
    return {"cases": n, "failures": len(bad), "failed": bad[:10]}


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["selftest"]:
        r = selftest()
        print("B3GPU_SELFTEST", r, flush=True)
        r2 = selftest_stream()
        print("B3GPU_STREAM_SELFTEST", r2, flush=True)
        r3 = selftest_decode()
        print("B3GPU_DECODE_SELFTEST", r3, flush=True)
        sys.exit(0 if r["failures"] == 0 and r2["failures"] == 0 and r3["failures"] == 0 else 1)
    if sys.argv[1:] == ["build"]:
        ext()
        print("built", flush=True)
