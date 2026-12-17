// Qwen3-4B decode, compiled with b3gpu.py. Each sequence has its own key, chunk counters and tree.
// A position contributes 5 hidden chunks and 2 chunks for each of the 72 K/V tensors (r1.segments).
#include <c10/cuda/CUDAGuard.h>

using T = torch::Tensor;
constexpr u32 EDGES = 3 * GROUP;
struct Batch {
  u32 rows, pad[256];          // rows includes left padding and excludes the final generated ID
};
struct Cache {
  const char* kv[72];          // alternating K,V, each contiguous BF16 [batch, 8, rows, 128]
};

__host__ __device__ inline u32 ceil_groups(u32 n) { return (n + GROUP - 1) / GROUP; }
__host__ __device__ inline u32 id_chunks(u32 m) { return (m + 256) / 256; }  // m + 1 uint32 IDs
__host__ __device__ inline u32 chunks(u32 m) { return id_chunks(m) + 149 * m; }

// Defer the first hidden group until the token IDs are known. Later groups alternate between two
// slots so a step can finish one and start the next in parallel. Only the unfinished edges need
// per-chunk storage. Completed groups keep a single chaining value each, starting at EDGES.
__device__ inline u32 slot(u32 g, u32 first, u32 t) {
  return g == first ? t : GROUP * (1 + (g & 1)) + t;
}

__global__ void __launch_bounds__(GROUP) ingest_rows(const char* x, Batch batch, u32 pitch, u32 steps,
    u32 step, const u32* keys, u32* table, u32 width, u32* err) {
  const u32 b = blockIdx.y, t = threadIdx.x, pad = batch.pad[b], m = batch.rows - pad;
  const u32 prompt = m + 1 - steps, ids = id_chunks(m), first = ids / GROUP;
  const u32 start = ids + (step ? 5 * (prompt + step - 1) : 0), end = start + (step ? 5 : 5 * prompt);
  const u32 g = start / GROUP + blockIdx.x, c = g * GROUP + t;
  if (g * GROUP >= end) return;
  if (EDGES + g >= width || end > ids + 5 * m || (!step && pad + prompt > pitch)) {
    if (t == 0) atomicOr(err + b, 8u);
    return;
  }
  u32* row = table + 8ull * b * width;
  const bool full = g > first && (g + 1) * GROUP <= end;
  u32 kw[8], cv[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) kw[j] = keys[8 * b + j];
  if (start <= c && c < end) {
    const u64 offset = (u64)b * pitch + (step ? 0 : pad);
    chunk_cv(x + 5120 * offset + 1024ull * (c - start), 256, c, kw, cv, 1);
    if (!full) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) row[8 * slot(g, first, t) + j] = cv[j];
    }
  } else if (full) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) cv[j] = row[8 * slot(g, first, t) + j];
  }
  if (full) {
    __shared__ u32 tree[GROUP * 9];
    #pragma unroll
    for (int j = 0; j < 8; ++j) tree[t * 9 + j] = cv[j];
    __syncthreads();
    tree_reduce(tree, GROUP, kw, false, row + 8 * (EDGES + g), 1);
  }
}

__global__ void pack_ids(Batch batch, const int64_t* seq, u32* ids, u32 stride) {
  const u32 b = blockIdx.x, pad = batch.pad[b], m = batch.rows - pad;
  for (u32 j = threadIdx.x; j < id_chunks(m) * 256; j += blockDim.x)
    ids[(u64)b * stride + j] = j <= m ? (u32)seq[(u64)b * (batch.rows + 1) + pad + j] : 0;
}

// One block per group and sequence, reading the cache in token-major order without gathering it.
__global__ void __launch_bounds__(GROUP) join_kv(Batch batch, Cache cache, const u32* keys, const u32* ids,
    u32 stride, const u32* table, u32 width, u32* output, u32* err) {
  const u32 b = blockIdx.y, g = blockIdx.x, pad = batch.pad[b], m = batch.rows - pad;
  const u32 tc = id_chunks(m), first = tc / GROUP, end = tc + 5 * m, n = chunks(m);
  if (g * GROUP >= n) return;
  const u32 t = threadIdx.x, c = g * GROUP + t;
  const u32* row = table + 8ull * b * width;
  u32* dest = output + ((u64)b * gridDim.x + g) * 8;
  if (g > first && (g + 1) * GROUP <= end) {
    if (EDGES + g >= width) { if (t == 0) atomicOr(err + b, 8u); return; }
    if (t < 8) dest[t] = row[8 * (EDGES + g) + t];
    return;
  }
  __shared__ u32 tree[GROUP * 9];
  u32 kw[8], cv[8] = {};
  #pragma unroll
  for (int j = 0; j < 8; ++j) kw[j] = keys[b * 8 + j];
  if (c < n) {
    if (c < tc) {
      chunk_cv((const char*)(ids + (u64)b * stride + c * 256), 256, c, kw, cv, 1);
    } else if (c < end) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) cv[j] = row[8 * slot(g, first, t) + j];
    } else {
      const u32 d = c - end, part = d / (2 * m), q = d % (2 * m);
      const u64 head = 256ull * batch.rows;
      if (part >= 72 || pad + q / 2 >= batch.rows) atomicOr(err + b, 16u);
      else {
        const char* p = cache.kv[part] + head * (8 * b + 4 * (q % 2)) + 256ull * (pad + q / 2);
        chunk_cv(p, head, c, kw, cv, 1);
      }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) tree[t * 9 + j] = cv[j];
  }
  __syncthreads();
  tree_reduce(tree, min(GROUP, n - g * GROUP), kw, false, dest, 1);
}

__global__ void reduce_batch(Batch batch, const u32* keys, const u32* in, u32 stride, u32 scale,
    u32* next, u32* roots) {
  __shared__ u32 tree[GROUP * 9];
  const u32 b = blockIdx.y, g = blockIdx.x, t = threadIdx.x;
  const u32 n = (chunks(batch.rows - batch.pad[b]) - 1) / scale + 1;
  if (n == 1 || g * GROUP >= n) return;     // shorter sequences can finish at an earlier level
  const u32 c = g * GROUP + t;
  u32 kw[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    kw[j] = keys[b * 8 + j];
    if (c < n) tree[t * 9 + j] = in[((u64)b * stride + c) * 8 + j];
  }
  __syncthreads();
  const bool top = n <= GROUP;
  tree_reduce(tree, min(GROUP, n - g * GROUP), kw, top, top ? roots + b * 8 : next + ((u64)b * gridDim.x + g) * 8, 1);
}

static u32* words(const T& t) { return reinterpret_cast<u32*>(t.data_ptr<int32_t>()); }

static Batch checked_batch(const std::vector<int64_t>& lens, int64_t steps, T keys, T table, T err) {
  const int64_t B = lens.size();
  TORCH_CHECK(B >= 1 && B <= 256 && steps >= 2 && *std::min_element(lens.begin(), lens.end()) >= 1);
  const int64_t P = *std::max_element(lens.begin(), lens.end());
  TORCH_CHECK(steps <= UINT32_MAX / 150 && P <= UINT32_MAX / 150 - steps, "decode chunk count overflow");
  Batch batch{};
  batch.rows = P + steps - 1;
  for (int b = 0; b < B; ++b) batch.pad[b] = P - lens[b];
  const u32 width = EDGES + ceil_groups(id_chunks(batch.rows) + 5 * batch.rows);
  TORCH_CHECK(keys.is_cuda() && table.device() == keys.device() && err.device() == keys.device() &&
              keys.is_contiguous() && table.is_contiguous() && err.is_contiguous() &&
              keys.numel() == B * 8 && err.numel() == B && table.numel() == B * width * 8);
  return batch;
}

void decode_hidden(T x, std::vector<int64_t> lens, int64_t steps, int64_t step, T keys, T table, T err) {
  const Batch batch = checked_batch(lens, steps, keys, table, err);
  const int64_t B = lens.size(), width = table.numel() / (8 * B);
  TORCH_CHECK(step >= 0 && step < steps && x.device() == keys.device() && x.is_contiguous() &&
              x.scalar_type() == torch::kBFloat16 && (uintptr_t)x.data_ptr() % 16 == 0 && x.dim() == 3 &&
              x.size(0) == B && x.size(1) == (step ? 1 : batch.rows + 1 - steps) && x.size(2) == 2560);
  c10::cuda::CUDAGuard guard(x.device());
  const int grid = step ? 2 : width - EDGES;
  ingest_rows<<<dim3(grid, B), GROUP, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const char*)x.data_ptr(), batch, x.size(1), steps, step, words(keys), words(table), width, words(err));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

T decode_finish(T seq, std::vector<int64_t> lens, int64_t steps, std::vector<T> kv, T keys, T table, T err) {
  const Batch batch = checked_batch(lens, steps, keys, table, err);
  const int64_t B = lens.size(), width = table.numel() / (8 * B);
  TORCH_CHECK(seq.device() == keys.device() && seq.is_contiguous() && seq.scalar_type() == torch::kInt64 &&
              seq.dim() == 2 && seq.size(0) == B && seq.size(1) == batch.rows + 1 && kv.size() == 72);
  c10::cuda::CUDAGuard guard(seq.device());
  Cache cache{};
  for (int i = 0; i < 72; ++i) {
    const T& x = kv[i];
    TORCH_CHECK(x.device() == seq.device() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 &&
                x.dim() == 4 && x.size(0) == B && x.size(1) == 8 && x.size(2) == batch.rows && x.size(3) == 128 &&
                (uintptr_t)x.data_ptr() % 16 == 0, "unexpected decode KV layout at part ", i);
    cache.kv[i] = (const char*)x.data_ptr();
  }
  const int64_t stride = id_chunks(batch.rows) * 256;
  u32 count = ceil_groups(chunks(batch.rows));
  auto ids = torch::empty({B, stride}, keys.options()), roots = torch::empty({B, 8}, keys.options());
  auto a = torch::empty({B, count, 8}, keys.options()), next = torch::empty({B, ceil_groups(count), 8}, keys.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  pack_ids<<<B, GROUP, 0, stream>>>(batch, seq.data_ptr<int64_t>(), words(ids), stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  join_kv<<<dim3(count, B), GROUP, 0, stream>>>(batch, cache, words(keys), words(ids), stride, words(table),
                                               width, words(a), words(err));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  for (u32 scale = GROUP; count > 1; scale *= GROUP) {
    const u32 n = ceil_groups(count);
    reduce_batch<<<dim3(n, B), GROUP, 0, stream>>>(batch, words(keys), words(a), count, scale, words(next), words(roots));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    std::swap(a, next);
    count = n;
  }
  return roots;
}
