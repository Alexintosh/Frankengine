#include "model/tp_runtime.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace ingine::model {
namespace {
using kernels::head::Candidate;

__device__ bool better(Candidate next, Candidate best) {
  return next.val > best.val || (next.val == best.val && next.global_id < best.global_id);
}

__global__ void store_candidate(const float* logits, const int32_t* index, int begin, int m, int stride, Candidate* local) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m) return;
  local[row] = {logits[std::size_t(row) * stride + index[row]], begin + index[row]};
}

__global__ void merge_candidates(const Candidate* ranks, int32_t* token, int m, int tp_size) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m) return;
  Candidate best = ranks[row];
  for (int rank = 1; rank < tp_size; ++rank) {
    const Candidate next = ranks[rank * m + row];
    if (better(next, best)) best = next;
  }
  token[row] = best.global_id;
}

template <int Ranks>
__global__ void merge_top16(const Candidate* ranks, int rows, int32_t* ids, float* values) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  constexpr int top_k = 16;
  const int rank_stride = rows * top_k;
  ranks += row * top_k;
  int cursor[Ranks]{};
  for (int i = 0; i < top_k; ++i) {
    Candidate best = ranks[cursor[0]];
    int winner = 0;
#pragma unroll
    for (int rank = 1; rank < Ranks; ++rank) {
      const auto next = ranks[rank * rank_stride + cursor[rank]];
      if (better(next, best)) {
        best = next;
        winner = rank;
      }
    }
#pragma unroll
    for (int rank = 0; rank < Ranks; ++rank) cursor[rank] += winner == rank;
    ids[row * top_k + i] = best.global_id;
    values[row * top_k + i] = best.val;
  }
}

__global__ void narrow_hidden(const float* in, __nv_bfloat16* out, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}
}  // namespace

void tp_store_candidate(const float* logits, const int32_t* index, int begin, int m, int stride, Candidate* local, cudaStream_t s) {
  if (m <= 0) return;
  const int threads = std::min(m, 128);
  store_candidate<<<(m + threads - 1) / threads, threads, 0, s>>>(logits, index, begin, m, stride, local);
  CUDA_CHECK(cudaGetLastError());
}

void tp_merge_candidates(const Candidate* ranks, int32_t* token, int m, cudaStream_t s, int tp_size) {
  const int threads = std::min(m, 128);
  merge_candidates<<<(m + threads - 1) / threads, threads, 0, s>>>(ranks, token, m, tp_size);
  CUDA_CHECK(cudaGetLastError());
}

void tp_merge_top16(const Candidate* ranks, int rows, int tp_size, int32_t* ids, float* values, cudaStream_t s) {
  const int threads = std::min(rows, 128);
  const int blocks = (rows + threads - 1) / threads;
  switch (tp_size) {
    case 1: merge_top16<1><<<blocks, threads, 0, s>>>(ranks, rows, ids, values); break;
    case 2: merge_top16<2><<<blocks, threads, 0, s>>>(ranks, rows, ids, values); break;
    case 4: merge_top16<4><<<blocks, threads, 0, s>>>(ranks, rows, ids, values); break;
    case 8: merge_top16<8><<<blocks, threads, 0, s>>>(ranks, rows, ids, values); break;
    default: throw std::invalid_argument("invalid top-16 merge TP size");
  }
  CUDA_CHECK(cudaGetLastError());
}

void tp_narrow_hidden(const float* in, __nv_bfloat16* out, std::size_t n, cudaStream_t s) {
  narrow_hidden<<<(n + 255) / 256, 256, 0, s>>>(in, out, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::model
