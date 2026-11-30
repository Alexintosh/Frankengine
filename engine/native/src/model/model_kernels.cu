#include <type_traits>
#include "model/model_kernels.h"

#include "core/device.h"

#include <math_constants.h>
#include <stdexcept>

namespace ingine::model {
namespace {

__global__ void f32_to_bf16_rows_kernel(const float* __restrict__ src, int rows, int cols,
                                        __nv_bfloat16* __restrict__ dst, long long dst_stride) {
  const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= (long long)rows * cols) return;
  const long long r = i / cols, c = i % cols;
  dst[r * dst_stride + c] = __float2bfloat16_rn(src[i]);
}

constexpr int kThreads = 256;
constexpr int kRowVec = CONV_ROW_FLOATS / 4;     // float4 per visit across the four conv states (1664)

// float4 q of [visit][k | v | attn | mlp] -> (tensor, visit, float4 column, float4 per row of the tensor)
struct ConvAt {
  int t, v, c, cols;
};
__device__ __forceinline__ ConvAt conv_at(int q, int kv_dim = KV_DIM) {
  const int row_vec = 2 * (kv_dim + HIDDEN) / 4;
  const int v = q / row_vec, c = q % row_vec;
  const int k4 = kv_dim / 4, h4 = HIDDEN / 4;
  if (c < k4) return {0, v, c, k4};
  if (c < 2 * k4) return {1, v, c - k4, k4};
  if (c < 2 * k4 + h4) return {2, v, c - 2 * k4, h4};
  return {3, v, c - 2 * k4 - h4, h4};
}

__device__ __forceinline__ float4* conv_row(float* const* conv, const ConvAt& a, int row) {
  return reinterpret_cast<float4*>(conv[a.t]) + (std::size_t(a.v) * 3 + row) * a.cols + a.c;
}

template <bool RingFp8>
__device__ __forceinline__ uint4* ring_row(void* ring, int r, int slot, int kv_dim = KV_DIM) {
  using Elem = std::conditional_t<RingFp8, std::uint8_t, __nv_bfloat16>;
  return reinterpret_cast<uint4*>(static_cast<Elem*>(ring) + (std::size_t(r) * WINDOW + slot) * kv_dim);
}

unsigned blocks_for(long long items) { return unsigned((items + kThreads - 1) / kThreads); }

struct StepInputs {
  long long tokens[kMaxDecodeWidth];
  long long pos;
  int m;
};

__global__ void set_step_inputs_kernel(StepInputs in, long long* __restrict__ token, long long* __restrict__ pos) {
  const int i = threadIdx.x;
  if (i < in.m) token[i] = in.tokens[i];
  if (i == 0) *pos = in.pos;
}

// items: conv row 0 (kConvVecs float4), ring k and v slots (40 * 2 * kRingVec uint4), ring positions (40)
template <bool RefCoda, bool RingFp8>
__global__ void chain_advance_kernel(const int* __restrict__ sampled, long long* __restrict__ token,
                                     long long* __restrict__ pos, int position, volatile int* host_token,
                                     StatePtrs st, StepUndo undo) {
  constexpr int rings = NUM_SLIDING_VISITS + (RefCoda ? REF_RING_VISITS : 0);
  constexpr int kRingVec = KV_DIM / (RingFp8 ? 16 : 8);
  constexpr int kConvVecs = (NUM_VISITS + (RefCoda ? CODA_VISITS : 0)) * kRowVec;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i == 0) {
    const int t = *sampled;
    *token = t;
    *pos = position;
    *host_token = t;
  }
  const int slot = position % WINDOW;
  if (i < kConvVecs) {
    const ConvAt a = conv_at(i);
    reinterpret_cast<float4*>(undo.conv)[i] = *conv_row(st.conv, a, 0);
    return;
  }
  int j = i - kConvVecs;
  if (j < rings * 2 * kRingVec) {
    const int r = j / (2 * kRingVec), k = j % (2 * kRingVec);
    if (k < kRingVec)
      reinterpret_cast<uint4*>(undo.k)[r * kRingVec + k] = ring_row<RingFp8>(st.k_ring, r, slot)[k];
    else
      reinterpret_cast<uint4*>(undo.v)[r * kRingVec + k - kRingVec] = ring_row<RingFp8>(st.v_ring, r, slot)[k - kRingVec];
    return;
  }
  j -= rings * 2 * kRingVec;
  if (j < rings) undo.pos[j] = st.ring_pos[std::size_t(j) * WINDOW + slot];
}

template <bool RefCoda, bool RingFp8>
__global__ void chain_undo_kernel(StatePtrs st, StepUndo undo, int position) {
  constexpr int rings = NUM_SLIDING_VISITS + (RefCoda ? REF_RING_VISITS : 0);
  constexpr int kRingVec = KV_DIM / (RingFp8 ? 16 : 8);
  constexpr int kConvVecs = (NUM_VISITS + (RefCoda ? CODA_VISITS : 0)) * kRowVec;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int slot = position % WINDOW;
  if (i < kConvVecs) {
    const ConvAt a = conv_at(i);
    float4* r0 = conv_row(st.conv, a, 0);
    float4* r1 = conv_row(st.conv, a, 1);
    float4* r2 = conv_row(st.conv, a, 2);
    const float4 x0 = *r0, x1 = *r1;
    *r2 = x1;
    *r1 = x0;
    *r0 = reinterpret_cast<const float4*>(undo.conv)[i];
    return;
  }
  int j = i - kConvVecs;
  if (j < rings * 2 * kRingVec) {
    const int r = j / (2 * kRingVec), k = j % (2 * kRingVec);
    if (k < kRingVec)
      ring_row<RingFp8>(st.k_ring, r, slot)[k] = reinterpret_cast<const uint4*>(undo.k)[r * kRingVec + k];
    else
      ring_row<RingFp8>(st.v_ring, r, slot)[k - kRingVec] = reinterpret_cast<const uint4*>(undo.v)[r * kRingVec + k - kRingVec];
    return;
  }
  j -= rings * 2 * kRingVec;
  if (j < rings) st.ring_pos[std::size_t(j) * WINDOW + slot] = undo.pos[j];
}

// items: conv rows 1, 2 (2 * kConvVecs), ring k/v rows r < m (40 * m * 2 * kRingVec), positions (40 * m)
template <bool RefCoda, bool RingFp8>
__global__ void verify_save_kernel(StatePtrs st, VerifyBackup bk, const long long* __restrict__ pos_dev,
                                   int pos_host, int m) {
  constexpr int rings = NUM_SLIDING_VISITS + (RefCoda ? REF_RING_VISITS : 0);
  constexpr int visits = NUM_VISITS + (RefCoda ? CODA_VISITS : 0);
  const int conv_vecs = visits * 2 * (st.kv_dim + HIDDEN) / 4;
  const int ring_vec = st.kv_dim / (RingFp8 ? 16 : 8);
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i < 2 * conv_vecs) {
    const int row = 1 + i / conv_vecs;
    const ConvAt a = conv_at(i % conv_vecs, st.kv_dim);
    *conv_row(bk.conv, a, row) = *conv_row(st.conv, a, row);
    return;
  }
  const int P = pos_dev ? int(*pos_dev) : pos_host;
  int j = i - 2 * conv_vecs;
  const int per_ring = m * 2 * ring_vec;
  if (j < rings * per_ring) {
    const int r = j / per_ring, k = j % per_ring;
    const int row = k / (2 * ring_vec), c = k % (2 * ring_vec);
    const int slot = (P + row) % WINDOW;
    const std::size_t b = (std::size_t(r) * bk.stride + row) * ring_vec;
    if (c < ring_vec)
      reinterpret_cast<uint4*>(bk.k)[b + c] = ring_row<RingFp8>(st.k_ring, r, slot, st.kv_dim)[c];
    else
      reinterpret_cast<uint4*>(bk.v)[b + c - ring_vec] = ring_row<RingFp8>(st.v_ring, r, slot, st.kv_dim)[c - ring_vec];
    return;
  }
  j -= rings * per_ring;
  if (j < rings * m) {
    const int r = j / m, row = j % m;
    bk.pos[r * bk.stride + row] = st.ring_pos[std::size_t(r) * WINDOW + (P + row) % WINDOW];
  }
}

struct Hist {
  const float* p[4];
};

// items: conv rows 0..2 (3 * conv_vecs), ring k/v rows r < m (only r >= commit restored), positions (40 * m)
template <bool RefCoda, bool RingFp8>
__global__ void verify_rollback_kernel(StatePtrs st, VerifyBackup bk, Hist hist, const long long* __restrict__ pos_dev,
                                       int pos_host, const int* __restrict__ accepted_dev, int commit_host, int m) {
  constexpr int rings = NUM_SLIDING_VISITS + (RefCoda ? REF_RING_VISITS : 0);
  constexpr int visits = NUM_VISITS + (RefCoda ? CODA_VISITS : 0);
  const int commit = accepted_dev ? *accepted_dev + 1 : commit_host;
  if (commit >= m) return;
  const int conv_vecs = visits * 2 * (st.kv_dim + HIDDEN) / 4;
  const int ring_vec = st.kv_dim / (RingFp8 ? 16 : 8);
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i < 3 * conv_vecs) {
    const int j = i / conv_vecs, src = commit + j;
    const ConvAt a = conv_at(i % conv_vecs, st.kv_dim);
    const float4 x = src < 3 ? *conv_row(bk.conv, a, src)
                             : reinterpret_cast<const float4*>(hist.p[a.t])[(std::size_t(a.v) * m + src - 3) * a.cols + a.c];
    *conv_row(st.conv, a, j) = x;
    return;
  }
  const int P = pos_dev ? int(*pos_dev) : pos_host;
  int j = i - 3 * conv_vecs;
  const int per_ring = m * 2 * ring_vec;
  if (j < rings * per_ring) {
    const int r = j / per_ring, k = j % per_ring;
    const int row = k / (2 * ring_vec), c = k % (2 * ring_vec);
    if (row < commit) return;
    const int slot = (P + row) % WINDOW;
    const std::size_t b = (std::size_t(r) * bk.stride + row) * ring_vec;
    if (c < ring_vec)
      ring_row<RingFp8>(st.k_ring, r, slot, st.kv_dim)[c] = reinterpret_cast<const uint4*>(bk.k)[b + c];
    else
      ring_row<RingFp8>(st.v_ring, r, slot, st.kv_dim)[c - ring_vec] = reinterpret_cast<const uint4*>(bk.v)[b + c - ring_vec];
    return;
  }
  j -= rings * per_ring;
  if (j < rings * m) {
    const int r = j / m, row = j % m;
    if (row >= commit) st.ring_pos[std::size_t(r) * WINDOW + (P + row) % WINDOW] = bk.pos[r * bk.stride + row];
  }
}

__device__ __forceinline__ unsigned width_index(const Widths& widths, int m) {
  unsigned idx = 0;
  while (int(idx) < widths.n && widths.w[idx] != m) ++idx;
  return idx;  // widths.n (no body) if m is not a width
}

__device__ int choose_width(const float* conf, float threshold, const Widths& widths, int slots) {
  if (!conf || widths.n < 1 || widths.n > kMaxDecodeWidth) return widths.w[0];
  int lead = 0;
  while (lead < slots && conf[lead] > threshold) ++lead;
  for (int i = 0; i < widths.n; ++i)
    if (widths.w[i] >= lead + 1) return widths.w[i];
  return widths.w[widths.n - 1];
}

__device__ int choose_width_dp(const float* conf, const Widths& widths, const DpWidthPolicy& dp, int slots) {
  if (!conf || widths.n < 1 || widths.n > kMaxDecodeWidth) return widths.w[0];
  float expected[kMaxDecodeWidth + 1];
  expected[1] = 1.f;
  float survival = 1.f;
#pragma unroll
  for (int m = 2; m <= kMaxDecodeWidth; ++m) {
    const float v = m - 2 < slots ? conf[m - 2] : 0.f;
    const float c = v > 0.f ? fminf(v, 1.f) : 0.f;
    survival = dp.cumulative ? c : survival * c;
    expected[m] = expected[m - 1] + (dp.gamma == 1.f ? survival : powf(survival, dp.gamma));
  }

  // Score the configured widths in ascending order. Constant array indices keep
  // expectations in registers and strict improvement breaks ties toward smaller widths.
  unsigned configured = 0;
  for (int i = 0; i < widths.n; ++i) {
    const int m = widths.w[i];
    if (m >= 1 && m <= slots + 1) configured |= 1u << m;
  }
  int best = 0;
  float best_score = -CUDART_INF_F;
#pragma unroll
  for (int m = 1; m <= kMaxDecodeWidth; ++m) {
    if (!(configured & (1u << m))) continue;
    const float score = expected[m] - dp.rate * dp.cost_ms[m];
    if (!best || score > best_score) {
      best = m;
      best_score = score;
    }
  }
  return best ? best : widths.w[0];
}

__global__ void verify_proposal_kernel(const float* conf, const int* drafts, float threshold,
                                       const __grid_constant__ Widths widths, int fixed_width, VerifyProposal* proposal,
                                       const __grid_constant__ DpWidthPolicy dp, int slots) {
  const int i = threadIdx.x;
  if (i < kMaxDecodeWidth - 1) proposal->drafts[i] = fixed_width >= 0 && i < slots ? drafts[i] : 0;
  if (i == 0) {
    int m = fixed_width;
    if (m == 0) m = dp.enabled ? choose_width_dp(conf, widths, dp, slots) : choose_width(conf, threshold, widths, slots);
    proposal->width = fixed_width < 0 ? 0 : m;
  }
}

__global__ void verify_select_kernel(const float* __restrict__ conf, const int* __restrict__ drafts, float threshold,
                                     const __grid_constant__ Widths widths, int fixed_width, long long* __restrict__ token,
                                     int* __restrict__ m_out, cudaGraphConditionalHandle handle,
                                     const __grid_constant__ DpWidthPolicy dp, int slots) {
  const int i = threadIdx.x;
  if (i < slots) token[1 + i] = drafts[i];
  if (i == 0) {
    int m = fixed_width;
    if (m == 0) m = dp.enabled ? choose_width_dp(conf, widths, dp, slots) : choose_width(conf, threshold, widths, slots);
    *m_out = m;
    cudaGraphSetConditional(handle, width_index(widths, m));
  }
}

__global__ void set_verify_inputs_from_device_kernel(int anchor, int position, int m, const int* drafts,
                                                     long long* tokens, long long* pos, VerifyProposal* proposal, int slots) {
  const int i = threadIdx.x;
  if (i < slots) {
    const int draft = drafts[i];
    tokens[i + 1] = draft;
    proposal->drafts[i] = draft;
  } else if (i < kMaxDecodeWidth - 1) {
    proposal->drafts[i] = 0;
  }
  if (i == 0) {
    tokens[0] = anchor;
    *pos = position;
    proposal->width = m;
  }
}

__global__ void width_select_kernel(const int* __restrict__ m, Widths widths, cudaGraphConditionalHandle handle) {
  cudaGraphSetConditional(handle, width_index(widths, *m));
}

__global__ void verify_publish_kernel(const int* __restrict__ m, const int* __restrict__ accepted,
                                      const int* __restrict__ next, const long long* __restrict__ token,
                                      volatile VerifyRecord* rec, int slots) {
  const int i = threadIdx.x;
  if (i < kMaxDecodeWidth - 1) rec->drafts[i] = i < slots ? int(token[1 + i]) : 0;
  if (i == 0) {
    rec->m = *m;
    rec->accepted = *accepted;
    if (next) rec->next = *next;
  }
}

__global__ void verify_greedy_accept_kernel(const int* target, const int* drafts, int eligible,
                                           kernels::draft::AcceptResult* out) {
  int accepted = 0;
  while (accepted < eligible && target[accepted] == drafts[accepted]) ++accepted;
  out->accepted = accepted;
  out->next = target[accepted];
}

StatePtrs checked(const StatePtrs& st) {
  for (float* c : st.conv)
    if (!c) throw std::invalid_argument("model kernels: null conv state");
  if (!st.k_ring || !st.v_ring || !st.ring_pos) throw std::invalid_argument("model kernels: null ring");
  return st;
}

}  // namespace

void f32_to_bf16_rows(const float* src, int rows, int cols, __nv_bfloat16* dst, std::int64_t dst_stride,
                      cudaStream_t stream) {
  const long long n = (long long)rows * cols;
  if (n == 0) return;
  f32_to_bf16_rows_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(src, rows, cols, dst, dst_stride);
  CUDA_CHECK(cudaGetLastError());
}

void set_step_inputs(const std::int32_t* tokens, int m, int position, std::int64_t* token, std::int64_t* pos,
                     cudaStream_t stream) {
  if (m < 1 || m > kMaxDecodeWidth) throw std::invalid_argument("set_step_inputs: width out of range");
  StepInputs in{};
  for (int i = 0; i < m; ++i) in.tokens[i] = tokens[i];
  in.pos = position;
  in.m = m;
  set_step_inputs_kernel<<<1, 32, 0, stream>>>(in, reinterpret_cast<long long*>(token),
                                               reinterpret_cast<long long*>(pos));
  CUDA_CHECK(cudaGetLastError());
}

void chain_advance(const std::int32_t* sampled, std::int64_t* token, std::int64_t* pos, int position,
                   std::int32_t* host_token, const StatePtrs& st, const StepUndo& undo, cudaStream_t stream) {
  const int visits = NUM_VISITS + (st.ref_coda ? CODA_VISITS : 0);
  const int rings = NUM_SLIDING_VISITS + (st.ref_coda ? REF_RING_VISITS : 0);
  const long long items = visits * kRowVec + rings * (KV_DIM / (st.kv_ring_fp8 ? 8 : 4) + 1);
  auto kernel = st.kv_ring_fp8
      ? (st.ref_coda ? chain_advance_kernel<true, true> : chain_advance_kernel<false, true>)
      : (st.ref_coda ? chain_advance_kernel<true, false> : chain_advance_kernel<false, false>);
  kernel<<<blocks_for(items), kThreads, 0, stream>>>(sampled, reinterpret_cast<long long*>(token),
                                                     reinterpret_cast<long long*>(pos), position,
                                                     host_token, checked(st), undo);
  CUDA_CHECK(cudaGetLastError());
}

void chain_undo(const StatePtrs& st, const StepUndo& undo, int position, cudaStream_t stream) {
  const int visits = NUM_VISITS + (st.ref_coda ? CODA_VISITS : 0);
  const int rings = NUM_SLIDING_VISITS + (st.ref_coda ? REF_RING_VISITS : 0);
  const long long items = visits * kRowVec + rings * (KV_DIM / (st.kv_ring_fp8 ? 8 : 4) + 1);
  auto kernel = st.kv_ring_fp8
      ? (st.ref_coda ? chain_undo_kernel<true, true> : chain_undo_kernel<false, true>)
      : (st.ref_coda ? chain_undo_kernel<true, false> : chain_undo_kernel<false, false>);
  kernel<<<blocks_for(items), kThreads, 0, stream>>>(checked(st), undo, position);
  CUDA_CHECK(cudaGetLastError());
}

void verify_save(const StatePtrs& st, const VerifyBackup& bk, const std::int64_t* pos_dev, int pos_host, int m,
                 cudaStream_t stream) {
  if (m < 1 || m > kMaxDecodeWidth || m > bk.stride) throw std::invalid_argument("verify_save: width out of range");
  const int visits = NUM_VISITS + (st.ref_coda ? CODA_VISITS : 0);
  const int rings = NUM_SLIDING_VISITS + (st.ref_coda ? REF_RING_VISITS : 0);
  const long long items = 2LL * visits * 2 * (st.kv_dim + HIDDEN) / 4 + rings * m * (st.kv_dim / (st.kv_ring_fp8 ? 8 : 4) + 1);
  auto kernel = st.kv_ring_fp8
      ? (st.ref_coda ? verify_save_kernel<true, true> : verify_save_kernel<false, true>)
      : (st.ref_coda ? verify_save_kernel<true, false> : verify_save_kernel<false, false>);
  kernel<<<blocks_for(items), kThreads, 0, stream>>>(
      checked(st), bk, reinterpret_cast<const long long*>(pos_dev), pos_host, m);
  CUDA_CHECK(cudaGetLastError());
}

void verify_rollback(const StatePtrs& st, const VerifyBackup& bk, const float* const hist[4],
                     const std::int64_t* pos_dev, int pos_host, const std::int32_t* accepted_dev, int commit_host,
                     int m, cudaStream_t stream) {
  if (m < 1 || m > kMaxDecodeWidth || m > bk.stride) throw std::invalid_argument("verify_rollback: width out of range");
  if (!accepted_dev && (commit_host < 1 || commit_host > m))
    throw std::invalid_argument("verify_rollback: commit out of range");
  const int visits = NUM_VISITS + (st.ref_coda ? CODA_VISITS : 0);
  const int rings = NUM_SLIDING_VISITS + (st.ref_coda ? REF_RING_VISITS : 0);
  const long long items = 3LL * visits * 2 * (st.kv_dim + HIDDEN) / 4 + rings * m * (st.kv_dim / (st.kv_ring_fp8 ? 8 : 4) + 1);
  const Hist h{{hist[0], hist[1], hist[2], hist[3]}};
  auto kernel = st.kv_ring_fp8
      ? (st.ref_coda ? verify_rollback_kernel<true, true> : verify_rollback_kernel<false, true>)
      : (st.ref_coda ? verify_rollback_kernel<true, false> : verify_rollback_kernel<false, false>);
  kernel<<<blocks_for(items), kThreads, 0, stream>>>(
      checked(st), bk, h, reinterpret_cast<const long long*>(pos_dev), pos_host, accepted_dev, commit_host, m);
  CUDA_CHECK(cudaGetLastError());
}

void verify_select(const float* conf, const std::int32_t* drafts, float threshold, const Widths& widths,
                   std::int64_t* token, std::int32_t* m_out, cudaGraphConditionalHandle handle, cudaStream_t stream) {
  if (widths.n < 1 || widths.n > kMaxDecodeWidth) throw std::invalid_argument("verify_select: 1 to 16 widths");
  verify_select_dflash2(conf, drafts, threshold, widths, 0, token, m_out, handle, stream);
}

void verify_select_dflash2(const float* conf, const std::int32_t* drafts, float threshold, const Widths& widths,
                           int fixed_width, std::int64_t* tokens, std::int32_t* width,
                           cudaGraphConditionalHandle handle, cudaStream_t stream, DpWidthPolicy dp, int slots) {
  verify_select_kernel<<<1, 32, 0, stream>>>(conf, drafts, threshold, widths, fixed_width,
                                             reinterpret_cast<long long*>(tokens), width, handle, dp, slots);
  CUDA_CHECK(cudaGetLastError());
}

void verify_proposal(const float* conf, const std::int32_t* drafts, float threshold, const Widths& widths,
                     int fixed_width, VerifyProposal* proposal, cudaStream_t stream, DpWidthPolicy dp, int slots) {
  verify_proposal_kernel<<<1, 32, 0, stream>>>(conf, drafts, threshold, widths, fixed_width, proposal, dp, slots);
  CUDA_CHECK(cudaGetLastError());
}

void set_verify_inputs_from_device(std::int32_t anchor, int position, int width, const std::int32_t* drafts,
                                   std::int64_t* tokens, std::int64_t* pos, VerifyProposal* proposal,
                                   cudaStream_t stream, int slots) {
  set_verify_inputs_from_device_kernel<<<1, 32, 0, stream>>>(
      anchor, position, width, drafts, reinterpret_cast<long long*>(tokens), reinterpret_cast<long long*>(pos),
      proposal, slots);
  CUDA_CHECK(cudaGetLastError());
}

void width_select(const std::int32_t* m, const Widths& widths, cudaGraphConditionalHandle handle,
                  cudaStream_t stream) {
  width_select_kernel<<<1, 1, 0, stream>>>(m, widths, handle);
  CUDA_CHECK(cudaGetLastError());
}

void verify_publish(const std::int32_t* m, const std::int32_t* accepted, const std::int32_t* next,
                    const std::int64_t* token, VerifyRecord* rec, cudaStream_t stream, int slots) {
  verify_publish_kernel<<<1, 32, 0, stream>>>(m, accepted, next, reinterpret_cast<const long long*>(token), rec, slots);
  CUDA_CHECK(cudaGetLastError());
}

void verify_greedy_accept(const std::int32_t* target, const std::int32_t* drafts, int eligible,
                          kernels::draft::AcceptResult* out, cudaStream_t stream) {
  if (eligible <= kernels::draft::GAMMA) {
    kernels::draft::greedy_accept(target, drafts, eligible, out, stream);
    return;
  }
  if (eligible >= kMaxDecodeWidth) throw std::invalid_argument("verify_greedy_accept: too many drafts");
  verify_greedy_accept_kernel<<<1, 1, 0, stream>>>(target, drafts, eligible, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::model
