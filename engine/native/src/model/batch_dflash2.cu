#include "model/batch_dflash2.h"
#include "model/batch_profile.h"
#include "model/tp_runtime.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/safetensors.h"
#include "kernels/batch/dense.h"
#include "kernels/batch/draft.h"
#include "kernels/batch/mx_gemm.h"
#include "kernels/dense/dense.h"
#include "kernels/draft/dflash2_selector.h"
#include "kernels/draft/gemm.h"
#include "kernels/draft/shortlist.h"
#include "kernels/prefill/prefill.h"

#include <cuda_fp8.h>
#include <math_constants.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <compare>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ingine::model {
namespace {

using Bf = __nv_bfloat16;
namespace head = kernels::head;
namespace pk = kernels::prefill;
namespace kbd = kernels::bdraft;

constexpr int H = 2304, I = 6912, Q = 4096, KV = 1024, W = BatchDFlash2::WINDOW;
constexpr int D = 128, QHeads = Q / D, KVHeads = KV / D, QPerKV = QHeads / KVHeads;
constexpr int Group = 16, Groups = H / Group, Coefficients = 4 * Groups;
constexpr int Threads = 128;
constexpr int Block = BatchDFlash2::BLOCK, Proposals = BatchDFlash2::GAMMA;
constexpr int Rank = 256, Vocabulary = 201024;
constexpr int NumLayers = 5;
constexpr int CommitColumns = NumLayers * 2 * KV;
constexpr int CommitTile = 256;
static_assert(std::size_t(CommitTile) * CommitColumns * sizeof(Bf) <= 8 * 1024 * 1024);

bool enabled(const char* name, bool fallback) {
  const char* env = std::getenv(name);
  return env && *env ? std::strcmp(env, "1") == 0 : fallback;
}

constexpr int GqaTile = 32;
constexpr int GqaRows = Block * QPerKV;  // 8 * 4 = 32
constexpr int MaxChunks = 32;
constexpr int TargetChunks = 128;
static_assert(GqaRows == 32 && GqaTile == 32 && QPerKV == 4 && D == 128);

__device__ __forceinline__ std::uint8_t bf_to_e4m3(Bf x) {
  return __nv_fp8_e4m3(__bfloat162float(x)).__x;
}

__device__ __forceinline__ Bf e4m3_to_bf(std::uint8_t x) {
  __nv_fp8_e4m3 v;
  v.__x = x;
  return __float2bfloat16_rn(float(v));
}

template <typename Vector>
__device__ __forceinline__ bool is_aligned(const void* ptr) {
  return reinterpret_cast<std::uintptr_t>(ptr) % alignof(Vector) == 0;
}

__device__ __forceinline__ unsigned int pack_bf16_pair(Bf low, Bf high) {
  return unsigned(__bfloat16_as_ushort(low)) | (unsigned(__bfloat16_as_ushort(high)) << 16);
}

__device__ __forceinline__ unsigned int normalize_pair(unsigned int x, unsigned int w, float scale) {
  const float low = __uint_as_float(x << 16) * scale * __uint_as_float(w << 16);
  const float high = __uint_as_float(x & 0xffff0000u) * scale * __uint_as_float(w & 0xffff0000u);
  return pack_bf16_pair(__float2bfloat16(low), __float2bfloat16(high));
}

__device__ __forceinline__ float rms_sum_squares(const Bf* values, int width, int lane) {
  float sum = 0.f;
  for (int i = lane; i < width; i += Threads) {
    const float value = __bfloat162float(values[i]);
    sum += value * value;
  }
  return sum;
}

template <bool Cached = false>
__device__ __forceinline__ void rmsnorm_row(const Bf* x, const Bf* weight, int width, Bf* out,
                                           float* sums, uint4* row_cache) {
  const int lane = threadIdx.x;
  const bool vectorized = width % 8 == 0 && is_aligned<uint4>(x) && is_aligned<uint4>(weight) &&
                          is_aligned<uint4>(out);
  // Keep the scalar kernel's per-thread summation order and reduction tree.
  if (vectorized) {
    const auto* input = reinterpret_cast<const uint4*>(x);
    if constexpr (!Cached)
      for (int i = lane; i < width / 8; i += Threads) row_cache[i] = input[i];
    __syncthreads();
    sums[lane] = rms_sum_squares(reinterpret_cast<const Bf*>(row_cache), width, lane);
  } else {
    sums[lane] = rms_sum_squares(x, width, lane);
  }
  __syncthreads();
  for (int stride = Threads / 2; stride; stride /= 2) {
    if (lane < stride) sums[lane] += sums[lane + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(sums[0] / width + 1e-6f);
  if (vectorized) {
    const auto* weights = reinterpret_cast<const uint4*>(weight);
    auto* output = reinterpret_cast<uint4*>(out);
    for (int i = lane; i < width / 8; i += Threads) {
      const uint4 v = row_cache[i];
      const uint4 w = weights[i];
      output[i] = make_uint4(normalize_pair(v.x, w.x, scale), normalize_pair(v.y, w.y, scale),
                             normalize_pair(v.z, w.z, scale), normalize_pair(v.w, w.w, scale));
    }
  } else {
    for (int i = lane; i < width; i += Threads)
      out[i] = __float2bfloat16(__bfloat162float(x[i]) * scale * __bfloat162float(weight[i]));
  }
}

// RMSNorm [rows, width], also used in place when committing context.
__global__ void rmsnorm_rows(const Bf* x, const Bf* weight, int width, Bf* out) {
  __shared__ float sums[Threads];
  extern __shared__ uint4 row_cache[];
  const std::size_t off = std::size_t(blockIdx.x) * width;
  rmsnorm_row(x + off, weight, width, out + off, sums, row_cache);
}

__device__ __forceinline__ void clear_hidden_row(Bf* out, int row) {
  auto* dst = reinterpret_cast<uint4*>(out + std::size_t(row) * H);
  for (int i = threadIdx.x; i < H / 8; i += blockDim.x) dst[i] = make_uint4(0, 0, 0, 0);
}

// Normalize the budgeted proposal rows of each block into contiguous [total_rows, H].
__global__ void final_norm_compact(const Bf* __restrict__ x, const Bf* __restrict__ weight,
                                   const std::int32_t* __restrict__ row_map, const int* live_rows,
                                   Bf* __restrict__ out) {
  __shared__ float sums[Threads];
  extern __shared__ uint4 row_cache[];
  const int row = blockIdx.x;
  if (row >= *live_rows) { clear_hidden_row(out, row); return; }
  const int src_row = row_map[2 * row] * Block + row_map[2 * row + 1] + 1;
  rmsnorm_row(x + std::size_t(src_row) * H, weight, H, out + std::size_t(row) * H, sums, row_cache);
}

// Commit scatter: kv [rows, 2*KV] (k | v) -> ring_k, ring_v at [slot, layer, pos % W, KV].
// Applies k_norm + RoPE to K, copies V; stores as FP8 E4M3 or BF16.
template <bool KV_FP8>
__device__ __forceinline__ void commit_store_head(const Bf* k_in, const Bf* knorm, int slot, int pos,
                                                 int layer, int head_idx, void* k_rings, void* v_rings) {
  __shared__ float sums[Threads];
  const int lane = threadIdx.x;
  const int ring_row = pos % W;
  const Bf* v_in = k_in + KV;
  const float kv_val = __bfloat162float(k_in[lane]);
  sums[lane] = kv_val * kv_val;
  __syncthreads();
  for (int stride = Threads / 2; stride; stride /= 2) {
    if (lane < stride) sums[lane] += sums[lane + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(sums[0] / D + 1e-6f);
  const int other = (lane + D / 2) % D;
  const float value = __bfloat162float(__float2bfloat16(kv_val * scale * __bfloat162float(knorm[lane])));
  const float pair =
      __bfloat162float(__float2bfloat16(__bfloat162float(k_in[other]) * scale * __bfloat162float(knorm[other])));
  float sine, cosine;
  sincosf(pos * powf(10000.f, -2.f * (lane % (D / 2)) / D), &sine, &cosine);
  const Bf k_rot = __float2bfloat16(value * cosine + (lane < D / 2 ? -pair : pair) * sine);
  const Bf v_val = v_in[lane];

  const std::size_t dst_off = ((std::size_t(slot) * NumLayers + layer) * W + ring_row) * KV + head_idx * D + lane;
  if constexpr (KV_FP8) {
    static_cast<std::uint8_t*>(k_rings)[dst_off] = bf_to_e4m3(k_rot);
    static_cast<std::uint8_t*>(v_rings)[dst_off] = bf_to_e4m3(v_val);
  } else {
    static_cast<Bf*>(k_rings)[dst_off] = k_rot;
    static_cast<Bf*>(v_rings)[dst_off] = v_val;
  }
}

template <bool Fp8>
__global__ void commit_store_kernel(const Bf* kv, const Bf* knorm, const int* slots, const int* pos, int layer,
                                    void* k_rings, void* v_rings) {
  const int row = blockIdx.x / KVHeads, head = blockIdx.x % KVHeads;
  commit_store_head<Fp8>(kv + std::size_t(row) * 2 * KV + head * D, knorm, slots[row], pos[row],
                         layer, head, k_rings, v_rings);
}

struct CommitNorms { const Bf* weight[NumLayers]; };

template <bool Fp8>
__global__ void commit_store_all_layers_kernel(const Bf* kv, CommitNorms norms, const int* slots, const int* pos,
                                               void* k_rings, void* v_rings) {
  const int row = blockIdx.x / KVHeads, head = blockIdx.x % KVHeads, layer = blockIdx.y;
  commit_store_head<Fp8>(kv + std::size_t(row) * CommitColumns + layer * 2 * KV + head * D, norms.weight[layer],
                         slots[row], pos[row], layer, head, k_rings, v_rings);
}

__global__ void import_solo_ring_fp8_kernel(const Bf* __restrict__ solo_ckpt, std::uint8_t* __restrict__ dst_k,
                                            std::uint8_t* __restrict__ dst_v) {
  constexpr std::size_t kLayerElems = std::size_t(W) * KV;
  const std::size_t idx = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (idx >= std::size_t(NumLayers) * kLayerElems) return;
  const std::size_t layer = idx / kLayerElems;
  const std::size_t off = idx % kLayerElems;
  const Bf* src_k = solo_ckpt + (2 * layer) * kLayerElems + off;
  const Bf* src_v = solo_ckpt + (2 * layer + 1) * kLayerElems + off;
  std::uint8_t pk[4], pv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    pk[i] = bf_to_e4m3(src_k[i]);
    pv[i] = bf_to_e4m3(src_v[i]);
  }
  *reinterpret_cast<std::uint32_t*>(dst_k + idx) = *reinterpret_cast<const std::uint32_t*>(pk);
  *reinterpret_cast<std::uint32_t*>(dst_v + idx) = *reinterpret_cast<const std::uint32_t*>(pv);
}

// Build [n * 8] int64 token ids for kernels::dense::embed: [anchor_b, mask*7] per sequence b.
__global__ void build_block_ids(const std::int32_t* __restrict__ anchors, std::int64_t* __restrict__ ids) {
  const int seq = blockIdx.x;
  const int r = threadIdx.x;  // 0..7
  ids[seq * Block + r] = r ? BatchDFlash2::MASK_TOKEN : anchors[seq];
}

__global__ void f32_to_bf16(const float* __restrict__ x, Bf* __restrict__ out, int size) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 3 < size && is_aligned<float4>(x) && is_aligned<uint2>(out)) {
    const float4 v = *reinterpret_cast<const float4*>(x + i);
    *reinterpret_cast<uint2*>(out + i) = make_uint2(
        pack_bf16_pair(__float2bfloat16(v.x), __float2bfloat16(v.y)),
        pack_bf16_pair(__float2bfloat16(v.z), __float2bfloat16(v.w)));
  } else {
    for (int j = 0; j < 4 && i + j < size; ++j) out[i + j] = __float2bfloat16(x[i + j]);
  }
}

// Batched 2-tap dynamic conv: resets shifted to 0 at every block boundary (row % 8 == 0).
__device__ __forceinline__ Bf conv_value(const Bf* x, const Bf* coeff, const Bf* base, int part, int row, int col) {
  const int row_in_block = row % Block;
  coeff += std::size_t(row) * Coefficients + part * 2 * Groups + col / Group;
  base += part * 2 * H + col;
  const std::size_t index = std::size_t(row) * H + col;
  const Bf a = __hadd(base[0], coeff[0]);
  const Bf b = __hadd(base[H], coeff[Groups]);
  const Bf shifted = row_in_block ? x[index - H] : __float2bfloat16(0.f);
  return __hadd_rn(__hmul_rn(a, x[index]), __hmul_rn(b, shifted));
}

__global__ void batch_convolution(const Bf* __restrict__ x, const Bf* __restrict__ coeff,
                                  const Bf* __restrict__ base, int part, Bf* __restrict__ out, bool residual) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (col >= H) return;
  const std::size_t index = std::size_t(row) * H + col;
  const Bf value = conv_value(x, coeff, base, part, row, col);
  out[index] = residual ? __hadd(out[index], value) : value;
}

// One CTA owns the residual and normalization of a row. The last MLP writes compact head rows.
template <bool Compact>
__global__ void residual_conv_norm(const Bf* projection, const Bf* coeff, const Bf* base, Bf* residual,
                                   const Bf* weight, Bf* output, const int* offsets, const int* counts,
                                   int backbone_rows = 0, int row_capacity = 0, const int* live_rows = nullptr) {
  __shared__ float sums[Threads];
  extern __shared__ uint4 cache[];
  const int row = blockIdx.x;
  int dst = row;
  if constexpr (Compact) {
    if (row >= backbone_rows) {
      const int tail = *live_rows + row - backbone_rows;
      if (tail < row_capacity) clear_hidden_row(output, tail);
      return;
    }
    const int edge = row % Block - 1;
    if (edge < 0 || edge >= counts[row / Block]) return;
    dst = offsets[row / Block] + edge;
  }
  Bf* values = reinterpret_cast<Bf*>(cache);
  for (int c = threadIdx.x; c < H; c += Threads) {
    const auto index = std::size_t(row) * H + c;
    const Bf value = __hadd(residual[index], conv_value(projection, coeff, base, 1, row, c));
    values[c] = value;
    if constexpr (!Compact) residual[index] = value;
  }
  rmsnorm_row<true>(values, weight, H, output + std::size_t(dst) * H, sums, cache);
}

// QKV split + Q/K RMSNorm + RoPE for all n * 8 block rows.
// qkv: [M, Q + 2*KV]; grid: M * (QHeads + KVHeads), block: 128.
template <bool KV_FP8>
__global__ void batch_qkv_rope(const Bf* __restrict__ qkv, const std::int32_t* __restrict__ seq_pos,
                               const Bf* __restrict__ qnorm, const Bf* __restrict__ knorm,
                               Bf* __restrict__ q_out, void* __restrict__ bk_out, void* __restrict__ bv_out) {
  __shared__ float sums[Threads];
  constexpr int TotalHeads = QHeads + KVHeads;
  constexpr int QKVWidth = Q + 2 * KV;
  const int row = blockIdx.x / TotalHeads;
  const int h = blockIdx.x % TotalHeads;
  const int seq = row / Block;
  const int r = row % Block;
  const int pos = seq_pos[seq] + r;
  const int lane = threadIdx.x;  // 0..127

  const bool is_q = h < QHeads;
  const int kh = is_q ? h : (h - QHeads);
  const Bf* in = qkv + std::size_t(row) * QKVWidth + (is_q ? h * D : Q + kh * D);
  const Bf* norm_w = is_q ? qnorm : knorm;

  const float val = __bfloat162float(in[lane]);
  sums[lane] = val * val;
  __syncthreads();
  for (int stride = Threads / 2; stride; stride /= 2) {
    if (lane < stride) sums[lane] += sums[lane + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(sums[0] / D + 1e-6f);
  const int other = (lane + D / 2) % D;
  const float normed = __bfloat162float(__float2bfloat16(val * scale * __bfloat162float(norm_w[lane])));
  const float pair =
      __bfloat162float(__float2bfloat16(__bfloat162float(in[other]) * scale * __bfloat162float(norm_w[other])));
  float sine, cosine;
  sincosf(pos * powf(10000.f, -2.f * (lane % (D / 2)) / D), &sine, &cosine);
  const Bf rot = __float2bfloat16(normed * cosine + (lane < D / 2 ? -pair : pair) * sine);

  if (is_q) {
    q_out[(std::size_t(row) * QHeads + h) * D + lane] = rot;
  } else {
    const Bf v_val = qkv[std::size_t(row) * QKVWidth + Q + KV + kh * D + lane];
    const std::size_t off = (std::size_t(row) * KVHeads + kh) * D + lane;
    if constexpr (KV_FP8) {
      static_cast<std::uint8_t*>(bk_out)[off] = bf_to_e4m3(rot);
      static_cast<std::uint8_t*>(bv_out)[off] = bf_to_e4m3(v_val);
    } else {
      static_cast<Bf*>(bk_out)[off] = rot;
      static_cast<Bf*>(bv_out)[off] = v_val;
    }
  }
}

__device__ __forceinline__ Bf swiglu_value(Bf gate, Bf up) {
  const float g = __bfloat162float(gate);
  return __hmul(__float2bfloat16(g / (1.f + expf(-g))), up);
}

__device__ __forceinline__ unsigned int swiglu_pair(unsigned int gate, unsigned int up) {
  const Bf low = swiglu_value(__ushort_as_bfloat16(gate & 0xffffu), __ushort_as_bfloat16(up & 0xffffu));
  const Bf high = swiglu_value(__ushort_as_bfloat16(gate >> 16), __ushort_as_bfloat16(up >> 16));
  return pack_bf16_pair(low, high);
}

// Batched SwiGLU on concatenated gate_up [M, 2*I] -> out [M, I].
__global__ void batch_swiglu(const Bf* __restrict__ gate_up, Bf* __restrict__ out, int total) {
  const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (idx >= total) return;
  if (I % 8 == 0 && idx + 7 < total && is_aligned<uint4>(gate_up) && is_aligned<uint4>(out)) {
    const int row = idx / I;
    const int col = idx % I;
    const Bf* gu = gate_up + std::size_t(row) * (2 * I) + col;
    const uint4 gate = *reinterpret_cast<const uint4*>(gu);
    const uint4 up = *reinterpret_cast<const uint4*>(gu + I);
    *reinterpret_cast<uint4*>(out + idx) = make_uint4(swiglu_pair(gate.x, up.x), swiglu_pair(gate.y, up.y),
                                                     swiglu_pair(gate.z, up.z), swiglu_pair(gate.w, up.w));
  } else {
    for (int j = 0; j < 8 && idx + j < total; ++j) {
      const int i = idx + j;
      const int row = i / I;
      const int col = i % I;
      const Bf* gu = gate_up + std::size_t(row) * (2 * I) + col;
      out[i] = swiglu_value(gu[0], gu[I]);
    }
  }
}

// Tensor-core GQA batched sliding-window + bidirectional block attention.
// Grid: (chunks, KVHeads, n), Block: 128 threads (4 warps).
// Static smem: qs(8KB) + kv(8KB) + scores(4KB) + probs(2KB) + scratch(4KB) + out_acc(16KB) + stats(0.4KB) = 42.4KB.
template <bool KV_FP8>
__global__ void __launch_bounds__(Threads)
    batch_gqa_attention(const Bf* __restrict__ query, const void* __restrict__ k_rings,
                        const void* __restrict__ v_rings, int layer, const void* __restrict__ block_k,
                        const void* __restrict__ block_v, const std::int32_t* __restrict__ d_slots,
                        const std::int32_t* __restrict__ d_pos, const std::int32_t* __restrict__ d_vbegin,
                        const std::int32_t* __restrict__ d_vend, int chunks, const int* live_chunk_keys,
                        float* __restrict__ partial_o, float* __restrict__ partial_ml) {
  using namespace nvcuda::wmma;
  __shared__ __align__(32) Bf qs[GqaRows][D];
  __shared__ __align__(32) Bf kv[GqaTile][D];
  __shared__ __align__(32) float scores[GqaRows][GqaTile];
  __shared__ __align__(32) Bf probs[GqaRows][GqaTile];
  __shared__ __align__(32) float scratch[4][16][16];
  __shared__ __align__(32) float out_acc[GqaRows][D];
  __shared__ float m_run[GqaRows], l_run[GqaRows], alpha_run[GqaRows];

  const int chunk = blockIdx.x;
  const int head = blockIdx.y;
  const int seq = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  const int slot = d_slots[seq];
  const int P = d_pos[seq];
  const int vbegin = d_vbegin[seq];
  const int vend = min(d_vend[seq], P);
  const int seq_begin = max(vbegin, P - W + 1);
  const int ring_count = max(0, vend - seq_begin);
  const int nkeys = ring_count + Block;
  const int chunk_keys = *live_chunk_keys;
  const int k0 = chunk * chunk_keys;
  const int kend = min(k0 + chunk_keys, nkeys);
  if (k0 >= nkeys) return;

  // Load qs[32][128] once for this (seq, kv_head) and zero out_acc.
  for (int i = tid; i < GqaRows * (D / 8); i += Threads) {
    const int row = i / (D / 8), col = i % (D / 8);
    const int qrow = row / QPerKV;
    const int qh = head * QPerKV + (row % QPerKV);
    const std::size_t qidx = (std::size_t(seq) * Block + qrow) * QHeads + qh;
    reinterpret_cast<uint4*>(qs[row])[col] = reinterpret_cast<const uint4*>(query + qidx * D)[col];
    reinterpret_cast<float4*>(&out_acc[row][col * 8])[0] = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(&out_acc[row][col * 8])[1] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  if (tid < GqaRows) {
    m_run[tid] = -CUDART_INF_F;
    l_run[tid] = 0.f;
    alpha_run[tid] = 0.f;
  }
  __syncthreads();

  const std::size_t ring_base = (std::size_t(slot) * NumLayers + layer) * W * KV;
  const std::size_t blk_base = std::size_t(seq) * Block * KV;

  auto load_kv_tile = [&](const void* ring_ptr, const void* blk_ptr, int t0) {
    for (int i = tid; i < GqaTile * (D / 8); i += Threads) {
      const int row = i / (D / 8), col = i % (D / 8);
      const int k = t0 + row;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (k < kend) {
        const bool in_ring = k < ring_count;
        const std::size_t elem_off = in_ring
                                         ? (ring_base + std::size_t((seq_begin + k) % W) * KV + head * D)
                                         : (blk_base + std::size_t(k - ring_count) * KV + head * D);
        const void* src_base = in_ring ? ring_ptr : blk_ptr;
        if constexpr (KV_FP8) {
          const std::uint8_t* p8 = static_cast<const std::uint8_t*>(src_base) + elem_off + col * 8;
          const uint2 packed = *reinterpret_cast<const uint2*>(p8);
          std::uint8_t bytes[8];
          *reinterpret_cast<uint2*>(bytes) = packed;
          Bf out8[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) out8[e] = e4m3_to_bf(bytes[e]);
          v = *reinterpret_cast<const uint4*>(out8);
        } else {
          const Bf* p16 = static_cast<const Bf*>(src_base) + elem_off + col * 8;
          v = *reinterpret_cast<const uint4*>(p16);
        }
      }
      reinterpret_cast<uint4*>(kv[row])[col] = v;
    }
  };

  fragment<matrix_a, 16, 16, 16, Bf, row_major> a;
  fragment<matrix_b, 16, 16, 16, Bf, col_major> bk_frag;
  fragment<matrix_b, 16, 16, 16, Bf, row_major> bv_frag;
  fragment<accumulator, 16, 16, 16, float> c;

  for (int t0 = k0; t0 < kend; t0 += GqaTile) {
    load_kv_tile(k_rings, block_k, t0);
    __syncthreads();

    fill_fragment(c, 0.f);
    for (int d = 0; d < D; d += 16) {
      load_matrix_sync(a, &qs[16 * (warp / 2)][d], D);
      load_matrix_sync(bk_frag, &kv[16 * (warp % 2)][d], D);
      mma_sync(c, a, bk_frag, c);
    }
    store_matrix_sync(&scores[16 * (warp / 2)][16 * (warp % 2)], c, GqaTile, mem_row_major);
    __syncthreads();

    for (int qr = warp; qr < GqaRows; qr += 4) {
      const int qrow = qr / QPerKV;
      const int k = t0 + lane;
      const int q_min_pos = max(vbegin, P + qrow - W + 1);
      const bool valid = (k < kend) && (k >= ring_count || (seq_begin + k) >= q_min_pos);
      const float score = valid ? scores[qr][lane] * rsqrtf(float(D)) : -CUDART_INF_F;
      float tile_peak = score;
      for (int off = 16; off; off /= 2) tile_peak = fmaxf(tile_peak, __shfl_xor_sync(0xffffffffu, tile_peak, off));
      const float old_m = m_run[qr];
      const float new_m = fmaxf(old_m, tile_peak);
      const float carry = (old_m == -CUDART_INF_F || new_m == -CUDART_INF_F) ? 0.f : __expf(old_m - new_m);
      const float p = (valid && new_m > -CUDART_INF_F) ? __expf(score - new_m) : 0.f;
      probs[qr][lane] = __float2bfloat16(p);
      float tile_sum = p;
      for (int off = 16; off; off /= 2) tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, off);
      if (lane == 0) {
        alpha_run[qr] = carry;
        m_run[qr] = new_m;
        l_run[qr] = l_run[qr] * carry + tile_sum;
      }
    }
    __syncthreads();

    load_kv_tile(v_rings, block_v, t0);
    __syncthreads();

    for (int d = (warp % 2) * 64; d < (warp % 2 + 1) * 64; d += 16) {
      fill_fragment(c, 0.f);
      for (int t = 0; t < GqaTile; t += 16) {
        load_matrix_sync(a, &probs[(warp / 2) * 16][t], GqaTile);
        load_matrix_sync(bv_frag, &kv[t][d], D);
        mma_sync(c, a, bv_frag, c);
      }
      store_matrix_sync(&scratch[warp][0][0], c, 16, mem_row_major);
      __syncwarp();
      for (int i = lane; i < 256; i += 32) {
        const int qr = (warp / 2) * 16 + i / 16;
        const int col = d + (i % 16);
        out_acc[qr][col] = out_acc[qr][col] * alpha_run[qr] + scratch[warp][i / 16][i % 16];
      }
      __syncwarp();
    }
    __syncthreads();
  }

  const std::size_t base = ((std::size_t(seq) * chunks + chunk) * KVHeads + head) * GqaRows;
  for (int i = tid; i < GqaRows * (D / 4); i += Threads) {
    const int qr = i / (D / 4), col4 = i % (D / 4);
    reinterpret_cast<float4*>(partial_o + (base + qr) * D)[col4] =
        reinterpret_cast<const float4*>(out_acc[qr])[col4];
  }
  if (tid < GqaRows) {
    partial_ml[(base + tid) * 2 + 0] = m_run[tid];
    partial_ml[(base + tid) * 2 + 1] = l_run[tid];
  }
}

// Merge attention chunks: Grid (Block * QHeads, n), Block 128.
__global__ void __launch_bounds__(Threads)
    batch_merge_attention(const float* __restrict__ partial_o, const float* __restrict__ partial_ml,
                          const std::int32_t* __restrict__ d_pos, const std::int32_t* __restrict__ d_vbegin,
                          const std::int32_t* __restrict__ d_vend, int chunks, const int* live_chunk_keys, Bf* __restrict__ out) {
  __shared__ float factors[MaxChunks];
  __shared__ float denominator;
  const int qidx = blockIdx.x;  // 0..Block*QHeads-1
  const int seq = blockIdx.y;
  const int d = threadIdx.x;    // 0..127

  const int qrow = qidx / QHeads;
  const int qh = qidx % QHeads;
  const int head = qh / QPerKV;
  const int qr = qrow * QPerKV + (qh % QPerKV);

  const int P = d_pos[seq];
  const int vbegin = d_vbegin[seq];
  const int vend = min(d_vend[seq], P);
  const int seq_begin = max(vbegin, P - W + 1);
  const int nkeys = max(0, vend - seq_begin) + Block;
  const int chunk_keys = *live_chunk_keys;
  const int mine = (nkeys + chunk_keys - 1) / chunk_keys;

  if (d == 0) {
    float peak = -CUDART_INF_F;
    for (int c = 0; c < mine; ++c) {
      const std::size_t base = ((std::size_t(seq) * chunks + c) * KVHeads + head) * GqaRows + qr;
      peak = fmaxf(peak, partial_ml[base * 2 + 0]);
    }
    float sum = 0.f;
    for (int c = 0; c < mine; ++c) {
      const std::size_t base = ((std::size_t(seq) * chunks + c) * KVHeads + head) * GqaRows + qr;
      const float mc = partial_ml[base * 2 + 0];
      const float lc = partial_ml[base * 2 + 1];
      const float f = (mc == -CUDART_INF_F) ? 0.f : __expf(mc - peak);
      factors[c] = f;
      sum += f * lc;
    }
    denominator = sum;
  }
  __syncthreads();

  float num = 0.f;
  for (int c = 0; c < mine; ++c) {
    const std::size_t base = ((std::size_t(seq) * chunks + c) * KVHeads + head) * GqaRows + qr;
    num += factors[c] * partial_o[base * D + d];
  }
  const std::size_t out_row = std::size_t(seq) * Block + qrow;
  out[out_row * Q + qh * D + d] = __float2bfloat16(denominator > 0.f ? num / denominator : 0.f);
}

// Keep BF16 rounding, lane accumulation, and warp reduction identical in both paths.
__device__ __forceinline__ float batch_edge_score(const Bf* pred_row, const Bf* succ_row, const Bf* proj_row,
                                                 const float* unary, int lane) {
  float dot = 0.f;
  for (int r = lane; r < Rank; r += 32) {
    const auto weighted = __float2bfloat16_rn(__bfloat162float(pred_row[r]) * __bfloat162float(proj_row[r]));
    dot = fmaf(__bfloat162float(weighted), __bfloat162float(succ_row[r]), dot);
  }
  for (int offset = 16; offset > 0; offset /= 2) dot += __shfl_down_sync(0xffffffffu, dot, offset);
  if (lane == 0) {
    const float score = *unary + __bfloat162float(__float2bfloat16_rn(dot));
    return 30.0f * tanhf(score / 30.0f);
  }
  return 0.f;
}

__global__ void batch_score_edges(const std::int32_t* __restrict__ ids, const float* __restrict__ unary,
                                  const Bf* __restrict__ projected, const Bf* __restrict__ predecessors,
                                  const Bf* __restrict__ successors, const std::int32_t* __restrict__ anchors,
                                  const std::int32_t* __restrict__ row_map, const int* live_rows, float* __restrict__ lattice) {
  const int row = blockIdx.x;
  if (live_rows && row >= *live_rows) return;
  const int seq = row_map[2 * row];
  const int edge = row_map[2 * row + 1];
  const int previous = blockIdx.y;
  const int next = blockIdx.z;
  const int lane = threadIdx.x;

  const int predecessor = (edge == 0) ? anchors[seq] : ids[(row - 1) * 16 + previous];
  const int candidate = ids[row * 16 + next];
  if (unsigned(predecessor) >= Vocabulary || unsigned(candidate) >= Vocabulary) return;
  const float score = batch_edge_score(predecessors + std::size_t(predecessor) * Rank,
                                       successors + std::size_t(candidate) * Rank,
                                       projected + std::size_t(row) * Rank, unary + row * 16 + next, lane);
  if (lane == 0) lattice[(row * 16 + previous) * 16 + next] = score;
}

__device__ __forceinline__ float draft_uniform(std::uint64_t seed, int seq, int edge) {
  constexpr std::uint64_t increment = 0x9E3779B97F4A7C15ull;
  std::uint64_t h = seed ^ (std::uint64_t(seq) << 32) ^ (std::uint64_t(edge) * increment);
  h += increment;
  h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
  h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
  h ^= h >> 31;
  return float(h >> 40) * 0x1p-24f;
}

__device__ __forceinline__ int batch_pick_candidate(const float* scores, float temperature, std::uint64_t seed,
                                                    int seq, int edge, bool cumulative, float& prod,
                                                    float& confidence, float* probs) {
  int best = 0;
  for (int next = 1; next < 16; ++next) {
    if (scores[next] > scores[best]) best = next;
  }
  float mass = 0.f;
  for (int next = 0; next < 16; ++next) mass += expf(scores[next] - scores[best]);
  const float c = 1.f / mass;
  prod *= c;
  confidence = cumulative ? prod : c;

  int picked = best;
  if (temperature > 0.f) {
    float q[16], sum = 0.f;
    for (int next = 0; next < 16; ++next) {
      // Center before scaling so the maximum stays finite at very small temperatures.
      q[next] = expf((scores[next] - scores[best]) / temperature);
      sum += q[next];
    }
    const float inv_sum = 1.f / sum;
    for (int next = 0; next < 16; ++next) {
      q[next] *= inv_sum;
      probs[next] = q[next];
    }

    const float u = draft_uniform(seed, seq, edge);
    float cdf = 0.f;
    for (int next = 0; next < 16; ++next) {
      // If rounding leaves a gap at the end, pick the last entry with positive mass.
      if (q[next] > 0.f) picked = next;
      cdf += q[next];
      if (u < cdf) break;
    }
  } else {
    for (int next = 0; next < 16; ++next) probs[next] = next == picked ? 1.f : 0.f;
  }
  return picked;
}

__device__ __forceinline__ void batch_clear_draft(int out, std::int32_t* tokens, float* confidence,
                                                  kernels::draft::DFlash2Support support) {
  tokens[out] = 0;
  confidence[out] = 0.f;
  support.picked[out] = 0;
  for (int next = 0; next < 16; ++next) {
    support.ids[out * 16 + next] = -1;
    support.probs[out * 16 + next] = 0.f;
  }
}

__global__ void batch_walk(const std::int32_t* __restrict__ ids, const float* __restrict__ lattice,
                           const std::int32_t* __restrict__ prop_off, const std::int32_t* __restrict__ prop_cnt,
                           const float* __restrict__ temps, const std::uint64_t* __restrict__ d_seed, bool cumulative,
                           std::int32_t* __restrict__ tokens, float* __restrict__ confidence,
                           kernels::draft::DFlash2Support support) {
  const int seq = blockIdx.x;
  const int start = prop_off[seq];
  const int count = prop_cnt[seq];
  const int output = seq * Proposals;
  const float temperature = temps[seq];
  const std::uint64_t seed = *d_seed;
  int previous = 0;
  float prod = 1.f;
  int edge = 0;
  for (; edge < count; ++edge) {
    const int row = start + edge;
    const int out = output + edge;
    const std::int32_t* row_ids = ids + row * 16;
    bool valid = true;
    for (int next = 0; next < 16; ++next) {
      valid &= unsigned(row_ids[next]) < Vocabulary;
      support.ids[out * 16 + next] = row_ids[next];
    }
    // A row with a missing candidate invalidates the remaining suffix.
    if (!valid) break;

    const float* scores = lattice + (row * 16 + previous) * 16;
    const int picked = batch_pick_candidate(scores, temperature, seed, seq, edge, cumulative, prod,
                                            confidence[out], support.probs + out * 16);
    tokens[out] = row_ids[picked];
    support.picked[out] = picked;
    previous = picked;
  }
  for (; edge < Proposals; ++edge) batch_clear_draft(output + edge, tokens, confidence, support);
}

__global__ void __launch_bounds__(512) batch_fused_selector(
    const std::int32_t* __restrict__ ids, const float* __restrict__ unary, const Bf* __restrict__ projected,
    const Bf* __restrict__ predecessors, const Bf* __restrict__ successors, const std::int32_t* __restrict__ anchors,
    const std::int32_t* __restrict__ prop_off, const std::int32_t* __restrict__ prop_cnt,
    const float* __restrict__ temps, const std::uint64_t* __restrict__ d_seed, bool cumulative,
    std::int32_t* __restrict__ tokens, float* __restrict__ confidence, kernels::draft::DFlash2Support support) {
  __shared__ float scores[16];
  __shared__ int picked_token;
  const int seq = blockIdx.x;
  const int next = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int start = prop_off[seq];
  const int count = prop_cnt[seq];
  const int output = seq * Proposals;
  const float temperature = temps[seq];
  const std::uint64_t seed = *d_seed;
  int predecessor = anchors[seq];
  float prod = 1.f;
  int edge = 0;
  for (; edge < count; ++edge) {
    const int row = start + edge;
    const int out = output + edge;
    const std::int32_t* row_ids = ids + row * 16;
    const int candidate = row_ids[next];
    if (lane == 0) support.ids[out * 16 + next] = candidate;
    // Every warp must agree before any codebook read or suffix write.
    if (!__syncthreads_and(unsigned(candidate) < Vocabulary && unsigned(predecessor) < Vocabulary)) break;

    const float score = batch_edge_score(predecessors + std::size_t(predecessor) * Rank,
                                         successors + std::size_t(candidate) * Rank,
                                         projected + std::size_t(row) * Rank, unary + row * 16 + next, lane);
    if (lane == 0) scores[next] = score;
    __syncthreads();

    if (threadIdx.x == 0) {
      const int picked = batch_pick_candidate(scores, temperature, seed, seq, edge, cumulative, prod,
                                              confidence[out], support.probs + out * 16);
      picked_token = row_ids[picked];
      tokens[out] = picked_token;
      support.picked[out] = picked;
    }
    __syncthreads();
    predecessor = picked_token;
  }
  if (threadIdx.x == 0)
    for (; edge < Proposals; ++edge) batch_clear_draft(output + edge, tokens, confidence, support);
}

__global__ void pack_batch_candidates(const float* __restrict__ values, const std::int32_t* __restrict__ ids,
                                      int count, head::Candidate* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = {values[i], ids[i]};
}

__global__ void merge_batch_head_candidates(const head::Candidate* __restrict__ gathered, int rows,
                                            std::int32_t* __restrict__ ids, float* __restrict__ values) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const int rank_stride = rows * 16;
  const auto* first = gathered + row * 16;
  const auto* second = first + rank_stride;
  int a = 0, b = 0;
  for (int i = 0; i < 16; ++i) {
    const auto x = first[a], y = second[b];
    const bool pick_first = x.val > y.val || (x.val == y.val && x.global_id < y.global_id);
    const auto cand = pick_first ? first[a++] : second[b++];
    ids[row * 16 + i] = cand.global_id;
    values[row * 16 + i] = cand.val;
  }
}

int chunk_target(int n) { return std::clamp((TargetChunks + n - 1) / n, 1, MaxChunks); }

std::size_t attention_partial_rows(int max_seqs) {
  std::size_t chunks = 0;
  for (int n = 1; n <= max_seqs; ++n) chunks = std::max(chunks, std::size_t(n) * chunk_target(n));
  return chunks * KVHeads * GqaRows;
}

struct LinearW {
  const Bf* bf16 = nullptr;
  kbd::Mx mx{};
  int rows = 0, cols = 0;
};

struct RowFp8 {
  std::uint8_t* codes = nullptr;
  float* scales = nullptr;
};

struct ConvProjection {
  const Bf* bf16 = nullptr;
  RowFp8 fp8;
};

struct LayerW {
  const Bf *pre = nullptr, *post = nullptr, *qnorm = nullptr, *knorm = nullptr;
  const Bf* attn_conv_base = nullptr;
  ConvProjection attn_conv_proj;
  const Bf* mlp_conv_base = nullptr;
  ConvProjection mlp_conv_proj;
  const Bf* kv_commit = nullptr;  // [2 * KV, H] BF16 for commit
  LinearW qkv, o, gate_up, down;
};

}  // namespace

// The selector test calls the same dispatcher with synthetic device rows.
namespace batch_dflash2_detail {

ProposeShape propose_shape(int n, int rows, int max_keys, bool bucketed) {
  const int target = chunk_target(n);
  const int live_chunk_keys = GqaTile * (((max_keys + target - 1) / target + GqaTile - 1) / GqaTile);
  if (!bucketed) return {rows, (max_keys + live_chunk_keys - 1) / live_chunk_keys, live_chunk_keys};

  constexpr std::array buckets{128, 256, 512, 1024, 2048, W - 1 + Block};
  const auto it = std::lower_bound(buckets.begin(), buckets.end(), max_keys);
  if (it == buckets.end()) throw std::invalid_argument("propose_shape: max_keys exceeds window capacity");
  const int bucket = *it;
  return {std::min(Proposals * n, 32 * ((rows + 31) / 32)),
          std::min(target, (bucket + 31) / 32), live_chunk_keys};
}

std::size_t selector_lattice_elements(int total_rows) {
  const char* env = std::getenv("INGINE_BATCH_DFLASH2_FUSED_SELECTOR");
  return env && std::strcmp(env, "0") == 0 ? std::size_t(total_rows) * 16 * 16 : 0;
}

void launch_selector(int n, int total_rows, const std::int32_t* ids, const float* unary, const Bf* projected,
                     const Bf* pred, const Bf* succ, const std::int32_t* anchors, const std::int32_t* row_map,
                     const std::int32_t* prop_off, const std::int32_t* prop_cnt, const float* temps,
                     const std::uint64_t* seed, bool cumulative, float* lattice, std::int32_t* tokens,
                     float* confidence, kernels::draft::DFlash2Support support, cudaStream_t stream, const int* live_rows) {
  if (lattice) {
    batch_score_edges<<<dim3(total_rows, 16, 16), 32, 0, stream>>>(
        ids, unary, projected, pred, succ, anchors, row_map, live_rows, lattice);
    batch_walk<<<n, 1, 0, stream>>>(ids, lattice, prop_off, prop_cnt, temps, seed, cumulative, tokens, confidence,
                                    support);
  } else {
    batch_fused_selector<<<n, 512, 0, stream>>>(ids, unary, projected, pred, succ, anchors, prop_off, prop_cnt, temps,
                                               seed, cumulative, tokens, confidence, support);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace batch_dflash2_detail

// =================================================================================================
// BatchDFlash2Head (TP=2 sharded NVFP4 head)
// =================================================================================================

struct BatchDFlash2Head::Impl {
  TpRuntime& tp;
  kernels::draft::DFlash2DraftHead draft_head;
  int max_seqs;
  cudaStream_t stream;
  std::vector<DeviceBuffer> storage;
  std::size_t bytes = 0;
  Bf* hidden = nullptr;
  void* head_ws = nullptr;
  float* top_vals = nullptr;
  std::int32_t* top_ids = nullptr;
  head::Candidate* local_cand = nullptr;
  head::Candidate* gathered_cand = nullptr;

  template <typename T = std::byte>
  T* alloc(std::size_t n) {
    storage.emplace_back(n * sizeof(T));
    bytes += storage.back().bytes;
    return static_cast<T*>(storage.back().p);
  }

  Impl(TpRuntime& tp_in, head::Nvfp4Matrix m, int max_s, cudaStream_t s)
      : tp(tp_in), draft_head(m, s, true, std::getenv("INGINE_BATCH_DFLASH2_SHORTLIST")), max_seqs(max_s), stream(s) {
    if (!m.codes || !m.scales || m.rows < 16)
      throw std::invalid_argument("BatchDFlash2Head requires --head-nvfp4");
    const int mh_max = max_seqs * GAMMA;
    hidden = alloc<Bf>(std::size_t(mh_max) * H);
    head_ws = alloc<std::byte>(kernels::batch::head_topk16_nvfp4_workspace_bytes(mh_max, draft_head.matrix().rows));
    top_vals = alloc<float>(std::size_t(mh_max) * 16);
    top_ids = alloc<std::int32_t>(std::size_t(mh_max) * 16);
    local_cand = alloc<head::Candidate>(std::size_t(mh_max) * 16);
    gathered_cand = alloc<head::Candidate>(std::size_t(2) * mh_max * 16);
  }
};

BatchDFlash2Head::BatchDFlash2Head(TpRuntime& tp, head::Nvfp4Matrix matrix, int max_seqs, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(tp, matrix, max_seqs, stream)) {}

BatchDFlash2Head::~BatchDFlash2Head() = default;

void BatchDFlash2Head::run(int n, const Bf* hidden_in) {
  if (n < 1 || n > impl_->max_seqs) throw std::invalid_argument("BatchDFlash2Head::run: n out of range");
  run_rows(n * GAMMA, hidden_in);
}

void BatchDFlash2Head::run_rows(int total_rows, const Bf* hidden_in) {
  auto& d = *impl_;
  if (total_rows < 1 || total_rows > d.max_seqs * GAMMA)
    throw std::invalid_argument("BatchDFlash2Head::run_rows: total_rows out of range");
  const std::size_t hidden_bytes = std::size_t(total_rows) * H * sizeof(Bf);
  Bf* input = hidden_in ? const_cast<Bf*>(hidden_in) : d.hidden;
  d.tp.exchange_draft_head(input, hidden_bytes, nullptr, d.stream);
  kernels::batch::head_topk16_nvfp4(input, H, d.draft_head.matrix(), total_rows, d.head_ws, d.top_vals,
                                    d.top_ids, d.stream);
  const int total_cands = total_rows * 16;
  d.draft_head.remap_ids(d.top_ids, total_cands, d.stream);
  pack_batch_candidates<<<(total_cands + 255) / 256, 256, 0, d.stream>>>(
      d.top_vals, d.top_ids, total_cands, d.local_cand);
  d.tp.exchange_draft_head(d.local_cand, std::size_t(total_cands) * sizeof(head::Candidate), d.gathered_cand,
                           d.stream);
  if (hidden_in) {
    merge_batch_head_candidates<<<(total_rows + 127) / 128, 128, 0, d.stream>>>(
        d.gathered_cand, total_rows, d.top_ids, d.top_vals);
  }
  CUDA_CHECK(cudaGetLastError());
}

const std::int32_t* BatchDFlash2Head::ids() const { return impl_->top_ids; }
const float* BatchDFlash2Head::values() const { return impl_->top_vals; }
std::size_t BatchDFlash2Head::device_bytes() const { return impl_->bytes + impl_->draft_head.device_bytes(); }

// =================================================================================================
// BatchDFlash2
// =================================================================================================

struct BatchDFlash2::Impl {
  BatchProfile* profile = nullptr;
  struct ProposeGraphKey {
    int n, row_capacity, chunk_capacity;
    auto operator<=>(const ProposeGraphKey&) const = default;
  };
  static constexpr std::size_t MaxProposeGraphs = 128;

  cudaStream_t s;
  int slots, max_seqs;
  Precision precision;
  bool kv_fp8;
  const bool fused_ops = enabled("INGINE_BATCH_DFLASH2_FUSED_OPS", true);
  // Activation quantization can change committed ring bytes relative to the BF16 reference.
  const bool fused_commit = enabled("INGINE_BATCH_DFLASH2_FUSED_COMMIT", false);
  const bool fp8_conv = enabled("INGINE_BATCH_DFLASH2_FP8_CONV_PROJ", false);
  bool cumulative = false;

  std::vector<DeviceBuffer> storage;
  std::size_t bytes = 0;

  kernels::draft::Bf16Gemm gemm;
  std::unique_ptr<kbd::MxGemm> mx_gemm;

  // Target embeddings and head
  const Bf* embed = nullptr;
  const float* embed_norm = nullptr;
  kernels::draft::DFlash2DraftHead draft_head;
  BatchDFlash2Head* sharded_head = nullptr;

  // DFlash2 weights
  const Bf* fc_bf16 = nullptr;
  const Bf *hidden_norm = nullptr, *final_norm = nullptr;
  const Bf *selector_w = nullptr, *pred = nullptr, *succ = nullptr;
  std::array<LayerW, NumLayers> layers;

  // Per-slot KV rings: [slots, 5, W, KV] in FP8 E4M3 or BF16
  void* k_rings = nullptr;
  void* v_rings = nullptr;
  std::vector<int> valid_begin, valid_end;

  RowFp8 commit_weights, activation;
  CommitNorms commit_norms{};
  // Commit scratch
  Bf *ctx = nullptr, *commit_kv = nullptr;
  std::int32_t *d_commit_slot = nullptr, *d_commit_pos = nullptr;
  MappedHostBuffer pin_commit_slot, pin_commit_pos;

  // Propose scratch (M = max_seqs * 8, MH = max_seqs * 7)
  // Live row count and chunk width, then seven n-element arrays and the compact (sequence, step) map.
  static constexpr int LiveFields = 2, ProposeFields = 7;
  std::size_t prefix_markers = 0;
  std::int32_t* d_propose_params = nullptr;
  float* d_temps_ = nullptr;
  std::uint64_t* d_seed_ = nullptr;
  MappedHostBuffer pin_propose_params, pin_temps, pin_seed_;
  cudaEvent_t propose_params_copied = nullptr;
  std::int64_t* ids = nullptr;
  float* embed_f32 = nullptr;
  Bf *x = nullptr, *normed = nullptr, *convolved = nullptr, *coeff = nullptr;
  Bf *qkv_buf = nullptr, *q = nullptr, *attn_out = nullptr, *projection = nullptr;
  Bf *gate_up_buf = nullptr, *act_buf = nullptr, *hidden_props = nullptr, *projected = nullptr;
  void *block_k = nullptr, *block_v = nullptr;
  kbd::Mx mx_act_h{}, mx_act_q{}, mx_act_i{};
  float *attn_partial_o = nullptr, *attn_partial_ml = nullptr;
  void* head_ws = nullptr;
  float *top_vals = nullptr, *lattice = nullptr, *conf = nullptr;
  std::int32_t *top_ids = nullptr, *tokens = nullptr;
  std::int32_t *support_ids_ = nullptr, *support_picked_ = nullptr;
  float* support_probs_ = nullptr;

  bool propose_graph_enabled = false;
  std::map<ProposeGraphKey, DecodeGraphExecutable> propose_graphs;
  std::set<ProposeGraphKey> warmed_propose_shapes;

  template <typename T = std::byte>
  T* alloc(std::size_t n) {
    storage.emplace_back(n * sizeof(T));
    bytes += storage.back().bytes;
    return static_cast<T*>(storage.back().p);
  }

  RowFp8 alloc_fp8(int rows) {
    return {alloc<std::uint8_t>(std::size_t(rows) * H), alloc<float>(rows)};
  }

  void run_fp8(const Bf* input, int rows, RowFp8 weights, int columns, Bf* out) {
    pk::quantize_fp8_rows(input, H, rows, H, activation.codes, activation.scales, s);
    pk::fp8_dense_gemm(activation.codes, activation.scales, H, weights.codes, weights.scales, H, out,
                       columns, false, rows, columns, H, s);
  }

  void run_conv_projection(int rows, const ConvProjection& w) {
    if (fp8_conv) run_fp8(normed, rows, w.fp8, Coefficients, coeff);
    else gemm.run(normed, rows, w.bf16, Coefficients, H, coeff, s);
  }

  LinearW make_linear(const Bf* src_bf16, int rows, int cols) {
    LinearW lw;
    lw.rows = rows;
    lw.cols = cols;
    if (precision == Precision::MXFP8) {
      lw.mx.q = alloc<std::uint8_t>(std::size_t(rows) * cols);
      lw.mx.sf = alloc<std::uint8_t>(kbd::mx_sf_bytes(rows, cols));
      kbd::mx_quantize(src_bf16, rows, cols, lw.mx, s);
    } else {
      // Match solo DFlash2 default FP8-row quantized weight values via BF16 GEMM.
      DeviceBuffer q8(std::size_t(rows) * cols), sc(std::size_t(rows) * sizeof(float));
      kernels::dense::fp8_rows(src_bf16, rows, cols, q8.p, static_cast<float*>(sc.p), s);
      Bf* dst = alloc<Bf>(std::size_t(rows) * cols);
      kernels::dense::dequant_rows(q8.p, static_cast<const float*>(sc.p), rows, cols, dst, s);
      CUDA_CHECK(cudaStreamSynchronize(s));
      lw.bf16 = dst;
    }
    return lw;
  }

  void run_linear(const Bf* input, int rows, const LinearW& w, kbd::Mx act_mx, Bf* out) {
    if (precision == Precision::MXFP8) {
      kbd::mx_quantize(input, rows, w.cols, act_mx, s);
      mx_gemm->run(act_mx.q, act_mx.sf, w.mx.q, w.mx.sf, out, w.rows, rows, w.rows, w.cols, s);
    } else {
      gemm.run(input, rows, w.bf16, w.rows, w.cols, out, s);
    }
  }

  Impl(const std::filesystem::path& checkpoint, const Weights& w, int slots_in, int max_seqs_in,
       cudaStream_t stream, Precision prec, bool kv_fp8_in, const head::Nvfp4Matrix* head_override,
       BatchDFlash2Head* sharded, BatchProfile* telemetry)
      : profile(telemetry), s(stream),
        slots(slots_in),
        max_seqs(max_seqs_in),
        precision(prec),
        kv_fp8(kv_fp8_in),
        cumulative(std::getenv("INKLING_DFLASH2_CUMULATIVE_CONFIDENCE") != nullptr),
        embed(static_cast<const Bf*>(w.embed.data)),
        embed_norm(static_cast<const float*>(w.embed_norm.data)),
        sharded_head(sharded),
        valid_begin(std::size_t(slots_in), 0),
        valid_end(std::size_t(slots_in), 0) {
    if (slots < 1 || max_seqs < 1 || max_seqs > slots)
      throw std::invalid_argument("BatchDFlash2: invalid slots or max_seqs");
    if (!embed || !embed_norm) throw std::invalid_argument("BatchDFlash2: missing target embeddings");
    propose_graph_enabled = !sharded_head && s && s != cudaStreamLegacy && enabled("INGINE_BATCH_DFLASH2_GRAPH", false);
    if (!sharded_head) {
      head::Nvfp4Matrix target_head;
      if (head_override && head_override->codes && head_override->scales) {
        target_head = *head_override;
      } else if (w.unembed_nvfp4.codes && w.unembed_nvfp4.scales) {
        target_head = w.unembed_nvfp4;
      } else {
        throw std::invalid_argument("BatchDFlash2 requires an NVFP4 target head (or BatchDFlash2Head)");
      }
      if (target_head.v_begin != 0 || target_head.rows < 16 || target_head.rows > Vocabulary)
        throw std::invalid_argument("BatchDFlash2 TP=1 requires the complete NVFP4 target head");
      // A padded override can include unused checkpoint rows after the tokenizer vocabulary.
      target_head.rows = std::min(target_head.rows, UNPADDED_VOCAB);
      draft_head = kernels::draft::DFlash2DraftHead(target_head, s, target_head.rows == UNPADDED_VOCAB,
                                                  std::getenv("INGINE_BATCH_DFLASH2_SHORTLIST"));
    }
    if (precision == Precision::MXFP8) mx_gemm = std::make_unique<kbd::MxGemm>();

    SafetensorsModel model(checkpoint);
    auto upload_tmp = [&](const std::string& name, std::vector<std::int64_t> shape, DeviceBuffer& buf) {
      const auto tensor = model.at(name);
      if (tensor->dtype != "BF16" || tensor->shape != shape)
        throw std::runtime_error("BatchDFlash2: unexpected tensor shape or dtype: " + name);
      buf = DeviceBuffer(tensor->bytes);
      const auto data = model.read(name);
      buf.copy_from_host(data.data(), data.size());
      return static_cast<Bf*>(buf.p);
    };
    auto load_perm = [&](const std::string& name, std::vector<std::int64_t> shape) {
      const auto tensor = model.at(name);
      if (tensor->dtype != "BF16" || tensor->shape != shape)
        throw std::runtime_error("BatchDFlash2: unexpected tensor shape or dtype: " + name);
      Bf* dst = alloc<Bf>(tensor->bytes / sizeof(Bf));
      const auto data = model.read(name);
      CUDA_CHECK(cudaMemcpyAsync(dst, data.data(), data.size(), cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      return static_cast<const Bf*>(dst);
    };

    auto load_conv_projection = [&](const std::string& name) {
      ConvProjection w;
      if (fp8_conv) {
        DeviceBuffer tmp;
        const Bf* src = upload_tmp(name, {Coefficients, H}, tmp);
        w.fp8 = alloc_fp8(Coefficients);
        kernels::dense::fp8_rows(src, Coefficients, H, w.fp8.codes, w.fp8.scales, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
      } else w.bf16 = load_perm(name, {Coefficients, H});
      return w;
    };

    if (fused_commit) commit_weights = alloc_fp8(CommitColumns);
    fc_bf16 = load_perm("fc.weight", {H, 4 * H});
    hidden_norm = load_perm("hidden_norm.weight", {H});
    final_norm = load_perm("norm.weight", {H});
    selector_w = load_perm("candidate_selector.hidden_projection.weight", {Rank, H});
    pred = load_perm("candidate_selector.predecessor_codebook", {Vocabulary, Rank});
    succ = load_perm("candidate_selector.successor_codebook", {Vocabulary, Rank});

    for (int i = 0; i < NumLayers; ++i) {
      auto& l = layers[i];
      const std::string p = "layers." + std::to_string(i) + ".";
      l.pre = load_perm(p + "input_layernorm.weight", {H});
      l.post = load_perm(p + "post_attention_layernorm.weight", {H});
      l.qnorm = load_perm(p + "self_attn.q_norm.weight", {D});
      l.knorm = load_perm(p + "self_attn.k_norm.weight", {D});
      l.attn_conv_base = load_perm(p + "attention_conv.base_kernel", {2, 2, H});
      l.attn_conv_proj = load_conv_projection(p + "attention_conv.kernel_projection.weight");
      l.mlp_conv_base = load_perm(p + "mlp_conv.base_kernel", {2, 2, H});
      l.mlp_conv_proj = load_conv_projection(p + "mlp_conv.kernel_projection.weight");

      // Fused QKV [6144, H] and KV commit [2048, H]
      {
        DeviceBuffer fq, fk, fv;
        const Bf* q_tmp = upload_tmp(p + "self_attn.q_proj.weight", {Q, H}, fq);
        const Bf* k_tmp = upload_tmp(p + "self_attn.k_proj.weight", {KV, H}, fk);
        const Bf* v_tmp = upload_tmp(p + "self_attn.v_proj.weight", {KV, H}, fv);
        DeviceBuffer qkv_cat(std::size_t(Q + 2 * KV) * H * sizeof(Bf));
        auto* qp = static_cast<Bf*>(qkv_cat.p);
        CUDA_CHECK(cudaMemcpyAsync(qp, q_tmp, std::size_t(Q) * H * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(qp + std::size_t(Q) * H, k_tmp, std::size_t(KV) * H * sizeof(Bf),
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(qp + std::size_t(Q + KV) * H, v_tmp, std::size_t(KV) * H * sizeof(Bf),
                                   cudaMemcpyDeviceToDevice, s));
        l.qkv = make_linear(qp, Q + 2 * KV, H);

        const Bf* kv_src = qp + std::size_t(Q) * H;
        commit_norms.weight[i] = l.knorm;
        if (fused_commit) {
          const int first = i * 2 * KV;
          kernels::dense::fp8_rows(kv_src, 2 * KV, H, commit_weights.codes + std::size_t(first) * H,
                                   commit_weights.scales + first, s);
          CUDA_CHECK(cudaStreamSynchronize(s));
        } else {
          DeviceBuffer q8(std::size_t(2 * KV) * H), sc(std::size_t(2 * KV) * sizeof(float));
          kernels::dense::fp8_rows(kv_src, 2 * KV, H, q8.p, static_cast<float*>(sc.p), s);
          Bf* kv_c = alloc<Bf>(std::size_t(2 * KV) * H);
          kernels::dense::dequant_rows(q8.p, static_cast<const float*>(sc.p), 2 * KV, H, kv_c, s);
          CUDA_CHECK(cudaStreamSynchronize(s));
          l.kv_commit = kv_c;
        }
      }
      {
        DeviceBuffer fo;
        const Bf* o_tmp = upload_tmp(p + "self_attn.o_proj.weight", {H, Q}, fo);
        l.o = make_linear(o_tmp, H, Q);
      }
      {
        DeviceBuffer fg, fu;
        const Bf* g_tmp = upload_tmp(p + "mlp.gate_proj.weight", {I, H}, fg);
        const Bf* u_tmp = upload_tmp(p + "mlp.up_proj.weight", {I, H}, fu);
        DeviceBuffer gu_cat(std::size_t(2 * I) * H * sizeof(Bf));
        auto* gp = static_cast<Bf*>(gu_cat.p);
        CUDA_CHECK(cudaMemcpyAsync(gp, g_tmp, std::size_t(I) * H * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(gp + std::size_t(I) * H, u_tmp, std::size_t(I) * H * sizeof(Bf),
                                   cudaMemcpyDeviceToDevice, s));
        l.gate_up = make_linear(gp, 2 * I, H);
      }
      {
        DeviceBuffer fd;
        const Bf* d_tmp = upload_tmp(p + "mlp.down_proj.weight", {H, I}, fd);
        l.down = make_linear(d_tmp, H, I);
      }
    }

    // Per-slot KV rings: [slots, 5, W, KV]
    const std::size_t es = kv_fp8 ? 1 : 2;
    const std::size_t ring_bytes = std::size_t(slots) * NumLayers * W * KV * es;
    k_rings = alloc<std::byte>(ring_bytes);
    v_rings = alloc<std::byte>(ring_bytes);
    CUDA_CHECK(cudaMemsetAsync(k_rings, 0, ring_bytes, s));
    CUDA_CHECK(cudaMemsetAsync(v_rings, 0, ring_bytes, s));

    // Commit scratch
    ctx = alloc<Bf>(std::size_t(COMMIT_PIECE) * H);
    commit_kv = alloc<Bf>(fused_commit ? CommitTile * CommitColumns : COMMIT_PIECE * 2 * KV);
    if (fused_commit || fp8_conv)
      activation = alloc_fp8(std::max(fused_commit ? CommitTile : 0, fp8_conv ? max_seqs * Block : 0));
    d_commit_slot = alloc<std::int32_t>(COMMIT_PIECE);
    d_commit_pos = alloc<std::int32_t>(COMMIT_PIECE);
    pin_commit_slot = MappedHostBuffer(std::size_t(COMMIT_PIECE) * sizeof(std::int32_t));
    pin_commit_pos = MappedHostBuffer(std::size_t(COMMIT_PIECE) * sizeof(std::int32_t));

    // Propose scratch
    const int M = max_seqs * Block;
    const int MH = max_seqs * Proposals;
    const std::size_t propose_ints = LiveFields + std::size_t(ProposeFields) * max_seqs + std::size_t(2) * MH;
    d_propose_params = alloc<std::int32_t>(propose_ints);
    pin_propose_params = MappedHostBuffer(propose_ints * sizeof(std::int32_t));
    d_temps_ = alloc<float>(max_seqs);
    pin_temps = MappedHostBuffer(std::size_t(max_seqs) * sizeof(float));
    d_seed_ = alloc<std::uint64_t>(1);
    pin_seed_ = MappedHostBuffer(sizeof(std::uint64_t));
    if (!fused_ops) {
      ids = alloc<std::int64_t>(M);
      embed_f32 = alloc<float>(std::size_t(M) * H);
    }
    x = alloc<Bf>(std::size_t(M) * H);
    normed = alloc<Bf>(std::size_t(M) * H);
    convolved = alloc<Bf>(std::size_t(M) * H);
    coeff = alloc<Bf>(std::size_t(M) * Coefficients);
    qkv_buf = alloc<Bf>(std::size_t(M) * (Q + 2 * KV));
    q = alloc<Bf>(std::size_t(M) * Q);
    block_k = alloc<std::byte>(std::size_t(M) * KV * es);
    block_v = alloc<std::byte>(std::size_t(M) * KV * es);
    attn_out = alloc<Bf>(std::size_t(M) * Q);
    projection = alloc<Bf>(std::size_t(M) * H);
    gate_up_buf = alloc<Bf>(std::size_t(M) * 2 * I);
    act_buf = alloc<Bf>(std::size_t(M) * I);
    hidden_props = alloc<Bf>(std::size_t(MH) * H);
    projected = alloc<Bf>(std::size_t(MH) * Rank);

    if (precision == Precision::MXFP8) {
      mx_act_h.q = alloc<std::uint8_t>(std::size_t(M) * H);
      mx_act_h.sf = alloc<std::uint8_t>(kbd::mx_sf_bytes(M, H));
      mx_act_q.q = alloc<std::uint8_t>(std::size_t(M) * Q);
      mx_act_q.sf = alloc<std::uint8_t>(kbd::mx_sf_bytes(M, Q));
      mx_act_i.q = alloc<std::uint8_t>(std::size_t(M) * I);
      mx_act_i.sf = alloc<std::uint8_t>(kbd::mx_sf_bytes(M, I));
    }

    const auto partial_rows = attention_partial_rows(max_seqs);
    attn_partial_o = alloc<float>(partial_rows * D);
    attn_partial_ml = alloc<float>(partial_rows * 2);

    if (!sharded_head) {
      head_ws = alloc<std::byte>(kernels::batch::head_topk16_nvfp4_workspace_bytes(MH, draft_head.matrix().rows));
      top_vals = alloc<float>(std::size_t(MH) * 16);
      top_ids = alloc<std::int32_t>(std::size_t(MH) * 16);
    }
    if (const auto elements = batch_dflash2_detail::selector_lattice_elements(MH))
      lattice = alloc<float>(elements);
    tokens = alloc<std::int32_t>(MH);
    conf = alloc<float>(MH);
    support_ids_ = alloc<std::int32_t>(std::size_t(MH) * 16);
    support_probs_ = alloc<float>(std::size_t(MH) * 16);
    support_picked_ = alloc<std::int32_t>(MH);
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaEventCreateWithFlags(&propose_params_copied, cudaEventDisableTiming));
  }

  ~Impl() {
    cudaEventSynchronize(propose_params_copied);
    if (!propose_graphs.empty()) cudaStreamSynchronize(s);
    propose_graphs.clear();
    cudaEventDestroy(propose_params_copied);
  }

  void reset_slot(int slot) {
    if (slot < 0 || slot >= slots) throw std::invalid_argument("BatchDFlash2::reset_slot: slot out of range");
    valid_begin[std::size_t(slot)] = 0;
    valid_end[std::size_t(slot)] = 0;
  }

  std::span<std::byte> slot_ring(int slot, bool keys) const {
    if (slot < 0 || slot >= slots) throw std::out_of_range("BatchDFlash2 ring slot");
    const std::size_t bytes = std::size_t(NumLayers) * W * KV * (kv_fp8 ? 1 : sizeof(Bf));
    return {static_cast<std::byte*>(keys ? k_rings : v_rings) + slot * bytes, bytes};
  }

  void clone_slot(int src_slot, int dst_slot, int len) {
    if (src_slot < 0 || src_slot >= slots || dst_slot < 0 || dst_slot >= slots || len < 0)
      throw std::invalid_argument("BatchDFlash2::clone_slot: invalid args");
    const int src_begin = valid_begin[std::size_t(src_slot)];
    const int src_end = valid_end[std::size_t(src_slot)];
    const int dst_end = std::min(src_end, len);
    if (src_slot == dst_slot) {
      valid_end[std::size_t(dst_slot)] = dst_end;
      if (dst_end <= src_begin) valid_begin[std::size_t(dst_slot)] = 0, valid_end[std::size_t(dst_slot)] = 0;
      return;
    }
    if (dst_end <= src_begin || dst_end == 0) {
      valid_begin[std::size_t(dst_slot)] = 0;
      valid_end[std::size_t(dst_slot)] = 0;
      return;
    }
    for (bool keys : {true, false}) {
      const auto src = slot_ring(src_slot, keys), dst = slot_ring(dst_slot, keys);
      const std::size_t stride = src.size() / NumLayers;
      if (src_end >= W || src_begin > 0) {
        CUDA_CHECK(cudaMemcpyAsync(dst.data(), src.data(), src.size(), cudaMemcpyDeviceToDevice, s));
      } else {
        const std::size_t bytes = dst_end * (stride / W);
        CUDA_CHECK(cudaMemcpy2DAsync(dst.data(), stride, src.data(), stride, bytes, NumLayers, cudaMemcpyDeviceToDevice, s));
      }
    }
    valid_begin[std::size_t(dst_slot)] = src_begin;
    valid_end[std::size_t(dst_slot)] = dst_end;
  }

  void import_solo_checkpoint(int slot, const void* solo_ckpt, std::size_t solo_ckpt_bytes, int len) {
    if (slot < 0 || slot >= slots || len < 0)
      throw std::invalid_argument("BatchDFlash2::import_solo_checkpoint: invalid args");
    constexpr std::size_t kExpectedBytes = std::size_t(NumLayers) * 2 * W * KV * sizeof(Bf);
    if (!solo_ckpt || len == 0 || solo_ckpt_bytes != kExpectedBytes) {
      reset_slot(slot);
      return;
    }
    const auto dst_k = slot_ring(slot, true);
    const auto dst_v = slot_ring(slot, false);
    if (kv_fp8) {
      constexpr std::size_t kTotalQuads = (std::size_t(NumLayers) * W * KV) / 4;
      constexpr int kBlock = 256;
      const int grid = int((kTotalQuads + kBlock - 1) / kBlock);
      import_solo_ring_fp8_kernel<<<grid, kBlock, 0, s>>>(
          static_cast<const Bf*>(solo_ckpt), reinterpret_cast<std::uint8_t*>(dst_k.data()),
          reinterpret_cast<std::uint8_t*>(dst_v.data()));
      CUDA_CHECK(cudaGetLastError());
    } else {
      const std::size_t layer_bytes = std::size_t(W) * KV * sizeof(Bf);
      const auto* src = static_cast<const std::byte*>(solo_ckpt);
      for (int l = 0; l < NumLayers; ++l) {
        CUDA_CHECK(cudaMemcpyAsync(dst_k.data() + l * layer_bytes, src + (2 * l) * layer_bytes, layer_bytes,
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(dst_v.data() + l * layer_bytes, src + (2 * l + 1) * layer_bytes, layer_bytes,
                                   cudaMemcpyDeviceToDevice, s));
      }
    }
    valid_begin[std::size_t(slot)] = std::max(0, len - W);
    valid_end[std::size_t(slot)] = len;
  }

  void commit(int n, const std::int32_t* slot_ids, const std::int64_t* start, const std::int32_t* count,
              const Bf* taps, std::span<int> pinned_metadata) {
    if (n <= 0) return;
    if (n > slots) throw std::invalid_argument("BatchDFlash2::commit: n exceeds slots");

    // Fast skip for single-sequence oversized prefill commit (> W rows).
    std::int32_t single_slot = 0, single_count = 0;
    std::int64_t single_start = 0;
    if (n == 1 && count[0] > W) {
      const int drop = count[0] - W;
      single_slot = slot_ids[0];
      single_start = start[0] + drop;
      single_count = W;
      taps += std::size_t(drop) * 4 * H;
      // Still update logical valid range starting from original start[0]
      const int sl = single_slot;
      if (valid_end[sl] == 0 || start[0] != valid_end[sl]) valid_begin[sl] = int(start[0]);
      valid_end[sl] = int(start[0] + count[0]);
      slot_ids = &single_slot;
      start = &single_start;
      count = &single_count;
    } else {
      for (int i = 0; i < n; ++i) {
        if (count[i] < 0 || slot_ids[i] < 0 || slot_ids[i] >= slots || start[i] < 0)
          throw std::invalid_argument("BatchDFlash2::commit: invalid slot/start/count");
        if (count[i] == 0) continue;
        const int sl = slot_ids[i];
        if (valid_end[sl] == 0 || int(start[i]) != valid_end[sl]) valid_begin[sl] = int(start[i]);
        valid_end[sl] = int(start[i] + count[i]);
      }
    }

    int total = 0;
    for (int i = 0; i < n; ++i) total += count[i];
    if (total == 0) return;
    if (profile) profile->commit.begin(s, "commit");

    std::vector<int> owned;
    if (pinned_metadata.empty()) {
      owned.resize(2 * std::size_t(total));
      pinned_metadata = owned;
    }
    if (pinned_metadata.size() < 2 * std::size_t(total))
      throw std::invalid_argument("BatchDFlash2::commit: short metadata buffer");
    auto all_slot = pinned_metadata.first(total), all_pos = pinned_metadata.subspan(total);
    int cursor = 0;
    for (int i = 0; i < n; ++i) {
      for (int r = 0; r < count[i]; ++r) {
        all_slot[std::size_t(cursor)] = slot_ids[i];
        all_pos[std::size_t(cursor)] = std::int32_t(start[i] + r);
        ++cursor;
      }
    }

    for (int r0 = 0; r0 < total; r0 += COMMIT_PIECE) {
      const int rows = std::min(COMMIT_PIECE, total - r0);
      // Admission owns pinned metadata until finish_prompts. Other callers use pageable staging.
      CUDA_CHECK(cudaMemcpyAsync(d_commit_slot, all_slot.data() + r0, std::size_t(rows) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(d_commit_pos, all_pos.data() + r0, std::size_t(rows) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, s));

      gemm.run(taps + std::size_t(r0) * 4 * H, rows, fc_bf16, H, 4 * H, ctx, s);
      rmsnorm_rows<<<rows, Threads, H * sizeof(Bf), s>>>(ctx, hidden_norm, H, ctx);
      if (fused_commit) {
        for (int offset = 0; offset < rows; offset += CommitTile) {
          const int tile = std::min(CommitTile, rows - offset);
          run_fp8(ctx + std::size_t(offset) * H, tile, commit_weights, CommitColumns, commit_kv);
          const auto scatter = kv_fp8 ? commit_store_all_layers_kernel<true> : commit_store_all_layers_kernel<false>;
          scatter<<<dim3(tile * KVHeads, NumLayers), Threads, 0, s>>>(
              commit_kv, commit_norms, d_commit_slot + offset, d_commit_pos + offset, k_rings, v_rings);
        }
        continue;
      }
      for (int l = 0; l < NumLayers; ++l) {
        gemm.run(ctx, rows, layers[l].kv_commit, 2 * KV, H, commit_kv, s);
        if (kv_fp8) {
          commit_store_kernel<true><<<rows * KVHeads, Threads, 0, s>>>(
              commit_kv, layers[l].knorm, d_commit_slot, d_commit_pos, l, k_rings, v_rings);
        } else {
          commit_store_kernel<false><<<rows * KVHeads, Threads, 0, s>>>(
              commit_kv, layers[l].knorm, d_commit_slot, d_commit_pos, l, k_rings, v_rings);
        }
      }
    }
    CUDA_CHECK(cudaGetLastError());
    if (profile) {
      profile->commit.mark(s, nullptr);
      profile->collect(profile->commit, "dflash2");
    }
  }

  Drafts propose(int n, const std::int32_t* slot_ids, const std::int32_t* anchors, const std::int64_t* pos,
                 const std::int32_t* max_drafts, const float* temps, std::uint64_t seed) {
    if (n < 1 || n > max_seqs) throw std::invalid_argument("BatchDFlash2::propose: n out of range");
    // Wait for the previous step's copies before overwriting the pinned inputs.
    CUDA_CHECK(cudaEventSynchronize(propose_params_copied));
    auto* live = static_cast<std::int32_t*>(pin_propose_params.data());
    auto* p = live + LiveFields;
    auto* row_map = p + ProposeFields * n;
    int total_rows = 0;
    int max_keys = Block;
    for (int i = 0; i < n; ++i) {
      const int sl = slot_ids[i];
      if (sl < 0 || sl >= slots || anchors[i] < 0 || anchors[i] >= Vocabulary || pos[i] < 0)
        throw std::invalid_argument("BatchDFlash2::propose: invalid slot/anchor/pos");
      const int P = int(pos[i]);
      const int vb = valid_begin[std::size_t(sl)];
      const int ve = std::min(valid_end[std::size_t(sl)], P);
      const int ring_count = std::max(0, ve - std::max(vb, P - W + 1));
      max_keys = std::max(max_keys, ring_count + Block);
      const int count = max_drafts ? std::clamp(int(max_drafts[i]), 1, Proposals) : Proposals;
      p[i] = sl;
      p[n + i] = anchors[i];
      p[2 * n + i] = P;
      p[3 * n + i] = vb;
      p[4 * n + i] = ve;
      p[5 * n + i] = total_rows;
      p[6 * n + i] = count;
      for (int step = 0; step < count; ++step) {
        row_map[2 * (total_rows + step)] = i;
        row_map[2 * (total_rows + step) + 1] = step;
      }
      total_rows += count;
    }
    const auto [row_cap, chunk_cap, chunk_keys] =
        batch_dflash2_detail::propose_shape(n, total_rows, max_keys, propose_graph_enabled);
    live[0] = total_rows;
    live[1] = chunk_keys;
    const std::size_t param_bytes = std::size_t(LiveFields + ProposeFields * n + 2 * total_rows) * sizeof(std::int32_t);
    const std::size_t temp_bytes = std::size_t(n) * sizeof(float);
    auto* staged_temps = static_cast<float*>(pin_temps.data());
    if (temps) {
      std::memcpy(staged_temps, temps, temp_bytes);
    } else {
      std::fill_n(staged_temps, n, 0.f);
    }
    std::memcpy(pin_seed_.data(), &seed, sizeof(seed));
    CUDA_CHECK(cudaMemcpyAsync(d_propose_params, live, param_bytes, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_temps_, staged_temps, temp_bytes, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_seed_, pin_seed_.data(), sizeof(seed), cudaMemcpyHostToDevice, s));
    // Keep the staging event on the stream even when the proposal body is captured.
    CUDA_CHECK(cudaEventRecord(propose_params_copied, s));

    const ProposeGraphKey key{n, row_cap, chunk_cap};
    bool hit = false, eligible = propose_graph_enabled;
    if (auto it = propose_graphs.find(key); eligible && it != propose_graphs.end()) {
      it->second.launch(s);
      hit = true;
    } else if (eligible && propose_graphs.size() < MaxProposeGraphs && warmed_propose_shapes.contains(key)) {
      const auto start = std::chrono::steady_clock::now();
      DecodeGraphDefinition definition;
      definition.capture(s, [&] { run_propose_prefix(key); });
      DecodeGraphExecutable executable;
      executable.instantiate(definition);
      auto cached = propose_graphs.emplace(key, std::move(executable)).first;
      warmed_propose_shapes.erase(key);
      if (propose_graphs.size() == MaxProposeGraphs) warmed_propose_shapes.clear();
      if (profile) {
        auto& phase = profile->phases[profile->phase];
        ++phase.propose_captures;
        phase.propose_capture_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
      }
      cached->second.launch(s);
    } else {
      // Warm the exact captured prefix, including the head's workspace and attributes.
      run_propose_prefix(key);
      if (eligible) {
        if (propose_graphs.size() < MaxProposeGraphs) {
          if (warmed_propose_shapes.size() == MaxProposeGraphs) warmed_propose_shapes.erase(warmed_propose_shapes.begin());
          warmed_propose_shapes.insert(key);
          if (profile) ++profile->phases[profile->phase].propose_first_sightings;
        } else {
          eligible = false;
          if (profile) ++profile->phases[profile->phase].propose_cap_bypasses;
        }
      }
    }
    // The cuBLASLt plan is selected by M. Keep that shape exact across replays.
    if (profile) profile->propose.resume_after_prefix(prefix_markers);
    run_selector_suffix(n, total_rows, row_cap);
    if (profile) {
      profile->phases[profile->phase].propose_padded_rows += row_cap - total_rows;
      profile->body(profile->propose, "dflash2", n, n * Block, total_rows, eligible, hit, row_cap);
    }
    return {tokens, conf, support_ids_, support_probs_, support_picked_};
  }

  void run_propose_prefix(const ProposeGraphKey& key) {
    const auto [n, row_cap, chunks] = key;
    const int* chunk_keys = d_propose_params + 1;
    const int* d_slots = d_propose_params + LiveFields;
    const int* d_anchors = d_slots + n;
    const int* d_pos = d_slots + 2 * n;
    const int* d_vbegin = d_slots + 3 * n;
    const int* d_vend = d_slots + 4 * n;
    const int* d_prop_off = d_slots + 5 * n;
    const int* d_prop_cnt = d_slots + 6 * n;
    const int* d_row_map = d_slots + ProposeFields * n;

    const int M = n * Block;

    if (profile) profile->propose.begin(s, "backbone");
    // 1. Embeddings: bit-exact with solo DFlash2 via kernels::dense::embed
    if (fused_ops) {
      kernels::dense::batch_embed_block(d_anchors, n, MASK_TOKEN, embed, embed_norm, x, s);
    } else {
      build_block_ids<<<n, Block, 0, s>>>(d_anchors, ids);
      kernels::dense::embed(ids, M, embed, embed_norm, embed_f32, false, s);
      f32_to_bf16<<<(M * H + 4 * Threads - 1) / (4 * Threads), Threads, 0, s>>>(embed_f32, x, M * H);
    }

    // 2. Five DFlash2 layers batched across all M = n * 8 rows
    const dim3 conv_grid((H + Threads - 1) / Threads, M);
    // Only the fused final layer needs extra CTAs to clear compact padding.
    const int tail_ctas = propose_graph_enabled ? std::min(31, row_cap - n) : 0;
    for (int l = 0; l < NumLayers; ++l) {
      const LayerW& L = layers[l];

      // Pre-norm + attention conv (part 0)
      if (!fused_ops || l == 0) rmsnorm_rows<<<M, Threads, H * sizeof(Bf), s>>>(x, L.pre, H, normed);
      run_conv_projection(M, L.attn_conv_proj);
      batch_convolution<<<conv_grid, Threads, 0, s>>>(normed, coeff, L.attn_conv_base, 0, convolved, false);

      // Fused QKV projection + Q/K norm + RoPE
      run_linear(convolved, M, L.qkv, mx_act_h, qkv_buf);
      if (kv_fp8) {
        batch_qkv_rope<true><<<M * (QHeads + KVHeads), Threads, 0, s>>>(
            qkv_buf, d_pos, L.qnorm, L.knorm, q, block_k, block_v);
        if (profile) profile->propose.mark(s, "gqa");
        batch_gqa_attention<true><<<dim3(chunks, KVHeads, n), Threads, 0, s>>>(
            q, k_rings, v_rings, l, block_k, block_v, d_slots, d_pos, d_vbegin, d_vend, chunks, chunk_keys,
            attn_partial_o, attn_partial_ml);
      } else {
        batch_qkv_rope<false><<<M * (QHeads + KVHeads), Threads, 0, s>>>(
            qkv_buf, d_pos, L.qnorm, L.knorm, q, block_k, block_v);
        if (profile) profile->propose.mark(s, "gqa");
        batch_gqa_attention<false><<<dim3(chunks, KVHeads, n), Threads, 0, s>>>(
            q, k_rings, v_rings, l, block_k, block_v, d_slots, d_pos, d_vbegin, d_vend, chunks, chunk_keys,
            attn_partial_o, attn_partial_ml);
      }
      batch_merge_attention<<<dim3(Block * QHeads, n), Threads, 0, s>>>(
          attn_partial_o, attn_partial_ml, d_pos, d_vbegin, d_vend, chunks, chunk_keys, attn_out);

      if (profile) profile->propose.mark(s, "backbone");
      // O projection + attention conv residual (part 1)
      run_linear(attn_out, M, L.o, mx_act_q, projection);
      if (fused_ops) {
        residual_conv_norm<false><<<M, Threads, H * sizeof(Bf), s>>>(
            projection, coeff, L.attn_conv_base, x, L.post, normed, nullptr, nullptr);
      } else {
        batch_convolution<<<conv_grid, Threads, 0, s>>>(projection, coeff, L.attn_conv_base, 1, x, true);
        rmsnorm_rows<<<M, Threads, H * sizeof(Bf), s>>>(x, L.post, H, normed);
      }

      // Post-norm + MLP conv (part 0) + fused gate_up + SwiGLU + down + MLP conv residual (part 1)
      run_conv_projection(M, L.mlp_conv_proj);
      batch_convolution<<<conv_grid, Threads, 0, s>>>(normed, coeff, L.mlp_conv_base, 0, convolved, false);

      run_linear(convolved, M, L.gate_up, mx_act_h, gate_up_buf);
      batch_swiglu<<<(M * I + 8 * Threads - 1) / (8 * Threads), Threads, 0, s>>>(gate_up_buf, act_buf, M * I);
      run_linear(act_buf, M, L.down, mx_act_i, projection);
      if (!fused_ops) {
        batch_convolution<<<conv_grid, Threads, 0, s>>>(projection, coeff, L.mlp_conv_base, 1, x, true);
      } else if (l + 1 < NumLayers) {
        residual_conv_norm<false><<<M, Threads, H * sizeof(Bf), s>>>(
            projection, coeff, L.mlp_conv_base, x, layers[l + 1].pre, normed, nullptr, nullptr);
      } else {
        residual_conv_norm<true><<<M + tail_ctas, Threads, H * sizeof(Bf), s>>>(
            projection, coeff, L.mlp_conv_base, x, final_norm, hidden_props, d_prop_off, d_prop_cnt, M, row_cap, d_propose_params);
      }
    }

    // 3. Final norm + compact proposal rows into hidden_props [row_cap, H]
    if (!fused_ops) final_norm_compact<<<row_cap, Threads, H * sizeof(Bf), s>>>(x, final_norm, d_row_map, d_propose_params, hidden_props);

    if (profile) profile->propose.mark(s, "head");
    // 4. Target NVFP4 head + top-16 (TP=1 or TP=2 sharded)
    if (sharded_head) {
      sharded_head->run_rows(row_cap, hidden_props);
    } else {
      kernels::batch::head_topk16_nvfp4(hidden_props, H, draft_head.matrix(), row_cap, head_ws, top_vals,
                                        top_ids, s);
      draft_head.remap_ids(top_ids, row_cap * 16, s);
    }

    if (profile) {
      profile->propose.mark(s, "selector");
      prefix_markers = profile->propose.marker_count();
    }
  }

  void run_selector_suffix(int n, int total_rows, int capacity) {
    const int* params = d_propose_params + LiveFields;
    const int* d_anchors = params + n;
    const int* d_prop_off = params + 5 * n;
    const int* d_prop_cnt = params + 6 * n;
    const int* d_row_map = params + ProposeFields * n;
    const auto* cand_ids = sharded_head ? sharded_head->ids() : top_ids;
    const auto* cand_vals = sharded_head ? sharded_head->values() : top_vals;
    // 5. Batched DFlash2 path selector
    gemm.run(hidden_props, total_rows, selector_w, Rank, H, projected, s);
    batch_dflash2_detail::launch_selector(n, capacity, cand_ids, cand_vals, projected, pred, succ, d_anchors,
                                         d_row_map, d_prop_off, d_prop_cnt, d_temps_, d_seed_, cumulative, lattice,
                                         tokens, conf, {support_ids_, support_probs_, support_picked_}, s, d_propose_params);
    if (profile) profile->propose.mark(s, nullptr);
  }
};

BatchDFlash2::BatchDFlash2(const std::filesystem::path& checkpoint, const Weights& w, int slots, int max_seqs,
                           cudaStream_t stream, Precision precision, bool kv_fp8,
                           const head::Nvfp4Matrix* head_override, BatchDFlash2Head* sharded_head, BatchProfile* profile)
    : impl_(std::make_unique<Impl>(checkpoint, w, slots, max_seqs, stream, precision, kv_fp8, head_override,
                                   sharded_head, profile)) {}

BatchDFlash2::~BatchDFlash2() = default;

batch_dflash2_detail::ProposeScratch batch_dflash2_detail::ProposeScratch::inspect(BatchDFlash2& draft) {
  auto& d = *draft.impl_;
  const auto partial_rows = attention_partial_rows(d.max_seqs);
  return {{d.d_propose_params, d.pin_propose_params.size() / sizeof(int)},
          {d.attn_partial_o, partial_rows * D}, {d.attn_partial_ml, partial_rows * 2},
          {d.hidden_props, size_t(d.max_seqs) * Proposals * H}};
}

void BatchDFlash2::reset_slot(int slot) { impl_->reset_slot(slot); }
void BatchDFlash2::clone_slot(int src_slot, int dst_slot, int len) { impl_->clone_slot(src_slot, dst_slot, len); }
void BatchDFlash2::import_solo_checkpoint(int slot, const void* solo_ckpt, std::size_t solo_ckpt_bytes, int len) {
  impl_->import_solo_checkpoint(slot, solo_ckpt, solo_ckpt_bytes, len);
}
void BatchDFlash2::commit(int n, const std::int32_t* slots, const std::int64_t* start, const std::int32_t* count,
                          const Bf* taps, std::span<int> pinned_metadata) {
  impl_->commit(n, slots, start, count, taps, pinned_metadata);
}
BatchDFlash2::Drafts BatchDFlash2::propose(int n, const std::int32_t* slots, const std::int32_t* anchors,
                                         const std::int64_t* pos, const std::int32_t* max_drafts,
                                         const float* temps, std::uint64_t seed) {
  return impl_->propose(n, slots, anchors, pos, max_drafts, temps, seed);
}
std::span<const std::byte> BatchDFlash2::slot_ring(int slot, bool keys) const {
  return impl_->slot_ring(slot, keys);
}

int BatchDFlash2::slots() const { return impl_->slots; }
int BatchDFlash2::max_seqs() const { return impl_->max_seqs; }
std::size_t BatchDFlash2::device_bytes() const {
  return impl_->bytes + impl_->draft_head.device_bytes() +
         (impl_->mx_gemm ? kbd::MxGemm::WORKSPACE_BYTES : 0) + (std::size_t(32) << 20);
}

BatchDFlash2::Precision BatchDFlash2::default_precision() {
  if (const char* e = std::getenv("INGINE_BATCH_DFLASH2_PRECISION")) {
    const std::string_view v(e);
    if (v == "bf16" || v == "BF16") return Precision::BF16;
    if (v == "mxfp8" || v == "MXFP8") return Precision::MXFP8;
    throw std::invalid_argument("INGINE_BATCH_DFLASH2_PRECISION must be mxfp8 or bf16");
  }
  return Precision::MXFP8;
}

bool BatchDFlash2::default_kv_fp8() {
  if (const char* e = std::getenv("INGINE_BATCH_DFLASH2_KV_BF16"); e && *e && std::atoi(e) != 0) return false;
  return true;
}

}  // namespace ingine::model
