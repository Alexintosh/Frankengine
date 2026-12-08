#include "kernels/megakernel/megakernel_device.cuh"
#include "kernels/common/residual_conv.cuh"
#include "model/model_data.h"
#include <algorithm>
#include <cstdio>
#include <mutex>
#include <vector>
#ifdef INGINE_MEGAKERNEL_NVLS
#include "intra_node_backend.h"
#include <map>
#include <numeric>
#endif

namespace ingine::kernels::mega {
namespace {
using namespace device;
using namespace model;
constexpr int H = HIDDEN, D = HEAD_DIM;
enum ProfileStage {
  Embed, Mix, GatesStage, Wproj, Attn, Wo, EpilogueAttn, Router, MoeW13, MoeW2,
  EpilogueMlp, FinalNorm, Head, TotalKernel, Calls = 15
};

// Module storage is zeroed once per device. Capturing the first launch or
// replaying a graph requires no allocation, reset, or host readback.
__device__ unsigned long long stage_ns[16];

struct StageClock {
  volatile unsigned long long last, elapsed[TotalKernel];

  __device__ __forceinline__ static unsigned long long now() {
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
  }

  __device__ __forceinline__ void start() {
    for (auto& ns : elapsed) ns = 0;
    last = now();
  }

  __device__ __forceinline__ void mark(ProfileStage stage) {
    const auto end = now();
    elapsed[stage] = elapsed[stage] + (end - last);
    last = end;
  }

  __device__ __forceinline__ void publish() const {
    unsigned long long total = 0;
    for (int i = 0; i < TotalKernel; ++i) {
      total += elapsed[i];
      atomicAdd(stage_ns + i, elapsed[i]);
    }
    atomicAdd(stage_ns + TotalKernel, total);
    atomicAdd(stage_ns + Calls, 1ull);
  }
};

__device__ __forceinline__ StageClock& stage_clock() {
  __shared__ StageClock clock;
  return clock;
}

template <bool Profile>
__device__ __forceinline__ void mark(ProfileStage stage) {
  if constexpr (Profile)
    if (blockIdx.x == 0 && threadIdx.x == 0) stage_clock().mark(stage);
}

struct Gates {
  const Bf *down, *forget, *gain;
};
struct ExpertWeights {
  const uint8_t *codes, *scales;
  const float* factor;
};
struct LayerData {
  Matrix proj, wo;
  Gates qkv_gate, mlp_gate;
  const float *attn_query, *mlp_query, *attn_norm, *qkv_norm, *mlp_norm;
  const float *qs, *rs, *rp, *kc, *vc, *ac, *mc, *bias;
  const Bf* router;
  ExpertWeights up, down;
  int width;
  bool nv;
};
struct Verify {
  LayerData layers[LAYERS];
  DomainView comm;
  const Bf* embed;
  const float *enorm, *message_q, *final_q, *final_norm;
  const float *adir, *aw, *mdir, *mw;
  bool detect, history, fp8[2], full_logits;
  const std::int64_t *tokens, *pos;
  int m, cap;
  VerifyLayout layout;
  float *b0, *b1, *b2[PASSES], *end[PASSES], *hid, *part, *y, *y2;
  float *attmix, *mlpmix, *msgs, *proj[2], *hist[4], *state[4], *wts, *logits;
  int *ids, *greedy;
  Bf *xin, *xm, *out, *act, *xf, *taps;
  void *keys[2], *values[2];
  std::int64_t* ringpos;
  head::Nvfp4Matrix head;
};
static_assert(sizeof(Verify) < 32764);

constexpr int verify_threads = 256, warps = verify_threads / 32;
union alignas(16) VerifyScratch {
  struct {
    float current[H], mixed[H], inv[6], scores[6];
    float2 moments[6][H / 128];
  } mix;
  float embed_sums[512];
  struct {
    float numerators[warps][D], peaks[warps], sums[warps];
  } attn;
  uint32_t weight_words[warps][4][4][32];
  Bf down[GATE_RANK];
  int expert_index[EXPERTS];
  head::Candidate candidates[verify_threads];
};
static_assert(sizeof(VerifyScratch) <= 48 * 1024);

__device__ __forceinline__ VerifyScratch& verify_scratch() {
  __shared__ VerifyScratch scratch;
  return scratch;
}

__device__ __forceinline__ float verify_sum(float x) {
  __shared__ float partial[warps];
  const int lane = threadIdx.x % 32;
  x = warp_sum(x);
  if (!lane) partial[threadIdx.x / 32] = x;
  __syncthreads();
  x = 0.f;
#pragma unroll
  for (int w = 0; w < warps; ++w) x += partial[w];
  __syncthreads();
  return x;
}

template <class T>
__device__ __forceinline__ float verify_inverse_rms(const T* x, int n) {
  float s = 0;
  for (int c = threadIdx.x; c < n; c += verify_threads) s = fmaf(float(x[c]), float(x[c]), s);
  return rsqrtf(verify_sum(s) / n + EPS);
}

struct Blocks {
  int count{}, pass{};
  const float* extra{};
  __device__ void add(const float* x) {
    extra = x;
    ++count;
  }
  __device__ const float* get(const Verify& a, int j) const {
    if (extra && j == count - 1) return extra;
    return j == 0 ? a.b0 : j == 1 ? a.b1 : j == 2 ? a.b2[pass] : a.end[2];
  }
};
__device__ Blocks blocks(int layer, int pass) {
  return {(layer >= 1) + (layer >= 7) + (layer >= 13) + (layer >= 19), layer < LOOP_END ? pass : 2};
}

__device__ void mix(VerifyScratch& scratch, const Verify& a, Blocks blocks, const float* base, const float* write,
                    const float* dir, const float* aw, float* partial, const float* query, int nq, const float* norm,
                    float* out, Bf* normalized, int tap = -1, bool copy_norm = false, bool publish = true) {
  auto& [current, mixed, inv, scores, moments] = scratch.mix;
  for (int r = blockIdx.x; r < a.m; r += gridDim.x) {
    const int off = r * H;
    float amount = 0;
    if (write && dir) {
      float d = 0, detector = 0;
      for (int c = threadIdx.x; c < H; c += verify_threads) {
        d = fmaf(write[off + c], dir[c], d);
        if (a.detect) detector = fmaf(write[off + c], dir[NUM_VISITS * H + c], detector);
      }
      d = verify_sum(d);
      if (a.detect) detector = verify_sum(detector);
      if (!a.detect || detector > aw[3]) amount = aw[0] * fmaxf(d - aw[1], aw[2]);
    }
    for (int c = threadIdx.x; c < H; c += verify_threads) {
      float val = base ? base[off + c] : 0.f;
      if (write) val += write[off + c] - (dir ? amount * dir[c] : 0.f);
      current[c] = val;
      if (partial) partial[off + c] = val;
      if (tap >= 0 && !copy_norm) a.taps[(r * 4 + tap) * H + c] = __float2bfloat16_rn(val);
    }
    __syncthreads();
    for (int q = 0; q < nq; ++q) {
      if (blocks.count) {
        constexpr int parts = H / 128;
        const int lane = threadIdx.x % 32;
        // The discrete mixer reduces contiguous float4s, then adds its
        // eighteen warp totals in channel order for every state and query.
        for (int i = threadIdx.x / 32; i < (blocks.count + 1) * parts; i += warps) {
          const int j = i / parts, k = i % parts;
          const float* x = j == blocks.count ? current : blocks.get(a, j) + off;
          float4 z = reinterpret_cast<const float4*>(x)[k * 32 + lane];
          float4 w = reinterpret_cast<const float4*>(query + q * H)[k * 32 + lane];
          float sq = warp_sum(z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w);
          float dot = warp_sum(w.x * z.x + w.y * z.y + w.z * z.z + w.w * z.w);
          if (!lane) moments[j][k] = make_float2(sq, dot);
        }
        __syncthreads();
        if (threadIdx.x <= blocks.count) {
          const int j = threadIdx.x;
          float sq = 0, dot = 0;
#pragma unroll
          for (int k = 0; k < parts; ++k) {
            float2 p = moments[j][k];
            sq += p.x;
            dot += p.y;
          }
          inv[j] = rsqrtf(sq / H + EPS);
          scores[j] = dot * inv[j] * (1.f / 48.f);
        }
        __syncthreads();
        if (!threadIdx.x) {
          float peak = scores[0], den = 0;
          for (int j = 1; j <= blocks.count; ++j) peak = fmaxf(peak, scores[j]);
          for (int j = 0; j <= blocks.count; ++j) {
            scores[j] = expf(scores[j] - peak);
            den += scores[j];
          }
          for (int j = 0; j <= blocks.count; ++j) scores[j] /= den;
        }
        __syncthreads();
        for (int c = threadIdx.x; c < H; c += verify_threads) {
          float val = 0;
          for (int j = 0; j <= blocks.count; ++j) {
            float x = j == blocks.count ? current[c] : blocks.get(a, j)[off + c];
            val += scores[j] * (x * inv[j]);
          }
          mixed[c] = val;
        }
      } else {
        for (int c = threadIdx.x; c < H; c += verify_threads) mixed[c] = current[c];
      }
      __syncthreads();
      float s = 1.f;
      if (normalized) {
        for (int k = threadIdx.x / 32; k < H / 128; k += warps) {
          const float4 v = reinterpret_cast<const float4*>(mixed)[k * 32 + threadIdx.x % 32];
          float sq = __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y))));
          sq = warp_sum(sq);
          if (!(threadIdx.x % 32)) moments[0][k].x = sq;
        }
        __syncthreads();
        if (!threadIdx.x) {
          float sq = 0;
          for (int k = 0; k < H / 128; ++k) sq += moments[0][k].x;
          inv[0] = rsqrtf(sq / H + EPS);
        }
        __syncthreads();
        s = inv[0];
      }
      for (int c = threadIdx.x; c < H; c += verify_threads) {
        int i = (q * a.m + r) * H + c;
        if (out) out[i] = mixed[c];
        if (normalized) {
          Bf y = __float2bfloat16_rn(mixed[c] * s * norm[q * H + c]);
          normalized[i] = y;
          if (copy_norm) a.taps[(r * 4 + tap) * H + c] = y;
        }
      }
      __syncthreads();
    }
  }
  if (publish) barrier();
}

enum class WeightType { Bf16, Fp8, Nvfp4, Mxfp8 };

// Each lane supplies contiguous columns for two weight rows and one token per
// N=8 fragment. The K permutation is identical for weights and activations.
template <int Halves>
struct MmaTile {
  float d[Halves][4]{};
};

template <WeightType Type, bool ExpertOrder = true, int Halves>
__device__ __forceinline__ void mma_columns(MmaTile<Halves>& total, const uint8_t* weights, const uint8_t* scales,
                                            float factor, int pitch, int row, int end_row, const Bf* x0, const Bf* x1,
                                            int begin, int end) {
  constexpr bool nv = Type == WeightType::Nvfp4, mx = Type == WeightType::Mxfp8;
  constexpr int chunk = nv || mx ? 32 : Type == WeightType::Fp8 ? 16 : 8;
  constexpr int bytes = Type == WeightType::Bf16 ? 2 : 1;
  const int lane = threadIdx.x % 32, r = row + lane / 4;
  const size_t i = size_t(r) * pitch;
  const int row_bytes = pitch * bytes / (nv ? 2 : 1);
  const uint8_t* a = weights + i * bytes / (nv ? 2 : 1);
  const uint8_t* b = a + 8 * row_bytes;
  for (int k = begin; k < end; k += 4 * chunk) {
    const int c = k + (lane % 4) * chunk;
    const bool live = c < end;
    uint4 lo{}, hi{};
    dense::WeightPair lo_mx{}, hi_mx{};
    if constexpr (mx) {
      // Expert rows and K shards are padded to whole 32-element blocks.
      if (live) {
        lo_mx = dense::ld_global_256_nc_na<l2::Evict::none>(a + c, 0);
        hi_mx = dense::ld_global_256_nc_na<l2::Evict::none>(b + c, 0);
      }
    } else {
      const int off = c * bytes / (nv ? 2 : 1);
      // A partial K tile or a TP NVFP4 row with 16-byte-only alignment
      // must use individual uint4s. Rows can also end inside an M tile.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
      if (!(reinterpret_cast<uintptr_t>(weights) & 31) && (row_bytes % 32 == 0) && k + 4 * chunk <= end) {
        auto pair =
            dense::unpack_mma_rows(dense::load_mma_rows<l2::Evict::none>(a, b, off, r < end_row, r + 8 < end_row, 0));
        lo = pair.lo;
        hi = pair.hi;
      } else
#endif
      {
        if (live && r < end_row) lo = l2::ld_stream<l2::Evict::none>(a + off, 0);
        if (live && r + 8 < end_row) hi = l2::ld_stream<l2::Evict::none>(b + off, 0);
      }
    }
    // Each lane owns its column in four bank-aligned codeword planes.
    auto& words = verify_scratch().weight_words[threadIdx.x / 32];
    auto stage = [&](int plane, uint4 v) {
      words[plane][0][lane] = v.x;
      words[plane][1][lane] = v.y;
      words[plane][2][lane] = v.z;
      words[plane][3][lane] = v.w;
    };
    if constexpr (ExpertOrder && (nv || mx)) {
      stage(0, mx ? lo_mx.lo : lo);
      stage(1, mx ? hi_mx.lo : hi);
      if constexpr (mx) {
        stage(2, lo_mx.hi);
        stage(3, hi_mx.hi);
      }
    }
    auto staged_word = [&](int plane, int word) {
      return *static_cast<volatile uint32_t*>(&words[plane][word][lane]);
    };
    auto scale_at = [&](size_t index, int row) -> unsigned {
      if (!live || row >= end_row) return 0;
      if constexpr (nv) return *reinterpret_cast<const uint16_t*>(scales + index / 16);
      if constexpr (mx) return scales[index / 32];
      return 0;
    };
    unsigned sa = scale_at(i + c, r), sb = scale_at(i + 8 * pitch + c, r + 8);
    MmaTile<Halves> part{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
    // Interleave codeword loads for the common single-fragment expert
    // tiles. Keep the wide tile rolled to fit both accumulators.
    constexpr int unroll_words = ExpertOrder && Halves == 1 && (nv || mx) ? 2 : 1;
#pragma unroll unroll_words
#else
#pragma unroll 1
#endif
    for (int j = 0; j < chunk; j += 8) {
      auto decode = [&](uint4 raw, uint4 upper, unsigned scale, int side) {
        if constexpr (Type == WeightType::Bf16) return raw;
        uint4 ret;
        if constexpr (nv) {
          uint32_t word;
          if constexpr (ExpertOrder) word = staged_word(side, j / 8);
          else word = j == 0 ? raw.x : j == 8 ? raw.y : j == 16 ? raw.z : raw.w;
          const unsigned scale_byte = (scale >> (j >= 16 ? 8 : 0)) & 255;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
          uint32_t decoded[16];
          nvfp4::decode(make_uint4(word, 0, 0, 0), scale_byte, factor, decoded);
          ret = make_uint4(decoded[0], decoded[1], decoded[2], decoded[3]);
#else
          unsigned char b = scale_byte;
          float sf = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&b));
#pragma unroll
          for (int p = 0; p < 4; ++p)
            reinterpret_cast<uint32_t*>(&ret)[p] = nvfp4::pack_bf16(fp4_value((word >> (8 * p)) & 15, sf, factor),
                                                                    fp4_value((word >> (8 * p + 4)) & 15, sf, factor));
#endif
        } else {
          float sf = mx ? __uint_as_float(scale ? scale << 23 : 0x00400000u) : 1.f;
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            int w = (j % 16) / 4 + p / 2;
            const uint4 v = mx && j >= 16 ? upper : raw;
            uint32_t word;
            if constexpr (mx && ExpertOrder) word = staged_word(side + 2 * (j / 16), w);
            else word = w < 2 ? (w ? v.y : v.x) : (w == 2 ? v.z : v.w);
            uint16_t bits = word >> (16 * (p % 2));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
            if constexpr (!mx) {
              asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(reinterpret_cast<uint32_t*>(&ret)[p]) : "h"(bits));
              continue;
            }
#endif
            uint32_t h = nvfp4::f16x2_from_e4m3x2(bits);
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
            reinterpret_cast<uint32_t*>(&ret)[p] = nvfp4::pack_bf16(f.x * sf, f.y * sf);
          }
        }
        return ret;
      };
      auto wa = decode(mx ? lo_mx.lo : lo, lo_mx.hi, sa, 0);
      auto wb = decode(mx ? hi_mx.lo : hi, hi_mx.hi, sb, 1);

#pragma unroll
      for (int h = 0; h < Halves; ++h) {
        auto x = h ? x1 : x0;
        const uint4 v = live && x ? dense::ld_act(x + c + j) : uint4{};
        auto& d = ExpertOrder && (nv || mx) ? part.d[h] : total.d[h];
        nvfp4::mma_bf16(d, wa.x, wb.x, wa.y, wb.y, v.x, v.y);
        nvfp4::mma_bf16(d, wa.z, wb.z, wa.w, wb.w, v.z, v.w);
      }
    }
    // Discrete MoE adds FP32 partials, one per four 32-element chunks.
    if constexpr (ExpertOrder && (nv || mx))
#pragma unroll
      for (int h = 0; h < Halves; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j) total.d[h][j] += part.d[h][j];
  }
}

// Each split has one FP32 output plane. The next consumer adds the planes in
// K order before applying the row scale or BF16 rounding.
struct SplitProjection {
  float* data;
  int pitch, splits;

  __device__ float sum(int i) const {
    float x = data[i];
    for (int k = 1; k < splits; ++k) x += data[k * pitch + i];
    return x;
  }
};

__device__ SplitProjection projection_workspace(const Verify& a, int rows, int splits) {
  // A local vocabulary shard has at least 25,007 floats per token at TP=8.
  // The head starts after the last visit and the preceding head rendezvous
  // retires readers before the next verifier can reuse this storage.
  return {a.comm.ranks == 1 ? a.logits : a.comm.shards[a.comm.rank], a.m * rows, splits};
}

template <int Halves>
__device__ __forceinline__ void dense_split(const Matrix& w, int first, int end, const Bf* x, int m,
                                            int split, int splits, float* dst, int stride, int offset) {
  const int lane = threadIdx.x % 32, g = lane / 4;
  const Bf* x0 = g < m ? x + g * w.cols : nullptr;
  const Bf* x1 = g + 8 < m ? x + (g + 8) * w.cols : nullptr;
  const int chunk = w.scale ? 64 : 32;
  const int steps = (w.cols + chunk - 1) / chunk;
  const int start = (steps * split / splits) * chunk;
  const int stop = min(w.cols, steps * (split + 1) / splits * chunk);
  auto* data = static_cast<const uint8_t*>(w.weights);
  MmaTile<Halves> d{};
  if (w.scale)
    mma_columns<WeightType::Fp8>(d, data, nullptr, 1, w.cols, first, end, x0, x1, start, stop);
  else
    mma_columns<WeightType::Bf16>(d, data, nullptr, 1, w.cols, first, end, x0, x1, start, stop);
#pragma unroll
  for (int h = 0; h < Halves; ++h)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int t = h * 8 + 2 * (lane % 4) + j % 2, r = first + g + 8 * (j / 2);
      if (t < m && r < end) dst[t * stride + r + offset] = d.d[h][j];
    }
}

template <bool Fp8>
__device__ void dense_single(const Matrix& w, int first, int end, const Bf* x, float* dst) {
  constexpr int lanes = Fp8 ? 16 : 32, width = Fp8 ? 16 : 8;
  const int lane = threadIdx.x % lanes;
  for (int r = first + blockIdx.x + gridDim.x * (threadIdx.x / lanes); r < end;
       r += gridDim.x * (verify_threads / lanes)) {
    float dot = 0;
    for (int c = lane * width; c < w.cols; c += lanes * width) {
      const size_t i = size_t(r) * (w.pitch ? w.pitch : w.cols) + c;
      float weights[width], input[width];
      if constexpr (Fp8) {
        dense::unpack_e4m3x16(l2::ld_stream<l2::Evict::none>(static_cast<const uint8_t*>(w.weights) + i, 0), weights);
        dense::unpack_bf16x8(dense::ld_act(x + c + 8), input + 8);
      } else {
        dense::unpack_bf16x8(l2::ld_stream<l2::Evict::none>(static_cast<const Bf*>(w.weights) + i, 0), weights);
      }
      dense::unpack_bf16x8(dense::ld_act(x + c), input);
#pragma unroll
      for (int k = 0; k < width; ++k) dot = fmaf(weights[k], input[k], dot);
    }
    dot = dense::group_sum<lanes>(dot);
    if (!lane) dst[r] = dot;
  }
}

__device__ void dense_project(const Matrix& w, int first, int end, const Bf* x, int m, SplitProjection part,
                              int stride, int offset = 0) {
  if (part.splits == 1 && m == 1 && w.cols % 256 == 0) {
    // All supported scalar K widths are a multiple of the lane group's 256 columns.
    if (w.scale) dense_single<true>(w, first, end, x, part.data + offset);
    else dense_single<false>(w, first, end, x, part.data + offset);
    return;
  }
  const int tiles = (end - first + 15) / 16;
  // Stripe short stages across CTAs before using their second warp.
  for (int task = blockIdx.x + gridDim.x * (threadIdx.x / 32); task < tiles * part.splits;
       task += gridDim.x * warps) {
    const int split = task / tiles, row = first + 16 * (task % tiles);
    float* dst = part.data + split * part.pitch;
    if (m > 8)
      dense_split<2>(w, row, end, x, m, split, part.splits, dst, stride, offset);
    else
      dense_split<1>(w, row, end, x, m, split, part.splits, dst, stride, offset);
  }
}

__device__ __forceinline__ void gates(VerifyScratch& scratch, const Verify& a, const Gates& w, const float* hidden,
                                      float* msgs, int groups, bool shared_hidden, const float* norm, Bf* output) {
  // y and y2 each hold two BF16 slabs. For the third QKV group the
  // three-slab output is free until every down projection finishes.
  auto inputs = [&](int g) {
    return g == 2 ? output : reinterpret_cast<Bf*>(g ? a.y2 : a.y);
  };
  for (int t = blockIdx.x; t < a.m; t += gridDim.x) {
    for (int g = 0; g < groups; ++g) {
      const int j = g * a.m + t;
      const float* h = hidden + (shared_hidden ? t : j) * H;
      const float* msg = msgs + j * H;
      auto dst = inputs(g) + t * 2 * H;
      const float hi = verify_inverse_rms(h, H), mi = verify_inverse_rms(msg, H);
      for (int c = threadIdx.x; c < H; c += verify_threads) {
        dst[c] = __float2bfloat16_rn(h[c] * hi);
        dst[c + H] = __float2bfloat16_rn(msg[c] * mi);
      }
    }
  }
  barrier();
  const int width = groups * GATE_RANK;
  // Split tall-K gate dots across CTAs. At M=1 the discrete gate adds two
  // warp-reduced FP32 dots (hidden and message) before its sole BF16 cast.
  const SplitProjection part{a.comm.ranks == 1 ? a.logits : a.comm.shards[a.comm.rank],
                             a.m * width, a.m == 1 ? 2 : 16};
  for (int g = 0; g < groups; ++g) {
    const Bf* weights = w.down + g * GATE_RANK * 2 * H;
    if (a.m == 1) {
      for (int half = 0; half < 2; ++half) {
        Matrix slice{weights + half * H, nullptr, GATE_RANK, H, {}, 2 * H};
        dense_single<false>(slice, 0, GATE_RANK, inputs(g) + half * H,
                            part.data + half * width + g * GATE_RANK);
      }
    } else {
      Matrix matrix{weights, nullptr, GATE_RANK, 2 * H};
      dense_project(matrix, 0, GATE_RANK, inputs(g), a.m, part, width, g * GATE_RANK);
    }
  }
  barrier();
  for (int j = blockIdx.x; j < groups * a.m; j += gridDim.x) {
    const int group = j / a.m;
    auto& x = scratch.down;
    if (threadIdx.x < GATE_RANK)
      x[threadIdx.x] = __float2bfloat16_rn(part.sum((j % a.m) * width + group * GATE_RANK + threadIdx.x));
    __syncthreads();
    float* gated = msgs + j * H;
    for (int c = threadIdx.x; c < H; c += verify_threads) {
      const int row = (group * H + c) * GATE_RANK;
      float forget = 0, gain = 0;
      for (int k = 0; k < GATE_RANK; k += 4) {
#pragma unroll
        for (int p = 3; p >= 0; --p) {
          const float v = float(x[k + p]);
          forget = fmaf(float(w.forget[row + k + p]), v, forget);
          gain = fmaf(float(w.gain[row + k + p]), v, gain);
        }
      }
      gated[c] = (1.f - tanhf(forget)) * hidden[(shared_hidden ? j % a.m : j) * H + c] + tanhf(gain) * gated[c];
    }
    const float s = verify_inverse_rms(gated, H);
    for (int c = threadIdx.x; c < H; c += verify_threads)
      output[j * H + c] = __float2bfloat16_rn(gated[c] * s * norm[(j / a.m) * H + c]);
  }
  barrier();
}

__device__ __forceinline__ float attn_sum(float x) {
#pragma unroll
  for (int o = 1; o < 32; o *= 2) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

__device__ float clip(float sq, float cap) {
  const float norm = sq > 0.f ? sq * rsqrtf(sq) : 0.f;
  return fminf(1.f, __fdividef(cap, norm + 1.e-6f));
}

template <bool Profile>
__device__ void attention(VerifyScratch& scratch, const Verify& a, const LayerData& l, Visit v, int pos) {
  const int m = a.m, kv = a.layout.kvdim, hq = a.layout.qdim / D;
  const int stride_r = a.layout.rows[v.full];
  float* proj = a.proj[v.full];
  const auto part = projection_workspace(a, stride_r, m == 1 ? 1 : 6);
  const int segments = v.full ? NUM_SEGS : SEG_K_DYN;
  for (int seg = 0; seg < segments; ++seg) {
    const int first = a.layout.weight_offsets[seg], end = a.layout.weight_offsets[seg + 1];
    const int input = (!v.full && !v.messages) || seg < SEG_K ? 0 : (seg == SEG_K || seg == SEG_K_DYN ? 1 : 2);
    dense_project(l.proj, first, end, a.xin + input * m * H, m, part, stride_r, a.layout.offsets[seg] - first);
  }
  barrier();
  mark<Profile>(Wproj);
  auto projected = [&](int t, int seg, int c) {
    float raw = part.sum(t * stride_r + a.layout.offsets[seg] + c);
    return bf(l.proj.scale ? raw * l.proj.scale[a.layout.weight_offsets[seg] + c] : raw);
  };
  for (int seg = 0; seg < SEG_K; ++seg) {
    const int rows = a.layout.weight_offsets[seg + 1] - a.layout.weight_offsets[seg];
    for (int i = tid(); i < m * rows; i += stride()) {
      const int t = i / rows, c = i % rows;
      proj[t * stride_r + a.layout.offsets[seg] + c] = projected(t, seg, c);
    }
  }
  // Retain every old ring entry until all M queries have consumed it.
  // Temporary new keys and values fit in the completed attention mix buffer.
  float* fresh = a.attmix;
  const bool fp8 = a.fp8[v.full];
  for (int j = int(blockIdx.x * warps + threadIdx.x / 32); j < 2 * kv / D; j += int(gridDim.x * warps)) {
    const int side = j / (kv / D), g = j % (kv / D);
    const int c = g * D + 4 * (threadIdx.x % 32);
    float* state = a.state[side] + v.conv * 3 * kv;
    const float* w = side ? l.vc : l.kc;
    float4 older = reinterpret_cast<const float4*>(state + c)[0];
    float4 prior = reinterpret_cast<const float4*>(state + kv + c)[0];
    float4 recent = reinterpret_cast<const float4*>(state + 2 * kv + c)[0];
    for (int t = 0; t < m; ++t) {
      float y[4], dyn[4]{};
      if (v.full) {
#pragma unroll
        for (int z = 0; z < 4; ++z) dyn[z] = projected(t, side ? SEG_V_DYN : SEG_K_DYN, g * 4 + z);
      }
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const float o = reinterpret_cast<float*>(&older)[z], p = reinterpret_cast<float*>(&prior)[z];
        const float last = reinterpret_cast<float*>(&recent)[z];
        const float cur = projected(t, side ? SEG_V : SEG_K, c + z);
        if (a.history) a.hist[side][(v.conv * m + t) * kv + c + z] = cur;
        float val = 0;
        if (v.full) {
          val = __fmul_rn(w[c + z] + dyn[0], cur);
          val = __fadd_rn(val, __fmul_rn(w[kv + c + z] + dyn[1], last));
          val = __fadd_rn(val, __fmul_rn(w[2 * kv + c + z] + dyn[2], p));
          val = __fadd_rn(val, __fmul_rn(w[3 * kv + c + z] + dyn[3], o));
          val = bf((val + cur) * (1.f / 3));
        } else {
          val = __fmul_rn(w[(c + z) * 4], o);
          val = __fadd_rn(val, __fmul_rn(w[(c + z) * 4 + 1], p));
          val = __fadd_rn(val, __fmul_rn(w[(c + z) * 4 + 2], last));
          val = __fadd_rn(val, __fmul_rn(w[(c + z) * 4 + 3], cur));
          val = bf((val + cur) * .4472135954999579f);
        }
        y[z] = val;
        reinterpret_cast<float*>(&older)[z] = p;
        reinterpret_cast<float*>(&prior)[z] = last;
        reinterpret_cast<float*>(&recent)[z] = cur;
      }
      const float sq = attn_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]);
      const float scale = side ? rsqrtf(sq / D + EPS) : clip(sq, QK_CLIP);
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        float val = bf(y[z] * scale);
        fresh[(side * m + t) * kv + c + z] = fp8 ? float(__nv_fp8_e4m3(val)) : val;
      }
    }
    *reinterpret_cast<float4*>(state + c) = older;
    *reinterpret_cast<float4*>(state + kv + c) = prior;
    *reinterpret_cast<float4*>(state + 2 * kv + c) = recent;
  }
  barrier();
  const int rows = v.full ? a.cap : WINDOW;
  size_t base = size_t(v.kv) * rows * kv;
  // One CTA per query and head. Eight warps cover disjoint KV positions.
  // Each lane reads its four contiguous channels in either cache format.
  auto& [numerators, peaks, sums] = scratch.attn;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int j = blockIdx.x; j < m * hq; j += gridDim.x) {
    const int t = j / hq, h = j % hq, g = h / 3;
    const float* x = proj + t * stride_r;
    const float tau = v.full ? 1.f + .1f * logf(fmaxf(float(pos + t + 1) / 8192.f, 1.f)) : 1.f;
    float q[4], sq = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int c = h * D + 4 * lane + k;
      q[k] = x[c] * l.qs[c];
    }
    sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    const float qscale = clip(attn_sum(sq), QK_CLIP);
#pragma unroll
    for (int k = 0; k < 4; ++k) q[k] = bf(bf(q[k] * qscale) * tau);
    float rel = lane < D_REL ? x[a.layout.offsets[SEG_REL] + h * D_REL + lane] * l.rs[h * D_REL + lane] : 0.f;
    rel = bf(bf(rel * clip(attn_sum(rel * rel), REL_CLIP)) * tau);
    constexpr float log2e = 1.4426950408889634f, qscale_log2 = .08838834764831845f * log2e;
    const float sink = x[a.layout.offsets[SEG_SINK] + h] * log2e;
    if (m == 1) {
#pragma unroll
      for (int k = 0; k < 4; ++k) q[k] *= qscale_log2;
    }
    float peak = -CUDART_INF_F, den = 0.f;
    float num[4] = {};
    const int first = v.full ? 0 : max(0, pos + t - WINDOW + 1);
    // The scalar decoder accumulates the new key first. Cached slot zero
    // shares its partial, so both values are combined before the sink.
    for (int step = first + warp - (m == 1 ? warps : 0); step <= pos + t - (m == 1); step += warps) {
      if (step < first && warp != 0) continue;
      const int p = step < first ? pos : step;
      int row = v.full ? p : p % WINDOW;
      if (!v.full && p < pos && a.ringpos[v.kv * WINDOW + row] != p) continue;
      const size_t addr = base + size_t(row) * kv + g * D + 4 * lane;
      const int fresh_index = max(0, p - pos) * kv + g * D + 4 * lane;
      auto load = [&](const void* cache, int side, float(&out)[4]) {
        if (p >= pos) {
          float4 v = *reinterpret_cast<const float4*>(fresh + side * m * kv + fresh_index);
          out[0] = v.x;
          out[1] = v.y;
          out[2] = v.z;
          out[3] = v.w;
        } else if (fp8) {
          const auto* packed = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(cache) + addr);
          dense::unpack_e4m3x4(__ldcg(packed), out);
        } else {
          const auto* packed = reinterpret_cast<const uint2*>(static_cast<const Bf*>(cache) + addr);
          const uint2 pair = __ldcg(packed);
          out[0] = dense::bf_lo(pair.x);
          out[1] = dense::bf_hi(pair.x);
          out[2] = dense::bf_lo(pair.y);
          out[3] = dense::bf_hi(pair.y);
        }
      };
      float score = 0, keys[4], values[4];
      load(a.keys[v.full], 0, keys);
      load(a.values[v.full], 1, values);
#pragma unroll
      for (int k = 0; k < 4; ++k) score = fmaf(q[k], keys[k], score);
      if (m == 1) {
        float first_four = __shfl_up_sync(0xffffffffu, score, 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) first_four = fmaf(q[k], keys[k], first_four);
        score = __shfl_sync(0xffffffffu, first_four, lane | 1);
#pragma unroll
        for (int off = 2; off < 32; off *= 2) score += __shfl_xor_sync(0xffffffffu, score, off);
      } else {
        score = attn_sum(score) * qscale_log2;
      }
      const int dist = pos + t - p;
      float bias = lane < D_REL && dist < REL_EXTENT ? rel * l.rp[lane * REL_EXTENT + dist] : 0.f;
      score = fmaf(bf(attn_sum(bias)), log2e, score);
      float next = fmaxf(peak, score), carry = exp2f(peak - next), weight = exp2f(score - next);
      den = __fadd_rn(__fmul_rn(den, carry), weight);
#pragma unroll
      for (int k = 0; k < 4; ++k) num[k] = fmaf(weight, values[k], __fmul_rn(num[k], carry));
      peak = next;
    }
    if (!lane) {
      peaks[warp] = peak;
      sums[warp] = den;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) numerators[warp][4 * lane + k] = num[k];
    __syncthreads();
    if (threadIdx.x < D) {
      float maximum = sink;
      for (int w = 0; w < warps; ++w) maximum = fmaxf(maximum, peaks[w]);
      float total = exp2f(sink - maximum), value = 0;
      for (int w = 0; w < warps; ++w) {
        float rescale = exp2f(peaks[w] - maximum);
        total += sums[w] * rescale;
        value += numerators[w][threadIdx.x] * rescale;
      }
      const int channel = h * D + threadIdx.x;
      a.out[t * a.layout.qdim + channel] =
          __float2bfloat16_rn(bf(value / total) * sigmoid(x[a.layout.offsets[SEG_GATE] + channel]));
    }
    __syncthreads();
  }
  barrier();
  for (int i = tid(); i < m * kv; i += stride()) {
    int t = i / kv, p = pos + t, s = v.full ? p : p % WINDOW;
    size_t dst = base + size_t(s) * kv + i % kv;
    for (int side = 0; side < 2; ++side) {
      void* cache = side ? a.values[v.full] : a.keys[v.full];
      float y = fresh[side * m * kv + i];
      if (fp8)
        static_cast<__nv_fp8_e4m3*>(cache)[dst] = __nv_fp8_e4m3(y);
      else
        static_cast<Bf*>(cache)[dst] = __float2bfloat16_rn(y);
    }
    if (!v.full && i % kv == 0) a.ringpos[v.kv * WINDOW + s] = p;
  }
  // Wo only reads the completed attention output. Its allreduce fences the cache stores.
}

// The producing warp writes directly to the FP32 multicast input. The
// epilogue consumes the result through its unicast alias after the done phase.
__device__ __forceinline__ void verify_phase(const DomainView& d, unsigned signature, bool ready) {
  __threadfence_system();
  barrier();
  if (!tid()) {
    auto* local = d.control[d.rank];
    const auto phase = acquire(&local->phase) + 1;
    if (ready) release(&local->signature, signature);
    release(&local->phase, phase);
    const auto start = timer();
    bool failed = false;
    for (int r = 0; r < d.ranks && !failed; ++r) {
      auto* peer = d.control[r];
      while (acquire(&peer->phase) < phase) {
        if (acquire(&peer->failed_epoch) || timer() - start >= d.timeout_ns) {
          failed = true;
          break;
        }
        __nanosleep(128);
      }
      failed |= acquire(&peer->failed_epoch) != 0 || (ready && acquire(&peer->signature) != signature);
    }
    if (failed) {
      // Reload the control pointer on the cold trap path. Keeping it live
      // throughout both collectives spills the address in the success path.
      const volatile int& rank = d.rank;
      auto* failed_rank = d.control[rank];
      release(&failed_rank->failed_epoch, (acquire(&failed_rank->phase) + 1) / 2);
      asm volatile("trap;");
    }
    if (!ready) release(&local->completed, phase / 2);
  }
  barrier();
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ void reduce_projection(const DomainView& d, int count, unsigned signature) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  asm volatile("fence.proxy.alias;" ::: "memory");
  verify_phase(d, signature, true);
  asm volatile("fence.proxy.alias;" ::: "memory");
  for (int i = 4 * (d.rank + tid() * d.ranks); i < count; i += 4 * stride() * d.ranks) {
    float x, y, z, w;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x), "=f"(y), "=f"(z), "=f"(w)
                 : "l"(d.mc + i)
                 : "memory");
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(d.mc + slot + i), "f"(x), "f"(y),
                 "f"(z), "f"(w)
                 : "memory");
  }
  asm volatile("fence.proxy.alias;" ::: "memory");
  verify_phase(d, 0, false);
  asm volatile("fence.proxy.alias;" ::: "memory");
#else
  asm volatile("trap;");
#endif
}

// W2 emits one FP32 slab per selected expert in the vocabulary workspace.
static_assert(UNPADDED_VOCAB / 8 >= TOP_K * H);
__device__ float* expert_slab(const Verify& a, int k) {
  float* base = a.comm.ranks == 1 ? a.logits : a.comm.shards[a.comm.rank];
  return base + k * a.m * H;
}

__device__ float weighted_experts(const Verify& a, int t, int c) {
  float total = 0;
  for (int k = 0; k < TOP_K; ++k)
    total = __fadd_rn(total, __fmul_rn(a.wts[t * TOP_K + k], expert_slab(a, k)[t * H + c]));
  return total;
}

// Keep each channel's three historical inputs with one owner through all
// M rows, just like proj_conv and moe_down. Commit the shifted window once.
template <bool Mlp, bool MultiRank>
__device__ void epilogue(const Verify& a, int v, const float* conv, float* out) {
  if constexpr (MultiRank) reduce_projection(a.comm, a.m * H, (a.m << 8) | (2 * v + Mlp));
  const auto& wo = a.layers[visit(v).layer].wo;
  const auto part = projection_workspace(a, H, a.m == 1 ? 1 : a.layout.qdim / 384);
  float* state = a.state[2 + Mlp] + v * 3 * H;
  for (int c = tid(); c < H; c += stride()) {
    const auto weights = reinterpret_cast<const float4*>(conv)[c];
    float x[4] = {state[c], state[H + c], state[2 * H + c], 0};
    for (int t = 0; t < a.m; ++t) {
      const int i = t * H + c;
      if constexpr (MultiRank) x[3] = bf(__ldcg(a.comm.local + slot + i));
      else if constexpr (Mlp) x[3] = bf(weighted_experts(a, t, c));
      else x[3] = bf(part.sum(i) * (wo.scale ? wo.scale[c] : 1.f));
      if (a.history) a.hist[2 + Mlp][(v * a.m + t) * H + c] = x[3];
      out[t * H + c] = residual_conv<Mlp>(weights, x);
      x[0] = x[1];
      x[1] = x[2];
      x[2] = x[3];
    }
    state[c] = x[0];
    state[H + c] = x[1];
    state[2 * H + c] = x[2];
  }
  barrier();
}

struct Membership {
  uint8_t first_slot, mask;
};
struct ActiveExperts {
  int count, expert[EXPERTS], members[EXPERTS];
  Membership entries[EXPERTS][16];
};
static_assert(sizeof(ActiveExperts) <= H * sizeof(float));
static_assert(16 * TOP_K <= 256);

__device__ void route(VerifyScratch& scratch, const Verify& a, const LayerData& l, ActiveExperts& plan) {
  Matrix router{l.router, nullptr, EXPERTS, H};
  const auto part = projection_workspace(a, EXPERTS, a.m == 1 ? 1 : 32);
  dense_project(router, 0, EXPERTS, a.xm, a.m, part, EXPERTS);
  barrier();
  if (blockIdx.x == 0) {
    // All route selections and the membership plan fit in one CTA. Warp t
    // selects its token's eight experts, breaking ties by increasing ID.
    const int lane = threadIdx.x % 32;
    for (int t = threadIdx.x / 32; t < a.m; t += warps) {
      unsigned ranked[EXPERTS / 32];
      float scores[EXPERTS / 32];
#pragma unroll
      for (int j = 0; j < EXPERTS / 32; ++j) {
        const int e = j * 32 + lane;
        scores[j] = sigmoid(part.sum(t * EXPERTS + e));
        const unsigned bits = __float_as_uint((scores[j] + l.bias[e]) + 0.f);
        ranked[j] = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
      }
      float selected = 0;
      for (int k = 0; k < TOP_K; ++k) {
        unsigned best = 0;
#pragma unroll
        for (int j = 0; j < EXPERTS / 32; ++j) best = max(best, ranked[j]);
        best = __reduce_max_sync(0xffffffffu, best);
        int e = EXPERTS;
#pragma unroll
        for (int j = 0; j < EXPERTS / 32; ++j)
          if (ranked[j] == best) e = min(e, j * 32 + lane);
        e = __reduce_min_sync(0xffffffffu, e);
#pragma unroll
        for (int j = 0; j < EXPERTS / 32; ++j)
          if (j * 32 + lane == e) ranked[j] = 0;
        float score = e < 64 ? (e < 32 ? scores[0] : scores[1]) : (e < 96 ? scores[2] : scores[3]);
        score = __shfl_sync(0xffffffffu, score, e % 32);
        if (lane == k) {
          a.ids[t * TOP_K + k] = e;
          selected = score;
        }
      }
      if (lane < TOP_K) {
        float total = selected;
#pragma unroll
        for (int d = 4; d; d /= 2) total += __shfl_xor_sync(0xffu, total, d);
        a.wts[t * TOP_K + lane] = selected / (total + 1.e-20f) * ROUTE_SCALE;
      }
    }
    auto& index = scratch.expert_index;
    for (int e = threadIdx.x; e < EXPERTS; e += verify_threads) index[e] = -1;
    __syncthreads();
    if (!threadIdx.x) {
      int count = 0;
      for (int slot = 0; slot < a.m * TOP_K; ++slot) {
        const int e = a.ids[slot];
        if (index[e] < 0) {
          index[e] = count++;
          plan.expert[index[e]] = e;
          plan.members[index[e]] = 0;
        }
        const int u = index[e];
        // Preserve repeated slots even if nonfinite router scores select an
        // expert twice. The member count is bounded by the number of tokens.
        int n = plan.members[u];
        if (!n || plan.entries[u][n - 1].first_slot / TOP_K != slot / TOP_K) {
          plan.entries[u][n] = {static_cast<uint8_t>(slot), 0};
          plan.members[u] = ++n;
        }
        plan.entries[u][n - 1].mask |= 1u << (slot % TOP_K);
      }
      plan.count = count;
    }
  }
  barrier();
}

template <bool Up, int Halves>
__device__ __forceinline__ void expert_tile(const Verify& a, const LayerData& l, const ActiveExperts& plan, int u,
                                            int row, int count) {
  const int e = plan.expert[u], cols = Up ? H : l.width, rows = Up ? 2 * l.width : H;
  const int lane = threadIdx.x % 32, g = lane / 4;
  auto input = [&](int t) -> const Bf* {
    if (t >= count) return nullptr;
    const int slot = plan.entries[u][t].first_slot;
    return Up ? a.xm + (slot / TOP_K) * H : a.act + slot * cols;
  };
  auto x0 = input(g), x1 = Halves > 1 ? input(8 + g) : nullptr;
  const auto& w = Up ? l.up : l.down;
  const size_t base = size_t(e) * rows * cols;
  MmaTile<Halves> d{};
  if (l.nv)
    mma_columns<WeightType::Nvfp4>(d, w.codes + base / 2, w.scales + base / 16, w.factor[e], cols, row, rows, x0, x1, 0,
                                   cols);
  else
    mma_columns<WeightType::Mxfp8>(d, w.codes + base, w.scales + base / 32, 1.f, cols, row, rows, x0, x1, 0, cols);
#pragma unroll
  for (int h = 0; h < Halves; ++h)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int t = h * 8 + 2 * (lane % 4) + j % 2, r = row + g + 8 * (j / 2);
      float y = d.d[h][j];
      if constexpr (Up) {
        float gate = bf(y);
        float value = __shfl_xor_sync(0xffffffffu, gate, 4);
        y = bf(4.f * tanhf(gate / 4.f) * sigmoid(gate) * (25.f * tanhf(value / 25.f)));
      } else if (a.comm.ranks == 1)
        y = bf(y);
      if (t < count && (!Up || !(g & 1))) {
        const auto member = plan.entries[u][t];
        const int tok = member.first_slot / TOP_K;
        for (int mask = member.mask; mask; mask &= mask - 1) {
          const int k = __ffs(mask) - 1;
          if constexpr (Up)
            a.act[(tok * TOP_K + k) * l.width + r / 2] = __float2bfloat16_rn(y);
          else
            expert_slab(a, k)[tok * H + r] = y;
        }
      }
    }
}

template <bool Up>
__device__ __forceinline__ void expert_project(const Verify& a, const LayerData& l, const ActiveExperts& plan) {
  const int tiles = (Up ? 2 * l.width : H) / 16;
  for (int i = int(blockIdx.x * warps + threadIdx.x / 32); i < plan.count * tiles; i += int(gridDim.x * warps)) {
    const int u = i / tiles, row = 16 * (i % tiles), count = plan.members[u];
    if (count > 8)
      expert_tile<Up, 2>(a, l, plan, u, row, count);
    else
      expert_tile<Up, 1>(a, l, plan, u, row, count);
  }
  barrier();
}

template <bool Profile, bool MultiRank>
__device__ void experts(VerifyScratch& scratch, const Verify& a, const LayerData& l) {
  auto& plan = *reinterpret_cast<ActiveExperts*>(a.y);
  route(scratch, a, l, plan);
  mark<Profile>(Router);
  expert_project<true>(a, l, plan);
  mark<Profile>(MoeW13);
  expert_project<false>(a, l, plan);
  if constexpr (MultiRank) {
    for (int i = tid(); i < a.m * H; i += stride())
      a.comm.local[i] = weighted_experts(a, i / H, i % H);
    if constexpr (Profile) barrier();
  }
}

template <int Halves>
__device__ void verify_logits(const Verify& a, float* out) {
  const auto& w = a.head;
  const int lane = threadIdx.x % 32, g = lane / 4;
  for (int tile = tid() / 32; tile < (w.rows + 15) / 16; tile += stride() / 32) {
    const int row = tile * 16;
    MmaTile<Halves> total{};
#pragma unroll 1
    for (int k = 0; k < H; k += 384) {
      MmaTile<Halves> part{};
      mma_columns<WeightType::Nvfp4, false>(part, w.codes, w.scales, w.outer_scale, H, row, w.rows,
          g < a.m ? a.xf + g * H : nullptr, g + 8 < a.m ? a.xf + (g + 8) * H : nullptr, k, k + 384);
#pragma unroll
      for (int h = 0; h < Halves; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j) total.d[h][j] += part.d[h][j];
    }
#pragma unroll
    for (int h = 0; h < Halves; ++h)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int r = row + g + 8 * (j / 2), t = 8 * h + 2 * (lane % 4) + j % 2;
        if (r < w.rows && t < a.m) out[t * w.rows + r] = 30.f * tanhf(bf(total.d[h][j]) / 30.f);
      }
  }
}

template <bool MultiRank>
__device__ void head_output(VerifyScratch& scratch, const Verify& a) {
  const auto& d = a.comm;
  const auto& w = a.head;
  float* logits = MultiRank ? d.shards[d.rank] : a.logits;
  if (a.m > 8) verify_logits<2>(a, logits);
  else verify_logits<1>(a, logits);
  if constexpr (!MultiRank) return;
  // Neighboring ranks may have vocabulary shards of unequal width.
  verify_phase(d, (a.m << 8) | 96 | (int(a.full_logits) << 16), true);
  if (a.full_logits && !d.rank) {
    for (int r = 0; r < d.ranks; ++r) {
      int first = UNPADDED_VOCAB * r / d.ranks, n = UNPADDED_VOCAB * (r + 1) / d.ranks - first;
      for (int i = tid(); i < a.m * n; i += stride())
        a.logits[(i / n) * UNPADDED_VOCAB + first + i % n] = __ldcg(d.shards[r] + i);
    }
  } else if (!a.full_logits) {
    // Publish one local candidate per row before the final allgather.
    auto& tmp = scratch.candidates;
    for (int t = blockIdx.x; t < a.m; t += gridDim.x) {
      head::Candidate best{-CUDART_INF_F, INT_MAX};
      for (int i = threadIdx.x; i < w.rows; i += verify_threads) {
        float v = __ldcg(logits + t * w.rows + i);
        if (v > best.val) best = {v, i + a.head.v_begin};
      }
      tmp[threadIdx.x] = best;
      __syncthreads();
      for (int s = verify_threads / 2; s; s >>= 1) {
        if (threadIdx.x < s) {
          auto& x = tmp[threadIdx.x];
          auto y = tmp[threadIdx.x + s];
          if (y.val > x.val || (y.val == x.val && y.global_id < x.global_id)) x = y;
        }
        __syncthreads();
      }
      if (!threadIdx.x) d.control[d.rank]->candidates[t] = tmp[0];
      __syncthreads();
    }
  }
  verify_phase(d, 0, false);
  if (!a.full_logits) {
    for (int t = tid(); t < a.m; t += stride()) {
      head::Candidate best{-CUDART_INF_F, INT_MAX};
      for (int r = 0; r < d.ranks; ++r) {
        const auto* c = d.control[r]->candidates + t;
        head::Candidate y{__ldcg(&c->val), __ldcg(&c->global_id)};
        if (y.val > best.val || (y.val == best.val && y.global_id < best.global_id)) best = y;
      }
      a.greedy[t] = best.global_id;
    }
  }
}

template <bool Profile, bool MultiRank = false>
__global__ void __maxnreg__(96) verify_kernel(const __grid_constant__ Verify a) {
  // The host always launches a one-dimensional cooperative grid. Expose
  // its shape to the inlined cooperative-groups barrier and stride loops.
  __builtin_assume(blockDim.x == verify_threads && blockDim.y == 1 && blockDim.z == 1);
  __builtin_assume(threadIdx.y == 0 && threadIdx.z == 0 && blockIdx.y == 0 && blockIdx.z == 0);
  __builtin_assume(gridDim.y == 1 && gridDim.z == 1);
  auto& scratch = verify_scratch();
  if constexpr (Profile)
    if (!blockIdx.x && !threadIdx.x) stage_clock().start();
  const auto position = *a.pos;
  if (position < 0 || position > a.cap - a.m) asm volatile("trap;");
  for (int t = blockIdx.x; t < a.m; t += gridDim.x) {
    auto x = a.embed + size_t(a.tokens[t]) * H;
    // Match the discrete embed reduction, including M=1's 512 virtual lanes.
    const int width = a.m == 1 ? 512 : a.m < 4 ? 256 : a.m < 8 ? 128 : 64;
    for (int i = threadIdx.x; i < width; i += verify_threads) {
      float acc[4]{};
      for (int q = i; q < H / 4; q += width) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float v = float(x[q * 4 + k]);
          acc[k] = __fadd_rn(acc[k], __fmul_rn(v, v));
        }
      }
      scratch.embed_sums[i] = ((acc[0] + acc[1]) + acc[2]) + acc[3];
    }
    for (int offset = width / 2; offset; offset /= 2) {
      __syncthreads();
      if (threadIdx.x < offset) scratch.embed_sums[threadIdx.x] += scratch.embed_sums[threadIdx.x + offset];
    }
    __syncthreads();
    float inv = rsqrtf(__fadd_rn(__fmul_rn(scratch.embed_sums[0], 1.f / H), EPS));
    for (int c = threadIdx.x; c < H; c += verify_threads) a.b0[t * H + c] = bf(float(x[c]) * inv * a.enorm[c]);
    __syncthreads();
  }
  barrier();
  mark<Profile>(Embed);
  for (int i = 0; i < NUM_VISITS; ++i) {
    Visit v = visit(i);
    const int n = v.layer, p = v.pass, prev = max(0, i - 1);
    const auto& l = a.layers[n];
    const bool restart = n == 6 && v.messages;
    float* hid = !i ? a.b0 : n == 6 ? a.b1 : n == 12 ? a.b2[p] : n == 18 ? a.end[2] : a.hid;
    const float* base = (!i || restart) ? hid : a.part;
    const float* write = (!i || restart) ? nullptr : a.y2;
    const float* dir = a.mdir ? a.mdir + prev * H : nullptr;
    const float* aw = a.mw ? a.mw + prev * 4 : nullptr;
    Blocks b = blocks(n, p);
    if (v.messages) {
      Blocks mb;
      mb.add(a.b2[p - 1]);
      mix(scratch, a, mb, restart ? a.part : a.end[p - 1], restart ? a.y2 : nullptr, dir, aw,
          restart ? a.end[p - 1] : nullptr, a.message_q + (n - 6) * 4 * H, 4, nullptr, a.msgs, nullptr, -1, false,
          false);
    }
    int tap = i == 5 ? 0 : i == 23 ? 1 : i == 41 ? 2 : -1;
    mix(scratch, a, b, base, write, dir, aw, hid != base ? hid : nullptr, l.attn_query, v.full ? 3 : 1, l.attn_norm,
        v.messages ? a.attmix : nullptr, v.messages ? nullptr : a.xin, tap, false, Profile || !v.messages);
    mark<Profile>(Mix);
    if (v.messages) {
      gates(scratch, a, l.qkv_gate, a.attmix, a.msgs, 3, !v.full, l.qkv_norm, a.xin);
      mark<Profile>(GatesStage);
    }
    attention<Profile>(scratch, a, l, v, int(position));
    if constexpr (Profile) barrier();
    mark<Profile>(Attn);
    const auto wo = projection_workspace(a, H, a.m == 1 ? 1 : a.layout.qdim / 384);
    dense_project(l.wo, 0, H, a.out, a.m, wo, H);
    barrier();
    if constexpr (MultiRank) {
      for (int i = tid(); i < a.m * H; i += stride())
        a.comm.local[i] = wo.sum(i) * (l.wo.scale ? l.wo.scale[i % H] : 1.f);
      if constexpr (Profile) barrier();
    }
    mark<Profile>(Wo);
    epilogue<false, MultiRank>(a, i, l.ac, a.y);
    mark<Profile>(EpilogueAttn);
    const bool boundary = n % 6 == 0;
    if (boundary) b.add(hid);
    mix(scratch, a, b, boundary ? nullptr : hid, a.y, a.adir ? a.adir + i * H : nullptr, a.aw ? a.aw + i * 4 : nullptr,
        a.part, l.mlp_query, 1, l.mlp_norm, v.messages ? a.mlpmix : nullptr, v.messages ? nullptr : a.xm, -1, false, Profile || !v.messages);
    mark<Profile>(Mix);
    if (v.messages) {
      gates(scratch, a, l.mlp_gate, a.mlpmix, a.msgs + 3 * a.m * H, 1, false, l.mlp_norm, a.xm);
      mark<Profile>(GatesStage);
    }
    experts<Profile, MultiRank>(scratch, a, l);
    mark<Profile>(MoeW2);
    epilogue<true, MultiRank>(a, i, l.mc, a.y2);
    mark<Profile>(EpilogueMlp);
  }
  mix(scratch, a, blocks(LAYERS, 0), a.part, a.y2, a.mdir ? a.mdir + 47 * H : nullptr,
      a.mw ? a.mw + 47 * 4 : nullptr, nullptr, a.final_q, 1, a.final_norm, nullptr, a.xf, 3, true);
  mark<Profile>(FinalNorm);
  head_output<MultiRank>(scratch, a);
  if constexpr (Profile) {
    barrier();
    mark<Profile>(Head);
    if (!blockIdx.x && !threadIdx.x) stage_clock().publish();
  }
}

#ifdef INGINE_MEGAKERNEL_NVLS
namespace comm = inkling::comm;
namespace nvls = comm::detail;
struct Domain {
  nvls::VmmHandle allocation;
  nvls::VmmMapping maps[8];
  nvls::MulticastBuffer multicast;
  DomainView view;

  Domain(const TpLayout& layout, bool draft) {
    auto options = comm::comm_options_from_env();
    options.rank = layout.tp_rank;
    options.world_size = layout.tp_size;
    options.bootstrap_dir += draft ? "-persistent-draft" : "-persistent-verify";
    CUDA_CHECK(cudaGetDevice(&options.cuda_device));
    CUdevice device;
    INKLING_DRIVER(cuDeviceGet(&device, options.cuda_device));
    const auto ranks = view.ranks = layout.tp_size, rank = view.rank = layout.tp_rank;
    const size_t slot_bytes = slot * sizeof(float);
    comm::CommPlan plan{slot_bytes, static_cast<std::uint64_t>(ranks), 0, 1};
    nvls::IntraNodeBootstrap boot(plan, options, nvls::IntraNodeTransport::nvls);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
    struct Identity {
      CUuuid id;
      int multicast;
    } local{};
    INKLING_DRIVER(cuDeviceGetUuid(&local.id, device));
    local.multicast = nvls::nvls_supported(device);
    const auto identities = boot.allgather(local);
    for (int r = 0; r < ranks; ++r) {
      if (!identities.values[r].multicast)
        throw std::invalid_argument("NVLS requires multicast, VMM and POSIX FD support on every GPU");
      for (int p = 0; p < r; ++p)
        if (!std::memcmp(&identities.values[r].id, &identities.values[p].id, sizeof(CUuuid)))
          throw std::invalid_argument("NVLS requires a distinct GPU per rank");
    }
    size_t gran;
    INKLING_DRIVER(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    multicast.create(boot, device, rank, ranks, slot_bytes, gran, true);
    const size_t control = multicast.size(), shard = control + sizeof(RankControl);
    size_t bytes = nvls::round_up(shard + 16 * sizeof(float) * ((UNPADDED_VOCAB + ranks - 1) / ranks), gran);
    allocation.allocate(bytes, prop);
    maps[rank].map(allocation, bytes, gran, device);
    cudaStream_t init;
    CUDA_CHECK(cudaStreamCreateWithFlags(&init, cudaStreamNonBlocking));
    auto status = cudaMemsetAsync(maps[rank].data() + control, 0, sizeof(RankControl), init);
    if (status == cudaSuccess) status = cudaStreamSynchronize(init);
    const auto destroyed = cudaStreamDestroy(init);
    CUDA_CHECK(status);
    CUDA_CHECK(destroyed);
    multicast.bind(boot, allocation, true);
    const auto fd = allocation.export_fd();
    struct Mapping {
      size_t bytes, gran, control;
    };
    const auto group = boot.allgather(Mapping{bytes, gran, control}, fd.get());
    for (int r = 0; r < ranks; ++r) {
      const auto peer = group.values[r];
      if (r != rank) {
        nvls::VmmHandle handle;
        handle.import_fd(group.fds[r].get());
        maps[r].map(handle, peer.bytes, std::lcm(gran, peer.gran), device);
      }
      view.control[r] = reinterpret_cast<RankControl*>(maps[r].data() + peer.control);
      view.shards[r] = reinterpret_cast<float*>(maps[r].data() + peer.control + sizeof(RankControl));
    }
    view.local = reinterpret_cast<float*>(maps[rank].data());
    view.mc = reinterpret_cast<float*>(multicast.data());
    view.timeout_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(options.timeout).count();
    boot.allgather(1);
  }
};
// Decoder's public layout is shared with builds that omit this library.
// Each owner releases its domain in its destructor, after graph retirement.
std::mutex domains_mu;
std::map<const void*, std::unique_ptr<Domain>> domains;
#endif

struct ProfileDevices {
  std::mutex mutex;
  std::vector<int> ids;
};

ProfileDevices& profile_devices() {
  static ProfileDevices devices;
  return devices;
}

void dump_profile() {
  constexpr const char* names[] = {"embed", "mix", "gates", "wproj", "attn", "wo", "epilogue_attn",
                                   "router", "moe_w13", "moe_w2", "epilogue_mlp", "final_norm", "head", "total_kernel"};
  static_assert(sizeof(names) / sizeof(*names) == TotalKernel + 1);
  auto& devices = profile_devices();
  const std::lock_guard lock(devices.mutex);
  int original;
  const auto have_device = cudaGetDevice(&original);
  for (int device : devices.ids) {
    unsigned long long ns[16];
    auto err = cudaSetDevice(device);
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpyFromSymbol(ns, stage_ns, sizeof(ns));
    if (err != cudaSuccess) {
      std::fprintf(stderr, "verify profile device=%d readback failed: %s\n", device, cudaGetErrorString(err));
      continue;
    }
    std::fprintf(stderr, "verify profile device=%d calls=%llu\n", device, ns[Calls]);
    if (!ns[Calls]) continue;
    std::fprintf(stderr, "%-16s %12s %10s\n", "stage", "us/verify", "% of total");
    for (int i = 0; i <= TotalKernel; ++i)
      std::fprintf(stderr, "%-16s %12.3f %9.2f%%\n", names[i], ns[i] / (1000.0 * ns[Calls]),
                   ns[TotalKernel] ? 100.0 * ns[i] / ns[TotalKernel] : 0.0);
  }
  if (have_device == cudaSuccess) cudaSetDevice(original);
}

void register_profile_device(int device) {
  static thread_local int last = -1;
  if (last == device) return;
  auto& devices = profile_devices();
  const std::lock_guard lock(devices.mutex);
  if (devices.ids.empty() && std::atexit(dump_profile) != 0)
    throw std::runtime_error("could not register verify profile dumper");
  if (std::find(devices.ids.begin(), devices.ids.end(), device) == devices.ids.end()) devices.ids.push_back(device);
  last = device;
}

Matrix matrix(const Dense& d) { return {d.w.data, ptr<float>(d.scale), d.rows(), d.cols(), {}}; }
ExpertWeights expert(const Tensor& w, const Tensor& scale, const Tensor& f) {
  return {ptr<uint8_t>(w), ptr<uint8_t>(scale), ptr<float>(f)};
}
}  // namespace

bool has_domain(const void* owner) {
#ifdef INGINE_MEGAKERNEL_NVLS
  std::lock_guard lock(domains_mu);
  return domains.contains(owner);
#else
  return false;
#endif
}

DomainView domain_view(const void* owner) {
#ifdef INGINE_MEGAKERNEL_NVLS
  std::lock_guard lock(domains_mu);
  return domains.at(owner)->view;
#else
  throw std::runtime_error("missing persistent NVLS domain");
#endif
}

void create_domain(const void* owner, const model::TpLayout& layout, bool draft) {
#ifdef INGINE_MEGAKERNEL_NVLS
  auto domain = std::make_unique<Domain>(layout, draft);
  std::lock_guard lock(domains_mu);
  domains.emplace(owner, std::move(domain));
#else
  throw std::runtime_error("persistent multi-rank decode requires the NVLS transport");
#endif
}
void destroy_domain(const void* owner) noexcept {
#ifdef INGINE_MEGAKERNEL_NVLS
  std::lock_guard lock(domains_mu);
  domains.erase(owner);
#endif
}

void verify(const void* owner, const Weights& w, const Ablation& abl, State& st, Buffers& b,
            const std::int64_t* pos, bool history, const TpLayout& tp, bool full_logits,
            cudaStream_t stream) {
  if (b.m < 1 || b.m > 16) throw std::invalid_argument("invalid verifier width");
  if (!w.unembed_nvfp4.codes) throw std::invalid_argument("verifier requires NVFP4 head weights");
  Verify a{};
  if (tp.tp_size > 1) a.comm = domain_view(owner);
  a.embed = ptr<Bf>(w.embed);
  a.enorm = ptr<float>(w.embed_norm);
  a.message_q = ptr<float>(w.message_queries);
  a.final_q = ptr<float>(w.final_query);
  a.final_norm = ptr<float>(w.final_norm);
  a.head = w.unembed_nvfp4;
  if (abl.active) {
    a.adir = ptr<float>(abl.attn_dirs);
    a.aw = ptr<float>(abl.attn_w);
    a.mdir = ptr<float>(abl.mlp_dirs);
    a.mw = ptr<float>(abl.mlp_w);
    a.detect = abl.detect;
  }
  a.m = b.m;
  a.history = history;
  a.full_logits = full_logits;
  a.layout = verify_layout(tp);
  for (int i = 0; i < LAYERS; ++i) {
    const auto& src = w.layers[i];
    auto& l = a.layers[i];
    l.proj = matrix(src.wproj);
    l.wo = matrix(src.wo);
    l.qkv_gate = {ptr<Bf>(src.qkv_gate_down), ptr<Bf>(src.qkv_gate_forget16), ptr<Bf>(src.qkv_gate_gain16)};
    l.mlp_gate = {ptr<Bf>(src.mlp1_gate_down), ptr<Bf>(src.mlp1_gate_forget16),
                  ptr<Bf>(src.mlp1_gate_gain16)};
    l.attn_query = ptr<float>(src.attn_query);
    l.mlp_query = ptr<float>(src.mlp_query);
    l.attn_norm = ptr<float>(src.attn_norm_mix);
    l.qkv_norm = ptr<float>(src.attn_norm3);
    l.mlp_norm = ptr<float>(src.mlp_norm1);
    l.qs = ptr<float>(src.q_scale);
    l.rs = ptr<float>(src.r_scale);
    l.rp = ptr<float>(src.rel_proj);
    l.kc = ptr<float>(src.full ? src.k_static : src.k_conv);
    l.vc = ptr<float>(src.full ? src.v_static : src.v_conv);
    l.ac = ptr<float>(src.attn_conv);
    l.mc = ptr<float>(src.mlp_conv);
    l.bias = ptr<float>(src.router_bias);
    l.router = ptr<Bf>(src.router_bf16);
    const auto& ex = src.experts;
    l.nv = ex.fmt == ExpertFormat::NVFP4;
    l.width = a.layout.packed_width[l.nv];
    l.up = expert(ex.w13, ex.w13_scale, ex.w13_factor);
    l.down = expert(ex.w2, ex.w2_scale, ex.w2_factor);
  }
  a.cap = st.max_ctx;
  a.fp8[0] = st.kv_ring_fp8;
  a.fp8[1] = st.kv_fp8;
  a.keys[0] = st.k_ring.data;
  a.keys[1] = st.k_full.data;
  a.values[0] = st.v_ring.data;
  a.values[1] = st.v_full.data;
  a.ringpos = ptr<std::int64_t>(st.ring_pos);
  a.pos = pos;
  a.tokens = ptr<std::int64_t>(b.token);
  a.state[0] = ptr<float>(st.conv_k);
  a.state[1] = ptr<float>(st.conv_v);
  a.state[2] = ptr<float>(st.conv_attn);
  a.state[3] = ptr<float>(st.conv_mlp);
  a.hist[0] = ptr<float>(b.hist_k);
  a.hist[1] = ptr<float>(b.hist_v);
  a.hist[2] = ptr<float>(b.hist_attn);
  a.hist[3] = ptr<float>(b.hist_mlp);
  a.b0 = ptr<float>(b.B0);
  a.b1 = ptr<float>(b.B1);
  for (int p = 0; p < PASSES; ++p) {
    a.b2[p] = ptr<float>(b.B2[p]);
    a.end[p] = ptr<float>(b.E[p]);
  }
  a.hid = ptr<float>(b.hid);
  a.part = ptr<float>(b.part);
  a.y = ptr<float>(b.y);
  a.y2 = ptr<float>(b.y2);
  a.attmix = ptr<float>(b.mixf);
  a.mlpmix = ptr<float>(b.mixm);
  a.msgs = ptr<float>(b.msgs);
  a.proj[0] = ptr<float>(b.proj_sliding);
  a.proj[1] = ptr<float>(b.proj_full);
  a.ids = ptr<int>(b.idx);
  a.wts = ptr<float>(b.wts);
  a.greedy = ptr<int>(b.greedy);
  a.xin = ptr<Bf>(b.xin);
  a.xm = ptr<Bf>(b.xm);
  a.out = ptr<Bf>(b.attn_out);
  a.act = ptr<Bf>(b.act);
  a.xf = ptr<Bf>(b.xf);
  a.taps = ptr<Bf>(b.taps);
  a.logits = ptr<float>(b.logits);
  int gpu, sms, resident;
  CUDA_CHECK(cudaGetDevice(&gpu));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, gpu));
  static const bool profile = enabled("INGINE_MEGA_PROFILE");
  if (profile) register_profile_device(gpu);
  auto kernel = profile ? verify_kernel<true> : verify_kernel<false>;
  if (tp.tp_size > 1) kernel = profile ? verify_kernel<true, true> : verify_kernel<false, true>;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, verify_threads, 0));
  void* argv[] = {&a};
  CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), dim3(sms * resident),
                                         dim3(verify_threads), argv, 0, stream));
}
}  // namespace ingine::kernels::mega
