#include "kernels/megakernel/megakernel_device.cuh"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <mutex>
#include <vector>

namespace ingine::kernels::mega {
namespace {
using namespace device;
constexpr int H = 2304, D = 128, W = 2048;
constexpr int Groups = H / 16;
static_assert(sizeof(Draft) < 32764);

enum ProfileStage {
  ConvAttn, Qkv, Rope, Attend, OProj, OConv, ConvMlp, GatedMlp, DownProj, DownConv,
  FinalNorm, HeadProj, Select16Merge, TotalKernel, Calls = 15
};

// Module storage is zeroed once per device. Capturing the first launch or
// replaying a graph requires no allocation, reset, or host readback.
__device__ unsigned long long stage_ns[16];

struct StageClock {
  unsigned long long last, elapsed[TotalKernel];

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
    elapsed[stage] += end - last;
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

// These are the rounded FP32 frequencies used by normalize_head_row in DFlash2.
__device__ constexpr float RopeInvFreq[D / 2] = {
  1.00000000f, 0.865964353f, 0.749894202f, 0.649381638f, 0.562341332f, 0.486967534f, 0.421696514f, 0.365174115f,
  0.316227764f, 0.273841977f, 0.237137377f, 0.205352500f, 0.177827939f, 0.153992653f, 0.133352146f, 0.115478195f,
  0.100000001f, 0.0865964293f, 0.0749894232f, 0.0649381652f, 0.0562341325f, 0.0486967526f, 0.0421696492f, 0.0365174115f,
  0.0316227749f, 0.0273841955f, 0.0237137377f, 0.0205352511f, 0.0177827943f, 0.0153992651f, 0.0133352140f, 0.0115478197f,
  0.00999999978f, 0.00865964312f, 0.00749894232f, 0.00649381615f, 0.00562341325f, 0.00486967526f, 0.00421696482f, 0.00365174119f,
  0.00316227763f, 0.00273841969f, 0.00237137382f, 0.00205352507f, 0.00177827943f, 0.00153992651f, 0.00133352145f, 0.00115478202f,
  0.00100000005f, 0.000865964335f, 0.000749894185f, 0.000649381604f, 0.000562341302f, 0.000486967532f, 0.000421696517f, 0.000365174114f,
  0.000316227757f, 0.000273841957f, 0.000237137370f, 0.000205352510f, 0.000177827940f, 0.000153992660f, 0.000133352150f, 0.000115478200f,
};

constexpr int DraftThreads = 256, Warps = DraftThreads / 32;

// Each lane streams two adjacent 16-byte chunks, then exchanges one with
// its neighbor to get corresponding fragments for rows r and r+8.
__device__ __forceinline__ dense::WeightPair weight_fragments(const uint8_t* data, int pitch_bytes, int row,
                                                              int col_bytes, int end_bytes,
                                                              bool lower = true, bool upper = true) {
  const uint8_t* a = data + size_t(row) * pitch_bytes;
  const uint8_t* b = a + 8 * pitch_bytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  // The condition is warp-uniform, including the TP=8 partial K stripe.
  if (!((reinterpret_cast<uintptr_t>(data) | pitch_bytes) & 31) && (col_bytes & ~63) + 64 <= end_bytes) {
    return dense::unpack_mma_rows(dense::load_mma_rows<l2::Evict::none>(a, b, col_bytes, lower, upper, 0));
  }
#endif
  if (col_bytes < end_bytes)
    return {lower ? l2::ld_stream<l2::Evict::none>(a + col_bytes, 0) : uint4{},
            upper ? l2::ld_stream<l2::Evict::none>(b + col_bytes, 0) : uint4{}};
  return {};
}

__device__ __forceinline__ uint32_t fp8_pair(unsigned x) {
  const uint32_t bits = nvfp4::f16x2_from_e4m3x2(uint16_t(x));
  const float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&bits));
  return nvfp4::pack_bf16(pair.x, pair.y);
}

// Convert just the eight weights consumed by the next pair of MMA
// instructions. Streaming the packed words bounds the live BF16 fragments.
template <int Bits>
__device__ __forceinline__ void unpack_eight(uint4& raw, float factor, uint16_t scale, uint32_t (&out)[4]) {
  if constexpr (Bits == 16) {
    out[0] = raw.x;
    out[1] = raw.y;
    out[2] = raw.z;
    out[3] = raw.w;
  } else if constexpr (Bits == 8) {
    out[0] = fp8_pair(raw.x);
    out[1] = fp8_pair(raw.x >> 16);
    out[2] = fp8_pair(raw.y);
    out[3] = fp8_pair(raw.y >> 16);
    raw.x = raw.z;
    raw.y = raw.w;
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    nvfp4::f16x2_from_e2m1x4(raw.x, out);
    const uint32_t packed_scale = nvfp4::f16x2_from_e4m3x2(scale);
    const __half2 group_scale = __low2half2(*reinterpret_cast<const __half2*>(&packed_scale));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 pair = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&out[i]), group_scale));
      out[i] = nvfp4::pack_bf16(pair.x * factor, pair.y * factor);
    }
#else
    const auto byte = static_cast<uint8_t>(scale);
    const float group_scale = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&byte));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t codes = raw.x >> (8 * i);
      out[i] = nvfp4::pack_bf16(fp4_value(codes & 15, group_scale, factor), fp4_value((codes >> 4) & 15, group_scale, factor));
    }
#endif
    raw.x = raw.y;
    raw.y = raw.z;
    raw.z = raw.w;
  }
}

template <int Tokens, int Bits, typename Input>
__device__ __forceinline__ void mma_fragments(dense::WeightPair weights, float factor, uint16_t lower_scale,
                                              uint16_t upper_scale, Input input, float (&acc)[Tokens / 8][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
#pragma unroll 2
#else
#pragma unroll 1
#endif
  for (int chunk = 0; chunk < 16 / Bits; ++chunk) {
    uint32_t lo[4], hi[4];
    const int shift = 8 * (chunk / 2);
    unpack_eight<Bits>(weights.lo, factor, lower_scale >> shift, lo);
    unpack_eight<Bits>(weights.hi, factor, upper_scale >> shift, hi);
#pragma unroll
    for (int h = 0; h < Tokens / 8; ++h) {
      const uint4 v = input(h, chunk);
      nvfp4::mma_bf16(acc[h], lo[0], hi[0], lo[1], hi[1], v.x, v.y);
      nvfp4::mma_bf16(acc[h], lo[2], hi[2], lo[3], hi[3], v.z, v.w);
    }
  }
}

// Each warp owns one of the original eight interleaved K stripes. A CTA
// completes one 16-channel by 8-token tile, including the BF16 epilogue.
constexpr int Stripes = Warps, HeadTiles = 4;
// Permute banks so both the MMA fragment stores and the row-major loads
// touch one bank per active lane.
__device__ __forceinline__ int tile_index(int i) {
  return i ^ (((i >> 5) & 3) << 3);
}

struct ProjectionTile {
  float sums[Stripes][128];
};

// Projection reductions and vocabulary K-splits have disjoint lifetimes.
template <int Tokens>
union SharedTiles {
  ProjectionTile projection;
  float head[HeadTiles][6][Tokens * 16];
};

template <int Bits>
__device__ __forceinline__ void project_tile(const Matrix& w, const Bf* x, int rows, int panel,
                                              int first, ProjectionTile& tile) {
  constexpr int Columns = 128 / Bits, Span = 4 * Columns;
  const int lane = threadIdx.x % 32, stripe = threadIdx.x / 32;
  const int row = first + lane / 4, token = 8 * panel + lane / 4;
  const int pitch = w.pitch ? w.pitch : w.cols;
  const auto* data = Bits == 4 ? w.packed.codes : static_cast<const uint8_t*>(w.weights);
  float acc[1][4]{};
  for (int base = stripe * Span; base < w.cols; base += Stripes * Span) {
    const int col = base + (lane % 4) * Columns;
    auto weights = weight_fragments(data, pitch * Bits / 8, row, col * Bits / 8, w.cols * Bits / 8);
    uint16_t lower = 0, upper = 0;
    if constexpr (Bits == 4) {
      if (col < w.cols) {
        const auto* scale = w.packed.scales + (size_t(row) * pitch + col) / 16;
        lower = *reinterpret_cast<const uint16_t*>(scale);
        upper = *reinterpret_cast<const uint16_t*>(scale + 8 * pitch / 16);
      }
    }
    auto input = [&](int, int chunk) {
      const int c = col + 8 * chunk;
      return token < rows && c < w.cols ? dense::ld_act(x + token * w.cols + c) : uint4{};
    };
    mma_fragments<8, Bits>(weights, w.packed.outer_scale, lower, upper, input, acc);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int t = 2 * (lane % 4) + i % 2, r = lane / 4 + 8 * (i / 2);
    tile.sums[stripe][tile_index(16 * t + r)] = acc[0][i];
  }
}

__device__ __forceinline__ float project_value(const Matrix& w, const Bf* x, int rows, int panel,
                                                int first, ProjectionTile& tile) {
  if (w.packed.codes) project_tile<4>(w, x, rows, panel, first, tile);
  else if (w.scale) project_tile<8>(w, x, rows, panel, first, tile);
  else project_tile<16>(w, x, rows, panel, first, tile);
  __syncthreads();
  float sum = 0;
  if (threadIdx.x < 128) {
#pragma unroll
    for (int s = 0; s < Stripes; ++s) sum += tile.sums[s][tile_index(threadIdx.x)];
    if (w.scale) sum *= w.scale[first + threadIdx.x % 16];
  }
  __syncthreads();
  return sum;
}

enum class Stage { Conv, Qkv, GateUp, Output };

template <int Tokens, bool Communication>
__device__ __forceinline__ void project_layer(const Draft& a, const DraftLayer& l, const DraftConv& conv,
                                              bool mlp, Stage stage, ProjectionTile& tile) {
  const Bf* x = a.conv;
  const Matrix* matrix = &l.q;
  Bf* dest = a.q;
  int width;
  if (stage == Stage::Qkv) {
    width = l.q.rows + l.k.rows + l.v.rows;
  } else if (stage == Stage::Conv) {
    x = a.norm;
    matrix = &conv.weights;
    dest = a.coeff;
    width = matrix->rows;
  } else if (stage == Stage::GateUp) {
    matrix = &l.gate;
    dest = a.gate;
    width = matrix->rows;
  } else {
    x = mlp ? a.gate : a.attention;
    matrix = mlp ? &l.down : &l.o;
    dest = a.projection;
    width = matrix->rows;
  }
  constexpr int Panels = Tokens / 8;
  for (int job = blockIdx.x; job < width / 16 * Panels; job += gridDim.x) {
    const int panel = job % Panels;
    int first = job / Panels * 16;
    const Matrix* w = matrix;
    Bf* out = dest;
    if (stage == Stage::Qkv && first >= l.q.rows) {
      first -= l.q.rows;
      w = &l.k;
      out = a.k;
      if (first >= l.k.rows) {
        first -= l.k.rows;
        w = &l.v;
        out = a.v;
      }
    }
    float value = project_value(*w, x, a.rows, panel, first, tile);
    if (stage == Stage::GateUp) {
      const float g = bf(value);
      const float up = project_value(l.up, x, a.rows, panel, first, tile);
      value = float(__hmul(__float2bfloat16_rn(g / (1.f + expf(-g))), __float2bfloat16_rn(up)));
    }
    const int token = panel * 8 + threadIdx.x / 16;
    if (threadIdx.x < 128 && token < a.rows) {
      const int i = token * w->rows + first + threadIdx.x % 16;
      if (Communication && stage == Stage::Output && a.comm.ranks > 1)
        a.partial[i] = a.fp32_wire && w->scale ? value : bf(value);
      else
        out[i] = __float2bfloat16_rn(value);
    }
  }
}

__device__ __forceinline__ void normalize(const Draft& a, const Bf* w) {
  // Retain the original 128-lane RMS accumulation and reduction order.
  for (int r = blockIdx.x; r < a.rows; r += gridDim.x) {
    __shared__ float sums[4];
    float sum = 0;
    if (threadIdx.x < 128) {
      for (int c = threadIdx.x; c < H; c += 128) {
        float v = float(a.x[r * H + c]);
        sum = fmaf(v, v, sum);
      }
      sum = warp_sum(sum);
      if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = sum;
    }
    __syncthreads();
    const float s = rsqrtf(warp_sum(threadIdx.x % 32 < 4 ? sums[threadIdx.x % 32] : 0.f) / H + 1.e-6f);
    for (int c = threadIdx.x; c < H; c += DraftThreads)
      a.norm[r * H + c] = __float2bfloat16_rn(float(a.x[r * H + c]) * s * float(w[c]));
    __syncthreads();
  }
  barrier();
}

__device__ __forceinline__ void convolve(const Draft& a, const DraftConv& conv, bool residual) {
  const Bf* x = residual ? a.projection : a.norm;
  Bf* out = residual ? a.x : a.conv;
  const int part = int(residual);
  // Spread vectors over SMs even when there are fewer vectors than grid threads.
  const int warp = blockIdx.x + (threadIdx.x / 32) * gridDim.x;
  for (int vec = 32 * warp + threadIdx.x % 32; vec < a.rows * H / 8; vec += stride()) {
    const int i = 8 * vec, c = i % H, r = i / H;
    const Bf* coeff = a.coeff + (4 * r + 2 * part) * Groups + c / 16;
    const Bf* base = conv.base + 2 * part * H + c;
    const auto c0 = __bfloat162bfloat162(coeff[0]), c1 = __bfloat162bfloat162(coeff[Groups]);
    const uint4 cur = dense::ld_act(x + i), prev = r ? dense::ld_act(x + i - H) : uint4{};
    const uint4 b0 = dense::ld_act(base), b1 = dense::ld_act(base + H);
    uint4 result = residual ? dense::ld_act(out + i) : uint4{};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      using Pair = __nv_bfloat162;
      const Pair v0 = __hmul2_rn(__hadd2(reinterpret_cast<const Pair*>(&b0)[k], c0),
                                 reinterpret_cast<const Pair*>(&cur)[k]);
      const Pair v1 = __hmul2_rn(__hadd2(reinterpret_cast<const Pair*>(&b1)[k], c1),
                                 reinterpret_cast<const Pair*>(&prev)[k]);
      auto& dst = reinterpret_cast<Pair*>(&result)[k];
      const Pair y = __hadd2_rn(v0, v1);
      dst = residual ? __hadd2(dst, y) : y;
    }
    *reinterpret_cast<uint4*>(out + i) = result;
  }
  barrier();
}

// RoPE angles are nonnegative and at most 2^31. Keep the CUDA FP32 sincos
// polynomial and short-angle reduction. For long positions, a split FP64
// pi/2 gives the same FP32 remainder without a per-thread Payne-Hanek array.
__device__ __forceinline__ float2 rotary_sincos(float angle) {
  int quadrant;
  float r;
  if (angle < 105615.f) {
    quadrant = __float2int_rn(angle * 0x1.45f306p-1f);
    const float q = float(quadrant);
    r = fmaf(q, -0x1.921fb4p+0f, angle);
    r = fmaf(q, -0x1.4442d0p-24f, r);
    r = fmaf(q, -0x1.84698ap-48f, r);
  } else {
    constexpr double half_pi = 0x1.921fb54442d18p+0, tail = 0x1.1a62633145c07p-54;
    double q = nearbyint(double(angle) * 0x1.45f306dc9c883p-1);
    double remainder = fma(-q, tail, fma(-q, half_pi, double(angle)));
    if (fabs(remainder) > half_pi * .5) {
      q += copysign(1., remainder);
      remainder = fma(-q, tail, fma(-q, half_pi, double(angle)));
    }
    quadrant = int(q);
    r = float(remainder);
  }
  const float rr = r * r;
  float c = fmaf(rr, 0x1.9758p-16f, -0x1.6c0fdap-10f);
  c = fmaf(c, rr, 0x1.555576p-5f);
  c = fmaf(c, rr, -0x1.fffffep-2f);
  c = fmaf(c, rr, 1.f);
  float s = fmaf(rr, -0x1.9a82a6p-13f, 0x1.110bc8p-7f);
  s = fmaf(s, rr, -0x1.555550p-3f);
  s = fmaf(s, rr * r, r);
  const float sine = quadrant & 1 ? c : s;
  const float cosine = quadrant & 1 ? s : c;
  return {quadrant & 2 ? -sine : sine, (quadrant + 1) & 2 ? -cosine : cosine};
}

__device__ __forceinline__ void prepare_angles(float2* angles, int pos, int rows) {
  for (int i = tid(); i < rows * (D / 2); i += stride())
    angles[i] = rotary_sincos(float(pos + i / (D / 2)) * RopeInvFreq[i % (D / 2)]);
}

__device__ __forceinline__ void rope(const Draft& a, const DraftLayer& l, const float2* angles) {
  const int c = 2 * (threadIdx.x % 32), q_heads = l.q.rows / D, heads = q_heads + l.k.rows / D;
  constexpr int half = D / 2;
  for (int job = blockIdx.x + (threadIdx.x / 32) * gridDim.x; job < a.rows * heads; job += gridDim.x * Warps) {
    const int token = job / heads, head = job % heads;
    const bool query = head < q_heads;
    const Bf* weights = query ? l.qnorm : l.knorm;
    Bf* values = query ? a.q : a.k;
    const int j = query ? token * q_heads + head : token * (heads - q_heads) + head - q_heads;
    Bf* x = values + j * D;
    const float x0 = float(x[c]), x1 = float(x[c + 1]);
    const float y0 = float(x[c + half]), y1 = float(x[c + half + 1]);
    const float even = __fadd_rn(__fmul_rn(x0, x0), __fmul_rn(y0, y0));
    const float odd = __fadd_rn(__fmul_rn(x1, x1), __fmul_rn(y1, y1));
    const float inv = rsqrtf((warp_sum(even) + warp_sum(odd)) / D + 1.e-6f);

    for (int k = 0; k < 2; ++k) {
      const int i = c + k;
      const float u = bf(float(x[i]) * inv * float(weights[i]));
      const float v = bf(float(x[i + half]) * inv * float(weights[i + half]));
      const auto [sine, cosine] = angles[token * half + i];
      x[i] = __float2bfloat16_rn(u * cosine + (-v) * sine);
      x[i + half] = __float2bfloat16_rn(v * cosine + u * sine);
    }
  }
}

// A half warp covers all 128 dimensions with aligned 16-byte K and V
// loads. All eight warps split the visible positions for one query.
__device__ __forceinline__ void attend(const Draft& a, const DraftLayer& l, int pos) {
  const int heads = l.q.rows / D, kvdim = l.k.rows;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, vec = lane % 16;
  __shared__ float partial[Warps][D], peaks[Warps], totals[Warps];
  for (int j = blockIdx.x; j < a.rows * heads; j += gridDim.x) {
    const int row = j / heads, group = (j % heads) / 4;
    const int start = max(0, pos + row - W + 1), count = pos + a.rows - start;
    const uint4 q = dense::ld_act(a.q + j * D + 8 * vec);
    float acc[8]{}, peak = -CUDART_INF_F, total = 0;
    for (int z = 2 * warp + lane / 16; z < count; z += 2 * Warps) {
      const int p = start + z;
      const int off = (p < pos ? p % W : p - pos) * kvdim + group * D + 8 * vec;
      const uint4 k = dense::ld_act((p < pos ? l.keys : a.k) + off);
      const uint4 v = dense::ld_act((p < pos ? l.values : a.v) + off);
      float score = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        score = fmaf(float(reinterpret_cast<const Bf*>(&k)[i]), float(reinterpret_cast<const Bf*>(&q)[i]), score);
      const unsigned mask = 0xffffu << (lane & 16);
      for (int d = 8; d; d >>= 1) score += __shfl_xor_sync(mask, score, d, 16);
      score *= rsqrtf(float(D));
      const float next = fmaxf(peak, score), old = expf(peak - next), weight = expf(score - next);
      total = fmaf(total, old, weight);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = fmaf(weight, float(reinterpret_cast<const Bf*>(&v)[i]), old * acc[i]);
      peak = next;
    }
    const float other = __shfl_xor_sync(0xffffffffu, peak, 16);
    const float high = fmaxf(peak, other);
    const float factor = total ? expf(peak - high) : 0.f;
    total *= factor;
    total += __shfl_xor_sync(0xffffffffu, total, 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float val = factor * acc[i];
      val += __shfl_xor_sync(0xffffffffu, val, 16);
      if (lane < 16) partial[warp][8 * vec + i] = val;
    }
    if (!lane) {
      peaks[warp] = high;
      totals[warp] = total;
    }
    __syncthreads();
    // The first eight lanes compute the normalization once per output warp.
    if (threadIdx.x < D) {
      float p = lane < Warps ? peaks[lane] : -CUDART_INF_F;
      float max_peak = p;
#pragma unroll
      for (int d = 4; d; d >>= 1) max_peak = fmaxf(max_peak, __shfl_xor_sync(0xffffffffu, max_peak, d));
      const float warp_total = lane < Warps ? totals[lane] : 0.f;
      float mult = (lane < Warps && warp_total > 0.f) ? expf(p - max_peak) : 0.f;
      float val = 0, den = 0;
#pragma unroll
      for (int w = 0; w < Warps; ++w) {
        const float weight = __shfl_sync(0xffffffffu, mult, w);
        val = fmaf(partial[w][threadIdx.x], weight, val);
        den = fmaf(__shfl_sync(0xffffffffu, warp_total, w), weight, den);
      }
      a.attention[j * D + threadIdx.x] = __float2bfloat16_rn(val / den);
    }
    if (j + gridDim.x < a.rows * heads) __syncthreads();
  }
  barrier();
}

__device__ __forceinline__ bool better(head::Candidate a, head::Candidate b) {
  return a.val > b.val || (a.val == b.val && a.global_id < b.global_id);
}

using Candidate = head::Candidate;
constexpr Candidate Missing{-std::numeric_limits<float>::infinity(), INT_MAX};
constexpr unsigned FullWarp = 0xffffffffu;

__device__ __forceinline__ Candidate peer(Candidate x, int distance) {
  return {__shfl_xor_sync(FullWarp, x.val, distance), __shfl_xor_sync(FullWarp, x.global_id, distance)};
}

// One sorted list per half warp, one candidate per lane.
__device__ __forceinline__ Candidate compare_exchange(Candidate x, int distance, bool take_best) {
  const Candidate y = peer(x, distance);
  return (take_best ? better(y, x) : better(x, y)) ? y : x;
}

__device__ __forceinline__ Candidate sort16(Candidate x) {
#pragma unroll
  for (int size = 2; size <= 16; size *= 2) {
#pragma unroll
    for (int d = size / 2; d; d /= 2)
      x = compare_exchange(x, d, ((threadIdx.x & 15 & size) == 0) == ((threadIdx.x & d) == 0));
  }
  return x;
}

__device__ __forceinline__ Candidate merge16(Candidate x, Candidate sorted) {
  const Candidate reverse = peer(sorted, 15);
  x = better(reverse, x) ? reverse : x;
#pragma unroll
  for (int d = 8; d; d /= 2) x = compare_exchange(x, d, (threadIdx.x & d) == 0);
  return x;
}

__device__ __forceinline__ void merge_head(const Draft& a) {
  const auto& d = a.comm;
  auto* local = reinterpret_cast<head::Candidate*>(d.shards[d.rank]);
  barrier();
  for (int i = tid(); i < (a.rows - 1) * 16; i += stride())
    local[i] = {a.values[i], a.ids[i]};
  rendezvous(d, (a.rows << 8) | 127, true);
  for (int row = tid(); d.rank == 0 && row < a.rows - 1; row += stride()) {
    // All lists are sorted and every rank owns a disjoint vocabulary shard.
    head::Candidate prev{CUDART_INF_F, -1};
    for (int k = 0; k < 16; ++k) {
      head::Candidate best{-CUDART_INF_F, INT_MAX};
      for (int r = 0; r < d.ranks; ++r) {
        auto* list = reinterpret_cast<const head::Candidate*>(d.shards[r]) + row * 16;
        for (int j = 0; j < 16; ++j) {
          const head::Candidate y{__ldcg(&list[j].val), __ldcg(&list[j].global_id)};
          if (y.val > prev.val || (y.val == prev.val && y.global_id <= prev.global_id)) continue;
          if (y.val > best.val || (y.val == best.val && y.global_id < best.global_id)) best = y;
          break;
        }
      }
      a.values[row * 16 + k] = best.val;
      a.ids[row * 16 + k] = best.global_id;
      prev = best;
    }
  }
  rendezvous(d, 0, false);
}

// Four vocabulary tiles per CTA iteration. The 24 (tile, K-split) jobs
// fill three waves of eight warps. Keep the six original FP32 sums in
// shared memory until the owning token lanes can add them in order.
template <int Tokens>
__device__ __forceinline__ void draft_logits(const Draft& a, Candidate* lists, int stripes,
                                              SharedTiles<Tokens>& shared) {
  auto& sums = shared.head;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int token = threadIdx.x / 16, channel = threadIdx.x % 16;
  const auto& w = a.head;
  Candidate best = Missing;
  const int tiles = (w.rows + 15) / 16;
  for (int base = blockIdx.x * HeadTiles; base < tiles; base += stripes * HeadTiles) {
#pragma unroll 1
    for (int job = warp; job < HeadTiles * 6; job += Warps) {
      const int tile = job / 6, split = job % 6;
      const int row = (base + tile) * 16 + lane / 4;
      float acc[Tokens / 8][4]{};
#pragma unroll 1
      for (int step = 0; step < 3; ++step) {
        const int col = (split * 3 + step) * 128 + (lane % 4) * 32;
        auto weights = weight_fragments(w.codes, H / 2, row, col / 2, H / 2, row < w.rows, row + 8 < w.rows);
        const uint8_t* scale = w.scales + (size_t(row) * H + col) / 16;
        const uint16_t lower = row < w.rows ? *reinterpret_cast<const uint16_t*>(scale) : 0;
        const uint16_t upper = row + 8 < w.rows ? *reinterpret_cast<const uint16_t*>(scale + 8 * H / 16) : 0;
        auto input = [&](int half, int chunk) {
          const int t = half * 8 + lane / 4;
          return t < a.rows - 1 ? dense::ld_act(a.norm + (1 + t) * H + col + 8 * chunk) : uint4{};
        };
        mma_fragments<Tokens, 4>(weights, w.outer_scale, lower, upper, input, acc);
      }
#pragma unroll
      for (int h = 0; h < Tokens / 8; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int t = 8 * h + 2 * (lane % 4) + i % 2, r = lane / 4 + 8 * (i / 2);
          sums[tile][split][tile_index(t * 16 + r)] = acc[h][i];
        }
    }
    __syncthreads();
    // Tokens is warp aligned in units of half warps (8 or 16).
    if (token < Tokens) {
#pragma unroll 1
      for (int tile = 0; tile < HeadTiles; ++tile) {
        const int row = (base + tile) * 16 + channel;
        Candidate x = Missing;
        if (row < w.rows && token < a.rows - 1) {
          float value = 0;
#pragma unroll
          for (int k = 0; k < 6; ++k) value += sums[tile][k][tile_index(threadIdx.x)];
          if (!a.raw_head) value = bf(value);
          if (a.logits) a.logits[token * w.rows + row] = value;
          if (!isnan(value)) x = {value, a.token_ids ? a.token_ids[row] : w.v_begin + row};
        }
        best = merge16(best, sort16(x));
      }
    }
    __syncthreads();
  }
  if (token < a.rows - 1)
    lists[(token * stripes + blockIdx.x) * 16 + channel] = best;
}

__device__ __forceinline__ void select16_merge(const Draft& a, const Candidate* lists, int stripes) {
  constexpr int Lists = DraftThreads / 16;
  __shared__ Candidate partial[Lists][16];
  const int group = threadIdx.x / 16, lane = threadIdx.x % 16;
  for (int t = blockIdx.x; t < a.rows - 1; t += gridDim.x) {
    Candidate best = Missing;
    for (int first = 0; first < stripes; first += Lists) {
      const int i = first + group;
      const Candidate x = i < stripes ? lists[(t * stripes + i) * 16 + lane] : Missing;
      best = merge16(best, x);
    }
#pragma unroll
    for (int d = Lists / 2; d; d /= 2) {
      partial[group][lane] = best;
      __syncthreads();
      // Both half warps participate even in the final pair.
      const Candidate other = partial[group ^ d][lane];
      best = merge16(best, other);
      __syncthreads();
    }
    if (group == 0) {
      a.values[t * 16 + lane] = best.val;
      a.ids[t * 16 + lane] = best.global_id;
    }
  }
}

template <int Tokens, bool Profile>
__device__ __forceinline__ void project_head(const Draft& a, float* scratch, SharedTiles<Tokens>& shared) {
  if (a.head.codes && a.rows > 1) {
    // The existing draft workspace guarantees at least 8 * H floats/row.
    constexpr int MaxStripes = Stripes * H * sizeof(float) / (16 * sizeof(Candidate));
    const int stripes = min(min(int(gridDim.x), MaxStripes), max(1, (a.head.rows + 63) / 64));
    auto* lists = reinterpret_cast<Candidate*>(scratch);
    if (blockIdx.x < stripes) draft_logits<Tokens>(a, lists, stripes, shared);
    barrier();
    mark<Profile>(HeadProj);
    select16_merge(a, lists, stripes);
  }
}

// Keep NVLS rendezvous registers out of the projection loop.
__device__ __noinline__ void reduce_projection(const Draft& a, int op) {
  allreduce(a.comm, a.partial, a.rows * H, (a.rows << 8) | op);
}

template <int Tokens, bool Profile, bool Communication>
__global__ void __maxnreg__(80) draft_kernel(const __grid_constant__ Draft a, float* scratch) {
  if constexpr (Profile)
    if (blockIdx.x == 0 && threadIdx.x == 0) stage_clock().start();
  __shared__ SharedTiles<Tokens> shared;
  const int pos = a.position ? *a.position : a.start;
  if (pos < 0 || pos > INT_MAX - a.rows) asm volatile("trap;");
  // The first normalization barrier publishes this table for all five layers.
  auto* angles = reinterpret_cast<float2*>(scratch);
  prepare_angles(angles, pos, a.rows);
#pragma unroll 1
  for (int pass = 0; pass < 30; ++pass) {
    const int op = pass / 3, phase = pass % 3;
    const bool mlp = op & 1;
    const auto& l = a.layers[op / 2];
    const DraftConv& conv = mlp ? l.mlp : l.attention;
    const Stage stage = phase == 0 ? Stage::Conv : phase == 2 ? Stage::Output : mlp ? Stage::GateUp : Stage::Qkv;
    if (stage == Stage::Conv) normalize(a, mlp ? l.post : l.pre);
    project_layer<Tokens, Communication>(a, l, conv, mlp, stage, shared.projection);
    if (stage == Stage::Conv) {
      barrier();
      convolve(a, conv, false);
      mark<Profile>(mlp ? ConvMlp : ConvAttn);
    } else if (stage == Stage::GateUp) {
      barrier();
      mark<Profile>(GatedMlp);
    } else if (stage == Stage::Qkv) {
      barrier();
      mark<Profile>(Qkv);
      rope(a, l, angles);
      barrier();
      mark<Profile>(Rope);
      attend(a, l, pos);
      mark<Profile>(Attend);
    } else {
      if constexpr (Communication) {
        if (a.comm.ranks > 1) {
          reduce_projection(a, op);
          for (int i = tid(); i < a.rows * H; i += stride()) a.projection[i] = __float2bfloat16_rn(a.partial[i]);
        }
      }
      barrier();
      mark<Profile>(mlp ? DownProj : OProj);
      convolve(a, conv, true);
      mark<Profile>(mlp ? DownConv : OConv);
    }
  }
  normalize(a, a.final_norm);
  mark<Profile>(FinalNorm);
  if (a.head.codes || a.sharded_head) {
    project_head<Tokens, Profile>(a, scratch, shared);
    if constexpr (Communication)
      if (a.sharded_head) merge_head(a);
    if constexpr (Profile) {
      // CTA zero can finish its selection before another row's CTA.
      barrier();
      mark<Profile>(Select16Merge);
    }
  }
  if constexpr (Profile)
    if (blockIdx.x == 0 && threadIdx.x == 0) stage_clock().publish();
}

template <bool Communication>
auto draft_entry(int rows, bool profile) {
  if (rows <= 8) return profile ? draft_kernel<8, true, Communication> : draft_kernel<8, false, Communication>;
  return profile ? draft_kernel<16, true, Communication> : draft_kernel<16, false, Communication>;
}

struct ProfileDevices {
  std::mutex mutex;
  std::vector<int> ids;
};

ProfileDevices& profile_devices() {
  static ProfileDevices devices;
  return devices;
}

void dump_profile() {
  constexpr const char* names[] = {"conv_attn", "qkv", "rope", "attend", "o_proj", "o_conv", "conv_mlp",
                                   "gated_mlp", "down_proj", "down_conv", "final_norm", "head_proj",
                                   "select16_merge", "total_kernel"};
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
      std::fprintf(stderr, "draft profile device=%d readback failed: %s\n", device, cudaGetErrorString(err));
      continue;
    }
    std::fprintf(stderr, "draft profile device=%d calls=%llu\n", device, ns[Calls]);
    if (!ns[Calls]) continue;
    std::fprintf(stderr, "%-16s %12s %10s\n", "stage", "us/draft", "% of total");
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
    throw std::runtime_error("could not register draft profile dumper");
  if (std::find(devices.ids.begin(), devices.ids.end(), device) == devices.ids.end()) devices.ids.push_back(device);
  last = device;
}
}  // namespace

void draft_with_workspace(const Draft& args, float* scratch, cudaStream_t stream) {
  if (args.rows < 1 || args.rows > 16) throw std::invalid_argument("invalid draft width");
  static const bool profile = enabled("INGINE_MEGA_PROFILE");
  int device, sms, resident;
  CUDA_CHECK(cudaGetDevice(&device));
  if (profile) register_profile_device(device);
  // Exclude the rendezvous timeout timers from the single-rank binary.
  const bool communication = args.comm.ranks > 1 || args.sharded_head;
  auto kernel = communication ? draft_entry<true>(args.rows, profile) : draft_entry<false>(args.rows, profile);
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, DraftThreads, 0));
  void* argv[] = {const_cast<Draft*>(&args), &scratch};
  CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), dim3(sms * resident),
                                         dim3(DraftThreads), argv, 0, stream));
}

void draft(const Draft& args, cudaStream_t stream) {
  if (args.rows < 1 || args.rows > 16) throw std::invalid_argument("invalid draft width");
  const int floats_per_row = args.head.codes && args.rows > 1 ? Stripes * H : D;
  float* scratch;
  CUDA_CHECK(cudaMallocAsync(&scratch, size_t(args.rows) * floats_per_row * sizeof(float), stream));
  try {
    draft_with_workspace(args, scratch, stream);
  } catch (...) {
    cudaFreeAsync(scratch, stream);
    throw;
  }
  CUDA_CHECK(cudaFreeAsync(scratch, stream));
}
}  // namespace ingine::kernels::mega
