#include "kernels/megakernel/megakernel_device.cuh"

#include <algorithm>
#include <cstdio>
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
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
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
#pragma unroll 1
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

// A single down-projection stripe needs at most 896 columns. Four
// interleaved stripes of the 2304-column gate or QKV input need at most
// 1280. Skew adjacent token rows by one vector to spread shared banks.
constexpr int Stripes = 8, MaxColumns = 1280;
struct ProjectionTile {
  uint4 input[8][MaxColumns / 8 + 1];
  float sums[2][Stripes][8 * 16];
};

template <int Bits, int Count>
__device__ __forceinline__ void stage_input(const Draft& a, const Matrix& w, const Bf* x, int stripe, int panel,
                                            ProjectionTile& tile) {
  constexpr int Span = 512 / Bits, Vectors = Span / 8;
  const int steps = (w.cols + Stripes * Span - 1 - stripe * Span) / (Stripes * Span);
  for (int i = threadIdx.x; i < steps * Count * 8 * Vectors; i += DraftThreads) {
    const int part = i / (8 * Vectors), t = i / Vectors % 8, v = i % Vectors;
    const int base = (stripe + part / Count * Stripes + part % Count) * Span;
    if (base < w.cols) {
      const int col = base + v * 8, token = 8 * panel + t;
      tile.input[t][part * Vectors + v] = token < a.rows && col < w.cols ? dense::ld_act(x + token * w.cols + col) : uint4{};
    }
  }
  __syncthreads();
}

template <int Bits, int Count>
__device__ __forceinline__ void accumulate_stripe(const Matrix& w, int stripe, int row, const ProjectionTile& tile,
                                                  float (&acc)[1][4]) {
  constexpr int Columns = 128 / Bits, Span = 4 * Columns;
  const int lane = threadIdx.x % 32, pitch = w.pitch ? w.pitch : w.cols;
  const auto* data = Bits == 4 ? w.packed.codes : static_cast<const uint8_t*>(w.weights);
  for (int base = stripe * Span, part = stripe % Count; base < w.cols; base += Stripes * Span, part += Count) {
    const int col = base + (lane % 4) * Columns;
    auto weights = weight_fragments(data, pitch * Bits / 8, row, col * Bits / 8, w.cols * Bits / 8);
    uint16_t lower = 0, upper = 0;
    if constexpr (Bits == 4) {
      if (col < w.cols) {
        const uint8_t* scale = w.packed.scales + (size_t(row) * pitch + col) / 16;
        lower = *reinterpret_cast<const uint16_t*>(scale);
        upper = *reinterpret_cast<const uint16_t*>(scale + 8 * pitch / 16);
      }
    }
    auto input = [&](int, int chunk) {
      return tile.input[lane / 4][part * (Span / 8) + (lane % 4) * (Columns / 8) + chunk];
    };
    mma_fragments<8, Bits>(weights, w.packed.outer_scale, lower, upper, input, acc);
  }
}

template <int Bits>
__device__ __forceinline__ void project_stripe(const Draft& a, const Matrix& w, const Bf* x, float* partial,
                                               int stripe, int panel, int block, int blocks, ProjectionTile& tile) {
  stage_input<Bits, 1>(a, w, x, stripe, panel, tile);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  partial += stripe * a.rows * w.rows;
  for (int tile_id = block + warp * blocks; tile_id < w.rows / 16; tile_id += blocks * Warps) {
    const int row = tile_id * 16 + lane / 4;
    float acc[1][4]{};
    accumulate_stripe<Bits, 1>(w, stripe, row, tile, acc);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int token = 8 * panel + 2 * (lane % 4) + i % 2;
      if (token < a.rows) partial[token * w.rows + row + 8 * (i / 2)] = acc[0][i];
    }
  }
}

template <int Tokens, int Bits>
__device__ __forceinline__ void project_grouped(const Draft& a, const Matrix& w, const Bf* x, float* out, Bf* direct,
                                                int block, int blocks, ProjectionTile& tile) {
  constexpr int Panels = Tokens / 8;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int jobs = (w.rows + 31) / 32 * Panels;
  for (int job = block; job < jobs; job += blocks) {
    const int first = job / Panels * 32, panel = job % Panels;
    const int row = first + warp / 4 * 16 + lane / 4;
#pragma unroll 1
    for (int half = 0; half < Stripes; half += 4) {
      stage_input<Bits, 4>(a, w, x, half, panel, tile);
      const int stripe = half + warp % 4;
      if (row < w.rows) {
        float acc[1][4]{};
        accumulate_stripe<Bits, 4>(w, stripe, row, tile, acc);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int t = 2 * (lane % 4) + i % 2, r = lane / 4 + 8 * (i / 2);
          tile.sums[warp / 4][stripe][16 * t + r] = acc[0][i];
        }
      }
      __syncthreads();
    }
    const int group = threadIdx.x / 128, idx = threadIdx.x % 128;
    const int token = 8 * panel + idx / 16, dest = first + 16 * group + idx % 16;
    if (dest < w.rows && token < a.rows) {
      float sum = 0;
#pragma unroll
      for (int stripe = 0; stripe < Stripes; ++stripe) sum += tile.sums[group][stripe][idx];
      const int i = token * w.rows + dest;
      if (direct) direct[i] = __float2bfloat16_rn(w.scale ? sum * w.scale[dest] : sum);
      else out[i] = sum;
    }
  }
}

template <int Tokens>
__device__ __forceinline__ void project(const Draft& a, const Matrix& w, const Bf* x, float* partial,
                                       int block, int blocks, ProjectionTile& tile) {
  constexpr int partitions = Stripes * (Tokens / 8);
  const int group = block / partitions;
  if (group >= w.rows / 16) return;
  for (int part = block % partitions; part < partitions; part += blocks) {
    const int groups = max(1, (blocks + partitions - 1 - part) / partitions);
    const int stripe = part % Stripes, panel = part / Stripes;
    if (w.packed.codes)
      project_stripe<4>(a, w, x, partial, stripe, panel, group, groups, tile);
    else if (w.scale)
      project_stripe<8>(a, w, x, partial, stripe, panel, group, groups, tile);
    else
      project_stripe<16>(a, w, x, partial, stripe, panel, group, groups, tile);
    if (blocks < partitions) __syncthreads();
  }
}

__device__ __forceinline__ float finish(const float* partial, const Matrix& w, int rows, int i, bool grouped = false) {
  float value = 0;
  if (grouped) {
    value = partial[i];
  } else {
#pragma unroll
    for (int s = 0; s < Stripes; ++s) value += partial[s * rows * w.rows + i];
  }
  return w.scale ? value * w.scale[i % w.rows] : value;
}

__device__ __forceinline__ void write_projection(const Draft& a, const Matrix& w, const float* scratch, Bf* out) {
  for (int i = tid(); i < a.rows * w.rows; i += stride()) {
    const float value = finish(scratch, w, a.rows, i);
    if (out) out[i] = __float2bfloat16_rn(value);
    else a.partial[i] = a.fp32_wire && w.scale ? value : bf(value);
  }
}

enum class Stage { Conv, Qkv, GateUp, Output };

template <int Tokens>
__device__ __forceinline__ void project_layer(const Draft& a, const DraftLayer& l, const DraftConv& conv,
                                              bool mlp, Stage stage, bool grouped, float* scratch, ProjectionTile& tile) {
  // Subdivide the grid in proportion to output width (Q:K:V = 4:1:1).
  // Each group owns a contiguous range in scratch for all eight K stripes.
  const int grid = gridDim.x;
  const int jobs = stage == Stage::Qkv ? max(6, grid) : stage == Stage::GateUp ? max(2, grid) : grid;
  for (int job = blockIdx.x; job < jobs; job += grid) {
    int begin = 0, end = jobs, offset = 0;
    const Matrix* w;
    const Bf* x;
    Bf* direct = nullptr;
    if (stage == Stage::Qkv) {
      x = a.conv;
      const int q_end = jobs * 4 / 6, k_end = q_end + (jobs - q_end) / 2;
      if (job < q_end) {
        w = &l.q;
        direct = a.q;
        end = q_end;
      } else if (job < k_end) {
        w = &l.k;
        direct = a.k;
        begin = q_end;
        end = k_end;
        offset = l.q.rows;
      } else {
        w = &l.v;
        direct = a.v;
        begin = k_end;
        offset = l.q.rows + l.k.rows;
      }
    } else if (stage == Stage::GateUp) {
      x = a.conv;
      if (job < jobs / 2) {
        w = &l.gate;
        end = jobs / 2;
      } else {
        w = &l.up;
        begin = jobs / 2;
        offset = l.gate.rows;
      }
    } else if (stage == Stage::Conv) {
      x = a.norm;
      w = &conv.weights;
    } else {
      x = mlp ? a.gate : a.attention;
      w = mlp ? &l.down : &l.o;
    }
    float* dest = scratch + Stripes * a.rows * offset;
    if (grouped) {
      if (w->packed.codes)
        project_grouped<Tokens, 4>(a, *w, x, dest, direct, job - begin, end - begin, tile);
      else if (w->scale)
        project_grouped<Tokens, 8>(a, *w, x, dest, direct, job - begin, end - begin, tile);
      else
        project_grouped<Tokens, 16>(a, *w, x, dest, direct, job - begin, end - begin, tile);
    } else {
      project<Tokens>(a, *w, x, dest, job - begin, end - begin, tile);
    }
    if (grid < jobs) __syncthreads();
  }
  barrier();
}

__device__ __forceinline__ void finish_gated(const Draft& a, const DraftLayer& l, const float* scratch, bool grouped) {
  const float* up = scratch + Stripes * a.rows * l.gate.rows;
  for (int i = tid(); i < a.rows * l.gate.rows; i += stride()) {
    const float g = bf(finish(scratch, l.gate, a.rows, i, grouped));
    a.gate[i] = __hmul(__float2bfloat16_rn(g / (1.f + expf(-g))), __float2bfloat16_rn(finish(up, l.up, a.rows, i, grouped)));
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
  for (int i = tid(); i < a.rows * H; i += stride()) {
    const int c = i % H, r = i / H;
    const Bf* coeff = a.coeff + (4 * r + 2 * part) * Groups + c / 16;
    const Bf* base = conv.base + 2 * part * H + c;
    const Bf prev = r ? x[i - H] : __float2bfloat16_rn(0.f);
    Bf y = __hadd_rn(__hmul_rn(__hadd(base[0], coeff[0]), x[i]),
                     __hmul_rn(__hadd(base[H], coeff[Groups]), prev));
    out[i] = residual ? __hadd(out[i], y) : y;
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

__device__ __forceinline__ void rope(const Draft& a, Bf* values, const Bf* weights, int heads, int pos) {
  const int c = 2 * (threadIdx.x % 32);
  constexpr int half = D / 2;
  for (int j = blockIdx.x * Warps + threadIdx.x / 32; j < a.rows * heads; j += gridDim.x * Warps) {
    Bf* x = values + j * D;
    const float x0 = float(x[c]), x1 = float(x[c + 1]);
    const float y0 = float(x[c + half]), y1 = float(x[c + half + 1]);
    const float even = __fadd_rn(__fmul_rn(x0, x0), __fmul_rn(y0, y0));
    const float odd = __fadd_rn(__fmul_rn(x1, x1), __fmul_rn(y1, y1));
    const float inv = rsqrtf((warp_sum(even) + warp_sum(odd)) / D + 1.e-6f);
    const int position = pos + j / heads;
    for (int k = 0; k < 2; ++k) {
      const int i = c + k;
      const float u = bf(float(x[i]) * inv * float(weights[i]));
      const float v = bf(float(x[i + half]) * inv * float(weights[i + half]));
      const auto [sine, cosine] = rotary_sincos(position * RopeInvFreq[i]);
      x[i] = __float2bfloat16_rn(u * cosine + (-v) * sine);
      x[i + half] = __float2bfloat16_rn(v * cosine + u * sine);
    }
  }
}

// A half warp covers all 128 dimensions with aligned 16-byte K and V
// loads. The two half warps accumulate disjoint softmax states. Long
// contexts use all eight warps per query and combine their partial states.
template <bool Split>
__device__ __forceinline__ void attend(const Draft& a, const DraftLayer& l, int pos) {
  const int heads = l.q.rows / D, kvdim = l.k.rows;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, vec = lane % 16;
  __shared__ float partial[Warps][D], peaks[Warps], totals[Warps];
  const int first = Split ? int(blockIdx.x) : int(blockIdx.x + warp * gridDim.x);
  for (int j = first; j < a.rows * heads; j += gridDim.x * (Split ? 1 : Warps)) {
    const int row = j / heads, group = (j % heads) / 4;
    const int start = max(0, pos + row - W + 1), count = pos + a.rows - start;
    const uint4 q = dense::ld_act(a.q + j * D + 8 * vec);
    float acc[8]{}, peak = -CUDART_INF_F, total = 0;
    for (int z = (Split ? 2 * warp : 0) + lane / 16; z < count; z += Split ? 2 * Warps : 2) {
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
      if (lane < 16) {
        if constexpr (Split)
          partial[warp][8 * vec + i] = val;
        else
          a.attention[j * D + 8 * vec + i] = __float2bfloat16_rn(val / total);
      }
    }
    if constexpr (Split) {
      if (!lane) {
        peaks[warp] = high;
        totals[warp] = total;
      }
      __syncthreads();
      if (threadIdx.x < D) {
        float max_peak = peaks[0];
        for (int w = 1; w < Warps; ++w) max_peak = fmaxf(max_peak, peaks[w]);
        float val = 0, den = 0;
        for (int w = 0; w < Warps; ++w) {
          const float mult = expf(peaks[w] - max_peak);
          val = fmaf(partial[w][threadIdx.x], mult, val);
          den = fmaf(totals[w], mult, den);
        }
        a.attention[j * D + threadIdx.x] = __float2bfloat16_rn(val / den);
      }
      __syncthreads();
    }
  }
  barrier();
}

__device__ __forceinline__ bool better(head::Candidate a, head::Candidate b) {
  return a.val > b.val || (a.val == b.val && a.global_id < b.global_id);
}

__device__ __forceinline__ head::Candidate warp_best(head::Candidate v) {
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    head::Candidate other{__shfl_down_sync(0xffffffffu, v.val, d), __shfl_down_sync(0xffffffffu, v.global_id, d)};
    if (better(other, v)) v = other;
  }
  return v;
}

template <bool Merge>
__device__ __forceinline__ void select16(const Draft& a, head::Candidate* lists, int row, int stripe, int stripes) {
  __shared__ head::Candidate winners[Warps], previous;
  head::Candidate prev{CUDART_INF_F, -1};
  const int width = Merge ? stripes * 16 : a.head.rows;
  const int step = DraftThreads * (Merge ? 1 : stripes);
  for (int k = 0; k < 16; ++k) {
    head::Candidate best{-CUDART_INF_F, INT_MAX};
    for (int i = stripe * DraftThreads + threadIdx.x; i < width; i += step) {
      head::Candidate v;
      if constexpr (Merge)
        v = lists[i];
      else
        v = {a.logits[row * width + i], a.token_ids ? a.token_ids[i] : a.head.v_begin + i};
      if (better(prev, v) && better(v, best)) best = v;
    }
    best = warp_best(best);
    if (!(threadIdx.x % 32)) winners[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x < 32) {
      best = warp_best(threadIdx.x < Warps ? winners[threadIdx.x] : head::Candidate{-CUDART_INF_F, INT_MAX});
      if (!threadIdx.x) {
        previous = best;
        if (Merge || stripes == 1) {
          a.values[row * 16 + k] = best.val;
          a.ids[row * 16 + k] = best.global_id;
        } else
          lists[stripe * 16 + k] = best;
      }
    }
    __syncthreads();
    prev = previous;
  }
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

// The packed head uses six contiguous 384-column sums. Tail rows still
// participate in the warp shuffles but never issue a weight or scale load.
template <int Tokens>
__device__ __forceinline__ void draft_logits(const Draft& a) {
  const auto& w = a.head;
  const int lane = threadIdx.x % 32, tokens = a.rows - 1;
  for (int tile = tid() / 32; tile < (w.rows + 15) / 16; tile += stride() / 32) {
    const int row = tile * 16 + lane / 4;
    float total[Tokens / 8][4]{};
#pragma unroll 1
    for (int split = 0; split < 6; ++split) {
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
          return t < tokens ? dense::ld_act(a.norm + (1 + t) * H + col + 8 * chunk) : uint4{};
        };
        mma_fragments<Tokens, 4>(weights, w.outer_scale, lower, upper, input, acc);
      }
#pragma unroll
      for (int h = 0; h < Tokens / 8; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) total[h][i] += acc[h][i];
    }
#pragma unroll
    for (int h = 0; h < Tokens / 8; ++h)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = row + 8 * (i / 2), t = 8 * h + 2 * (lane % 4) + i % 2;
        if (r < w.rows && t < tokens) a.logits[t * w.rows + r] = a.raw_head ? total[h][i] : bf(total[h][i]);
      }
  }
}

template <int Tokens, bool Profile>
__device__ __forceinline__ void project_head(const Draft& a) {
  draft_logits<Tokens>(a);
  barrier();
  mark<Profile>(HeadProj);
  // The final projection is dead after final_norm. Its H BF16 values per
  // token hold up to 36 stripe lists while preserving all vocabulary logits.
  constexpr int MaxStripes = H * sizeof(Bf) / (16 * sizeof(head::Candidate));
  const int stripes = min(MaxStripes, (a.head.rows + DraftThreads - 1) / DraftThreads);
  auto* scratch = reinterpret_cast<head::Candidate*>(a.projection);
  for (int j = blockIdx.x; j < (a.rows - 1) * stripes; j += gridDim.x) {
    const int row = j / stripes;
    select16<false>(a, scratch + row * stripes * 16, row, j % stripes, stripes);
  }
  if (stripes > 1) {
    barrier();
    for (int row = blockIdx.x; row < a.rows - 1; row += gridDim.x)
      select16<true>(a, scratch + row * stripes * 16, row, 0, stripes);
  }
}

template <int Tokens, bool Profile>
__device__ __forceinline__ void finish_head(const Draft& a) {
  if (a.head.codes) project_head<Tokens, Profile>(a);
  if (a.sharded_head) merge_head(a);
}

// Keep NVLS rendezvous registers out of the projection loop.
__device__ __noinline__ void reduce_projection(const Draft& a, int op) {
  allreduce(a.comm, a.partial, a.rows * H, (a.rows << 8) | op);
}

template <int Tokens, bool Profile>
__global__ void __maxnreg__(80) draft_kernel(const __grid_constant__ Draft a, float* scratch) {
  if constexpr (Profile)
    if (blockIdx.x == 0 && threadIdx.x == 0) stage_clock().start();
  __shared__ ProjectionTile tile;
  const int pos = a.position ? *a.position : a.start;
  if (pos < 0 || pos > INT_MAX - a.rows) asm volatile("trap;");
#pragma unroll 1
  for (int pass = 0; pass < 30; ++pass) {
    const int op = pass / 3, phase = pass % 3;
    const bool mlp = op & 1;
    const auto& l = a.layers[op / 2];
    const DraftConv& conv = mlp ? l.mlp : l.attention;
    const Stage stage = phase == 0 ? Stage::Conv : phase == 2 ? Stage::Output : mlp ? Stage::GateUp : Stage::Qkv;
    if (stage == Stage::Conv) normalize(a, mlp ? l.post : l.pre);
    const int tiles = stage == Stage::Qkv ? (l.q.rows + l.k.rows + l.v.rows) / 16 :
                      stage == Stage::GateUp ? (l.gate.rows + l.up.rows) / 16 : 0;
    const int pairs = (tiles * (Tokens / 8) + 1) / 2;
    // When tile pairs can keep roughly one CTA per SM busy, four warps
    // per tile reduce locally. Narrow matrices spread K across the grid.
    const bool grouped = pairs >= (int(gridDim.x) + 2) / 3;
    project_layer<Tokens>(a, l, conv, mlp, stage, grouped, scratch, tile);
    if (stage == Stage::Conv) {
      write_projection(a, conv.weights, scratch, a.coeff);
      barrier();
      convolve(a, conv, false);
      mark<Profile>(mlp ? ConvMlp : ConvAttn);
    } else if (stage == Stage::GateUp) {
      finish_gated(a, l, scratch, grouped);
      barrier();
      mark<Profile>(GatedMlp);
    } else if (stage == Stage::Qkv) {
      if (!grouped) {
        const float* k = scratch + Stripes * a.rows * l.q.rows;
        write_projection(a, l.q, scratch, a.q);
        write_projection(a, l.k, k, a.k);
        write_projection(a, l.v, k + Stripes * a.rows * l.k.rows, a.v);
        barrier();
      }
      mark<Profile>(Qkv);
      rope(a, a.q, l.qnorm, l.q.rows / D, pos);
      rope(a, a.k, l.knorm, l.k.rows / D, pos);
      barrier();
      mark<Profile>(Rope);
      if (pos > 64) attend<true>(a, l, pos);
      else attend<false>(a, l, pos);
      mark<Profile>(Attend);
    } else {
      const bool local = a.comm.ranks == 1;
      write_projection(a, mlp ? l.down : l.o, scratch, local ? a.projection : nullptr);
      if (!local) {
        reduce_projection(a, op);
        for (int i = tid(); i < a.rows * H; i += stride()) a.projection[i] = __float2bfloat16_rn(a.partial[i]);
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
    finish_head<Tokens, Profile>(a);
    if constexpr (Profile) {
      // CTA zero can finish its selection before another row's CTA.
      barrier();
      mark<Profile>(Select16Merge);
    }
  }
  if constexpr (Profile)
    if (blockIdx.x == 0 && threadIdx.x == 0) stage_clock().publish();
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
  auto kernel = profile ? (args.rows <= 8 ? draft_kernel<8, true> : draft_kernel<16, true>)
                        : (args.rows <= 8 ? draft_kernel<8, false> : draft_kernel<16, false>);
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, DraftThreads, 0));
  void* argv[] = {const_cast<Draft*>(&args), &scratch};
  CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), dim3(sms * resident),
                                         dim3(DraftThreads), argv, 0, stream));
}

void draft(const Draft& args, cudaStream_t stream) {
  if (args.rows < 1 || args.rows > 16) throw std::invalid_argument("invalid draft width");
  int width = H;
  for (const auto& l : args.layers) {
    width = std::max(width, l.q.rows + l.k.rows + l.v.rows);
    width = std::max(width, l.gate.rows + l.up.rows);
  }
  float* scratch;
  CUDA_CHECK(cudaMallocAsync(&scratch, size_t(Stripes) * args.rows * width * sizeof(float), stream));
  try {
    draft_with_workspace(args, scratch, stream);
  } catch (...) {
    cudaFreeAsync(scratch, stream);
    throw;
  }
  CUDA_CHECK(cudaFreeAsync(scratch, stream));
}
}  // namespace ingine::kernels::mega
