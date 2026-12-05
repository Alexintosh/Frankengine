#include "kernels/megakernel/megakernel_device.cuh"

namespace ingine::kernels::mega {
namespace {
using namespace device;
constexpr int H = 2304, D = 128, W = 2048;
constexpr int Groups = H / 16;
static_assert(sizeof(Draft) < 32764);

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

// One CTA owns 16 output rows. Its eight warps split the reduction over K.
// Each lane streams two adjacent 16-byte chunks, then exchanges one with
// its neighbor to get corresponding fragments for rows r and r+8.
__device__ __forceinline__ dense::WeightPair weight_fragments(const uint8_t* data, int pitch_bytes, int row,
                                                              int col_bytes, int end_bytes) {
  const uint8_t* a = data + size_t(row) * pitch_bytes;
  const uint8_t* b = a + 8 * pitch_bytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  // The condition is warp-uniform, including the TP=8 partial K stripe.
  if (!((reinterpret_cast<uintptr_t>(data) | pitch_bytes) & 31) && (col_bytes & ~63) + 64 <= end_bytes) {
    return dense::unpack_mma_rows(dense::load_mma_rows<l2::Evict::none>(a, b, col_bytes, true, true, 0));
  }
#endif
  if (col_bytes < end_bytes)
    return {l2::ld_stream<l2::Evict::none>(a + col_bytes, 0), l2::ld_stream<l2::Evict::none>(b + col_bytes, 0)};
  return {};
}

__device__ __forceinline__ uint32_t fp8_pair(unsigned x) {
  const uint32_t bits = nvfp4::f16x2_from_e4m3x2(uint16_t(x));
  const float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&bits));
  return nvfp4::pack_bf16(pair.x, pair.y);
}

template <int Bits>
__device__ __forceinline__ void decode_chunk(uint4 raw, const Matrix& w, size_t index, bool live,
                                             uint32_t (&result)[64 / Bits]) {
  if constexpr (Bits == 16) {
    result[0] = raw.x;
    result[1] = raw.y;
    result[2] = raw.z;
    result[3] = raw.w;
  } else if constexpr (Bits == 8) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      result[2 * i] = fp8_pair(words[i]);
      result[2 * i + 1] = fp8_pair(words[i] >> 16);
    }
  } else {
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    const uint16_t scale = live ? *reinterpret_cast<const uint16_t*>(w.packed.scales + index / 16) : 0;
    nvfp4::decode(raw, scale, w.packed.outer_scale, result);
#else
#pragma unroll
    for (int i = 0; i < 16; ++i)
      result[i] = live ? nvfp4::pack_bf16(fp4(w.packed.codes, w.packed.scales, index + 2 * i, w.packed.outer_scale),
                                          fp4(w.packed.codes, w.packed.scales, index + 2 * i + 1, w.packed.outer_scale))
                       : 0;
#endif
  }
}

template <int Tokens>
struct ProjectionTile {
  union WarpTile {
    uint4 inputs[Tokens * 128 / 8];
    float sums[Tokens * 16];
  } warp[Warps];
};

template <int Tokens, int Bits>
__device__ __forceinline__ void accumulate(const Draft& a, const Matrix& w, const Bf* x, int first,
                                           ProjectionTile<Tokens>& tile, float (&acc)[Tokens / 8][4]) {
  constexpr int Columns = 128 / Bits, Span = 4 * Columns;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = first + lane / 4, pitch = w.pitch ? w.pitch : w.cols;
  const auto* data = Bits == 4 ? w.packed.codes : static_cast<const uint8_t*>(w.weights);
  for (int base = warp * Span; base < w.cols; base += Warps * Span) {
    uint4* input = tile.warp[warp].inputs;
    for (int i = lane; i < Tokens * Span / 8; i += 32) {
      const int token = i / (Span / 8), col = base + (i % (Span / 8)) * 8;
      input[i] = token < a.rows && col < w.cols ? dense::ld_act(x + token * w.cols + col) : uint4{};
    }
    const int col = base + (lane % 4) * Columns;
    auto weights = weight_fragments(data, pitch * Bits / 8, row, col * Bits / 8, w.cols * Bits / 8);
    uint32_t lo[Columns / 2], hi[Columns / 2];
    decode_chunk<Bits>(weights.lo, w, size_t(row) * pitch + col, col < w.cols, lo);
    decode_chunk<Bits>(weights.hi, w, size_t(row + 8) * pitch + col, col < w.cols, hi);
    __syncwarp();
#pragma unroll
    for (int chunk = 0; chunk < Columns / 8; ++chunk) {
#pragma unroll
      for (int h = 0; h < Tokens / 8; ++h) {
        const uint4 v = input[(8 * h + lane / 4) * (Span / 8) + (lane % 4) * (Columns / 8) + chunk];
        nvfp4::mma_bf16(acc[h], lo[4 * chunk], hi[4 * chunk], lo[4 * chunk + 1], hi[4 * chunk + 1], v.x, v.y);
        nvfp4::mma_bf16(acc[h], lo[4 * chunk + 2], hi[4 * chunk + 2], lo[4 * chunk + 3], hi[4 * chunk + 3], v.z, v.w);
      }
    }
    __syncwarp();
  }
}

// All DFlash2 row counts, including the TP slices, are multiples of 16.
// The thread that owns a result also owns its epilogue for both gate and up.
template <int Tokens>
__device__ __forceinline__ float project_tile(const Draft& a, const Matrix& w, const Bf* x, int first,
                                              ProjectionTile<Tokens>& tile) {
  float acc[Tokens / 8][4]{};
  if (w.packed.codes)
    accumulate<Tokens, 4>(a, w, x, first, tile, acc);
  else if (w.scale)
    accumulate<Tokens, 8>(a, w, x, first, tile, acc);
  else
    accumulate<Tokens, 16>(a, w, x, first, tile, acc);
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int h = 0; h < Tokens / 8; ++h)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int token = 8 * h + 2 * (lane % 4) + i % 2, row = lane / 4 + 8 * (i / 2);
      tile.warp[threadIdx.x / 32].sums[token * 16 + row] = acc[h][i];
    }
  __syncthreads();
  float value = 0;
  if (threadIdx.x < a.rows * 16) {
#pragma unroll
    for (int i = 0; i < Warps; ++i) value += tile.warp[i].sums[threadIdx.x];
    if (w.scale) value *= w.scale[first + threadIdx.x % 16];
  }
  __syncthreads();
  return value;
}

template <int Tokens>
__device__ __forceinline__ void write_tile(const Draft& a, const Matrix& w, const Bf* x, Bf* out, int first,
                                           ProjectionTile<Tokens>& tile) {
  float value = project_tile<Tokens>(a, w, x, first, tile);
  const int token = threadIdx.x / 16;
  if (token < a.rows) {
    const int i = token * w.rows + first + threadIdx.x % 16;
    if (out)
      out[i] = __float2bfloat16_rn(value);
    else
      a.partial[i] = a.fp32_wire && w.scale ? value : bf(value);
  }
}

template <int Tokens>
__device__ __forceinline__ void linear(const Draft& a, const Matrix& w, const Bf* x, Bf* out,
                                       ProjectionTile<Tokens>& tile) {
  for (int r = blockIdx.x * 16; r < w.rows; r += gridDim.x * 16) write_tile<Tokens>(a, w, x, out, r, tile);
  barrier();
}

template <int Tokens>
__device__ __forceinline__ void qkv(const Draft& a, const DraftLayer& l, ProjectionTile<Tokens>& tile) {
  for (int r = blockIdx.x * 16; r < l.q.rows + l.k.rows + l.v.rows; r += gridDim.x * 16) {
    const Matrix* matrix = &l.q;
    Bf* out = a.q;
    int row = r;
    if (r >= l.q.rows + l.k.rows) {
      matrix = &l.v;
      out = a.v;
      row -= l.q.rows + l.k.rows;
    } else if (r >= l.q.rows) {
      matrix = &l.k;
      out = a.k;
      row -= l.q.rows;
    }
    write_tile<Tokens>(a, *matrix, a.conv, out, row, tile);
  }
  barrier();
}

template <int Tokens>
__device__ __forceinline__ void gated_mlp(const Draft& a, const DraftLayer& l, ProjectionTile<Tokens>& tile) {
  for (int r = blockIdx.x * 16; r < l.gate.rows; r += gridDim.x * 16) {
    const float g = bf(project_tile<Tokens>(a, l.gate, a.conv, r, tile));
    const Bf up = __float2bfloat16_rn(project_tile<Tokens>(a, l.up, a.conv, r, tile));
    if (threadIdx.x / 16 < a.rows)
      a.gate[(threadIdx.x / 16) * l.gate.rows + r + threadIdx.x % 16] =
          __hmul(__float2bfloat16_rn(g / (1.f + expf(-g))), up);
  }
  barrier();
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

template <int Tokens>
__device__ __noinline__ void project_head(const Draft& a) {
  head_logits<(Tokens > 8)>(a.head, a.norm + H, a.rows - 1, a.logits, false, a.raw_head);
  barrier();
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

// The exact block shape and an out-of-line collective keep the CUDA 13.5
// allocator from carrying rendezvous state through the projection loop.
// Earlier ptxas releases allocate fewer registers with the collective inlined.
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5)
#define DRAFT_BLOCK_SHAPE __block_size__((DraftThreads, 1, 1))
#define DRAFT_COLLECTIVE __noinline__
#else
#define DRAFT_BLOCK_SHAPE
#define DRAFT_COLLECTIVE __forceinline__
#endif
__device__ DRAFT_COLLECTIVE void reduce_projection(const Draft& a, int op) {
  allreduce(a.comm, a.partial, a.rows * H, (a.rows << 8) | op);
}

template <int Tokens>
__device__ __forceinline__ void projection(const Draft& a, const Matrix& w, const Bf* x, int op,
                                           ProjectionTile<Tokens>& tile) {
  const bool local = a.comm.ranks == 1;
  for (int r = blockIdx.x * 16; r < w.rows; r += gridDim.x * 16)
    write_tile<Tokens>(a, w, x, local ? a.projection : nullptr, r, tile);
  if (local) {
    barrier();
    return;
  }
  reduce_projection(a, op);
  for (int i = tid(); i < a.rows * H; i += stride()) a.projection[i] = __float2bfloat16_rn(a.partial[i]);
  barrier();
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

// A 96-register cap leaves room for two 256-thread CTAs per SM. A
// two-block launch bound alone permits 128 registers on SM100.
template <int Tokens>
__global__ void DRAFT_BLOCK_SHAPE __maxnreg__(96) draft_kernel(const __grid_constant__ Draft a) {
  __shared__ ProjectionTile<Tokens> tile;
  const int pos = a.position ? *a.position : a.start;
  if (pos < 0 || pos > INT_MAX - a.rows) asm volatile("trap;");
  for (int op = 0; op < 10; ++op) {
    const bool mlp = op & 1;
    const auto& l = a.layers[op / 2];
    const DraftConv& conv = mlp ? l.mlp : l.attention;
    normalize(a, mlp ? l.post : l.pre);
    linear<Tokens>(a, conv.weights, a.norm, a.coeff, tile);
    convolve(a, conv, false);
    if (mlp) {
      gated_mlp<Tokens>(a, l, tile);
    } else {
      qkv<Tokens>(a, l, tile);
      rope(a, a.q, l.qnorm, l.q.rows / D, pos);
      rope(a, a.k, l.knorm, l.k.rows / D, pos);
      barrier();
      if (pos > 64) attend<true>(a, l, pos);
      else attend<false>(a, l, pos);
    }
    projection<Tokens>(a, mlp ? l.down : l.o, mlp ? a.gate : a.attention, op, tile);
    convolve(a, conv, true);
  }
  normalize(a, a.final_norm);
  if (a.head.codes) project_head<Tokens>(a);
  if (a.sharded_head) merge_head(a);
}
#undef DRAFT_BLOCK_SHAPE
#undef DRAFT_COLLECTIVE
}  // namespace

void draft(const Draft& args, cudaStream_t stream) {
  if (args.rows < 1 || args.rows > 16) throw std::invalid_argument("invalid draft width");
  auto kernel = args.rows <= 8 ? draft_kernel<8> : draft_kernel<16>;
  int device, sms, resident;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, DraftThreads, 0));
  void* argv[] = {const_cast<Draft*>(&args)};
  CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), dim3(sms * resident),
                                         dim3(DraftThreads), argv, 0, stream));
}
}  // namespace ingine::kernels::mega
