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

// Each CTA stages the same input tile for four output rows. Each warp copies
// one contiguous weight row tile and keeps all token accumulators in registers.
// Columns enter each lane in the same order as the scalar warp dot.
constexpr int Tile = 256, Warps = threads / 32;

__device__ __forceinline__ void stage_weights(uint4* dst, const uint8_t* src, int bytes) {
  const int lane = threadIdx.x % 32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  if (reinterpret_cast<uintptr_t>(src) % 32 == 0) {
    const int pairs = bytes / 32;
    if (lane < pairs) {
      uint4 lo, hi;
      asm volatile("ld.global.nc.L1::no_allocate.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                   : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                     "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                   : "l"(src + lane * 32));
      dst[2 * lane] = lo;
      dst[2 * lane + 1] = hi;
    } else if (lane == pairs && bytes % 32) {
      dst[2 * lane] = reinterpret_cast<const uint4*>(src)[2 * lane];
    }
    return;
  }
#endif
  // All supported draft widths and physical row pitches cover whole vectors.
  if (lane * 16 < bytes) dst[lane] = reinterpret_cast<const uint4*>(src)[lane];
}

template <int Tokens>
__device__ __forceinline__ void row_dots(int m, const Matrix& w, const Bf* x, Bf* out,
                                         float* partial, bool fp32_wire) {
  __shared__ uint4 inputs[Tokens][Tile / 8];
  __shared__ uint4 weights[Warps][Tile * sizeof(Bf) / sizeof(uint4)];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int pitch = w.pitch ? w.pitch : w.cols;
  const bool packed = w.packed.codes != nullptr;
  const auto* data = packed ? w.packed.codes : static_cast<const uint8_t*>(w.weights);
  const int bits = packed ? 4 : w.scale ? 8 : 16;
  for (int first = blockIdx.x * Warps; first < w.rows; first += gridDim.x * Warps) {
    const int row = first + warp;
    const size_t offset = size_t(row) * pitch;
    float acc[Tokens]{};
    for (int base = 0; base < w.cols; base += Tile) {
      const int cols = min(Tile, w.cols - base);
      for (int i = threadIdx.x; i < Tokens * (Tile / 8); i += threads) {
        const int t = i / (Tile / 8), v = i % (Tile / 8);
        if (8 * v < cols)
          inputs[t][v] = t < m ? reinterpret_cast<const uint4*>(x + t * w.cols + base)[v] : uint4{};
      }
      if (row < w.rows)
        stage_weights(weights[warp], data + (offset + base) * bits / 8, cols * bits / 8);
      __syncthreads();
      if (row < w.rows) {
        for (int c = lane; c < cols; c += 32) {
          float weight;
          if (packed)
            weight = fp4(reinterpret_cast<const uint8_t*>(weights[warp]),
                         w.packed.scales + (offset + base) / 16, c, w.packed.outer_scale);
          else if (w.scale)
            weight = float(reinterpret_cast<const __nv_fp8_e4m3*>(weights[warp])[c]);
          else
            weight = float(reinterpret_cast<const Bf*>(weights[warp])[c]);
#pragma unroll
          for (int t = 0; t < Tokens; ++t)
            acc[t] = fmaf(weight, float(reinterpret_cast<const Bf*>(inputs[t])[c]), acc[t]);
        }
      }
      __syncthreads();
    }
    if (row < w.rows) {
      const float scale = w.scale ? w.scale[row] : 1.f;
#pragma unroll
      for (int t = 0; t < Tokens; ++t) {
        if (t >= m) break;
        const float value = warp_sum(acc[t]) * scale;
        if (lane == 0) {
          const int i = t * w.rows + row;
          if (partial) partial[i] = fp32_wire && w.scale ? value : bf(value);
          else out[i] = __float2bfloat16_rn(value);
        }
      }
    }
  }
}

template <int Tokens>
__device__ void linear(int m, const Matrix& w, const Bf* x, Bf* out) {
  row_dots<Tokens>(m, w, x, out, nullptr, false);
  barrier();
}

void __device__ normalize(const Draft& a, const Bf* w) {
  for (int r = blockIdx.x; r < a.rows; r += gridDim.x) {
    const float s = inverse_rms(a.x + r * H, H);
    for (int c = threadIdx.x; c < H; c += threads)
      a.norm[r * H + c] = __float2bfloat16_rn(float(a.x[r * H + c]) * s * float(w[c]));
  }
  barrier();
}

void __device__ convolve(const Draft& a, const DraftConv& conv, bool residual) {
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

void __device__ rope(const Draft& a, Bf* values, const Bf* weights, int heads, int pos) {
  const int c = 2 * (threadIdx.x % 32);
  constexpr int half = D / 2;
  for (int j = tid() / 32; j < a.rows * heads; j += stride() / 32) {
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
  barrier();
}

void __device__ attend(const Draft& a, const DraftLayer& l, int pos) {
  const int qdim = l.q.rows, kvdim = l.k.rows;
  __shared__ float scores[W + 16];
  for (int j = blockIdx.x; j < a.rows * (qdim / D); j += gridDim.x) {
    const int row = j / (qdim / D), group = (j % (qdim / D)) / 4;
    const int start = max(0, pos + row - W + 1), count = pos + a.rows - start;
    const int lane = threadIdx.x % 32;
    for (int z = threadIdx.x / 32; z < count; z += threads / 32) {
      int p = start + z;
      const Bf* k = p < pos ? l.keys + (p % W) * kvdim : a.k + (p - pos) * kvdim;
      float v = 0;
      for (int c = lane; c < D; c += 32)
        v = fmaf(float(k[group * D + c]), float(a.q[j * D + c]), v);
      v = warp_sum(v);
      if (!lane) scores[z] = v * rsqrtf(float(D));
    }
    __syncthreads();
    float local_max = -CUDART_INF_F;
    for (int z = threadIdx.x; z < count; z += threads)
      local_max = fmaxf(local_max, scores[z]);
    __shared__ float maxima[threads];
    maxima[threadIdx.x] = local_max;
    __syncthreads();
    for (int d = threads / 2; d; d >>= 1) {
      if (threadIdx.x < d)
        maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + d]);
      __syncthreads();
    }
    const float peak = maxima[0];
    float local = 0;
    for (int z = threadIdx.x; z < count; z += threads)
      local += (scores[z] = expf(scores[z] - peak));
    const float den = sum(local);
    float v = 0;
    for (int z = 0; z < count; ++z) {
      int p = start + z;
      const Bf* value = p < pos ? l.values + (p % W) * kvdim : a.v + (p - pos) * kvdim;
      v = fmaf(scores[z], float(value[group * D + threadIdx.x]), v);
    }
    a.attention[j * D + threadIdx.x] = __float2bfloat16_rn(v / den);
    __syncthreads();
  }
  barrier();
}

void __device__ project_head(const Draft& a) {
  const int n = a.head.rows;
  project_logits(a.head, a.norm + H, a.rows - 1, a.logits, false, a.raw_head);
  barrier();
  __shared__ head::Candidate candidates[threads];
  for (int r = blockIdx.x; r < a.rows - 1; r += gridDim.x) {
    head::Candidate prev{CUDART_INF_F, -1};
    for (int k = 0; k < 16; ++k) {
      head::Candidate best{-CUDART_INF_F, INT_MAX};
      for (int i = threadIdx.x; i < n; i += threads) {
        const float v = a.logits[r * n + i];
        const int id = a.token_ids ? a.token_ids[i] : a.head.v_begin + i;
        if ((v < prev.val || (v == prev.val && id > prev.global_id)) &&
            (v > best.val || (v == best.val && id < best.global_id)))
          best = {v, id};
      }
      candidates[threadIdx.x] = best;
      __syncthreads();
      for (int d = threads / 2; d; d >>= 1) {
        if (threadIdx.x < d) {
          auto& x = candidates[threadIdx.x];
          const auto y = candidates[threadIdx.x + d];
          if (y.val > x.val || (y.val == x.val && y.global_id < x.global_id)) x = y;
        }
        __syncthreads();
      }
      prev = candidates[0];
      if (!threadIdx.x) {
        a.values[r * 16 + k] = prev.val;
        a.ids[r * 16 + k] = prev.global_id;
      }
      __syncthreads();
    }
  }
}

template <int Tokens>
__device__ void projection(const Draft& a, const Matrix& w, const Bf* x, int op) {
  if (a.comm.ranks == 1) {
    linear<Tokens>(a.rows, w, x, a.projection);
    return;
  }
  row_dots<Tokens>(a.rows, w, x, nullptr, a.partial, a.fp32_wire);
  allreduce(a.comm, a.partial, a.rows * H, (a.rows << 8) | op);
  for (int i = tid(); i < a.rows * H; i += stride())
    a.projection[i] = __float2bfloat16_rn(a.partial[i]);
  barrier();
}

__device__ void merge_head(const Draft& a) {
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

template <int Tokens>
__global__ void draft_kernel(const __grid_constant__ Draft a) {
  const int pos = a.position ? *a.position : a.start;
  if (pos < 0 || pos > INT_MAX - a.rows) asm volatile("trap;");
  for (int i = 0; i < 5; ++i) {
    const auto& l = a.layers[i];
    normalize(a, l.pre);
    linear<Tokens>(a.rows, l.attention.weights, a.norm, a.coeff);
    convolve(a, l.attention, false);
    linear<Tokens>(a.rows, l.q, a.conv, a.q);
    linear<Tokens>(a.rows, l.k, a.conv, a.k);
    linear<Tokens>(a.rows, l.v, a.conv, a.v);
    rope(a, a.q, l.qnorm, l.q.rows / D, pos);
    rope(a, a.k, l.knorm, l.k.rows / D, pos);
    attend(a, l, pos);
    projection<Tokens>(a, l.o, a.attention, 2 * i);
    convolve(a, l.attention, true);
    normalize(a, l.post);
    linear<Tokens>(a.rows, l.mlp.weights, a.norm, a.coeff);
    convolve(a, l.mlp, false);
    linear<Tokens>(a.rows, l.gate, a.conv, a.gate);
    linear<Tokens>(a.rows, l.up, a.conv, a.up);
    for (int j = tid(); j < a.rows * l.gate.rows; j += stride()) {
      float g = float(a.gate[j]);
      a.gate[j] = __hmul(__float2bfloat16_rn(g / (1.f + expf(-g))), a.up[j]);
    }
    barrier();
    projection<Tokens>(a, l.down, a.gate, 2 * i + 1);
    convolve(a, l.mlp, true);
  }
  normalize(a, a.final_norm);
  if (a.head.codes) project_head(a);
  if (a.sharded_head) merge_head(a);
}
}  // namespace

void draft(const Draft& args, cudaStream_t stream) {
  if (args.rows < 1 || args.rows > 16) throw std::invalid_argument("invalid draft width");
  if (args.rows <= 8) device::launch(draft_kernel<8>, args, stream);
  else device::launch(draft_kernel<16>, args, stream);
}
}  // namespace ingine::kernels::mega
