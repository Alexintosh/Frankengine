#include "kernels/megakernel/megakernel_device.cuh"
#include "kernels/common/residual_conv.cuh"
#include "model/model_data.h"
#ifdef INGINE_MEGAKERNEL_NVLS
#include "intra_node_backend.h"
#include <map>
#include <mutex>
#include <numeric>
#endif

namespace ingine::kernels::mega {
namespace {
using namespace device;
using namespace model;
constexpr int H = HIDDEN, D = HEAD_DIM;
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

constexpr int tile_cols = 256, input_cols = 128;
struct WarpTile {
  uint4 weights[tile_cols * sizeof(Bf) / sizeof(uint4)];
  uint4 scales[2];
  uint4 inputs[16][input_cols * sizeof(Bf) / sizeof(uint4)];
};
union VerifyScratch {
  struct { float current[H], mixed[H], inv[6], scores[6]; } mix;
  struct { Bf inputs[2 * H]; float down[GATE_RANK], gated[H]; } gate;
  struct { float numerators[threads / 32][D], peaks[threads / 32], sums[threads / 32]; } attn;
  WarpTile tiles[threads / 32];
  struct { float score[EXPERTS], ranked[EXPERTS]; } router;
  int expert_index[EXPERTS];
  head::Candidate candidates[threads];
};

struct Blocks {
  const float *b0{}, *b1{}, *b2{}, *end{}, *extra{};
  int count{};
  __device__ void add(const float* x) { extra = x; ++count; }
  __device__ const float* get(int j) const {
    if (extra && j == count - 1) return extra;
    return j == 0 ? b0 : j == 1 ? b1 : j == 2 ? b2 : end;
  }
};
__device__ Blocks blocks(const Verify& a, int layer, int pass) {
  return {a.b0, a.b1, a.b2[layer < LOOP_END ? pass : 2], a.end[2], nullptr,
          (layer >= 1) + (layer >= 7) + (layer >= 13) + (layer >= 19)};
}

__device__ void mix(VerifyScratch& scratch, const Verify& a, Blocks blocks, const float* base, const float* write, const float* dir,
                    const float* aw, float* partial, const float* query, int nq, const float* norm,
                    float* out, Bf* normalized, int tap = -1, bool copy_norm = false) {
  auto& [current, mixed, inv, scores] = scratch.mix;
  for (int r = blockIdx.x; r < a.m; r += gridDim.x) {
    const int off = r * H;
    float amount = 0;
    if (write && dir) {
      float d = 0, detector = 0;
      for (int c = threadIdx.x; c < H; c += threads) {
        d = fmaf(write[off + c], dir[c], d);
        if (a.detect) detector = fmaf(write[off + c], dir[NUM_VISITS * H + c], detector);
      }
      d = sum(d);
      if (a.detect) detector = sum(detector);
      if (!a.detect || detector > aw[3]) amount = aw[0] * fmaxf(d - aw[1], aw[2]);
    }
    for (int c = threadIdx.x; c < H; c += threads) {
      float val = base ? base[off + c] : 0.f;
      if (write) val += write[off + c] - (dir ? amount * dir[c] : 0.f);
      current[c] = val;
      if (partial) partial[off + c] = val;
      if (tap >= 0 && !copy_norm) a.taps[(r * 4 + tap) * H + c] = __float2bfloat16_rn(val);
    }
    __syncthreads();
    for (int q = 0; q < nq; ++q) {
      if (blocks.count) {
        float peak = -CUDART_INF_F;
        for (int j = 0; j <= blocks.count; ++j) {
          const float* x = j == blocks.count ? current : blocks.get(j) + off;
          float d = 0;
          for (int c = threadIdx.x; c < H; c += threads)
            d = fmaf(x[c], query[q * H + c], d);
          const float s = inverse_rms(x, H);
          float score = sum(d) * s / 48.f;
          if (!threadIdx.x) {
            scores[j] = score;
            inv[j] = s;
          }
          peak = fmaxf(peak, score);
        }
        __syncthreads();
        float den = 0;
        for (int j = 0; j <= blocks.count; ++j)
          den += expf(scores[j] - peak);
        for (int c = threadIdx.x; c < H; c += threads) {
          float val = 0;
          for (int j = 0; j <= blocks.count; ++j) {
            float x = j == blocks.count ? current[c] : blocks.get(j)[off + c];
            val += expf(scores[j] - peak) / den * x * inv[j];
          }
          mixed[c] = val;
        }
      } else {
        for (int c = threadIdx.x; c < H; c += threads)
          mixed[c] = current[c];
      }
      __syncthreads();
      float s = normalized ? inverse_rms(mixed, H) : 1.f;
      for (int c = threadIdx.x; c < H; c += threads) {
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
  barrier();
}

__device__ void gates(VerifyScratch& scratch, const Verify& a, const Gates& w, const float* hidden, const float* msgs, int groups,
                      bool shared_hidden, const float* norm, Bf* output) {
  auto& [inputs, down, gated] = scratch.gate;
  for (int j = blockIdx.x; j < groups * a.m; j += gridDim.x) {
    const int g = j / a.m;
    auto h = hidden + (shared_hidden ? j % a.m : j) * H;
    auto m = msgs + j * H;
    const float hi = inverse_rms(h, H), mi = inverse_rms(m, H);
    for (int c = threadIdx.x; c < H; c += threads) {
      inputs[c] = __float2bfloat16_rn(h[c] * hi);
      inputs[H + c] = __float2bfloat16_rn(m[c] * mi);
    }
    __syncthreads();
    for (int k = threadIdx.x / 32; k < GATE_RANK; k += threads / 32) {
      const Bf* row = w.down + (g * GATE_RANK + k) * 2 * H;
      float v = 0;
      for (int c = threadIdx.x % 32; c < 2 * H; c += 32)
        v = fmaf(float(inputs[c]), float(row[c]), v);
      v = bf(warp_sum(v));
      if (!(threadIdx.x % 32)) down[k] = v;
    }
    __syncthreads();
    for (int c = threadIdx.x; c < H; c += threads) {
      float f = 0, gain = 0;
      for (int k = 0; k < GATE_RANK; ++k) {
        const int i = (g * H + c) * GATE_RANK + k;
        f = fmaf(float(w.forget[i]), down[k], f);
        gain = fmaf(float(w.gain[i]), down[k], gain);
      }
      gated[c] = (1.f - tanhf(f)) * h[c] + tanhf(gain) * m[c];
    }
    __syncthreads();
    float s = inverse_rms(gated, H);
    for (int c = threadIdx.x; c < H; c += threads)
      output[j * H + c] = __float2bfloat16_rn(gated[c] * s * norm[g * H + c]);
    __syncthreads();
  }
  barrier();
}

__device__ float clip(float sq, float cap) { return fminf(1.f, cap / (sqrtf(sq) + 1.e-6f)); }

enum class WeightType { Bf16, Fp8, Nvfp4, Mxfp8 };

// Lane j supplies the activation row for member j and receives its final dot.
// Each accumulator follows the scalar kernel's column order and XOR reduction.
template <WeightType type>
__device__ __forceinline__ float token_dots(WarpTile& tile, const uint8_t* weights, const uint8_t* scales,
                                            float factor, int cols, const Bf* x, int input_row, int count) {
  constexpr bool nv = type == WeightType::Nvfp4, mx = type == WeightType::Mxfp8;
  constexpr int bytes = type == WeightType::Bf16 ? 2 : 1, divisor = nv ? 2 : 1;
  const int lane = threadIdx.x % 32;
  float acc[16]{};
  for (int base = 0; base < cols; base += tile_cols) {
    const int n = min(tile_cols, cols - base);
    stream_weight_tile(tile.weights, weights + base * bytes / divisor, n * bytes / divisor);
    float scale = 0;
    if constexpr (nv || mx) {
      constexpr int block = nv ? 16 : 32;
      const uint8_t* first = scales + base / block;
      // The packed scale tensor begins and ends on 16-byte boundaries.
      // A TP row can begin inside a vector, or span two adjacent vectors.
      const int prefix = reinterpret_cast<uintptr_t>(first) & 15;
      const int size = (prefix + n / block + 15) & ~15;
      stream_weight_tile(tile.scales, first - prefix, size);
      if (lane < n / block) {
        const auto* src = reinterpret_cast<const uint8_t*>(tile.scales) + prefix;
        if constexpr (nv) scale = float(reinterpret_cast<const __nv_fp8_e4m3*>(src)[lane]);
        else scale = int(src[lane]) - 127;
      }
    }
    for (int first = 0; first < n; first += input_cols) {
      const int length = min(input_cols, n - first);
      constexpr int vectors = input_cols / 8;
      for (int t = 0; t < count; t += 32 / vectors) {
        const int member = t + lane / vectors, v = lane % vectors;
        const int row = __shfl_sync(0xffffffff, input_row, member);
        if (member < count && 8 * v < length)
          tile.inputs[member][v] = reinterpret_cast<const uint4*>(x + row * cols + base + first)[v];
      }
      __syncwarp();
      for (int i = lane; i < length; i += 32) {
        const int c = first + i;
        float w;
        if constexpr (nv) {
          const unsigned byte = reinterpret_cast<const uint8_t*>(tile.weights)[c / 2];
          w = fp4_value((byte >> (4 * (c & 1))) & 15, __shfl_sync(0xffffffff, scale, c / 16), factor);
        } else if constexpr (type == WeightType::Bf16) {
          w = float(reinterpret_cast<const Bf*>(tile.weights)[c]);
        } else {
          w = float(reinterpret_cast<const __nv_fp8_e4m3*>(tile.weights)[c]);
          if constexpr (mx) w = bf(ldexpf(w, int(__shfl_sync(0xffffffff, scale, c / 32))));
        }
#pragma unroll
        for (int j = 0; j < 16; ++j)
          if (j < count) acc[j] = fmaf(w, float(reinterpret_cast<const Bf*>(tile.inputs[j])[i]), acc[j]);
      }
      __syncwarp();
    }
  }
  float result = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if (j < count) {
      float v = warp_sum(acc[j]);
      if (lane == j) result = v;
    }
  }
  return result;
}

__device__ inline float dense_dots(VerifyScratch& scratch, const Matrix& w, int r, const Bf* x, int m) {
  WarpTile& tile = scratch.tiles[threadIdx.x / 32];
  const int lane = threadIdx.x % 32;
  size_t offset = size_t(r) * w.cols;
  auto* bytes = static_cast<const uint8_t*>(w.weights);
  if (w.scale)
    return token_dots<WeightType::Fp8>(tile, bytes + offset, nullptr, 1, w.cols, x, lane, m) * w.scale[r];
  return token_dots<WeightType::Bf16>(tile, bytes + 2 * offset, nullptr, 1, w.cols, x, lane, m);
}

__device__ void attention(VerifyScratch& scratch, const Verify& a, const LayerData& l, Visit v, int pos) {
  const int m = a.m, kv = a.layout.kvdim, hq = a.layout.qdim / D;
  const int stride_r = a.layout.rows[v.full];
  float* proj = a.proj[v.full];
  for (int r = tid() / 32; r < l.proj.rows; r += stride() / 32) {
    int t = threadIdx.x % 32, seg = 0;
    while (r >= a.layout.weight_offsets[seg + 1])
      ++seg;
    int input = (!v.full && !v.messages) || seg < SEG_K ? 0 : (seg == SEG_K || seg == SEG_K_DYN ? 1 : 2);
    float y = dense_dots(scratch, l.proj, r, a.xin + input * m * H, m);
    if (t < m) proj[t * stride_r + a.layout.offsets[seg] + r - a.layout.weight_offsets[seg]] = bf(y);
  }
  barrier();
  // Retain every old ring entry until all M queries have consumed it.
  // Temporary new keys and values fit in the completed attention mix buffer.
  float* fresh = a.attmix;
  const bool fp8 = a.fp8[v.full];
  for (int j = blockIdx.x; j < 2 * kv / D; j += gridDim.x) {
    const int side = j / (kv / D), g = j % (kv / D), c = g * D + threadIdx.x;
    float* state = a.state[side] + v.conv * 3 * kv;
    const float* w = side ? l.vc : l.kc;
    float o = state[c], p = state[kv + c], last = state[2 * kv + c];
    for (int t = 0; t < m; ++t) {
      const float* x = proj + t * stride_r;
      const float cur = x[a.layout.offsets[side ? SEG_V : SEG_K] + c];
      if (a.history) a.hist[side][(v.conv * m + t) * kv + c] = cur;
      float val = 0;
      if (v.full) {
        const float* dyn = x + a.layout.offsets[side ? SEG_V_DYN : SEG_K_DYN] + g * 4;
        val = __fmul_rn(w[c] + dyn[0], cur);
        val = __fadd_rn(val, __fmul_rn(w[kv + c] + dyn[1], last));
        val = __fadd_rn(val, __fmul_rn(w[2 * kv + c] + dyn[2], p));
        val = __fadd_rn(val, __fmul_rn(w[3 * kv + c] + dyn[3], o));
        val = bf((val + cur) * (1.f / 3));
      } else {
        val = __fmul_rn(w[c * 4], o);
        val = __fadd_rn(val, __fmul_rn(w[c * 4 + 1], p));
        val = __fadd_rn(val, __fmul_rn(w[c * 4 + 2], last));
        val = __fadd_rn(val, __fmul_rn(w[c * 4 + 3], cur));
        val = bf((val + cur) * .4472135954999579f);
      }
      float sq = sum(val * val);
      val = bf(val * (side ? rsqrtf(sq / D + EPS) : clip(sq, QK_CLIP)));
      fresh[(side * m + t) * kv + c] = fp8 ? float(__nv_fp8_e4m3(val)) : val;
      o = p;
      p = last;
      last = cur;
    }
    state[c] = o;
    state[kv + c] = p;
    state[2 * kv + c] = last;
  }
  barrier();
  const int rows = v.full ? a.cap : WINDOW;
  size_t base = size_t(v.kv) * rows * kv;
  auto load = [&](const void* cache, size_t i) {
    return fp8 ? float(static_cast<const __nv_fp8_e4m3*>(cache)[i]) : float(static_cast<const Bf*>(cache)[i]);
  };
  // Four warps scan disjoint keys of the same query. Only the merge
  // synchronizes the CTA, including for a long full-attention prefix.
  auto& [numerators, peaks, sums] = scratch.attn;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int j = blockIdx.x; j < m * hq; j += gridDim.x) {
    const int t = j / hq, h = j % hq, g = h / 3;
    const float* x = proj + t * stride_r;
    const float tau = v.full ? 1.f + .1f * logf(fmaxf(float(pos + t + 1) / 8192.f, 1.f)) : 1.f;
    float q[4], sq = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int c = h * D + 32 * k + lane;
      q[k] = x[c] * l.qs[c];
      sq = fmaf(q[k], q[k], sq);
    }
    const float qscale = clip(warp_sum(sq), QK_CLIP);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      q[k] = bf(bf(q[k] * qscale) * tau);
    float rel = lane < D_REL ? x[a.layout.offsets[SEG_REL] + h * D_REL + lane] * l.rs[h * D_REL + lane] : 0.f;
    rel = bf(bf(rel * clip(warp_sum(rel * rel), REL_CLIP)) * tau);
    const float sink = x[a.layout.offsets[SEG_SINK] + h];
    // Exactly one partition contributes the learned sink mass.
    float peak = sink, den = warp == 0 ? 1.f : 0.f;
    float num[4] = {};
    const int first = v.full ? 0 : max(0, pos + t - WINDOW + 1);
    for (int p = first + warp; p <= pos + t; p += threads / 32) {
      int row = v.full ? p : p % WINDOW;
      if (!v.full && p < pos && a.ringpos[v.kv * WINDOW + row] != p) continue;
      const size_t addr = base + size_t(row) * kv + g * D + lane;
      const int new_index = max(0, p - pos) * kv + g * D + lane;
      float score = 0, values[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float key = p < pos ? load(a.keys[v.full], addr + 32 * k) : fresh[new_index + 32 * k];
        values[k] = p < pos ? load(a.values[v.full], addr + 32 * k) : fresh[m * kv + new_index + 32 * k];
        score = fmaf(q[k], key, score);
      }
      const int dist = pos + t - p;
      float bias = lane < D_REL && dist < REL_EXTENT ? rel * l.rp[lane * REL_EXTENT + dist] : 0.f;
      score = warp_sum(score) * .08838834764831844f + bf(warp_sum(bias));
      float next = fmaxf(peak, score), carry = expf(peak - next), weight = expf(score - next);
      den = den * carry + weight;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        num[k] = num[k] * carry + weight * values[k];
      peak = next;
    }
    if (!lane) {
      peaks[warp] = peak;
      sums[warp] = den;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k)
      numerators[warp][32 * k + lane] = num[k];
    __syncthreads();
    float maximum = sink;
    for (int w = 0; w < threads / 32; ++w)
      maximum = fmaxf(maximum, peaks[w]);
    float total = 0, value = 0;
    for (int w = 0; w < threads / 32; ++w) {
      float rescale = expf(peaks[w] - maximum);
      total += sums[w] * rescale;
      value += numerators[w][threadIdx.x] * rescale;
    }
    const int channel = h * D + threadIdx.x;
    a.out[t * a.layout.qdim + channel] =
        __float2bfloat16_rn(bf(value / total) * sigmoid(x[a.layout.offsets[SEG_GATE] + channel]));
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
  barrier();
}

template <bool Mlp>
__device__ void epilogue(const Verify& a, int v, const float* conv, float* out) {
  allreduce(a.comm, out, a.m * H, (a.m << 8) | (2 * v + Mlp));
  float* state = a.state[2 + Mlp] + v * 3 * H;
  for (int c = tid(); c < H; c += stride()) {
    const auto weights = reinterpret_cast<const float4*>(conv)[c];
    float x[4] = {state[c], state[H + c], state[2 * H + c], 0};
    for (int t = 0; t < a.m; ++t) {
      x[3] = bf(out[t * H + c]);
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
  const int lane = threadIdx.x % 32;
  // y is free after the attention residual mix. It holds M x EXPERTS scores.
  WarpTile& tile = scratch.tiles[threadIdx.x / 32];
  for (int e = tid() / 32; e < EXPERTS; e += stride() / 32) {
    auto* row = reinterpret_cast<const uint8_t*>(l.router + e * H);
    float d = token_dots<WeightType::Bf16>(tile, row, nullptr, 1, H, a.xm, lane, a.m);
    if (lane < a.m) a.y[lane * EXPERTS + e] = sigmoid(d);
  }
  barrier();
  auto& [score, ranked] = scratch.router;
  for (int t = blockIdx.x; t < a.m; t += gridDim.x) {
    for (int e = threadIdx.x; e < EXPERTS; e += threads) {
      score[e] = a.y[t * EXPERTS + e];
      ranked[e] = score[e] + l.bias[e];
    }
    __syncthreads();
    if (!threadIdx.x) {
      float den = 0;
      for (int k = 0; k < TOP_K; ++k) {
        int best = 0;
        for (int e = 1; e < EXPERTS; ++e)
          if (ranked[e] > ranked[best]) best = e;
        ranked[best] = -CUDART_INF_F;
        den += score[best];
        a.ids[t * TOP_K + k] = best;
      }
      for (int k = 0; k < TOP_K; ++k)
        a.wts[t * TOP_K + k] = score[a.ids[t * TOP_K + k]] / (den + 1.e-20f) * ROUTE_SCALE;
    }
    __syncthreads();
  }
  barrier();
  if (blockIdx.x == 0) {
    auto& index = scratch.expert_index;
    for (int e = threadIdx.x; e < EXPERTS; e += threads) index[e] = -1;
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

__device__ inline float expert_dots(WarpTile& tile, const ExpertWeights& w, bool nv, int e, int rows, int cols,
                                    int row, const Bf* x, int input, int count) {
  const size_t base = (size_t(e) * rows + row) * cols;
  if (nv)
    return token_dots<WeightType::Nvfp4>(tile, w.codes + base / 2, w.scales + base / 16,
                                         w.factor[e], cols, x, input, count);
  return token_dots<WeightType::Mxfp8>(tile, w.codes + base, w.scales + base / 32, 1, cols, x, input, count);
}

// After the MLP gates, these eight [M,H] slabs are free until the next visit.
__device__ inline float* expert_slab(const Verify& a, int k) {
  static_assert(TOP_K == 8);
  return k < 4 ? a.msgs + k * a.m * H : k < 7 ? a.attmix + (k - 4) * a.m * H : a.mlpmix;
}

__device__ void experts(VerifyScratch& scratch, const Verify& a, const LayerData& l) {
  // The attention write and router scores in y retire before the plan is built.
  auto& plan = *reinterpret_cast<ActiveExperts*>(a.y);
  route(scratch, a, l, plan);
  const int lane = threadIdx.x % 32, width = l.width;
  WarpTile& tile = scratch.tiles[threadIdx.x / 32];
  for (int i = tid() / 32; i < plan.count * width; i += stride() / 32) {
    const int u = i / width, row = i % width, count = plan.members[u], e = plan.expert[u];
    const Membership member = lane < count ? plan.entries[u][lane] : Membership{};
    const int slot = member.first_slot;
    float g = bf(expert_dots(tile, l.up, l.nv, e, 2 * width, H, 2 * row, a.xm, slot / TOP_K, count));
    float v = bf(expert_dots(tile, l.up, l.nv, e, 2 * width, H, 2 * row + 1, a.xm, slot / TOP_K, count));
    if (lane < count) {
      Bf y = __float2bfloat16_rn(4.f * tanhf(g / 4.f) * sigmoid(g) * (25.f * tanhf(v / 25.f)));
      for (int mask = member.mask; mask; mask &= mask - 1)
        a.act[((slot / TOP_K) * TOP_K + __ffs(mask) - 1) * width + row] = y;
    }
  }
  barrier();
  for (int i = tid() / 32; i < plan.count * H; i += stride() / 32) {
    const int u = i / H, row = i % H, count = plan.members[u];
    const Membership member = lane < count ? plan.entries[u][lane] : Membership{};
    const int slot = member.first_slot;
    float y = expert_dots(tile, l.down, l.nv, plan.expert[u], H, width, row, a.act, slot, count);
    if (lane < count) {
      y = a.comm.ranks == 1 ? bf(y) : y;
      for (int mask = member.mask; mask; mask &= mask - 1)
        expert_slab(a, __ffs(mask) - 1)[(slot / TOP_K) * H + row] = y;
    }
  }
  barrier();
  for (int i = tid(); i < a.m * H; i += stride()) {
    float total = 0;
    for (int k = 0; k < TOP_K; ++k)
      total = __fadd_rn(total, __fmul_rn(a.wts[(i / H) * TOP_K + k], expert_slab(a, k)[i]));
    a.y2[i] = total;
  }
}

__device__ void head_output(VerifyScratch& scratch, const Verify& a) {
  const auto& d = a.comm;
  const auto& w = a.head;
  float* logits = d.ranks == 1 ? a.logits : d.shards[d.rank];
  project_logits(w, a.xf, a.m, logits, true, false);
  if (d.ranks == 1) return;
  // Neighboring ranks may have vocabulary shards of unequal width.
  rendezvous(d, (a.m << 8) | 96 | (int(a.full_logits) << 16), true);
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
      for (int i = threadIdx.x; i < w.rows; i += threads) {
        float v = __ldcg(logits + t * w.rows + i);
        if (v > best.val) best = {v, i + a.head.v_begin};
      }
      tmp[threadIdx.x] = best;
      __syncthreads();
      for (int s = threads / 2; s; s >>= 1) {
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
  rendezvous(d, 0, false);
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

__global__ void verify_kernel(const __grid_constant__ Verify a) {
  __shared__ VerifyScratch scratch;
  const auto position = *a.pos;
  if (position < 0 || position > a.cap - a.m) asm volatile("trap;");
  for (int t = blockIdx.x; t < a.m; t += gridDim.x) {
    auto x = a.embed + size_t(a.tokens[t]) * H;
    float inv = inverse_rms(x, H);
    for (int c = threadIdx.x; c < H; c += threads)
      a.b0[t * H + c] = bf(float(x[c]) * inv * a.enorm[c]);
  }
  barrier();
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
    Blocks b = blocks(a, n, p);
    if (v.messages) {
      Blocks mb;
      mb.add(a.b2[p - 1]);
      mix(scratch, a, mb, restart ? a.part : a.end[p - 1], restart ? a.y2 : nullptr, dir, aw,
          restart ? a.end[p - 1] : nullptr, a.message_q + (n - 6) * 4 * H, 4, nullptr, a.msgs, nullptr);
    }
    int tap = i == 5 ? 0 : i == 23 ? 1 : i == 41 ? 2 : -1;
    mix(scratch, a, b, base, write, dir, aw, hid != base ? hid : nullptr, l.attn_query, v.full ? 3 : 1, l.attn_norm,
        v.messages ? a.attmix : nullptr, v.messages ? nullptr : a.xin, tap);
    if (v.messages) gates(scratch, a, l.qkv_gate, a.attmix, a.msgs, 3, !v.full, l.qkv_norm, a.xin);
    attention(scratch, a, l, v, int(position));
    for (int r = tid() / 32; r < H; r += stride() / 32) {
      float y = dense_dots(scratch, l.wo, r, a.out, a.m);
      int t = threadIdx.x % 32;
      if (t < a.m) a.y[t * H + r] = y;
    }
    epilogue<false>(a, i, l.ac, a.y);
    const bool boundary = n % 6 == 0;
    if (boundary) b.add(hid);
    mix(scratch, a, b, boundary ? nullptr : hid, a.y, a.adir ? a.adir + i * H : nullptr, a.aw ? a.aw + i * 4 : nullptr,
        a.part, l.mlp_query, 1, l.mlp_norm, v.messages ? a.mlpmix : nullptr, v.messages ? nullptr : a.xm);
    if (v.messages) gates(scratch, a, l.mlp_gate, a.mlpmix, a.msgs + 3 * a.m * H, 1, false, l.mlp_norm, a.xm);
    experts(scratch, a, l);
    epilogue<true>(a, i, l.mc, a.y2);
  }
  mix(scratch, a, blocks(a, LAYERS, 0), a.part, a.y2, a.mdir ? a.mdir + 47 * H : nullptr,
      a.mw ? a.mw + 47 * 4 : nullptr, nullptr, a.final_q, 1, a.final_norm, nullptr, a.xf, 3, true);
  head_output(scratch, a);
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
  device::launch(verify_kernel, a, stream);
}
}  // namespace ingine::kernels::mega
