// S4.0 scheduling probes. Build this target with INGINE_BUILD_TESTS=ON.
#include "common/test_util.h"
#include "kernels/common/residual_conv.cuh"

#include <cooperative_groups.h>
#include <math_constants.h>

#include <algorithm>
#include <charconv>
#include <type_traits>
#include <string_view>
#include <utility>

namespace {
namespace cg = cooperative_groups;
using ingine::test::DeviceArray;
using bf16 = __nv_bfloat16;

constexpr int threads = 128;
constexpr unsigned mask = 0xffffffffu;

template <class Launch>
double elapsed_us(Launch launch) {
  cudaEvent_t start, stop;
  INGINE_TEST_CUDA(cudaEventCreate(&start));
  INGINE_TEST_CUDA(cudaEventCreate(&stop));
  INGINE_TEST_CUDA(cudaEventRecord(start));
  launch();
  INGINE_TEST_CUDA(cudaEventRecord(stop));
  INGINE_TEST_CUDA(cudaEventSynchronize(stop));
  float ms;
  INGINE_TEST_CUDA(cudaEventElapsedTime(&ms, start, stop));
  INGINE_TEST_CUDA(cudaEventDestroy(stop));
  INGINE_TEST_CUDA(cudaEventDestroy(start));
  INGINE_CHECK(ms > 0);
  return double(ms) * 1000;
}

template <class Kernel>
void check_residency(Kernel fn) {
  // All cooperative launches below use exactly one block per reported SM in total.
  int active = 0;
  INGINE_TEST_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, 0));
  INGINE_CHECK(active >= 1);
}

template <class Kernel, class... Args>
void resident_launch(Kernel fn, int blocks, Args... args) {
  void* params[] = {static_cast<void*>(&args)...};
  INGINE_TEST_CUDA(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(fn), blocks, threads, params));
}

// Every kernel reads exactly one full buffer. Permuting the low 27 bits gives
// nonconstant cache lines and an analytic 32-bit modular checksum.
constexpr unsigned words = 1u << 27;
constexpr unsigned scramble = 0x85ebca6bu;
__global__ void init_stream(unsigned* data) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
    unsigned p = ((i ^ (i >> 13)) * 0x7feb352du) & (words - 1);
    data[i] = (p ^ (p >> 16)) * scramble + 1;
  }
}

template <bool Prefetch>
__device__ __forceinline__ unsigned load4(const unsigned* p) {
  unsigned a, b, c, d;
  if constexpr (Prefetch) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p));
  } else {
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p));
  }
  return (a + b) + (c + d);
}

template <bool Prefetch>
__device__ __forceinline__ unsigned load8(const unsigned* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  unsigned a, b, c, d, e, f, g, h;
  if constexpr (Prefetch) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d), "=r"(e), "=r"(f), "=r"(g), "=r"(h) : "l"(p));
  } else {
    asm volatile("ld.global.nc.L1::no_allocate.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d), "=r"(e), "=r"(f), "=r"(g), "=r"(h) : "l"(p));
  }
  return ((a + b) + (c + d)) + ((e + f) + (g + h));
#else
  return load4<Prefetch>(p) + load4<Prefetch>(p + 4);
#endif
}

template <int Width, bool Prefetch>
__global__ void stream_read(const unsigned* data, unsigned* sink) {
  unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned sum = 0;
  for (unsigned i = tid; i < words / Width; i += gridDim.x * blockDim.x) {
    if constexpr (Width == 4) sum += load4<Prefetch>(data + i * Width);
    else sum += load8<Prefetch>(data + i * Width);
  }
  sum = __reduce_add_sync(mask, sum);
  if ((threadIdx.x & 31) == 0) sink[tid / 32] = sum;
}

template <int Width, bool Prefetch>
bool bandwidth_case(const char* label, int blocks, int iters, const unsigned* data, DeviceArray<unsigned>& sink) {
  auto run = [&](int n) {
    for (int i = 0; i < n; ++i) stream_read<Width, Prefetch><<<blocks, threads>>>(data, sink.get());
    INGINE_TEST_CUDA(cudaGetLastError());
  };
  INGINE_TEST_CUDA(cudaMemset(sink.get(), 0xff, sink.count * sizeof(unsigned)));
  run(50);
  double seconds = elapsed_us([&] { run(iters); }) * 1e-6;
  unsigned sum = 0;
  for (unsigned x : sink.download()) sum += x;
  const unsigned expect = static_cast<unsigned>(uint64_t(words / 2) * (words - 1)) * scramble + words;
  double bytes = double(words) * sizeof(unsigned) * iters;
  double gbps = bytes / 1e9 / seconds;
  std::printf("bw %-7s L2-hint=%-4s %.3f GB/s  %.3f GiB/s  %.3f%% of 8000 GB/s  checksum=%08x %s\n",
              label, Prefetch ? "256B" : "none", gbps, bytes / 1073741824.0 / seconds, gbps / 80,
              sum, sum == expect ? "PASS" : "FAIL");
  return sum == expect;
}

bool bandwidth(const cudaDeviceProp& prop, int iters) {
  int blocks = prop.multiProcessorCount * 32;
  DeviceArray<unsigned> data(words), sink(blocks * threads / 32);
  init_stream<<<blocks, threads>>>(data.get());
  INGINE_TEST_CUDA(cudaGetLastError());
  const char* wide = (prop.major >= 10 && prop.major < 12) ? "v8" : "2xv4";
  bool ok = bandwidth_case<4, false>("v4", blocks, iters, data.get(), sink);
  ok &= bandwidth_case<8, false>(wide, blocks, iters, data.get(), sink);
  ok &= bandwidth_case<4, true>("v4", blocks, iters, data.get(), sink);
  ok &= bandwidth_case<8, true>(wide, blocks, iters, data.get(), sink);
  return ok;
}

// Keep arrival counters and release generations on separate 128-byte cache lines
// so polling waiters do not contend with late arrivers on the same L2 sector.
// CTA IDs define logical groups only; CUDA does not promise die placement.
struct alignas(128) Gate {
  alignas(128) unsigned count;
  alignas(128) unsigned generation;
};

__device__ __forceinline__ bool arrive(Gate* gate, unsigned members) {
  unsigned prior;
  asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prior) : "l"(&gate->count) : "memory");
  if (prior + 1 != members) return false;
  // Acquire all previous arrivals through the contiguous sequence of RMWs.
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(&gate->count) : "memory");
  return true;
}

__device__ __forceinline__ void publish(Gate* gate, unsigned gen) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&gate->generation), "r"(gen) : "memory");
}

__device__ __forceinline__ void await_generation(Gate* gate, unsigned gen) {
  unsigned seen;
  do {
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(&gate->generation) : "memory");
  } while (seen != gen);
}

__device__ __forceinline__ void rendezvous(Gate* gate, unsigned members, unsigned gen) {
  if (arrive(gate, members)) publish(gate, gen);
  else await_generation(gate, gen);
}

enum class Barrier { Flat, Grid, Groups };

template <Barrier B>
__device__ __forceinline__ void synchronize(Gate* gates, unsigned gen) {
  if constexpr (B == Barrier::Grid) {
    cg::this_grid().sync();
  } else {
    __syncthreads();
    if (threadIdx.x == 0) {
      if constexpr (B == Barrier::Flat) {
        rendezvous(gates, gridDim.x, gen);
      } else {
        unsigned group = blockIdx.x / 8;
        Gate* local = gates + 1 + group;
        if (arrive(local, min(8u, gridDim.x - group * 8))) {
          rendezvous(gates, (gridDim.x + 7) / 8, gen);
          publish(local, gen);
        } else {
          await_generation(local, gen);
        }
      }
    }
    __syncthreads();
  }
}

struct Interval { unsigned long long start, end; };

__device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}

template <Barrier B, bool Check>
__global__ void barrier_rounds(Gate* gates, unsigned* sentinel, unsigned* errors, Interval* times, unsigned rounds) {
  constexpr unsigned warmup = Check ? 0u : 100u;
  unsigned long long start = 0;
  if constexpr (!Check) {
#pragma unroll 1
    for (unsigned r = 1; r <= warmup; ++r) synchronize<B>(gates, r);
    if (threadIdx.x == 0) start = global_ns();
  }
  unsigned bid = blockIdx.x, neighbor = (bid + 1) % gridDim.x;
  for (unsigned round = 1; round <= rounds; ++round) {
    // The following round's barrier orders every read before the slot is reused.
    unsigned offset = (round & 1u) * gridDim.x;
    if constexpr (Check) {
      if (threadIdx.x == blockDim.x - 1) sentinel[offset + bid] = round * 100003u + bid;
    }
    synchronize<B>(gates, warmup + round);
    if constexpr (Check) {
      if (threadIdx.x == 1 && sentinel[offset + neighbor] != round * 100003u + neighbor) atomicOr(errors, 1u);
    }
  }
  if constexpr (!Check) {
    if (threadIdx.x == 0) times[bid] = {start, global_ns()};
  }
}

template <Barrier B>
bool barrier_case(const char* name, int blocks, int rounds) {
  DeviceArray<Gate> gates(1 + (blocks + 7) / 8);
  DeviceArray<unsigned> sentinel(2 * blocks), errors(1);
  DeviceArray<Interval> times(blocks);
  check_residency(barrier_rounds<B, true>);
  check_residency(barrier_rounds<B, false>);
  resident_launch(barrier_rounds<B, true>, blocks, gates.get(), sentinel.get(), errors.get(), times.get(),
                  unsigned(rounds));
  bool ok = errors.download()[0] == 0;
  INGINE_TEST_CUDA(cudaMemset(gates.get(), 0, gates.count * sizeof(Gate)));
  resident_launch(barrier_rounds<B, false>, blocks, gates.get(), sentinel.get(), errors.get(), times.get(),
                  unsigned(rounds));
  auto stamps = times.download();
  unsigned long long first = stamps[0].start, last = stamps[0].end;
  for (const auto& stamp : stamps) {
    first = std::min(first, stamp.start);
    last = std::max(last, stamp.end);
  }
  double us = double(last - first) * 0.001;
  std::printf("barrier %-12s CTAs=%d rounds=%d %.6f us/barrier  neighbor check %s\n",
              name, blocks, rounds, us / rounds, ok ? "PASS" : "FAIL");
  return ok;
}

// A short sliding-layer visit with cached history and consecutive speculative
// tokens. BF16 weights are already decoded; both schedules do identical GEMVs.
constexpr int D = 2048, HQ = 24, HKV = 8, HD = 128, KV = 128, Rel = 16;
constexpr int E = 128, Top = 8, I = 1152, MaxM = 16;
constexpr int Q = HQ * HD, C = HKV * HD;
constexpr int GateOff = Q, RelOff = GateOff + Q, SinkOff = RelOff + HQ * Rel;
constexpr int KeyOff = SinkOff + HQ, ValOff = KeyOff + C, R = ValOff + C;

struct Inputs {
  float x[MaxM][D], norm_w[2][D], bias[E];
  float conv_w[2][D][4], conv_pre[2][3][D];
  float kv_w[2][C][4], kv_pre[2][3][C];
  float q_scale[Q], r_scale[HQ * Rel];
  bf16 rel_proj[Rel][KV], cache[2][KV][C];
};

struct Row {
  bf16 att_norm[D], proj[R], key[C], value[C], context[Q], wo[D];
  float residual[D];
  bf16 mlp_norm[D];
  float score[E], weight[Top];
  int expert[Top];
  bf16 act[Top][I], down[D];
  float out[D];
};

struct Visit {
  const Inputs* in;
  const bf16 *wproj, *wo, *router, *w13, *w2;
  Row* row;
  int m;
};

__global__ void init_weights(bf16* w, unsigned n, unsigned seed, float scale) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    unsigned v = i + seed;
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    v ^= v >> 16;
    float x = float(v >> 8) * (1.f / 8388608.f) - 1.f;
    w[i] = __float2bfloat16_rn(x * scale);
  }
}

template <class T, size_t N>
void fill(T (&arr)[N], ingine::test::Rng& rng, float center, float radius) {
  for (auto& x : arr) {
    if constexpr (std::is_array_v<T>) fill(x, rng, center, radius);
    else x = static_cast<T>(center + radius * rng.uniform(-1, 1));
  }
}

__device__ __forceinline__ int lane() { return threadIdx.x & 31; }
__device__ __forceinline__ int warp_id() { return (blockIdx.x * threads + threadIdx.x) / 32; }
__device__ __forceinline__ int warp_stride() { return gridDim.x * (threads / 32); }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(mask, x, d);
  return x;
}

template <int K>
__device__ __forceinline__ float dot(const bf16* w, const bf16* x) {
  float s = 0;
#pragma unroll 4
  for (int k = lane(); k < K; k += 32) s = fmaf(float(w[k]), float(x[k]), s);
  return warp_sum(s);  // Only lane zero commits dot products.
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float rounded(float x) { return float(__float2bfloat16_rn(x)); }

template <bool Mlp>
__device__ __forceinline__ void norm(const Visit& a) {
  for (int t = warp_id(); t < a.m; t += warp_stride()) {
    const float* src = Mlp ? a.row[t].residual : a.in->x[t];
    bf16* dest = Mlp ? a.row[t].mlp_norm : a.row[t].att_norm;
    float sq = 0;
    for (int k = lane(); k < D; k += 32) sq = fmaf(src[k], src[k], sq);
    float inv = rsqrtf(__shfl_sync(mask, warp_sum(sq), 0) / D + 1.e-6f);
    for (int k = lane(); k < D; k += 32) dest[k] = bf16(src[k] * inv * a.in->norm_w[Mlp][k]);
  }
}

enum Stage { AttNorm, Project, PrepareKV, Attention, OutputProj, AttConv,
             MlpNorm, Router, Select, Up, Down, MlpConv, StageCount };

template <Stage S>
__device__ __forceinline__ void project(const Visit& a) {
  constexpr int rows = S == Project ? R : (S == OutputProj ? D : E);
  constexpr int cols = S == OutputProj ? Q : D;
  const bf16* w = S == Project ? a.wproj : (S == OutputProj ? a.wo : a.router);
  for (int j = warp_id(); j < a.m * rows; j += warp_stride()) {
    int t = j / rows, r = j % rows;
    Row& row = a.row[t];
    const bf16* x = S == Project ? row.att_norm : (S == OutputProj ? row.context : row.mlp_norm);
    float s = dot<cols>(w + r * cols, x);
    if (lane() == 0) {
      if constexpr (S == Project) row.proj[r] = bf16(s);
      else if constexpr (S == OutputProj) row.wo[r] = bf16(s);
      else row.score[r] = sigmoid(s);
    }
  }
}

__device__ __forceinline__ float4 taps(const float (&w)[4]) { return make_float4(w[0], w[1], w[2], w[3]); }

// A block owns one 128-channel head. Broadcast lane zero's tree reduction to
// every thread, including warps other than the warp that finishes the sum.
__device__ __forceinline__ float head_sum(float v, float* partial) {
  float s = warp_sum(v);
  if (lane() == 0) partial[threadIdx.x / 32] = s;
  __syncthreads();
  s = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  __syncthreads();
  return s;
}

template <int Which>
__device__ __forceinline__ float kv_conv(const Visit& a, int t, int c) {
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int prev = t + j - 3;
    x[j] = prev < 0 ? a.in->kv_pre[Which][prev + 3][c]
                    : float(a.row[prev].proj[(Which ? ValOff : KeyOff) + c]);
  }
  return rounded(ingine::kernels::residual_conv<false>(taps(a.in->kv_w[Which][c]), x));
}

__device__ __forceinline__ void prepare_kv(const Visit& a) {
  __shared__ float partial[4];
  for (int j = blockIdx.x; j < a.m * HKV; j += gridDim.x) {
    int t = j / HKV, c = (j % HKV) * HD + threadIdx.x;
    float k = kv_conv<0>(a, t, c), v = kv_conv<1>(a, t, c);
    float kscale = fminf(1.f, 22.627417f / (sqrtf(head_sum(k * k, partial)) + 1.e-6f));
    float vscale = rsqrtf(head_sum(v * v, partial) / HD + 1.e-6f);
    a.row[t].key[c] = bf16(k * kscale);
    a.row[t].value[c] = bf16(v * vscale);
  }
}

__device__ __forceinline__ void attend(const Visit& a) {
  __shared__ float q[HD], rel[Rel], scores[KV], partial[4];
  const int d = threadIdx.x, old = KV - a.m;
  for (int j = blockIdx.x; j < a.m * HQ; j += gridDim.x) {
    int t = j / HQ, h = j % HQ, kv_base = (h / (HQ / HKV)) * HD, end = old + t;
    const bf16* proj = a.row[t].proj;
    float qv = float(proj[h * HD + d]) * a.in->q_scale[h * HD + d];
    float rv = d < Rel ? float(proj[RelOff + h * Rel + d]) * a.in->r_scale[h * Rel + d] : 0.f;
    float qclip = fminf(1.f, 22.627417f / (sqrtf(head_sum(qv * qv, partial)) + 1.e-6f));
    float rclip = fminf(1.f, 8.f / (sqrtf(head_sum(rv * rv, partial)) + 1.e-6f));
    q[d] = rounded(qv * qclip);
    if (d < Rel) rel[d] = rounded(rv * rclip);
    __syncthreads();
    for (int p = d / 32; p <= end; p += threads / 32) {
      const bf16* key = p < old ? a.in->cache[0][p] : a.row[p - old].key;
      float s = 0;
#pragma unroll
      for (int i = lane(); i < HD; i += 32) s = fmaf(q[i], float(key[kv_base + i]), s);
      float bias = lane() < Rel ? rel[lane()] * float(a.in->rel_proj[lane()][end - p]) : 0.f;
      s = warp_sum(s) * 0.08838834765f + rounded(warp_sum(bias));
      if (lane() == 0) scores[p] = s;
    }
    __syncthreads();
    float sink = float(proj[SinkOff + h]);
    float logit = d <= end ? scores[d] : -CUDART_INF_F;
    float hi = fmaxf(sink, logit);
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) hi = fmaxf(hi, __shfl_xor_sync(mask, hi, delta));
    if (lane() == 0) partial[d / 32] = hi;
    __syncthreads();
    hi = fmaxf(fmaxf(partial[0], partial[1]), fmaxf(partial[2], partial[3]));
    __syncthreads();
    float mass = expf(logit - hi);
    scores[d] = mass;
    float den = head_sum(mass, partial) + expf(sink - hi);
    float weighted = 0;
    for (int p = 0; p <= end; ++p) {
      const bf16* value = p < old ? a.in->cache[1][p] : a.row[p - old].value;
      weighted = fmaf(scores[p], float(value[kv_base + d]), weighted);
    }
    a.row[t].context[h * HD + d] = bf16(rounded(weighted / den) * sigmoid(float(proj[GateOff + h * HD + d])));
    __syncthreads();
  }
}

template <bool Mlp>
__device__ __forceinline__ void residual(const Visit& a) {
  for (int i = blockIdx.x * threads + threadIdx.x; i < a.m * D; i += gridDim.x * threads) {
    int t = i / D, c = i % D;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int prev = t + j - 3;
      x[j] = prev < 0 ? a.in->conv_pre[Mlp][prev + 3][c]
                      : float(Mlp ? a.row[prev].down[c] : a.row[prev].wo[c]);
    }
    float write = ingine::kernels::residual_conv<Mlp>(taps(a.in->conv_w[Mlp][c]), x);
    if constexpr (Mlp) a.row[t].out[c] = a.row[t].residual[c] + write;
    else a.row[t].residual[c] = a.in->x[t][c] + write;
  }
}

// Select in descending (score + bias) order, breaking ties by smaller expert ID.
__device__ __forceinline__ void topk(const Visit& a) {
  for (int t = warp_id(); t < a.m; t += warp_stride()) {
    Row& row = a.row[t];
    float last = CUDART_INF_F, total = 0;
    int last_id = -1;
    for (int k = 0; k < Top; ++k) {
      float best = -CUDART_INF_F;
      int id = E;
      for (int e = lane(); e < E; e += 32) {
        float s = row.score[e] + a.in->bias[e];
        if ((s < last || (s == last && e > last_id)) && s > best) { best = s; id = e; }
      }
#pragma unroll
      for (int delta = 16; delta; delta >>= 1) {
        float other = __shfl_xor_sync(mask, best, delta);
        int other_id = __shfl_xor_sync(mask, id, delta);
        if (other > best || (other == best && other_id < id)) { best = other; id = other_id; }
      }
      last = best;
      last_id = id;
      if (lane() == 0) {
        row.expert[k] = id;
        row.weight[k] = row.score[id];
        total += row.score[id];
      }
    }
    if (lane() == 0) {
      for (int k = 0; k < Top; ++k) row.weight[k] *= Top / (total + 1.e-20f);
    }
  }
}

__device__ __forceinline__ void moe_up(const Visit& a) {
  for (int j = warp_id(); j < a.m * Top * I; j += warp_stride()) {
    int t = j / (Top * I), k = (j / I) % Top, i = j % I;
    Row& row = a.row[t];
    const bf16* w = a.w13 + ((size_t(row.expert[k]) * I + i) * 2) * D;
    float g = rounded(dot<D>(w, row.mlp_norm)), u = rounded(dot<D>(w + D, row.mlp_norm));
    if (lane() == 0) row.act[k][i] = bf16((4.f * tanhf(g * 0.25f)) * sigmoid(g) * (25.f * tanhf(u / 25.f)));
  }
}

__device__ __forceinline__ void moe_down(const Visit& a) {
  for (int j = warp_id(); j < a.m * D; j += warp_stride()) {
    int t = j / D, d = j % D;
    Row& row = a.row[t];
    float sum = 0;
    for (int k = 0; k < Top; ++k) {
      const bf16* w = a.w2 + (size_t(row.expert[k]) * D + d) * I;
      sum = fmaf(row.weight[k], rounded(dot<I>(w, row.act[k])), sum);
    }
    if (lane() == 0) row.down[d] = bf16(sum);
  }
}

template <Stage S>
__device__ __forceinline__ void stage(const Visit& a) {
  if constexpr (S == AttNorm || S == MlpNorm) norm<S == MlpNorm>(a);
  if constexpr (S == Project || S == OutputProj || S == Router) project<S>(a);
  if constexpr (S == PrepareKV) prepare_kv(a);
  if constexpr (S == Attention) attend(a);
  if constexpr (S == AttConv || S == MlpConv) residual<S == MlpConv>(a);
  if constexpr (S == Select) topk(a);
  if constexpr (S == Up) moe_up(a);
  if constexpr (S == Down) moe_down(a);
}

template <Stage S>
__global__ void discrete_stage(const __grid_constant__ Visit a) { stage<S>(a); }

template <int S = 0>
__device__ __forceinline__ void persistent_stages(const Visit& a) {
  stage<static_cast<Stage>(S)>(a);
  if constexpr (S + 1 < StageCount) {
    cg::this_grid().sync();
    persistent_stages<S + 1>(a);
  }
}

__global__ void persistent_visit(const __grid_constant__ Visit a) { persistent_stages(a); }

template <int... S>
void discrete_visit(Visit a, int blocks, std::integer_sequence<int, S...>) {
  (discrete_stage<static_cast<Stage>(S)><<<blocks, threads>>>(a), ...);
}

// Compare every produced tensor, including cache appends, routing IDs and both
// convolution streams (the last three projected inputs form the next history).
struct Errors {
  double max_abs = 0, max_rel = 0;
  bool finite = true;

  template <class T, size_t N>
  void compare(const T (&ref)[N], const T (&got)[N]) {
    for (size_t i = 0; i < N; ++i) {
      if constexpr (std::is_array_v<T>) {
        compare(ref[i], got[i]);
      } else {
        double x = static_cast<float>(ref[i]), y = static_cast<float>(got[i]);
        finite &= std::isfinite(x) && std::isfinite(y);
        double diff = std::abs(y - x);
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / std::max(1.e-6, std::abs(x)));
      }
    }
  }

  bool pass() const { return finite && max_abs <= 1.e-5 && max_rel <= 1.e-5; }
};

Errors compare_visit(const std::vector<Row>& reference, const std::vector<Row>& result) {
  Errors err;
  for (size_t i = 0; i < reference.size(); ++i) {
    const Row& r = reference[i];
    const Row& g = result[i];
    err.compare(r.att_norm, g.att_norm);
    err.compare(r.proj, g.proj);
    err.compare(r.key, g.key);
    err.compare(r.value, g.value);
    err.compare(r.context, g.context);
    err.compare(r.wo, g.wo);
    err.compare(r.residual, g.residual);
    err.compare(r.mlp_norm, g.mlp_norm);
    err.compare(r.score, g.score);
    err.compare(r.weight, g.weight);
    err.compare(r.expert, g.expert);
    err.compare(r.act, g.act);
    err.compare(r.down, g.down);
    err.compare(r.out, g.out);
  }
  return err;
}

bool visits(int blocks, int iters) {
  check_residency(persistent_visit);
  ingine::test::Rng rng(34521);
  std::vector<Inputs> host(1);
  Inputs& p = host.front();
  fill(p.x, rng, 0, 1);
  fill(p.norm_w, rng, 1, 0.1f);
  fill(p.bias, rng, 0, 0.02f);
  fill(p.conv_w, rng, 0, 0.4f);
  fill(p.conv_pre, rng, 0, 1);
  fill(p.kv_w, rng, 0, 0.4f);
  fill(p.kv_pre, rng, 0, 1);
  fill(p.q_scale, rng, 1, 0.1f);
  fill(p.r_scale, rng, 1, 0.1f);
  fill(p.rel_proj, rng, 0, 0.2f);
  fill(p.cache, rng, 0, 1);
  DeviceArray<Inputs> inputs(host);
  DeviceArray<bf16> wproj(R * D), wo(D * Q), router(E * D);
  DeviceArray<bf16> w13(size_t(E) * 2 * I * D), w2(size_t(E) * D * I);
  auto init = [&](DeviceArray<bf16>& w, unsigned seed, int fan_in) {
    init_weights<<<blocks * 16, threads>>>(w.get(), static_cast<unsigned>(w.count), seed, std::sqrt(3.f / fan_in));
    INGINE_TEST_CUDA(cudaGetLastError());
  };
  init(wproj, 0x13401000u, D);
  init(wo, 0x23edda50u, Q);
  init(router, 0x731ad1beu, D);
  init(w13, 0x99157000u, D);
  init(w2, 0xe439d000u, I);

  bool ok = true;
  for (int m : {1, 8, 16}) {
    DeviceArray<Row> reference(m), persistent(m);
    Visit a{inputs.get(), wproj.get(), wo.get(), router.get(), w13.get(), w2.get(), reference.get(), m};
    Visit b = a;
    b.row = persistent.get();
    auto discrete = [&] { discrete_visit(a, blocks, std::make_integer_sequence<int, StageCount>{}); };
    auto resident = [&] { resident_launch(persistent_visit, blocks, b); };
    // Different initial contents expose unwritten fields and prevent a previous
    // iteration's correct intermediate from masking a missing stage barrier.
    INGINE_TEST_CUDA(cudaMemset(a.row, 0x00, m * sizeof(Row)));
    INGINE_TEST_CUDA(cudaMemset(b.row, 0xff, m * sizeof(Row)));
    discrete();
    INGINE_TEST_CUDA(cudaGetLastError());
    resident();
    Errors errors = compare_visit(reference.download(), persistent.download());
    std::printf("visit M=%d max_abs_err=%.9g rel_err=%.9g all tensors %s\n",
                m, errors.max_abs, errors.max_rel, errors.pass() ? "PASS" : "FAIL");
    ok &= errors.pass();
    auto time_visits = [&](auto launch) {
      for (int w = 0; w < 3; ++w) launch();
      INGINE_TEST_CUDA(cudaGetLastError());
      return elapsed_us([&] {
        for (int n = 0; n < iters; ++n) launch();
        INGINE_TEST_CUDA(cudaGetLastError());
      }) / iters;
    };
    double discrete_us = time_visits(discrete);
    double persistent_us = time_visits(resident);
    std::printf("visit M=%d discrete=%.6f us/visit persistent=%.6f us/visit delta=%.6f us/visit "
                "launches=%d->1 saved=%d\n", m, discrete_us, persistent_us, discrete_us - persistent_us,
                int(StageCount), int(StageCount) - 1);
  }
  return ok;
}

void usage(FILE* out) {
  std::fprintf(out, "bench_sm100_persistent [--mode all|bw|barrier|visit] [--iters N] [--verify]\n"
                    "Default: all modes, verification enabled. Timed counts: bw 200, barrier 1000, visit 10.\n");
}
}  // namespace

int main(int argc, char** argv) {
  std::string_view mode = "all";
  int iters = 0;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "--help") { usage(stdout); return 0; }
    if (arg == "--verify") continue;  // Always on, including when flags are omitted.
    if (arg == "--mode" && i + 1 < argc) {
      mode = argv[++i];
      if (mode == "all" || mode == "bw" || mode == "barrier" || mode == "visit") continue;
    } else if (arg == "--iters" && i + 1 < argc) {
      std::string_view value(argv[++i]);
      auto parsed = std::from_chars(value.data(), value.data() + value.size(), iters);
      if (parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size() && iters > 0) continue;
    }
    usage(stderr);
    return 2;
  }
  if (ingine::test::skip_without_gpu()) return ingine::test::kSkip;
  int device;
  cudaDeviceProp prop{};
  INGINE_TEST_CUDA(cudaGetDevice(&device));
  INGINE_TEST_CUDA(cudaGetDeviceProperties(&prop, device));
  int blocks = prop.multiProcessorCount;
  std::printf("device=%s sm_%d%d SMs=%d mode=%.*s\n", prop.name, prop.major, prop.minor,
              blocks, int(mode.size()), mode.data());
  bool ok = true;
  if (mode == "bw" || mode == "all") ok &= bandwidth(prop, iters ? iters : 200);
  if (mode != "bw") {
    int supported;
    INGINE_TEST_CUDA(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device));
    if (!supported) { std::fprintf(stderr, "Resident grids require cooperative launch support\n"); return 1; }
  }
  if (mode == "barrier" || mode == "all") {
    int rounds = iters ? iters : 1000;
    ok &= barrier_case<Barrier::Flat>("flat", blocks, rounds);
    ok &= barrier_case<Barrier::Grid>("grid.sync", blocks, rounds);
    ok &= barrier_case<Barrier::Groups>("groups-of-8", blocks, rounds);
  }
  if (mode == "visit" || mode == "all") ok &= visits(blocks, iters ? iters : 10);
  return ok ? 0 : 1;
}
