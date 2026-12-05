#pragma once

#include "kernels/megakernel/megakernel.h"
#include "core/device.h"
#include "kernels/common/nvfp4.cuh"
#include "kernels/dense/dense.cuh"
#include <cooperative_groups.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <climits>

namespace ingine::kernels::mega::device {
constexpr int threads = 128;

__device__ __forceinline__ void barrier() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  // CUDA's grid barrier uses a release arrival and an acquire load of
  // the generation bit, bracketed by CTA barriers.
  cooperative_groups::this_grid().sync();
}

__device__ inline int tid() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ inline int stride() { return gridDim.x * blockDim.x; }
__device__ inline float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ inline float warp_sum(float x) {
  for (int d = 16; d; d >>= 1)
    x += __shfl_xor_sync(0xffffffff, x, d);
  return x;
}

// Called collectively by one CTA. All lanes receive the result.
__device__ inline float sum(float x) {
  __shared__ float lanes[threads / 32];
  x = warp_sum(x);
  if (!(threadIdx.x % 32)) lanes[threadIdx.x / 32] = x;
  __syncthreads();
  x = warp_sum(threadIdx.x % 32 < threads / 32 ? lanes[threadIdx.x % 32] : 0.f);
  __syncthreads();
  return x;
}

template <class T>
__device__ float inverse_rms(const T* x, int n) {
  float s = 0;
  for (int c = threadIdx.x; c < n; c += threads)
    s = fmaf(float(x[c]), float(x[c]), s);
  return rsqrtf(sum(s) / n + 1.e-6f);
}

__device__ __forceinline__ float fp4_value(unsigned code, float scale, float factor) {
  const unsigned mag = code & 7;
  const float value = mag <= 4 ? .5f * mag : mag == 5 ? 3.f : mag == 6 ? 4.f : 6.f;
  return bf(((code & 8 ? -value : value) * scale) * factor);
}

__device__ __forceinline__ float fp4(const uint8_t* codes, const uint8_t* scales, size_t i, float factor) {
  unsigned n = (codes[i >> 1] >> (4 * (i & 1))) & 15;
  return fp4_value(n, float(reinterpret_cast<const __nv_fp8_e4m3*>(scales)[i / 16]), factor);
}

// One warp owns a single dot. FP8 dense matrices apply the row scale
// after accumulating the unscaled weights, matching the dense epilogue.
__device__ inline float dot(const Matrix& w, int r, const Bf* x) {
  const size_t offset = size_t(r) * (w.pitch ? w.pitch : w.cols);
  float acc = 0;
  for (int c = threadIdx.x % 32; c < w.cols; c += 32) {
    const size_t i = offset + c;
    float a;
    if (w.packed.codes)
      a = fp4(w.packed.codes, w.packed.scales, i, w.packed.outer_scale);
    else if (w.scale)
      a = float(static_cast<const __nv_fp8_e4m3*>(w.weights)[i]);
    else
      a = float(static_cast<const Bf*>(w.weights)[i]);
    acc = fmaf(a, float(x[c]), acc);
  }
  return warp_sum(acc) * (w.scale ? w.scale[r] : 1.f);
}

// A warp stages a piece of one row before consuming it in the original
// lane + 32*k order. All verifier row sizes are multiples of 16 bytes.
__device__ __forceinline__ void stream_weight_tile(uint4* tile, const uint8_t* src, int bytes) {
  const int off = (threadIdx.x % 32) * 32;
  if (off + 32 <= bytes) {
    auto pair = dense::ld_global_256_nc_na<l2::Evict::none>(src + off, 0);
    tile[off / 16] = pair.lo;
    tile[off / 16 + 1] = pair.hi;
  } else if (off < bytes) {
    tile[off / 16] = l2::ld_stream<l2::Evict::none>(src + off, 0);
  }
  __syncwarp();
}

// Keep the discrete NVFP4 head's six 384-column accumulators and reduction
// order. A warp reuses one packed 16-row tile for up to 16 queries.
template <bool Wide>
__device__ void head_logits(head::Nvfp4Matrix w, const Bf* x, int m, float* out, bool softcap, bool raw) {
  constexpr int H = 2304, halves = Wide ? 2 : 1;
  const int lane = threadIdx.x % 32;
  for (int tile = tid() / 32; tile < (w.rows + 15) / 16; tile += stride() / 32) {
    const int row = tile * 16 + lane / 4;
    float total[halves][4]{};
#pragma unroll 1
    for (int split = 0; split < 6; ++split) {
      float partial[halves][4]{};
#pragma unroll 1
      for (int step = 0; step < 3; ++step) {
        const int col = 32 * ((split * 3 + step) * 4 + lane % 4);
        uint32_t lo[16], hi[16];
        auto decode = [&](int r, uint32_t(&words)[16]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
          uint4 codes{};
          uint16_t scales = 0;
          if (r < w.rows) {
            codes = *reinterpret_cast<const uint4*>(w.codes + (size_t(r) * H + col) / 2);
            scales = *reinterpret_cast<const uint16_t*>(w.scales + (size_t(r) * H + col) / 16);
          }
          nvfp4::decode(codes, scales, w.outer_scale, words);
#else
          // nvcc may also emit a generic Blackwell image with -arch=sm_100a.
          // Keep the MMA fragments identical when E2M1 conversion is unavailable.
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const size_t addr = size_t(r) * H + col + 2 * i;
            words[i] = r < w.rows ? nvfp4::pack_bf16(fp4(w.codes, w.scales, addr, w.outer_scale),
                                                     fp4(w.codes, w.scales, addr + 1, w.outer_scale)) : 0;
          }
#endif
        };
        decode(row, lo);
        decode(row + 8, hi);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
#pragma unroll
          for (int h = 0; h < halves; ++h) {
            int t = h * 8 + lane / 4;
            uint4 v{};
            if (t < m) v = *reinterpret_cast<const uint4*>(x + t * H + col + 8 * p);
            nvfp4::mma_bf16(partial[h], lo[4 * p], hi[4 * p], lo[4 * p + 1], hi[4 * p + 1], v.x, v.y);
            nvfp4::mma_bf16(partial[h], lo[4 * p + 2], hi[4 * p + 2], lo[4 * p + 3], hi[4 * p + 3], v.z, v.w);
          }
        }
      }
#pragma unroll
      for (int h = 0; h < halves; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          total[h][i] += partial[h][i];
    }
#pragma unroll
    for (int h = 0; h < halves; ++h)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int r = row + 8 * (i / 2), t = h * 8 + 2 * (lane % 4) + i % 2;
        if (r < w.rows && t < m) {
          float y = raw ? total[h][i] : bf(total[h][i]);
          out[t * w.rows + r] = softcap ? 30.f * tanhf(y / 30.f) : y;
        }
      }
  }
}

__device__ inline void project_logits(head::Nvfp4Matrix w, const Bf* x, int m, float* out, bool softcap,
                                      bool raw) {
  if (m > 8)
    head_logits<true>(w, x, m, out, softcap, raw);
  else
    head_logits<false>(w, x, m, out, softcap, raw);
}

__device__ inline unsigned long long acquire(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ inline void release(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ inline unsigned long long timer() {
  unsigned long long v;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
  return v;
}

// All producer CTAs publish before their rank announces arrival. The next
// ready rendezvous also retires readers of the previous multicast output.
__device__ inline void rendezvous(const DomainView& d, unsigned long long signature, bool ready) {
  __threadfence_system();
  barrier();
  if (!tid()) {
    auto* local = d.control[d.rank];
    auto gen = acquire(&local->phase) + 1;
    auto fail = [&] {
      release(&local->failed_epoch, (gen + 1) / 2);
      asm volatile("trap;");
    };
    if (ready) release(&local->signature, signature);
    release(&local->phase, gen);
    const auto start = timer();
    for (int r = 0; r < d.ranks; ++r) {
      const auto* peer = d.control[r];
      while (acquire(&peer->phase) < gen) {
        if (acquire(&peer->failed_epoch) || timer() - start >= d.timeout_ns) fail();
        __nanosleep(128);
      }
      if (acquire(&peer->failed_epoch) || (ready && acquire(&peer->signature) != signature)) fail();
    }
    if (!ready) release(&local->completed, gen / 2);
  }
  barrier();
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ inline void allreduce(const DomainView& d, float* raw, int count, unsigned signature) {
  barrier();
  if (d.ranks == 1) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  for (int i = tid(); i < count; i += stride())
    d.local[i] = raw[i];
  asm volatile("fence.proxy.alias;" ::: "memory");
  rendezvous(d, signature, true);
  asm volatile("fence.proxy.alias;" ::: "memory");
  for (int i = 4 * (d.rank + tid() * d.ranks); i < count; i += 4 * stride() * d.ranks) {
    float x, y, z, w;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x), "=f"(y), "=f"(z), "=f"(w)
                 : "l"(d.mc + i)
                 : "memory");
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(d.mc + slot + i), "f"(x),
                 "f"(y), "f"(z), "f"(w)
                 : "memory");
  }
  asm volatile("fence.proxy.alias;" ::: "memory");
  rendezvous(d, 0, false);
  asm volatile("fence.proxy.alias;" ::: "memory");
  for (int i = tid(); i < count; i += stride())
    raw[i] = __ldcg(d.local + slot + i);
  barrier();
#else
  asm volatile("trap;");
#endif
}

template <class Args, class Kernel>
void launch(Kernel kernel, const Args& args, cudaStream_t stream) {
  int device, sms, resident;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, threads, 0));
  void* argv[] = {const_cast<Args*>(&args)};
  CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), dim3(sms * resident),
                                         dim3(threads), argv, 0, stream));
}
}  // namespace ingine::kernels::mega::device
