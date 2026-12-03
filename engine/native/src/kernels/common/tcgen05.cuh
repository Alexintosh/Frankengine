// 5th-generation Tensor Core UMMA (tcgen05 + TMEM) primitives for datacenter Blackwell (sm_100a / sm_103a).
// Descriptor bitfields and PTX encodings match PTX ISA 8.7+ / 9.0 (CUTLASS SM100 UMMA specification).
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 1000) || (__CUDA_ARCH__ == 1030))
#define INGINE_ARCH_TCGEN05 1
#else
#define INGINE_ARCH_TCGEN05 0
#endif

namespace ingine::kernels::tcgen05 {

// SMEM descriptor layout modes (UMMA::LayoutType).
enum class LayoutType : uint8_t {
  SwizzleNone = 0,
  Swizzle128BBase32B = 1,
  Swizzle128B = 2,
  Swizzle64B = 4,
  Swizzle32B = 6,
};

// Swizzled byte offsets for K-major SMEM tiles (16-byte chunks), matching CuTe Swizzle<B, 4, 3>
// (bit 7 = 128B SMEM bank cycle XORed into 16B chunk bits). Tile base addresses must be aligned
// to 1024B (SW128), 512B (SW64), or 256B (SW32) when base_offset = 0.
__host__ __device__ __forceinline__ constexpr int swz128(int row, int chunk16) {
  return row * 128 + ((chunk16 ^ (row & 7)) << 4);
}

__host__ __device__ __forceinline__ constexpr int swz64(int row, int chunk16) {
  return row * 64 + ((chunk16 ^ ((row >> 1) & 3)) << 4);
}

__host__ __device__ __forceinline__ constexpr int swz32(int row, int chunk16) {
  return row * 32 + ((chunk16 ^ ((row >> 2) & 1)) << 4);
}

// Byte offset inside one 512-byte SMEM scale-factor atom (128 rows x 4 scale blocks)
// matching CUTLASS Sm1xxBlockScaledBasicChunk::SfKMajorAtom for tcgen05.cp.32x128b.warpx4:
//   Shape<Shape<32, 4>, 4> : Stride<Stride<16, 4>, 1>
__host__ __device__ __forceinline__ constexpr int sf_smem_byte(int row, int sfk) {
  return ((row & 31) << 4) | (((row >> 5) & 3) << 2) | (sfk & 3);
}

// 64-bit SMEM matrix descriptor (UMMA::SmemDescriptor, Blackwell version = 1).
__host__ __device__ __forceinline__ constexpr uint64_t make_smem_desc(
    uint32_t smem_addr_bytes, uint32_t sbo_bytes, uint32_t lbo_bytes, LayoutType layout) {
  const uint64_t start = static_cast<uint64_t>((smem_addr_bytes >> 4) & 0x3FFFu);
  const uint64_t lbo = static_cast<uint64_t>((lbo_bytes >> 4) & 0x3FFFu);
  const uint64_t sbo = static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFFu);
  constexpr uint64_t version = 1ull;  // Blackwell UMMA descriptor version
  const uint64_t ltype = static_cast<uint64_t>(static_cast<uint8_t>(layout) & 7u);
  return start | (lbo << 16) | (sbo << 32) | (version << 46) | (ltype << 61);
}

// K-major SMEM descriptors for swizzled 128B / 64B / 32B tiles and UTCCP 32x16B scale atoms.
__host__ __device__ __forceinline__ constexpr uint64_t make_smem_desc_k_sw128(uint32_t smem_addr_bytes) {
  return make_smem_desc(smem_addr_bytes, 8u * 128u, 16u, LayoutType::Swizzle128B);
}

__host__ __device__ __forceinline__ constexpr uint64_t make_smem_desc_k_sw64(uint32_t smem_addr_bytes) {
  return make_smem_desc(smem_addr_bytes, 8u * 64u, 16u, LayoutType::Swizzle64B);
}

__host__ __device__ __forceinline__ constexpr uint64_t make_smem_desc_k_sw32(uint32_t smem_addr_bytes) {
  return make_smem_desc(smem_addr_bytes, 8u * 32u, 16u, LayoutType::Swizzle32B);
}

__host__ __device__ __forceinline__ constexpr uint64_t make_smem_desc_utccp(uint32_t smem_addr_bytes) {
  return make_smem_desc(smem_addr_bytes, 8u * 16u, 16u, LayoutType::SwizzleNone);
}

// 32-bit Instruction Descriptor (UMMA::InstrDescriptor) for dense FP8 E4M3 (kind::f8f6f4, F32 acc, K-major A & B).
__host__ __device__ __forceinline__ constexpr uint32_t make_idesc_f8_e4m3(int M, int N) {
  // c_format=1 (F32) [4:6), a_format=0 (E4M3) [7:10), b_format=0 (E4M3) [10:13),
  // a_major=0 (K) [15], b_major=0 (K) [16], n_dim=N>>3 [17:23), m_dim=M>>4 [24:29).
  return (1u << 4) | ((static_cast<uint32_t>(N >> 3) & 0x3Fu) << 17) |
         ((static_cast<uint32_t>(M >> 4) & 0x1Fu) << 24);
}

// 32-bit Instruction Descriptor (UMMA::InstrDescriptor) for dense BF16 (kind::f16, F32 acc, K-major A & B).
__host__ __device__ __forceinline__ constexpr uint32_t make_idesc_bf16(int M, int N) {
  // c_format=1 (F32) [4:6), a_format=1 (BF16) [7:10), b_format=1 (BF16) [10:13),
  // a_major=0 (K) [15], b_major=0 (K) [16], n_dim=N>>3 [17:23), m_dim=M>>4 [24:29).
  return (1u << 4) | (1u << 7) | (1u << 10) | ((static_cast<uint32_t>(N >> 3) & 0x3Fu) << 17) |
         ((static_cast<uint32_t>(M >> 4) & 0x1Fu) << 24);
}

// 32-bit Block-Scaled Instruction Descriptor (UMMA::InstrDescriptorBlockScaled) for NVFP4
// (kind::mxf4nvf4.block_scale, E2M1 x E2M1, UE4M3 scales, K=64, M=128, N multiple of 8).
__host__ __device__ __forceinline__ constexpr uint32_t make_idesc_nvfp4(int M, int N) {
  // b_sf_id=0 [4:6), a_format=1 (MXF4::E2M1) [7:10), b_format=1 (MXF4::E2M1) [10:13),
  // a_major=0 [15], b_major=0 [16], n_dim=N>>3 [17:23), scale_format=0 (UE4M3) [23],
  // m_dim=M>>4 [24:29), a_sf_id=0 [29:31), k_size=0 (K=64) [31].
  return (1u << 7) | (1u << 10) | ((static_cast<uint32_t>(N >> 3) & 0x3Fu) << 17) |
         ((static_cast<uint32_t>(M >> 4) & 0x1Fu) << 24);
}

// 32-bit Block-Scaled Instruction Descriptor (UMMA::InstrDescriptorBlockScaled) for MXFP8
// (kind::mxf8f6f4.block_scale, E4M3 x E4M3, UE8M0 scales, K=32, M=128, N multiple of 8).
// a_sf_id and b_sf_id in {0, 1, 2, 3} select the byte lane within the 32-bit TMEM scale word.
__host__ __device__ __forceinline__ constexpr uint32_t make_idesc_mxfp8(
    int M, int N, uint32_t a_sf_id = 0, uint32_t b_sf_id = 0) {
  // b_sf_id [4:6), a_format=0 (E4M3) [7:10), b_format=0 (E4M3) [10:13),
  // a_major=0 [15], b_major=0 [16], n_dim=N>>3 [17:23), scale_format=1 (UE8M0) [23],
  // m_dim=M>>4 [24:29), a_sf_id [29:31), k_size=0 (K=32) [31].
  return ((b_sf_id & 3u) << 4) | ((static_cast<uint32_t>(N >> 3) & 0x3Fu) << 17) | (1u << 23) |
         ((static_cast<uint32_t>(M >> 4) & 0x1Fu) << 24) | ((a_sf_id & 3u) << 29);
}

// TMEM address encoding: lane (0..127) in upper 16 bits, column (0..511) in lower 16 bits.
__host__ __device__ __forceinline__ constexpr uint32_t tmem_addr(uint32_t base_col, uint32_t lane = 0) {
  return (lane << 16) | (base_col & 0xFFFFu);
}

// Runtime control: INGINE_SM100_TCGEN05=auto|1|0 (default: auto = enabled on sm_100a/sm_103a).
inline bool env_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("INGINE_SM100_TCGEN05");
    const std::string_view v = env ? env : "";
    if (v.empty() || v == "auto" || v == "1") return true;
    if (v == "0") return false;
    throw std::invalid_argument("INGINE_SM100_TCGEN05 must be 0, 1, auto or empty");
  }();
  return enabled;
}

inline int current_device_major() {
  static std::atomic<int8_t> cached[64];
  static const bool init = [] {
    for (auto& c : cached) c.store(-1, std::memory_order_relaxed);
    return true;
  }();
  (void)init;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (dev >= 0 && dev < 64) {
    const int8_t v = cached[dev].load(std::memory_order_acquire);
    if (v >= 0) return static_cast<int>(v);
  }
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (dev >= 0 && dev < 64 && major >= 0 && major <= 127) {
    cached[dev].store(static_cast<int8_t>(major), std::memory_order_release);
  }
  return major;
}

inline bool device_is_sm100() { return current_device_major() == 10; }
inline bool device_is_sm120_plus() { return current_device_major() >= 12; }

template <class Kernel>
inline bool kernel_ready(Kernel fn) {
  if (!env_enabled() || !device_is_sm100()) return false;
  static std::atomic<int8_t> cached[64];
  static const bool init = [] {
    for (auto& c : cached) c.store(-1, std::memory_order_relaxed);
    return true;
  }();
  (void)init;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev >= 0 && dev < 64) {
    const int8_t v = cached[dev].load(std::memory_order_acquire);
    if (v >= 0) return v != 0;
  }
  cudaFuncAttributes attr{};
  const bool ok = cudaFuncGetAttributes(&attr, fn) == cudaSuccess &&
                  (attr.binaryVersion == 100 || attr.binaryVersion == 103);
  if (!ok) (void)cudaGetLastError();
  if (dev >= 0 && dev < 64) {
    cached[dev].store(ok ? int8_t(1) : int8_t(0), std::memory_order_release);
  }
  return ok;
}

#if INGINE_ARCH_TCGEN05

__device__ __forceinline__ uint32_t to_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ bool elect_one() {
  uint32_t pred = 0;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xffffffff;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}\n"
      : "=r"(pred));
  return pred != 0;
}

__device__ __forceinline__ void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// Required by PTX ISA 8.7+ to order asynchronous tcgen05.mma TMEM writes before cross-warp tcgen05.ld
// after a thread synchronization barrier (mbar_wait / __syncthreads).
__device__ __forceinline__ void fence_after_thread_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

// Required by PTX ISA 8.7+ to order tcgen05.ld TMEM reads before a thread synchronization barrier
// that precedes subsequent tcgen05.mma TMEM writes or tcgen05.dealloc.
__device__ __forceinline__ void fence_before_thread_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(to_smem_u32(mbar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
  const uint32_t addr = to_smem_u32(mbar);
  asm volatile(
      "{\n\t"
      ".reg .pred P1;\n\t"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
      "@!P1 bra LAB_WAIT;\n\t"
      "}\n"
      :: "r"(addr), "r"(phase) : "memory");
}

// Execute on one full warp (32 active lanes). ncols must be a power of 2 in [32, 512].
__device__ __forceinline__ void tmem_alloc(uint32_t* smem_dst, uint32_t ncols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               :: "r"(to_smem_u32(smem_dst)), "r"(ncols) : "memory");
}

__device__ __forceinline__ void tmem_relinquish_alloc_permit() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_dealloc(uint32_t base, uint32_t ncols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(base), "r"(ncols) : "memory");
}

// Single elected thread issues async copy of 32x16B scale atom from SMEM into 4 TMEM cols (multicast x4 warpgroups).
__device__ __forceinline__ void cp_sf_32x128b(uint32_t tmem_sf, uint64_t smem_desc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sf), "l"(smem_desc) : "memory");
}

// Single elected thread issues async dense FP8 E4M3 UMMA (K=32).
__device__ __forceinline__ void mma_f8f6f4(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b,
                                           uint32_t idesc, bool accum) {
  const uint32_t sc = accum ? 1u : 0u;
  const uint32_t z = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n\t"
      "}\n"
      :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(sc), "r"(z), "r"(z), "r"(z), "r"(z)
      : "memory");
}

// Single elected thread issues async dense BF16 UMMA (K=16).
__device__ __forceinline__ void mma_bf16(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b,
                                         uint32_t idesc, bool accum) {
  const uint32_t sc = accum ? 1u : 0u;
  const uint32_t z = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n\t"
      "}\n"
      :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(sc), "r"(z), "r"(z), "r"(z), "r"(z)
      : "memory");
}

// Single elected thread issues async block-scaled MXFP8 UMMA (K=32, UE8M0 scales in TMEM).
__device__ __forceinline__ void mma_mxfp8(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b,
                                          uint32_t idesc, uint32_t tmem_sfa, uint32_t tmem_sfb, bool accum) {
  const uint32_t sc = accum ? 1u : 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n\t"
      "}\n"
      :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(sc), "r"(tmem_sfa), "r"(tmem_sfb)
      : "memory");
}

// Single elected thread issues async block-scaled NVFP4 UMMA (K=64, UE4M3 per-16 scales in TMEM).
__device__ __forceinline__ void mma_nvfp4(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b,
                                          uint32_t idesc, uint32_t tmem_sfa, uint32_t tmem_sfb, bool accum) {
  const uint32_t sc = accum ? 1u : 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
#if (__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)
      "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n\t"
#else
      "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%5], [%6], p;\n\t"
#endif
      "}\n"
      :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(sc), "r"(tmem_sfa), "r"(tmem_sfb)
      : "memory");
}

// Single elected thread commits prior tcgen05 operations to an mbarrier.
__device__ __forceinline__ void commit(uint64_t* mbar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(to_smem_u32(mbar)) : "memory");
}

// Warp-level TMEM loads: 32 lanes read 4 or 8 consecutive FP32 columns from [tmem_src].
__device__ __forceinline__ void ld_32x32b_x4(float (&dst)[4], uint32_t tmem_src) {
  uint32_t r0, r1, r2, r3;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(tmem_src));
  dst[0] = __uint_as_float(r0);
  dst[1] = __uint_as_float(r1);
  dst[2] = __uint_as_float(r2);
  dst[3] = __uint_as_float(r3);
}

__device__ __forceinline__ void ld_32x32b_x8(float (&dst)[8], uint32_t tmem_src) {
  uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
      : "r"(tmem_src));
  dst[0] = __uint_as_float(r0);
  dst[1] = __uint_as_float(r1);
  dst[2] = __uint_as_float(r2);
  dst[3] = __uint_as_float(r3);
  dst[4] = __uint_as_float(r4);
  dst[5] = __uint_as_float(r5);
  dst[6] = __uint_as_float(r6);
  dst[7] = __uint_as_float(r7);
}

__device__ __forceinline__ void wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

#endif  // INGINE_ARCH_TCGEN05

}  // namespace ingine::kernels::tcgen05
