// Routed-expert kernels for Inkling-2-Mini decode: moe_up (W13 GEMV + softcapped SwiGLU) and moe_down
// (W2 GEMV + routing-weighted sum + post-MLP short conv). Contract: native/KERNELS.md, area `moe`.
//
// Design
// ------
// * Weights are streamed once per call in their checkpoint encoding and decoded in registers to exactly
//   the BF16 values `model.decode_experts` produces (NVFP4: bf16(fp32(code * e4m3_scale) * factor), with
//   code * scale exact in f16; MXFP8: bf16(fp8 * 2^(s-127)), exact). Products run on tensor cores
//   (mma.m16n8k16 bf16 -> fp32): A = 16 weight rows x 16 k, B = 16 k x 8 tokens, so M = 1..8 tokens cost
//   the same weight traffic and instruction count as M = 1 (tokens >= M are zero columns).
// * Work unit: a "chunk" is 32 consecutive columns of one row (NVFP4: 16 B codes + 2 B scales; MXFP8:
//   32 B codes + 1 B scale). A warp owns one 128-column group of a 16-row tile: lane (g = lane/4,
//   t = lane%4) loads chunk 4*group + t of rows g and g+8, so a quad reads 64 B (NVFP4) / 128 B (MXFP8)
//   contiguous per row with 16-byte vector loads that bypass L1. The k order inside an mma is permuted
//   (lane t owns columns 32c+4i..32c+4i+3 of mma i) and B, read with 16-byte loads from L1/L2-resident
//   activations, uses the same permutation, so fragments need no shuffles and no shared memory.
// * Latency hiding: one chunk pair per warp per step and many warps per SM. (Giving a warp several chunks
//   does not help: ptxas sinks the extra loads next to their uses, measured 64% vs 89% of DRAM bandwidth.)
// * Expert deduplication for M > 1: the slots (token, k) that select the same expert share one pass over
//   its weights; tokens that do not select it get zero B columns and their outputs are discarded.
// * moe_up: grid (144 tiles of 16 W13 rows = 8 gate/up pairs) x (M*8 slots); a block whose slot is not the
//   first occurrence of its expert exits at once. 18 warps cover the 18 column groups of K = 2304; their
//   accumulators are summed in a fixed order through shared memory, then gate/up are rounded to BF16 and
//   the activation written for every slot that selected the expert.
// * moe_down: grid of 144 tiles of 16 W2 rows (output channels). A block handles all experts of all tokens
//   for its channels, so the weighted expert sum, its BF16 rounding and the post-MLP conv (with the state
//   update) are fused without atomics, workspaces or extra launches. 18 warps = 2 experts x 9 column
//   groups of K = 1152 per round; the next round's weights and activations are loaded into registers
//   before the current round is computed (ptxas cannot sink them past the round's barriers), so a block
//   keeps 18 KB (NVFP4) / 36 KB (MXFP8) of weights in flight. Per round the 9 partial dots of each expert
//   are summed in a fixed order and rounded to BF16; the weighted sum runs in slot order k = 0..7.
//   (Measured alternatives that were slower at M = 1: one warp per expert with 9 chunk pairs per lane
//   (ptxas sinks the loads), 4-block clusters sharing the tile through DSMEM (2x slower), and L2 prefetch
//   of later rounds.) Only 144 blocks exist, so the ~2 us of prologue/epilogue latency is visible; with
//   pdl (below) the prologue and first weight loads overlap the tail of moe_up.
// * Optional programmatic dependent launch (pdl=True): moe_up waits for its predecessor before reading
//   anything, then lets dependents launch; moe_down reads idx, enumerates experts and issues its first
//   round of weight loads before griddepcontrol.wait, and reads act/wts/conv state only after it. This is
//   only valid when the kernel before moe_down cannot still be writing idx (true for moe_up, which
//   triggers after its own wait). Without pdl both are ordinary stream-ordered launches.
// * Deterministic (fixed reduction orders) and capturable: no allocation, no host sync, current stream;
//   M is a launch-shape parameter of the captured graph and all routing is read from device memory.
// Ported from engine/csrc/moe/moe.cu (kernel bodies unchanged; torch launchers -> raw pointers).
#include "kernels/moe/moe.h"

#include "kernels/common/l2.cuh"
#if defined(INGINE_BUILD_SM100_DECODE_MOE)
#include "kernels/dense/dense.cuh"
#include <atomic>
#endif
#include "kernels/common/nvfp4.cuh"
#include "kernels/common/residual_conv.cuh"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ingine::kernels::moe {
namespace {

constexpr int H = 2304;
constexpr int I = 1152;
constexpr int TOPK = 8;
constexpr int MAXM = 8;
constexpr int TILE = 16;                    // weight rows per block
constexpr int UP_WARPS = H / 128;           // 18: one column group of W13 per warp
constexpr int DOWN_PAR = 2;                 // experts per round
template <int K> constexpr int down_groups = (K + 127) / 128;
template <int K> constexpr int down_warps = down_groups<K> * DOWN_PAR;

// ------------------------------------------------------------------------------------------- loads

// Expert weights are read once per step: their L2 lines are filled evict-first (kernels/common/l2.cuh), so
// they stop evicting the activations, KV rings and the small kernels' evict-last constants.
constexpr l2::Evict WEIGHT_L2 = l2::Evict::first;

#if defined(INGINE_BUILD_SM100_DECODE_MOE)
#define MOE_RESTRICT
std::atomic<int> ld256_policy{-1};
struct WeightCodes {
    const uint8_t* data;
    bool wide;
    __device__ operator const uint8_t*() const { return data; }
};

WeightCodes weight_codes(const void* ptr) {
    int wide = ld256_policy.load(std::memory_order_relaxed);
    if (wide < 0) {
        const char* env = std::getenv("INGINE_SM100_MOE_LD256");
        const std::string_view value = env ? env : "";
        if (value.empty() || value == "auto" || value == "1") wide = 1;
        else if (value == "0") wide = 0;
        else throw std::invalid_argument("INGINE_SM100_MOE_LD256 must be auto, 1 or 0");
        ld256_policy.store(wide, std::memory_order_relaxed);
    }
    return {static_cast<const uint8_t*>(ptr), bool(wide)};
}
__device__ __forceinline__ bool wide_loads(WeightCodes w) { return w.wide; }
#else
#define MOE_RESTRICT __restrict__
using WeightCodes = const uint8_t*;
WeightCodes weight_codes(const void* p) { return static_cast<WeightCodes>(p); }
__device__ __forceinline__ bool wide_loads(WeightCodes) { return false; }
#endif

__device__ __forceinline__ uint4 ld_stream(const void* p, std::uint64_t pol) {
    uint4 v;
    if constexpr (l2::hinted<WEIGHT_L2>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}
__device__ __forceinline__ uint16_t ld_scale2(const void* p, std::uint64_t pol) {
    uint16_t v;
    if constexpr (l2::hinted<WEIGHT_L2>) asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    else asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint8_t ld_scale1(const void* p, std::uint64_t pol) {
    uint16_t v;
    if constexpr (l2::hinted<WEIGHT_L2>) asm volatile("ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    else asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(v) : "l"(p));
    return uint8_t(v);
}

// Inputs written by earlier kernels (x, act, idx, wts, conv_state) use coherent loads in volatile asm with a
// memory clobber: with programmatic dependent launch the producer may still be running when this kernel
// starts, so these loads must neither be non-coherent (.nc requires data read-only for the kernel's
// lifetime) nor be movable above griddepcontrol.wait (an __ldg is an invariant load the compiler may hoist).
__device__ __forceinline__ uint4 ld_dep(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}
__device__ __forceinline__ int ld_dep(const int* p) {
    int v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float ld_dep(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

// One 32-column chunk of one row in checkpoint encoding.
template <int FMT>
struct Chunk;
template <>
struct Chunk<0> {  // NVFP4: 32 E2M1 codes (even element in the low nibble) + 2 E4M3 block scales
    uint4 q;
    uint16_t s;
};
template <>
struct Chunk<1> {  // MXFP8: 32 E4M3 codes + 1 E8M0 block scale
    uint4 q0, q1;
    uint8_t s;
};

template <int FMT>
struct Layout {
    // bytes per row of codes / scales for a matrix with K columns
    static constexpr int code_bytes(int K) { return FMT == 0 ? K / 2 : K; }
    static constexpr int scale_bytes(int K) { return FMT == 0 ? K / 16 : (K + 31) / 32; }
};

template <int FMT>
__device__ __forceinline__ Chunk<FMT> load_chunk(const uint8_t* codes, const uint8_t* scales, int c, std::uint64_t pol) {
    Chunk<FMT> ch;
    if constexpr (FMT == 0) {
        ch.q = ld_stream(codes + 16 * c, pol);
        ch.s = ld_scale2(scales + 2 * c, pol);
    } else {
        ch.q0 = ld_stream(codes + 32 * c, pol);
        ch.q1 = ld_stream(codes + 32 * c + 16, pol);
        ch.s = ld_scale1(scales + c, pol);
    }
    return ch;
}

// ------------------------------------------------------------------------------------------ decode

using nvfp4::f16x2_from_e4m3x2;
using nvfp4::pack_bf16;
using nvfp4::mma_bf16;

__device__ __forceinline__ void decode(const Chunk<0>& ch, float factor, uint32_t (&o)[16]) {
    nvfp4::decode(ch.q, ch.s, factor, o);
}

__device__ __forceinline__ void decode(const Chunk<1>& ch, float /*factor*/, uint32_t (&o)[16]) {
    // E8M0 -> 2^(s-127); s = 0 is 2^-127 (fp32 subnormal), s = 255 would be NaN (never produced).
    const float sc = ch.s ? __uint_as_float(uint32_t(ch.s) << 23) : __uint_as_float(0x00400000u);
    const uint32_t words[8] = {ch.q0.x, ch.q0.y, ch.q0.z, ch.q0.w, ch.q1.x, ch.q1.y, ch.q1.z, ch.q1.w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t h2 = f16x2_from_e4m3x2(uint16_t(words[w] >> (16 * hh)));
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            o[2 * w + hh] = pack_bf16(v.x * sc, v.y * sc);  // exact: fp8 value times a power of two
        }
    }
}

// ------------------------------------------------------------------------------------------- mma

// One warp step: chunk c of rows g and g+8 of a 16-row tile, plus the lane's B column (token g) for the
// same 32 columns (zero if the token does not use this expert).
template <int FMT>
struct Frag {
    Chunk<FMT> r0, r1;
    uint32_t x[16];
    float factor;
};

// Weights: `codes`/`scales` point at row g of the tile (row g+8 is 8 rows further).
template <int FMT, int K, bool SingleRow = false>
__device__ __forceinline__ void load_w(Frag<FMT>& f, const uint8_t* codes, const uint8_t* scales, int c,
                                       float factor, std::uint64_t pol, bool wide) {
    constexpr int CB = Layout<FMT>::code_bytes(K), SB = Layout<FMT>::scale_bytes(K);
#if defined(INGINE_BUILD_SM100_DECODE_MOE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
    // Adjacent NVFP4 lanes consume 16 bytes each. One lane fetches both
    // pieces of row A and its partner both pieces of B, then they exchange
    // their inner halves. A short or unaligned pair uses the original loads.
    if constexpr (FMT == 0) {
        const int offset = (c & ~1) * 16;
        if (wide && offset + 32 <= CB && !(reinterpret_cast<uintptr_t>(codes + offset) & 31)) {
            const bool odd = c & 1;
            const auto v = dense::ld_global_256_nc_na<WEIGHT_L2, true>(codes + (odd && !SingleRow ? 8 * CB : 0) + offset, pol);
            if constexpr (SingleRow) {
                f.r0.q = odd ? v.hi : v.lo;
                f.r1 = {};
            } else {
                const auto rows = dense::unpack_mma_rows(v, 3u << (threadIdx.x & 30));
                f.r0.q = rows.lo;
                f.r1.q = rows.hi;
            }
            auto scales2 = [&](const uint8_t* p) {
                if constexpr (SB % 2 == 0) return ld_scale2(p, pol);
                else return uint16_t(ld_scale1(p, pol) | uint16_t(ld_scale1(p + 1, pol)) << 8);
            };
            f.r0.s = scales2(scales + 2 * c);
            if constexpr (!SingleRow) f.r1.s = scales2(scales + 8 * SB + 2 * c);
            f.factor = factor;
            return;
        }
    } else if (wide && 32 * c + 32 <= CB) {
        const auto a = dense::ld_global_256_nc_na<WEIGHT_L2>(codes + 32 * c, pol);
        f.r0 = {a.lo, a.hi, ld_scale1(scales + c, pol)};
        if constexpr (SingleRow) f.r1 = {};
        else {
            const auto b = dense::ld_global_256_nc_na<WEIGHT_L2>(codes + 8 * CB + 32 * c, pol);
            f.r1 = {b.lo, b.hi, ld_scale1(scales + 8 * SB + c, pol)};
        }
        f.factor = factor;
        return;
    }
#endif
    auto chunk = [&](const uint8_t* row, const uint8_t* scale) {
        if constexpr (K % 32 == 0) {
            return load_chunk<FMT>(row, scale, c, pol);
        } else {
            // A 144-channel NVFP4 row is 72 bytes. Odd rows and its final half chunk
            // only guarantee 8-byte code alignment and single-byte scale alignment.
            const bool upper = 32 * c + 16 < K;
            Chunk<FMT> ch{};
            if constexpr (FMT == 0) {
                const auto* words = reinterpret_cast<const uint2*>(row + c * 16);
                const uint2 lo = __ldg(words);
                const uint2 hi = upper ? __ldg(words + 1) : make_uint2(0, 0);
                ch.q = make_uint4(lo.x, lo.y, hi.x, hi.y);
                ch.s = ld_scale1(scale + 2 * c, pol);
                if (upper) ch.s |= uint16_t(ld_scale1(scale + 2 * c + 1, pol)) << 8;
            } else {
                ch.q0 = ld_stream(row + c * 32, pol);
                if (upper) ch.q1 = ld_stream(row + c * 32 + 16, pol);
                ch.s = ld_scale1(scale + c, pol);
            }
            return ch;
        }
    };
    f.r0 = chunk(codes, scales);
    if constexpr (SingleRow) f.r1 = {};
    else f.r1 = chunk(codes + 8 * CB, scales + 8 * SB);
    f.factor = factor;
}

// Activations: `xrow` is the lane's token activation row (K bf16) or nullptr (zero column).
template <int K, int FMT>
__device__ __forceinline__ void load_x(Frag<FMT>& f, const __nv_bfloat16* xrow, int c) {
    if (xrow) {
        const uint8_t* xp = reinterpret_cast<const uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = K % 32 == 0 || 32 * c + 8 * v < K ? ld_dep(xp + 16 * v) : make_uint4(0, 0, 0, 0);
            f.x[4 * v] = q.x, f.x[4 * v + 1] = q.y, f.x[4 * v + 2] = q.z, f.x[4 * v + 3] = q.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) f.x[v] = 0;
    }
}

// Programmatic dependent launch (no-ops when the kernel is launched without the PDL attribute).
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

template <int FMT>
__device__ __forceinline__ void mma_frag(const Frag<FMT>& f, float (&d)[4]) {
    uint32_t a[16], b[16];
    decode(f.r0, f.factor, a);
    decode(f.r1, f.factor, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) mma_bf16(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], f.x[2 * i], f.x[2 * i + 1]);
}

// Slots 0..63 (token * 8 + k) whose expert equals e, from a warp-wide view of idx (lo = idx[lane],
// hi = idx[lane + 32], -1 beyond M*8).
__device__ __forceinline__ uint64_t slot_mask(int e, int lo, int hi) {
    const uint32_t m0 = __ballot_sync(0xffffffffu, lo == e);
    const uint32_t m1 = __ballot_sync(0xffffffffu, hi == e);
    return uint64_t(m0) | (uint64_t(m1) << 32);
}

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// --------------------------------------------------------------------------------------- moe_up

template <int FMT>
__global__ void __launch_bounds__(UP_WARPS * 32)
moe_up_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ idx, WeightCodes MOE_RESTRICT w,
              const uint8_t* __restrict__ ws, const float* __restrict__ wfactor, int M, int intermediate,
              __nv_bfloat16* __restrict__ out) {
    constexpr int K = H;
    const int R = 2 * intermediate;
    constexpr int CB = Layout<FMT>::code_bytes(K), SB = Layout<FMT>::scale_bytes(K);
    __shared__ float red[UP_WARPS][32][4];
    __shared__ float tile_out[TILE][MAXM + 1];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x, slot = blockIdx.y;
    const int nslots = M * TOPK;
    pdl_wait();     // x and idx come from earlier kernels
    pdl_trigger();  // moe_down may launch once every block got here (it waits for us before reading act)
    const int lo = lane < nslots ? ld_dep(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
    const int e = ld_dep(idx + slot);
    const uint64_t mask = slot_mask(e, lo, hi);
    if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;  // an earlier slot owns this expert

    const size_t row = static_cast<size_t>(e) * R + tile * TILE + g;
    const bool on = g < M && ((mask >> (8 * g)) & 0xffu);
    Frag<FMT> f;
    load_w<FMT, K>(f, w + row * CB, ws + row * SB, 4 * warp + t, FMT == 0 ? wfactor[e] : 1.f,
                   l2::policy<WEIGHT_L2>(), wide_loads(w));
    load_x<K>(f, on ? x + static_cast<size_t>(g) * K : nullptr, 4 * warp + t);
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    mma_frag(f, d);

#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (threadIdx.x < 32) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ww = 0; ww < UP_WARPS; ++ww)
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
        tile_out[g][2 * t] = s[0];
        tile_out[g][2 * t + 1] = s[1];
        tile_out[g + 8][2 * t] = s[2];
        tile_out[g + 8][2 * t + 1] = s[3];
    }
    __syncthreads();
    if (threadIdx.x < TILE / 2 * MAXM) {
        const int p = threadIdx.x & 7, n = threadIdx.x >> 3;  // gate/up pair p, token n
        uint32_t kmask = n < M ? uint32_t(mask >> (8 * n)) & 0xffu : 0u;
        if (kmask) {
            const float gate = bf16_round(tile_out[2 * p][n]);
            const float up = bf16_round(tile_out[2 * p + 1][n]);
            const float a = tanhf(gate / 4.f) * 4.f * (1.f / (1.f + expf(-gate))) * (tanhf(up / 25.f) * 25.f);
            const __nv_bfloat16 ab = __float2bfloat16_rn(a);
            while (kmask) {
                const int k = __ffs(kmask) - 1;
                kmask &= kmask - 1;
                out[(static_cast<size_t>(n) * TOPK + k) * intermediate + tile * (TILE / 2) + p] = ab;
            }
        }
    }
}

// ------------------------------------------------------------------------------------- moe_down

template <int FMT, int K, bool Partial, int Rows = TILE>
__global__ void __launch_bounds__(down_warps<K> * 32)
moe_down_kernel(const __nv_bfloat16* __restrict__ act, const int* __restrict__ idx, const float* __restrict__ wts,
                WeightCodes MOE_RESTRICT w, const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                int M, const float* __restrict__ conv_w, float* __restrict__ conv_state, float* __restrict__ out,
                float* __restrict__ conv_hist, __nv_bfloat16* __restrict__ wire,
                float* __restrict__ expert_dots) {
    constexpr int R = H, DOWN_GROUPS = down_groups<K>, DOWN_WARPS = down_warps<K>;
    constexpr int CB = Layout<FMT>::code_bytes(K), SB = Layout<FMT>::scale_bytes(K);
    __shared__ float part[DOWN_WARPS][32][4];        // per-warp partial dots of the current round
    __shared__ float ybuf[TOPK * MAXM][Rows][MAXM];  // expert outputs [unique expert][row][token]
    __shared__ int uexp[TOPK * MAXM];                // unique experts in first-slot order
    __shared__ unsigned long long umask[TOPK * MAXM];  // slots selecting each unique expert
    __shared__ uint8_t slot_u[TOPK * MAXM];          // slot -> unique expert index
    __shared__ int nuniq;
    __shared__ float sbuf[MAXM][Rows];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = M * TOPK;

    if constexpr (Partial) pdl_wait();
    if (warp == 0) {
        // idx is read before pdl_wait on purpose: it was written by the router, which completed before
        // moe_up passed its own wait and triggered this launch.
        const int lo = lane < nslots ? ld_dep(idx + lane) : -1;
        const int hi = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
        uint64_t remaining = nslots == 64 ? ~0ull : ((1ull << nslots) - 1);
        int u = 0;
        for (; remaining; ++u) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xffffffffu, s < 32 ? lo : hi, s & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            remaining &= ~mask;
            if (lane == 0) uexp[u] = e, umask[u] = mask;
            if ((mask >> lane) & 1) slot_u[lane] = uint8_t(u);
            if ((mask >> (lane + 32)) & 1) slot_u[lane + 32] = uint8_t(u);
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();

    const int U = nuniq;
    const int p = warp / DOWN_GROUPS, c = 4 * (warp % DOWN_GROUPS) + t;
    auto xrow = [&](int u) -> const __nv_bfloat16* {
        const uint32_t kmask = g < M ? uint32_t(umask[u] >> (8 * g)) & 0xffu : 0u;
        return kmask ? act + (static_cast<size_t>(g) * TOPK + (__ffs(kmask) - 1)) * K : nullptr;
    };
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    // Lanes beyond the final weight chunk contribute zero to the warp MMA.
    const bool valid_chunk = c < (K + 31) / 32;
    auto load = [&](int u, Frag<FMT>& f) {
        if constexpr (K % 128 != 0) {
            if (!valid_chunk) {
                f = {};
                return;
            }
        }
        const int e = uexp[u];
        const size_t row = static_cast<size_t>(e) * R + tile * Rows + g;
        load_w<FMT, K, Rows == 8>(f, w + row * CB, ws + row * SB, c, FMT == 0 ? wfactor[e] : 1.f, wpol, wide_loads(w));
    };

    // The first round's weights do not depend on moe_up: fetch them before waiting for it (PDL).
    Frag<FMT> nxt;
    if (p < U) load(p, nxt);
    pdl_wait();
    if (p < U) load_x<K>(nxt, valid_chunk ? xrow(p) : nullptr, c);
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const Frag<FMT> cur = nxt;
        const int u = base + p;
        if (u + DOWN_PAR < U) load(u + DOWN_PAR, nxt), load_x<K>(nxt, valid_chunk ? xrow(u + DOWN_PAR) : nullptr, c);  // next round
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < U) mma_frag(cur, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < DOWN_PAR * 32 && base + (threadIdx.x >> 5) < U) {
            const int pp = threadIdx.x >> 5;
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < DOWN_GROUPS; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[pp * DOWN_GROUPS + j][lane][v];
            float(&y)[Rows][MAXM] = ybuf[base + pp];
            y[g][2 * t] = Partial ? s[0] : bf16_round(s[0]);
            y[g][2 * t + 1] = Partial ? s[1] : bf16_round(s[1]);
            if constexpr (Rows == TILE) {
                y[g + 8][2 * t] = Partial ? s[2] : bf16_round(s[2]);
                y[g + 8][2 * t + 1] = Partial ? s[3] : bf16_round(s[3]);
            }
        }
        __syncthreads();
    }
    pdl_trigger();  // only the short epilogue remains; dependents still wait for our completion

    for (int i = threadIdx.x; i < Rows * M; i += blockDim.x) {
        const int r = i % Rows, n = i / Rows;
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const int sl = n * TOPK + k;
            const float dot = ybuf[slot_u[sl]][r][n];
            if constexpr (Partial) {
                if (expert_dots) expert_dots[sl * H + tile * Rows + r] = dot;
            }
            s = __fadd_rn(s, __fmul_rn(ld_dep(wts + sl), dot));
        }
        if constexpr (Partial) {
            const int i = n * H + tile * Rows + r;
            if (out) out[i] = s;
            if (wire) wire[i] = __float2bfloat16_rn(s);
        } else {
            sbuf[n][r] = bf16_round(s);
        }
    }
    if constexpr (!Partial) {
        __syncthreads();

        if (threadIdx.x < Rows) {
            const int ch = tile * Rows + threadIdx.x;
            const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
            float ext[MAXM + 3];
            ext[0] = ld_dep(conv_state + ch);
            ext[1] = ld_dep(conv_state + H + ch);
            ext[2] = ld_dep(conv_state + 2 * H + ch);
#pragma unroll
            for (int m = 0; m < MAXM; ++m) ext[m + 3] = m < M ? sbuf[m][threadIdx.x] : 0.f;
#pragma unroll
            for (int m = 0; m < MAXM; ++m) {
                if (m < M) {
                    out[static_cast<size_t>(m) * H + ch] = residual_conv<true>(cw, ext + m);
                    if (conv_hist) conv_hist[static_cast<size_t>(m) * H + ch] = ext[m + 3];  // for rollback
                }
            }
#pragma unroll
            for (int j = 0; j < 3; ++j)
#pragma unroll
                for (int m = 1; m <= MAXM; ++m)  // constant indices keep ext[] in registers
                    if (m == M) conv_state[j * H + ch] = ext[m + j];
        }
    }
}

// Independent expert/tile work supplies more resident blocks than the
// 144-channel-tile kernel. Store only the selected token/expert pairs.
template <int FMT, int K>
__global__ void __launch_bounds__(down_groups<K> * 32)
moe_down_experts(const __nv_bfloat16* act, const int* idx, WeightCodes w, const uint8_t* ws,
                 const float* wfactor, int M, float* dots) {
    constexpr int Groups = down_groups<K>;
    constexpr int CB = Layout<FMT>::code_bytes(K), SB = Layout<FMT>::scale_bytes(K);
    __shared__ float part[Groups][32][4];
    __shared__ float tile[TILE][MAXM + 1];
    const int slot = blockIdx.y, tile_idx = blockIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane / 4, t = lane % 4;
    pdl_wait();
    const int nslots = M * TOPK;
    const int lo = lane < nslots ? ld_dep(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
    const int e = ld_dep(idx + slot);
    const uint64_t mask = slot_mask(e, lo, hi);
    if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;

    const int c = 4 * warp + t;
    const bool valid = c < (K + 31) / 32;
    const unsigned token_slots = g < M ? unsigned(mask >> (8 * g)) & 0xffu : 0u;
    const auto* x = token_slots && valid
        ? act + (g * TOPK + __ffs(token_slots) - 1) * K : nullptr;
    const size_t row = static_cast<size_t>(e) * H + tile_idx * TILE + g;
    Frag<FMT> f{};
    if (valid)
        load_w<FMT, K>(f, w + row * CB, ws + row * SB, c, FMT == 0 ? wfactor[e] : 1.f,
                       l2::policy<WEIGHT_L2>(), wide_loads(w));
    load_x<K>(f, x, c);
    float d[4]{};
    mma_frag(f, d);
#pragma unroll
    for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        float sum[4]{};
#pragma unroll
        for (int j = 0; j < Groups; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) sum[v] += part[j][lane][v];
        tile[g][2 * t] = sum[0];
        tile[g][2 * t + 1] = sum[1];
        tile[g + 8][2 * t] = sum[2];
        tile[g + 8][2 * t + 1] = sum[3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < M * TILE; i += blockDim.x) {
        const int n = i / TILE, r = i % TILE;
        unsigned slots = unsigned(mask >> (8 * n)) & 0xffu;
        while (slots) {
            const int k = __ffs(slots) - 1;
            slots &= slots - 1;
            dots[(n * TOPK + k) * H + tile_idx * TILE + r] = tile[r][n];
        }
    }
}

// Wide verification keeps one packed weight fragment live across two 8-token MMAs.
constexpr int WideM = 16;
struct Mask128 {
    uint64_t lo, hi;

    __device__ int first() const { return lo ? __ffsll(static_cast<long long>(lo)) - 1 : hi ? 63 + __ffsll(static_cast<long long>(hi)) : -1; }
    __device__ unsigned row(int token) const {
        return unsigned((token < 8 ? lo : hi) >> (8 * (token & 7))) & 0xffu;
    }
};
static_assert(sizeof(Mask128) == 16);

struct SlotIndices {
    int by_lane[4];

    __device__ explicit SlotIndices(const int* idx, int count, int lane) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int slot = lane + 32 * i;
            by_lane[i] = slot < count ? ld_dep(idx + slot) : -1;
        }
    }

    __device__ Mask128 mask(int expert) const {
        const auto a = __ballot_sync(0xffffffffu, by_lane[0] == expert);
        const auto b = __ballot_sync(0xffffffffu, by_lane[1] == expert);
        const auto c = __ballot_sync(0xffffffffu, by_lane[2] == expert);
        const auto d = __ballot_sync(0xffffffffu, by_lane[3] == expert);
        return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
    }

    __device__ int expert_at(int slot) const {
        const int e = slot < 64 ? (slot < 32 ? by_lane[0] : by_lane[1])
                                : (slot < 96 ? by_lane[2] : by_lane[3]);
        return __shfl_sync(0xffffffffu, e, slot & 31);
    }
};

template <int FMT, int K, int Groups, bool Up, bool Round>
__device__ __forceinline__ void wide_tile(
    Frag<FMT>& f, Mask128 mask, int c, const __nv_bfloat16* x,
    float (&part)[Groups][32][4], float (&tile)[WideM][TILE]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int n = half * 8 + g;
        const unsigned slots = mask.row(n);
        const auto* row = slots && c < (K + 31) / 32
            ? x + size_t(Up ? n : n * TOPK + __ffs(slots) - 1) * K : nullptr;
        load_x<K>(f, row, c);
        float d[4]{};
        mma_frag(f, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
        __syncthreads();
        if (warp == 0) {
            float sum[4]{};
#pragma unroll
            for (int j = 0; j < Groups; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) sum[v] += part[j][lane][v];
            tile[half * 8 + 2 * t][g] = Round ? bf16_round(sum[0]) : sum[0];
            tile[half * 8 + 2 * t + 1][g] = Round ? bf16_round(sum[1]) : sum[1];
            tile[half * 8 + 2 * t][g + 8] = Round ? bf16_round(sum[2]) : sum[2];
            tile[half * 8 + 2 * t + 1][g + 8] = Round ? bf16_round(sum[3]) : sum[3];
        }
        __syncthreads();
    }
}

template <int FMT, int K, int Rows = TILE>
__device__ __forceinline__ void wide_weights(Frag<FMT>& f, int expert, int tile, int rows, int c,
                                              WeightCodes w, const uint8_t* ws, const float* factor) {
    constexpr int CB = Layout<FMT>::code_bytes(K), SB = Layout<FMT>::scale_bytes(K);
    const int g = (threadIdx.x & 31) >> 2;
    const size_t row = size_t(expert) * rows + tile * Rows + g;
    if (c < (K + 31) / 32)
        load_w<FMT, K, Rows == 8>(f, w + row * CB, ws + row * SB, c, FMT == 0 ? factor[expert] : 1.f,
                       l2::policy<WEIGHT_L2>(), wide_loads(w));
}

template <int FMT, int K, bool Up>
__global__ void __launch_bounds__(down_groups<K> * 32)
moe_wide_experts(const __nv_bfloat16* x, const int* idx, WeightCodes w, const uint8_t* ws,
                 const float* factor, int M, int rows, __nv_bfloat16* act, float* dots) {
    __shared__ float part[down_groups<K>][32][4];
    __shared__ float tile[WideM][TILE];
    const int tid = threadIdx.x;
    const int slot = blockIdx.y, tile_id = blockIdx.x;
    pdl_wait();
    if constexpr (Up) pdl_trigger();
    const SlotIndices indices(idx, M * TOPK, tid & 31);
    const int expert = ld_dep(idx + slot);
    const Mask128 mask = indices.mask(expert);
    if (mask.first() != slot) return;

    const int c = 4 * (tid >> 5) + (tid & 3);
    Frag<FMT> frag{};
    wide_weights<FMT, K>(frag, expert, tile_id, rows, c, w, ws, factor);
    wide_tile<FMT, K, down_groups<K>, Up, false>(frag, mask, c, x, part, tile);

    constexpr int Channels = Up ? TILE / 2 : TILE;
    for (int i = tid; i < M * Channels; i += blockDim.x) {
        const int n = i / Channels, r = i % Channels;
        unsigned slots = mask.row(n);
        if (!slots) continue;
        if constexpr (Up) {
            const float gate = bf16_round(tile[n][2 * r]);
            const float up = bf16_round(tile[n][2 * r + 1]);
            const float a = tanhf(gate / 4.f) * 4.f * (1.f / (1.f + expf(-gate))) * (tanhf(up / 25.f) * 25.f);
            const auto value = __float2bfloat16_rn(a);
            while (slots) {
                const int k = __ffs(slots) - 1;
                slots &= slots - 1;
                act[(size_t(n) * TOPK + k) * (rows / 2) + tile_id * Channels + r] = value;
            }
        } else {
            while (slots) {
                const int k = __ffs(slots) - 1;
                slots &= slots - 1;
                dots[(n * TOPK + k) * H + tile_id * TILE + r] = tile[n][r];
            }
        }
    }
}

#if defined(INGINE_BUILD_SM100_DECODE_MOE)
// Each warp owns up to two of the original K partitions. Both compressed
// fragments are in flight before the first MMA. Keep the two partial sums in
// their original shared-memory positions to preserve the reduction bit order.
template <int K> constexpr int pipeline_warps = (down_groups<K> + 1) / 2;
template <int FMT, int K, bool Up, int TileRows = TILE>
__global__ void __launch_bounds__(pipeline_warps<K> * 32) moe_expert_pipeline(
    const __nv_bfloat16* x, const int* idx, WeightCodes w, const uint8_t* ws,
    const float* factor, int M, int rows, __nv_bfloat16* out, float* dots) {
    constexpr int Groups = down_groups<K>, Warps = pipeline_warps<K>, Channels = Up ? TileRows / 2 : TileRows;
    __shared__ float part[Groups][32][4], tile[TILE][8];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, pair = lane % 4;
    const int slot = blockIdx.y, tile_id = blockIdx.x;
    pdl_wait();
    if constexpr (Up) pdl_trigger();
    const SlotIndices indices(idx, M * TOPK, lane);
    const int expert = ld_dep(idx + slot);
    const auto mask = indices.mask(expert);
    if (mask.first() != slot) return;
    const int c = warp * 4 + pair;
    const int c1 = c + 4 * Warps;
    Frag<FMT> cur{}, next{};
    wide_weights<FMT, K, TileRows>(cur, expert, tile_id, rows, c, w, ws, factor);
    if constexpr (Groups > 1)
        wide_weights<FMT, K, TileRows>(next, expert, tile_id, rows, c1, w, ws, factor);
    for (int base = 0; base < M; base += 8) {
        const int n = base + r;
        const unsigned slots = mask.row(n);
        const auto* row = slots ? x + size_t(Up ? n : n * TOPK + __ffs(slots) - 1) * K : nullptr;
        load_x<K>(cur, c < (K + 31) / 32 ? row : nullptr, c);
        if constexpr (Groups > 1)
            load_x<K>(next, c1 < (K + 31) / 32 ? row : nullptr, c1);
        float lo[4]{};
        mma_frag(cur, lo);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[warp][lane][v] = lo[v];
        if constexpr (Groups > 1) {
            if (warp + Warps < Groups) {
                float hi[4]{};
                mma_frag(next, hi);
#pragma unroll
                for (int v = 0; v < 4; ++v) part[warp + Warps][lane][v] = hi[v];
            }
        }
        __syncthreads();
        if (warp == 0) {
            float sum[4]{};
#pragma unroll
            for (int k = 0; k < Groups; ++k)
#pragma unroll
                for (int v = 0; v < 4; ++v) sum[v] += part[k][lane][v];
            tile[r][2 * pair] = sum[0];
            tile[r][2 * pair + 1] = sum[1];
            tile[r + 8][2 * pair] = sum[2];
            tile[r + 8][2 * pair + 1] = sum[3];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 8 * Channels; i += blockDim.x) {
            const int token = i / Channels, ch = i % Channels;
            unsigned hits = mask.row(base + token);
            if (!hits) continue;
            float value;
            if constexpr (Up) {
                const float g = bf16_round(tile[2 * ch][token]), u = bf16_round(tile[2 * ch + 1][token]);
                value = tanhf(g / 4.f) * 4.f * (1.f / (1.f + expf(-g))) * (tanhf(u / 25.f) * 25.f);
            } else value = tile[ch][token];
            while (hits) {
                const int sl = (base + token) * TOPK + __ffs(hits) - 1;
                hits &= hits - 1;
                if constexpr (Up) out[size_t(sl) * (rows / 2) + tile_id * Channels + ch] = __float2bfloat16_rn(value);
                else dots[size_t(sl) * H + tile_id * Channels + ch] = value;
            }
        }
        __syncthreads();
    }
}
#endif

template <int FMT, int K, bool Partial, int Rows = TILE>
#if defined(INGINE_BUILD_SM100_DECODE_MOE)
__global__ void __launch_bounds__(down_groups<K> * 32, 1)
#else
__global__ void __launch_bounds__(down_groups<K> * 32)
#endif
moe_down_wide(const __nv_bfloat16* act, const int* idx, const float* wts,
              WeightCodes w, const uint8_t* ws, const float* factor,
              int M, const float* conv_w, float* conv_state, float* out, float* hist,
              __nv_bfloat16* wire, float* dots) {
    __shared__ float part[down_groups<K>][32][4];
    __shared__ float tile[WideM][TILE], sbuf[WideM][Rows];
    __shared__ Mask128 masks[WideM * TOPK];
    __shared__ int experts[WideM * TOPK], count;
    __shared__ float weights[WideM * TOPK];
    const int tid = threadIdx.x, tile_id = blockIdx.x;
    const int c = 4 * (tid >> 5) + (tid & 3);
    pdl_wait();
    if (tid < 32) {
        const SlotIndices indices(idx, M * TOPK, tid);
        const int high = (M - 8) * TOPK;
        Mask128 remaining{~uint64_t{0}, ~uint64_t{0} >> (64 - high)};
        int u = 0;
        for (int slot = remaining.first(); slot >= 0; slot = remaining.first()) {
            const int e = indices.expert_at(slot);
            const Mask128 mask = indices.mask(e);
            remaining.lo &= ~mask.lo;
            remaining.hi &= ~mask.hi;
            if (tid == 0) {
                masks[u] = mask;
                experts[u] = e;
            }
            ++u;
        }
        if (tid == 0) count = u;
    }
    for (int i = tid; i < M * TOPK; i += blockDim.x) weights[i] = ld_dep(wts + i);
    for (int i = tid; i < M * Rows; i += blockDim.x) sbuf[i / Rows][i % Rows] = 0.f;
    __syncthreads();

#if defined(INGINE_BUILD_SM100_DECODE_MOE)
    Frag<FMT> next{};
    wide_weights<FMT, K, Rows>(next, experts[0], tile_id, H, c, w, ws, factor);
#endif
    for (int u = 0; u < count; ++u) {
        const auto mask = masks[u];
        Frag<FMT> frag{};
#if defined(INGINE_BUILD_SM100_DECODE_MOE)
        frag = next;
        if (u + 1 < count) wide_weights<FMT, K, Rows>(next, experts[u + 1], tile_id, H, c, w, ws, factor);
#else
        wide_weights<FMT, K, Rows>(frag, experts[u], tile_id, H, c, w, ws, factor);
#endif
        wide_tile<FMT, K, down_groups<K>, false, !Partial>(frag, mask, c, act, part, tile);
        for (int i = tid; i < M * Rows; i += blockDim.x) {
            const int n = i / Rows, r = i % Rows;
            unsigned slots = mask.row(n);
            if (!slots) continue;
            const float dot = tile[n][r];
            float sum = sbuf[n][r];
            while (slots) {
                const int slot = n * TOPK + __ffs(slots) - 1;
                slots &= slots - 1;
                if constexpr (Partial) {
                    if (dots) dots[slot * H + tile_id * Rows + r] = dot;
                }
                sum = __fadd_rn(sum, __fmul_rn(weights[slot], dot));
            }
            sbuf[n][r] = sum;
        }
        __syncthreads();
    }
    pdl_trigger();
    if constexpr (Partial) {
        for (int i = tid; i < M * Rows; i += blockDim.x) {
            const int n = i / Rows, r = i % Rows, dst = n * H + tile_id * Rows + r;
            if (out) out[dst] = sbuf[n][r];
            if (wire) wire[dst] = __float2bfloat16_rn(sbuf[n][r]);
        }
    } else if (tid < Rows) {
        const int ch = tile_id * Rows + tid;
        const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
        // Keep the four-tap window in scalar registers as each token becomes current.
        float a = ld_dep(conv_state + ch), b = ld_dep(conv_state + H + ch);
        float d = ld_dep(conv_state + 2 * H + ch);
        for (int n = 0; n < M; ++n) {
            const float value = bf16_round(sbuf[n][tid]);
            const float ext[4] = {a, b, d, value};
            out[size_t(n) * H + ch] = residual_conv<true>(cw, ext);
            if (hist) hist[size_t(n) * H + ch] = value;
            a = b;
            b = d;
            d = value;
        }
        conv_state[ch] = a;
        conv_state[H + ch] = b;
        conv_state[2 * H + ch] = d;
    }
}

#if defined(INGINE_BUILD_SM100_DECODE_MOE)
// Each warp reduces one token across 32 adjacent channels. Keep the rounded
// inputs in shared memory so every token sees the original three state rows.
template <bool Wide>
__global__ void moe_down_combine_conv(const float* dots, const int* idx, const float* wts, int M,
                                      const float* conv_w, float* state, float* out, float* hist) {
    constexpr int lanes = 32;
    const int tid = threadIdx.x, lane = tid % lanes, warp = tid / lanes;
    const int ch = blockIdx.x * lanes + lane;
    __shared__ float window[WideM + 3][lanes];
    __shared__ int order[WideM * TOPK];
    pdl_wait();
    pdl_trigger();
    if constexpr (Wide) {
        // moe_down_wide visits experts in order of first appearance across the batch.
        __shared__ int experts[WideM * TOPK];
        const int slots = M * TOPK;
        const int expert = tid < slots ? ld_dep(idx + tid) : -1;
        experts[tid] = expert;
        __syncthreads();
        int first = 0;
        while (first < tid && experts[first] != expert) ++first;
        int rank = 0;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const int other = __shfl_sync(0xffffffffu, first, k, TOPK);
            rank += other < first || (other == first && k < tid % TOPK);
        }
        order[tid / TOPK * TOPK + rank] = tid;
        __syncthreads();
    }
    if (warp < 3) window[warp][lane] = ld_dep(state + warp * H + ch);
    for (int t = warp; t < M; t += 4) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const int sl = Wide ? order[t * TOPK + k] : t * TOPK + k;
            const float dot = bf16_round(ld_dep(dots + sl * H + ch));
            sum = __fadd_rn(sum, __fmul_rn(ld_dep(wts + sl), dot));
        }
        window[t + 3][lane] = bf16_round(sum);
    }
    __syncthreads();
    const float4 cw = reinterpret_cast<const float4*>(conv_w)[ch];
    for (int t = warp; t < M; t += 4) {
        const float ext[4] = {window[t][lane], window[t + 1][lane], window[t + 2][lane], window[t + 3][lane]};
        out[t * H + ch] = residual_conv<true>(cw, ext);
        if (hist) hist[t * H + ch] = ext[3];
    }
    if (warp < 3) state[warp * H + ch] = window[M + warp][lane];
}
#endif

__global__ void moe_down_combine(const float4* dots, const float* wts, float4* fp32, __nv_bfloat16* bf16) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H / 4) return;
    const int n = blockIdx.y;
    float4 sum{};
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const int slot = n * TOPK + k;
        const auto v = dots[slot * (H / 4) + c];
        const float weight = wts[slot];
        sum.x = __fadd_rn(sum.x, __fmul_rn(v.x, weight));
        sum.y = __fadd_rn(sum.y, __fmul_rn(v.y, weight));
        sum.z = __fadd_rn(sum.z, __fmul_rn(v.z, weight));
        sum.w = __fadd_rn(sum.w, __fmul_rn(v.w, weight));
    }
    const int i = n * (H / 4) + c;
    if (fp32) fp32[i] = sum;
    if (bf16) {
        auto* dst = reinterpret_cast<uint2*>(bf16);
        dst[i] = make_uint2(pack_bf16(sum.x, sum.y), pack_bf16(sum.z, sum.w));
    }
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("moe: ") + what);
}

// Launch on `stream`; with pdl the kernel may start before its predecessor finishes
// (programmatic dependent launch, captured as a programmatic edge in CUDA graphs).
template <typename... Params, typename... Args>
void launch(void (*kernel)(Params...), dim3 grid, int threads, bool pdl, cudaStream_t stream, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...));
}

template <int K, bool Partial>
void launch_fused_down(bool nv, int M, bool pdl, cudaStream_t stream, const __nv_bfloat16* act,
                       const int* idx, const float* weights, WeightCodes codes, const void* scales,
                       const float* factor, const float* conv_w, float* state, float* out,
                       float* hist, __nv_bfloat16* wire, float* dots) {
    auto issue = [&]<int Rows>() {
        const auto kernel = M > MAXM
            ? (nv ? moe_down_wide<0, K, Partial, Rows> : moe_down_wide<1, K, Partial, Rows>)
            : (nv ? moe_down_kernel<0, K, Partial, Rows> : moe_down_kernel<1, K, Partial, Rows>);
        const int warps = M > MAXM ? down_groups<K> : down_warps<K>;
        launch(kernel, dim3(H / Rows), warps * 32, pdl, stream, act, idx, weights, codes,
               static_cast<const uint8_t*>(scales), nv ? factor : nullptr, M, conv_w, state, out, hist, wire, dots);
    };
#if defined(INGINE_BUILD_SM100_DECODE_MOE)
    // 288 independent output tiles on 148 SMs, including single-token decode
    // without an expert-dot workspace. Each CTA reads only its eight rows.
    if (codes.wide) return issue.template operator()<8>();
#endif
    issue.template operator()<TILE>();
}

}  // namespace

#if defined(INGINE_BUILD_SM100_DECODE_MOE)
void sm100::reload_load_policy() { ld256_policy.store(-1, std::memory_order_relaxed); }
#endif

void moe_up(const __nv_bfloat16* x, int M, const int* idx, const void* w13, const void* w13_scale,
            const float* w13_factor, Format fmt, __nv_bfloat16* out, bool pdl, cudaStream_t stream, int intermediate) {
    require(M >= 1 && M <= WideM, "M must be in 1..16");
    require(x && idx && w13 && w13_scale && out, "moe_up: null argument");
    require(fmt == Format::MXFP8 || w13_factor, "NVFP4 experts need a factor tensor");
    const bool nv = fmt == Format::NVFP4;
    require(intermediate > 0 && intermediate <= I && intermediate % 8 == 0, "moe_up: invalid width");
#if defined(INGINE_BUILD_SM100_DECODE_MOE)
    if (sm100::enabled()) {
        sm100::run(sm100::Mode::Up, fmt,
                   {x, idx, static_cast<const uint8_t*>(w13), static_cast<const uint8_t*>(w13_scale),
                    w13_factor, M, intermediate, out}, pdl, stream);
        return;
    }
#endif
    const dim3 grid(2 * intermediate / TILE, M * TOPK);
#if defined(INGINE_BUILD_SM100_DECODE_MOE)
    const auto codes = weight_codes(w13);
    if (codes.wide) {
        auto issue = [&]<int Rows>() {
            launch(nv ? moe_expert_pipeline<0, H, true, Rows> : moe_expert_pipeline<1, H, true, Rows>,
                   dim3(2 * intermediate / Rows, M * TOPK), pipeline_warps<H> * 32, pdl, stream,
                   x, idx, codes, static_cast<const uint8_t*>(w13_scale), w13_factor, M, 2 * intermediate, out, nullptr);
        };
        // At M=1 the 128- and 144-wide shards launch only 128 or 144 CTAs
        // with a 16-row tile. An eight-row tile fills a second wave on B200.
        if (M == 1 && intermediate <= 144) return issue.template operator()<8>();
        return issue.template operator()<TILE>();
    }
#endif
    if (M > MAXM) {
        launch(nv ? moe_wide_experts<0, H, true> : moe_wide_experts<1, H, true>, grid, UP_WARPS * 32,
               pdl, stream, x, idx, weight_codes(w13), static_cast<const uint8_t*>(w13_scale),
               nv ? w13_factor : nullptr, M, 2 * intermediate, out, nullptr);
        return;
    }
    launch(nv ? moe_up_kernel<0> : moe_up_kernel<1>, grid, UP_WARPS * 32, pdl, stream, x, idx,
           weight_codes(w13), static_cast<const uint8_t*>(w13_scale), nv ? w13_factor : nullptr, M,
           intermediate, out);
}

void moe_down(const __nv_bfloat16* act, int M, const int* idx, const float* wts, const void* w2,
              const void* w2_scale, const float* w2_factor, Format fmt, const float* conv_w, float* conv_state,
              float* out, float* conv_hist, bool pdl, cudaStream_t stream, float* workspace) {
    require(M >= 1 && M <= WideM, "M must be in 1..16");
    require(act && idx && wts && w2 && w2_scale && conv_w && conv_state && out, "moe_down: null argument");
    require(fmt == Format::MXFP8 || w2_factor, "NVFP4 experts need a factor tensor");
    const bool nv = fmt == Format::NVFP4;
#if defined(INGINE_BUILD_SM100_DECODE_MOE)
    const bool native = workspace && sm100::enabled();
    if (workspace && (native || weight_codes(w2).wide)) {
        if (native) {
            sm100::run(sm100::Mode::Dots, fmt,
                       {act, idx, static_cast<const uint8_t*>(w2), static_cast<const uint8_t*>(w2_scale),
                        w2_factor, M, I, nullptr, workspace}, pdl, stream);
        } else {
            // 144 fused CTAs leave four B200 SMs idle and cannot hide HBM
            // latency. Split along routed experts, preserving every K reduction.
            const dim3 grid(H / TILE, M * TOPK);
            const auto* scales = static_cast<const uint8_t*>(w2_scale);
            launch(nv ? moe_expert_pipeline<0, I, false> : moe_expert_pipeline<1, I, false>, grid,
                   pipeline_warps<I> * 32, pdl, stream, act, idx, weight_codes(w2), scales, w2_factor,
                   M, H, nullptr, workspace);
        }
        launch(M > MAXM ? moe_down_combine_conv<true> : moe_down_combine_conv<false>, dim3(H / 32),
               128, pdl, stream, workspace, idx, wts, M, conv_w, conv_state, out, conv_hist);
        return;
    }
#endif
    launch_fused_down<I, false>(nv, M, pdl, stream, act, idx, wts, weight_codes(w2), w2_scale, w2_factor,
                                conv_w, conv_state, out, conv_hist, nullptr, nullptr);
}

void moe_down_partial(const __nv_bfloat16* act, int M, const int* idx, const float* wts, const void* w2,
                      const void* w2_scale, const float* w2_factor, Format fmt, int intermediate,
                      __nv_bfloat16* out_bf16, float* out_f32, float* expert_dots,
                      bool pdl, cudaStream_t stream, float* workspace) {
    require(M >= 1 && M <= WideM, "M must be in 1..16");
    require(act && idx && wts && w2 && w2_scale && (out_bf16 || out_f32 || expert_dots), "moe_down_partial: null argument");
    require(fmt == Format::MXFP8 || w2_factor, "NVFP4 experts need a factor tensor");
    const bool nv = fmt == Format::NVFP4;
#if defined(INGINE_BUILD_SM100_DECODE_MOE)
    const bool native = sm100::enabled();
    const bool split_narrow = M <= MAXM && weight_codes(w2).wide;
#else
    constexpr bool native = false, split_narrow = false;
#endif
    auto go = [&]<int K>() {
        if (workspace && (native || split_narrow || (K != I && M >= 2))) {
            auto* dots = expert_dots ? expert_dots : workspace;
#if defined(INGINE_BUILD_SM100_DECODE_MOE)
            if (native) {
                sm100::run(sm100::Mode::Dots, fmt,
                           {act, idx, static_cast<const uint8_t*>(w2), static_cast<const uint8_t*>(w2_scale),
                            w2_factor, M, K, nullptr, dots}, pdl, stream);
            } else if (weight_codes(w2).wide) {
                launch(nv ? moe_expert_pipeline<0, K, false> : moe_expert_pipeline<1, K, false>,
                       dim3(H / TILE, M * TOPK), pipeline_warps<K> * 32, pdl, stream, act, idx,
                       weight_codes(w2), static_cast<const uint8_t*>(w2_scale), w2_factor, M, H, nullptr, dots);
            } else
#endif
            if (M > MAXM) {
                launch(nv ? moe_wide_experts<0, K, false> : moe_wide_experts<1, K, false>,
                       dim3(H / TILE, M * TOPK), down_groups<K> * 32, pdl, stream, act, idx,
                       weight_codes(w2), static_cast<const uint8_t*>(w2_scale),
                       nv ? w2_factor : nullptr, M, H, nullptr, dots);
            } else {
                launch(nv ? moe_down_experts<0, K> : moe_down_experts<1, K>, dim3(H / TILE, M * TOPK),
                       down_groups<K> * 32, pdl, stream, act, idx, weight_codes(w2),
                       static_cast<const uint8_t*>(w2_scale), nv ? w2_factor : nullptr, M, dots);
            }
            if (out_f32 || out_bf16) {
                constexpr int threads = 128;
                moe_down_combine<<<dim3((H / 4 + threads - 1) / threads, M), threads, 0, stream>>>(
                    reinterpret_cast<const float4*>(dots), wts, reinterpret_cast<float4*>(out_f32), out_bf16);
                CUDA_CHECK(cudaGetLastError());
            }
            return;
        }
#if defined(INGINE_BUILD_SM100_DECODE_MOE)
        if (native) {
            sm100::run(sm100::Mode::Partial, fmt,
                       {act, idx, static_cast<const uint8_t*>(w2), static_cast<const uint8_t*>(w2_scale),
                        w2_factor, M, K, out_bf16, expert_dots, wts, out_f32}, pdl, stream);
            return;
        }
#endif
        launch_fused_down<K, true>(nv, M, pdl, stream, act, idx, wts, weight_codes(w2), w2_scale, w2_factor,
                                   nullptr, nullptr, out_f32, nullptr, out_bf16, expert_dots);
    };
    if (intermediate == I / 2) go.operator()<I / 2>();
    else if (intermediate == I) go.operator()<I>();
    else if (intermediate == 288) go.operator()<288>();
    else if (intermediate == 160) go.operator()<160>();
    else if (intermediate == 144) go.operator()<144>();
    else if (intermediate == 128) go.operator()<128>();
    else require(false, "moe_down_partial: unsupported intermediate width");
}

}  // namespace ingine::kernels::moe
