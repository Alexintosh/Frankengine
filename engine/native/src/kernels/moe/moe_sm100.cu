// Native block-scaled decode. Eight token rows occupy A and 32 checkpoint rows occupy B.
// A has zero stride between groups of eight rows. Only the first eight accumulator lanes
// are consumed. This avoids allocating 128 physical A rows for the 128x32 instruction.
#include "kernels/moe/moe.h"
#include "kernels/common/tcgen05.cuh"
#include "kernels/prefill/common.cuh"
#include "core/device.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace ingine::kernels::moe::sm100 {
namespace {
constexpr int H = 2304, Top = 8, Rows = 32, Tokens = 8, Threads = 128, Stages = 3;

struct Control {
    uint64_t barrier[Stages];
    uint32_t tmem;
    int expert[Top * Tokens];
    unsigned slots[Tokens];
    int order[Top * Tokens];
    float factor[Tokens];
    float tile[Tokens][Rows];
};

template <bool NV>
struct alignas(1024) Stage {
    static constexpr int Step = NV ? 256 : 128;
    static constexpr int Atoms = NV ? 4 : 1;
    uint8_t a[Tokens * 128], b[Rows * 128];
    uint8_t sfa[Atoms][512], sfb[Atoms][512];
};
static_assert(Stages * sizeof(Stage<true>) + sizeof(Control) < 32768);

#if INGINE_ARCH_TCGEN05
template <bool Up>
__device__ __forceinline__ int input_row(const Control& ctl, int t) {
    const int token = blockIdx.z * Tokens + t;
    return Up ? token : token * Top + __ffs(ctl.slots[t]) - 1;
}

// A row factor keeps the entire BF16 activation range available to UE4M3 block scales.
template <bool Up>
__device__ void row_factors(Control& ctl, const Args& g, int k) {
    const int lane = threadIdx.x % 32;
    for (int t = threadIdx.x / 32; t < Tokens; t += Threads / 32) {
        float peak = 0.f;
        if (ctl.slots[t]) {
            const auto* x = g.x + size_t(input_row<Up>(ctl, t)) * k;
            for (int i = lane; i < k; i += 32) peak = fmaxf(peak, fabsf(__bfloat162float(x[i])));
        }
        peak = prefill::warp_max(peak);
        if (!lane) ctl.factor[t] = peak > 0.f ? peak / (448.f * 6.f) : 1.f;
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t pack_fp4(const float (&x)[8]) {
    uint32_t out;
    asm("{ .reg .b8 a,b,c,d; "
        "cvt.rn.satfinite.e2m1x2.f32 a, %2, %1; cvt.rn.satfinite.e2m1x2.f32 b, %4, %3; "
        "cvt.rn.satfinite.e2m1x2.f32 c, %6, %5; cvt.rn.satfinite.e2m1x2.f32 d, %8, %7; "
        "mov.b32 %0, {a,b,c,d}; }"
        : "=r"(out) : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]), "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]));
    return out;
}

template <bool NV, bool Up>
__device__ __forceinline__ void stage_inputs(Stage<NV>& s, const Args& g, const Control& ctl,
                                            int e, int rows, int k, int step) {
    using S = Stage<NV>;
    const int tid = threadIdx.x, base = blockIdx.x * Rows;
    const int stride = NV ? k / 2 : k, sfstride = NV ? k / 16 : (k + 31) / 32;
    const size_t first = size_t(e) * rows + base;
    for (int i = tid; i < Rows * 8; i += Threads) {
        const int row = i / 8, sector = i % 8, pos = step * 128 + sector * 16;
        const bool live = base + row < rows && pos < stride;
        auto* dst = s.b + tcgen05::swz128(row, sector);
        if ((stride & 15) == 0) {
            prefill::cp_async16(dst, live ? g.codes + (first + row) * stride + pos : g.codes, live ? 16 : 0);
        } else {
            // NVFP4 I=144 has eight-byte-aligned rows and a short final sector.
#pragma unroll
            for (int j = 0; j < 16; j += 8) {
                const bool valid = live && pos + j < stride;
                const auto* src = valid ? g.codes + (first + row) * stride + pos + j : g.codes;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                    :: "r"(tcgen05::to_smem_u32(dst + j)), "l"(src), "r"(valid ? 8 : 0) : "memory");
            }
        }
    }
    prefill::cp_commit();

    // One warp quantizes a token row. Every lane reads one aligned vector
    // and writes one packed word. Neighbor lanes share the block maximum.
    constexpr int Block = NV ? 16 : 32, Blocks = S::Step / Block, Elements = S::Step / 32;
    constexpr int Lanes = Block / Elements;
    const int lane = tid % 32, b = lane / Lanes;
    for (int t = tid / 32; t < Tokens; t += Threads / 32) {
        const int k0 = step * S::Step + lane * Elements;
        uint4 words{};
        if (ctl.slots[t] && k0 < k) {
            const auto* x = g.x + size_t(input_row<Up>(ctl, t)) * k + k0;
            if constexpr (NV) words = *reinterpret_cast<const uint4*>(x);
            else {
                const uint2 pair = *reinterpret_cast<const uint2*>(x);
                words.x = pair.x;
                words.y = pair.y;
            }
        }
        const uint32_t packed[] = {words.x, words.y, words.z, words.w};
        float values[Elements], peak = 0.f;
#pragma unroll
        for (int i = 0; i < Elements; ++i) {
            values[i] = i % 2 ? prefill::bf_hi(packed[i / 2]) : prefill::bf_lo(packed[i / 2]);
            peak = fmaxf(peak, fabsf(values[i]));
        }
#pragma unroll
        for (int d = 1; d < Lanes; d *= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
        uint8_t scale;
        uint32_t code;
        if constexpr (NV) {
            scale = prefill::f2e4m3(__fdiv_rn(peak, 6.f * ctl.factor[t]));
            const float sc = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&scale)) * ctl.factor[t];
            const float inv = sc > 0.f ? __frcp_rn(sc) : 0.f;
#pragma unroll
            for (float& x : values) x = isinf(inv) ? __fdiv_rn(x, sc) : x * inv;
            code = pack_fp4(values);
        } else {
            const int ex = prefill::mx_exp(peak);
            scale = uint8_t(ex + 127);
            const float inv = prefill::mx_inv(ex);
            code = prefill::cvt_e4m3x4(values[0] * inv, values[1] * inv, values[2] * inv, values[3] * inv);
        }
        if (lane % Lanes == 0) s.sfa[b / 4][tcgen05::sf_smem_byte(t, b % 4)] = scale;
        *reinterpret_cast<uint32_t*>(s.a + tcgen05::swz128(t, lane / 4) + (lane % 4) * 4) = code;
    }
    if (tid < Rows) {
#pragma unroll
        for (int atom = 0; atom < S::Atoms; ++atom) {
            uint32_t word = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int b = step * Blocks + 4 * atom + i;
                if (base + tid < rows && b < sfstride)
                    word |= uint32_t(g.scales[(first + tid) * sfstride + b]) << (8 * i);
            }
            *reinterpret_cast<uint32_t*>(s.sfb[atom] + tcgen05::sf_smem_byte(tid, 0)) = word;
        }
    }
}

template <bool NV, bool Up>
__device__ void dot(Stage<NV>* stages, Control& ctl, const Args& g, int expert,
                    int rows, int k, unsigned& phases) {
    using S = Stage<NV>;
    const int steps = (k + S::Step - 1) / S::Step;
    const int preload = min(2, steps);
    for (int p = 0; p < preload; ++p) stage_inputs<NV, Up>(stages[p], g, ctl, expert, rows, k, p);
    tcgen05::fence_after_thread_sync();
    unsigned pending = 0;
    for (int p = 0; p < steps; ++p) {
        const int slot = p % Stages;
        auto& s = stages[slot];
        if (p + 1 < steps) prefill::cp_wait<1>();
        else prefill::cp_wait<0>();
        tcgen05::fence_async_smem();
        __syncthreads();
        if (threadIdx.x < 32 && tcgen05::elect_one()) {
            const unsigned sf = ctl.tmem + 32 + slot * (8 * S::Atoms);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (p * S::Step + sub * (S::Step / 4) >= k) break;
                const int atom = NV ? sub : 0;
                const auto sa = tcgen05::tmem_addr(sf + 4 * atom);
                const auto sb = tcgen05::tmem_addr(sf + 4 * (S::Atoms + atom));
                if (NV || sub == 0) {
                    tcgen05::cp_sf_32x128b(sa, tcgen05::make_smem_desc_utccp(tcgen05::to_smem_u32(s.sfa[atom])));
                    tcgen05::cp_sf_32x128b(sb, tcgen05::make_smem_desc_utccp(tcgen05::to_smem_u32(s.sfb[atom])));
                }
                const auto da = tcgen05::make_smem_desc(tcgen05::to_smem_u32(s.a) + 32 * sub,
                                                        0, 16, tcgen05::LayoutType::Swizzle128B);
                const auto db = tcgen05::make_smem_desc_k_sw128(tcgen05::to_smem_u32(s.b) + 32 * sub);
                if constexpr (NV)
                    tcgen05::mma_nvfp4(ctl.tmem, da, db, tcgen05::make_idesc_nvfp4(128, Rows), sa, sb, p || sub);
                else
                    tcgen05::mma_mxfp8(ctl.tmem, da, db, tcgen05::make_idesc_mxfp8(128, Rows, sub, sub),
                                       sa, sb, p || sub);
            }
            tcgen05::commit(&ctl.barrier[slot]);
        }
        pending |= 1u << slot;
        const int next = p + preload, ns = next % Stages;
        if (next < steps) {
            if (pending & (1u << ns)) {
                tcgen05::mbar_wait(&ctl.barrier[ns], (phases >> ns) & 1);
                phases ^= 1u << ns;
                pending ^= 1u << ns;
            }
            stage_inputs<NV, Up>(stages[ns], g, ctl, expert, rows, k, next);
        }
    }
#pragma unroll
    for (int s = 0; s < Stages; ++s) {
        if (pending & (1u << s)) {
            tcgen05::mbar_wait(&ctl.barrier[s], (phases >> s) & 1);
            phases ^= 1u << s;
        }
    }
    __syncthreads();
    tcgen05::fence_after_thread_sync();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int c = 0; c < Rows; c += 8) {
            float v[8];
            tcgen05::ld_32x32b_x8(v, tcgen05::tmem_addr(ctl.tmem + c));
            tcgen05::wait_ld();
            if (threadIdx.x < Tokens)
#pragma unroll
                for (int j = 0; j < 8; ++j) ctl.tile[threadIdx.x][c + j] = v[j];
        }
    }
    tcgen05::fence_before_thread_sync();
    __syncthreads();
}
#endif

template <bool NV, Mode mode>
__global__ void __launch_bounds__(Threads, 1) decode_kernel(Args g) {
#if INGINE_ARCH_TCGEN05
    constexpr bool up = mode == Mode::Up, independent = mode != Mode::Partial;
    constexpr int tcols = NV ? 128 : 64;
    __shared__ Stage<NV> stages[Stages];
    __shared__ Control ctl;
    const int tid = threadIdx.x, t0 = blockIdx.z * Tokens;
    const int slots = min(Tokens, g.tokens - t0) * Top;
    const int rows = up ? 2 * g.intermediate : H, k = up ? H : g.intermediate;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (independent) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (independent && blockIdx.y >= slots) return;
    if (tid < slots) ctl.expert[tid] = g.idx[t0 * Top + tid];
    __syncthreads();
    auto first = [&](int sl) {
        for (int j = 0; j < sl; ++j) if (ctl.expert[j] == ctl.expert[sl]) return false;
        return true;
    };
    const int begin = independent ? blockIdx.y : 0, end = independent ? begin + 1 : slots;
    if (independent && !first(begin)) return;
    if constexpr (!independent) {
        // Match the narrow slot-order reduction and the wide first-expert
        // reduction, including experts first selected by another token group.
        if (tid < Top * Tokens) {
            int rank = tid % Top;
            if (g.tokens > 8) {
                int seen = 0;
                if (tid < slots)
                    while (g.idx[seen] != ctl.expert[tid]) ++seen;
                rank = 0;
#pragma unroll
                for (int j = 0; j < Top; ++j) {
                    const int other = __shfl_sync(0xffffffffu, seen, j, Top);
                    rank += other < seen || (other == seen && j < tid % Top);
                }
            }
            ctl.order[tid] = rank;
        }
    }
    // UTCCP copies whole 512-byte atoms, including unused scale rows.
#pragma unroll
    for (int slot = 0; slot < Stages; ++slot)
#pragma unroll
        for (int a = 0; a < Stage<NV>::Atoms; ++a) {
            const int off = tcgen05::sf_smem_byte(tid, 0);
            if (tid >= Tokens) *reinterpret_cast<uint32_t*>(stages[slot].sfa[a] + off) = 0;
            if (tid >= Rows) *reinterpret_cast<uint32_t*>(stages[slot].sfb[a] + off) = 0;
        }
    if (tid < Stages) tcgen05::mbar_init(&ctl.barrier[tid], 1);
    tcgen05::fence_async_smem();
    if (tid < 32) {
        tcgen05::tmem_alloc(&ctl.tmem, tcols);
        tcgen05::tmem_relinquish_alloc_permit();
    }
    __syncthreads();
    unsigned phases = 0;
    float products[Tokens * Rows / Threads][Top]{};
    for (int owner = begin; owner < end; ++owner) {
        if (!independent && !first(owner)) continue;
        const int expert = ctl.expert[owner];
        if (tid < Tokens) {
            unsigned mask = 0;
            if (tid * Top < slots)
#pragma unroll
                for (int j = 0; j < Top; ++j) mask |= unsigned(ctl.expert[tid * Top + j] == expert) << j;
            ctl.slots[tid] = mask;
        }
        __syncthreads();
        if constexpr (NV) row_factors<up>(ctl, g, k);
        dot<NV, up>(stages, ctl, g, expert, rows, k, phases);
        const float factor = NV ? g.factors[expert] : 1.f;
#pragma unroll
        for (int j = 0; j < Tokens * Rows / Threads; ++j) {
            const int i = j * Threads + tid, t = i / Rows, c = i % Rows, row = blockIdx.x * Rows + c;
            unsigned mask = ctl.slots[t];
            if (!mask || row >= rows) continue;
            const float scale = NV ? ctl.factor[t] * factor : 1.f;
            float v = ctl.tile[t][c] * scale;
            if constexpr (up) {
                if (c & 1) continue;
                const float gate = prefill::round_bf16(v);
                const float u = prefill::round_bf16(ctl.tile[t][c + 1] * scale);
                v = tanhf(gate / 4.f) * 4.f * (1.f / (1.f + expf(-gate))) * (tanhf(u / 25.f) * 25.f);
            }
            while (mask) {
                const int sl = (t + t0) * Top + __ffs(mask) - 1;
                mask &= mask - 1;
                if constexpr (up) g.bf16[size_t(sl) * g.intermediate + row / 2] = __float2bfloat16_rn(v);
                else {
                    if (g.dots) g.dots[size_t(sl) * H + row] = v;
                    if constexpr (!independent) {
                        const int pos = ctl.order[sl - t0 * Top];
                        const float product = __fmul_rn(g.weights[sl], v);
#pragma unroll
                        for (int k = 0; k < Top; ++k)
                            if (k == pos) products[j][k] = product;
                    }
                }
            }
        }
        __syncthreads();
    }
    tcgen05::fence_after_thread_sync();
    if (tid < 32) tcgen05::tmem_dealloc(ctl.tmem, tcols);
    if constexpr (!independent) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
        for (int j = 0; j < Tokens * Rows / Threads; ++j) {
            const int i = j * Threads + tid, t = t0 + i / Rows;
            if (t >= g.tokens) continue;
            const int dst = t * H + blockIdx.x * Rows + i % Rows;
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < Top; ++k) sum = __fadd_rn(sum, products[j][k]);
            if (g.out) g.out[dst] = sum;
            if (g.bf16) g.bf16[dst] = __float2bfloat16_rn(sum);
        }
    }
#endif
}

constexpr int Devices = 64;
std::atomic<int> policy[Devices]{};  // 0 unknown, 1 disabled, 2 enabled

bool read_policy() {
    const char* env = std::getenv("INGINE_SM100_DECODE_MOE_TCGEN05");
    const std::string_view value = env ? env : "";
    if (value.empty() || value == "auto" || value == "0") return false;
    if (value == "1") return tcgen05::kernel_ready(decode_kernel<true, Mode::Up>);
    throw std::invalid_argument("INGINE_SM100_DECODE_MOE_TCGEN05 must be auto, 1 or 0");
}

template <bool NV, Mode mode>
void launch(const Args& g, bool pdl, cudaStream_t stream) {
    constexpr bool independent = mode == Mode::Up || mode == Mode::Dots;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    const int rows = mode == Mode::Up ? 2 * g.intermediate : H;
    const int min_tokens = std::min(Tokens, g.tokens);
    cfg.gridDim = dim3((rows + Rows - 1) / Rows, independent ? Top * min_tokens : 1,
                       (g.tokens + Tokens - 1) / Tokens);
    cfg.blockDim = dim3(Threads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = &attribute;
    cfg.numAttrs = pdl ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, decode_kernel<NV, mode>, g));
}
}  // namespace

bool enabled() {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= Devices) return read_policy();
    const int cached = policy[dev].load(std::memory_order_acquire);
    if (cached) return cached == 2;
    const bool on = read_policy();
    policy[dev].store(on ? 2 : 1, std::memory_order_release);
    return on;
}

void reload_policy() {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < Devices) policy[dev].store(0, std::memory_order_release);
}

void run(Mode mode, Format format, const Args& args, bool pdl, cudaStream_t stream) {
    auto dispatch = [&]<Mode m>() {
        if (format == Format::NVFP4) launch<true, m>(args, pdl, stream);
        else launch<false, m>(args, pdl, stream);
    };
    switch (mode) {
        case Mode::Up: return dispatch.operator()<Mode::Up>();
        case Mode::Dots: return dispatch.operator()<Mode::Dots>();
        case Mode::Partial: return dispatch.operator()<Mode::Partial>();
    }
}
}  // namespace ingine::kernels::moe::sm100
