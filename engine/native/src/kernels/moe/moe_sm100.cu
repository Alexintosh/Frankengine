// Decode consumes BF16 activations. Expand checkpoint weights to the BF16 values
// of decode_experts before issuing dense BF16 x BF16 UMMA with FP32 accumulation.
#include "kernels/moe/moe.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/nvfp4.cuh"
#include "kernels/common/tcgen05.cuh"
#include "kernels/prefill/common.cuh"
#include "core/device.h"

#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace ingine::kernels::moe::sm100 {
namespace {
constexpr int H = 2304, Top = 8, Rows = 128, Tokens = 16, Step = 64, Stages = 3;

struct Control {
    uint64_t barrier[Stages];
    uint32_t tmem;
    int expert[Top * Tokens], owner[Top * Tokens];
    unsigned slots[Tokens];  // low eight bits select this expert in each token
    float weights[Top * Tokens];
};

template <bool NV>
struct Stage {
    static constexpr int packed_row = NV ? Step / 2 : Step;
    alignas(1024) uint8_t a[Rows * 128], b[Tokens * 128];
    uint8_t codes[Rows][packed_row];
    uint32_t scales[Rows];
};
static_assert(sizeof(Stage<true>) == 23 * 1024 && sizeof(Stage<false>) == 27 * 1024);

#if INGINE_ARCH_TCGEN05
template <bool NV, bool Up>
__device__ __forceinline__ void stage_inputs(Stage<NV>& s, const Args& g, const Control& ctl,
                                            int e, int rows, int k, int step) {
    constexpr int packed = Stage<NV>::packed_row;
    const int tid = threadIdx.x, base = blockIdx.x * Rows;
    const int stride = NV ? k / 2 : k, sfstride = NV ? k / 16 : (k + 31) / 32;
    const size_t first = size_t(e) * rows + base;
    const auto policy = l2::policy<l2::Evict::first>();
    for (int i = tid; i < Rows * (packed / 16); i += Rows) {
        const int row = i / (packed / 16), col = (i % (packed / 16)) * 16;
        const int offset = step * packed + col;
        const bool live = base + row < rows && offset < stride;
        auto* dst = s.codes[row] + col;
        const auto* src = g.codes + (live ? (first + row) * stride + offset : 0);
        if (NV && (stride & 15)) {
            // I=144 has 72-byte rows. Both the odd rows and the tail are only 8-byte aligned.
#pragma unroll
            for (int j = 0; j < 16; j += 8) {
                const bool valid = live && offset + j < stride;
                const auto addr = tcgen05::to_smem_u32(dst + j);
                const auto* source = valid ? src + j : g.codes;
                if constexpr (l2::hinted<l2::Evict::first>)
                    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                 :: "r"(addr), "l"(source), "r"(valid ? 8 : 0), "l"(policy) : "memory");
                else
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                                 :: "r"(addr), "l"(source), "r"(valid ? 8 : 0) : "memory");
            }
        } else if constexpr (l2::hinted<l2::Evict::first>) {
            asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
                         :: "r"(tcgen05::to_smem_u32(dst)), "l"(src), "r"(live ? 16 : 0), "l"(policy) : "memory");
        } else {
            prefill::cp_async16(dst, src, live ? 16 : 0);
        }
    }

    constexpr int blocks = NV ? Step / 16 : Step / 32;
    uint32_t scales = 0;
    if (base + tid < rows) {
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            const int pos = step * blocks + b;
            if (pos < sfstride)
                scales |= uint32_t(__ldg(g.scales + (first + tid) * sfstride + pos)) << (8 * b);
        }
    }
    s.scales[tid] = scales;

    const int t = tid / 8, col = tid % 8;
    const unsigned slots = ctl.slots[t];
    const int k0 = step * Step + col * 8;
    const bool live = slots && k0 < k;
    const int row = Up ? t : t * Top + __ffs(slots) - 1;
    const auto* src = g.x + (live ? size_t(row) * k + k0 : 0);
    prefill::cp_async16(s.b + tcgen05::swz128(t, col), src, live ? 16 : 0);
    prefill::cp_commit();
}

template <bool NV>
__device__ __forceinline__ void expand_weights(Stage<NV>& s, float factor) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = tid; i < Rows * 8; i += Rows) {
        const int row = i / 8, sector = i % 8;
        uint32_t halves[4];
        float multiplier;
        __half2 nv_scale;
        if constexpr (NV) {
            const uint32_t codes = reinterpret_cast<const uint32_t*>(s.codes[row])[sector];
            nvfp4::f16x2_from_e2m1x4(codes, halves);
            const uint8_t sc = uint8_t(s.scales[row] >> (8 * (sector / 2)));
            const uint32_t pair = nvfp4::f16x2_from_e4m3x2(sc);
            nv_scale = __low2half2(*reinterpret_cast<const __half2*>(&pair));
            multiplier = factor;
        } else {
            const uint2 codes = reinterpret_cast<const uint2*>(s.codes[row])[sector];
            halves[0] = nvfp4::f16x2_from_e4m3x2(uint16_t(codes.x));
            halves[1] = nvfp4::f16x2_from_e4m3x2(uint16_t(codes.x >> 16));
            halves[2] = nvfp4::f16x2_from_e4m3x2(uint16_t(codes.y));
            halves[3] = nvfp4::f16x2_from_e4m3x2(uint16_t(codes.y >> 16));
            const uint8_t sc = uint8_t(s.scales[row] >> (8 * (sector / 4)));
            multiplier = __uint_as_float(sc ? uint32_t(sc) << 23 : 0x00400000u);
        }
        uint4 result;
        auto pair = [&](int j) {
            __half2 h = *reinterpret_cast<const __half2*>(&halves[j]);
            if constexpr (NV) h = __hmul2(h, nv_scale);
            const float2 v = __half22float2(h);
            return nvfp4::pack_bf16(__fmul_rn(v.x, multiplier), __fmul_rn(v.y, multiplier));
        };
        result = make_uint4(pair(0), pair(1), pair(2), pair(3));
        *reinterpret_cast<uint4*>(s.a + tcgen05::swz128(row, sector)) = result;
    }
}

template <bool NV, bool Up>
__device__ __forceinline__ void dot(Stage<NV>* stages, Control& ctl, const Args& g, int expert,
                                    int rows, int k, unsigned& phases) {
    const int steps = (k + Step - 1) / Step;
    const int preload = min(2, steps);
    for (int p = 0; p < preload; ++p) stage_inputs<NV, Up>(stages[p], g, ctl, expert, rows, k, p);
    const float factor = NV ? __ldg(g.factors + expert) : 1.f;
    // A previous expert may have read this same D tile from all four warps.
    tcgen05::fence_after_thread_sync();
    unsigned pending = 0;
    // Two outstanding copy groups leave a third slot free. Wait on the
    // issuing warp's completion barrier before recycling a slot for new inputs.
    for (int p = 0; p < steps; ++p) {
        const int slot = p % Stages;
        auto& s = stages[slot];
        if (p + 1 < steps) prefill::cp_wait<1>();
        else prefill::cp_wait<0>();
        __syncthreads();
        expand_weights(s, factor);
        tcgen05::fence_async_smem();
        __syncthreads();

        if (threadIdx.x < 32 && tcgen05::elect_one()) {
            constexpr auto idesc = tcgen05::make_idesc_bf16(Rows, Tokens);
#pragma unroll
            for (int sub = 0; sub < Step / 16; ++sub) {
                if (p * Step + sub * 16 >= k) break;
                const auto da = tcgen05::make_smem_desc_k_sw128(tcgen05::to_smem_u32(s.a) + sub * 32);
                const auto db = tcgen05::make_smem_desc_k_sw128(tcgen05::to_smem_u32(s.b) + sub * 32);
                tcgen05::mma_bf16(ctl.tmem, da, db, idesc, p != 0 || sub != 0);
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
}
#endif

template <bool NV, Mode mode>
__global__ void __launch_bounds__(Rows) decode_kernel(Args g) {
#if INGINE_ARCH_TCGEN05
    constexpr bool up = mode == Mode::Up;
    constexpr bool independent = up || mode == Mode::Dots;
    extern __shared__ __align__(1024) uint8_t storage[];
    auto* stages = reinterpret_cast<Stage<NV>*>(storage);
    auto& ctl = *reinterpret_cast<Control*>(stages + Stages);
    auto* sums = reinterpret_cast<float*>(&ctl + 1);

    const int tid = threadIdx.x, warp = tid / 32, row = blockIdx.x * Rows + tid;
    const int nslots = Top * g.tokens;
    const int rows = up ? 2 * g.intermediate : H, k = up ? H : g.intermediate;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (independent) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (tid < nslots) {
        asm volatile("ld.global.s32 %0, [%1];" : "=r"(ctl.expert[tid]) : "l"(g.idx + tid) : "memory");
        if constexpr (!independent)
            asm volatile("ld.global.f32 %0, [%1];" : "=f"(ctl.weights[tid]) : "l"(g.weights + tid) : "memory");
    }
    __syncthreads();
    if (tid < nslots) {
        const int e = ctl.expert[tid];
        bool first = true;
        for (int i = 0; i < tid && first; ++i) first = ctl.expert[i] != e;
        ctl.owner[tid] = first;
    }
    __syncthreads();
    const int begin = independent ? int(blockIdx.y) : 0;
    const int end = independent ? begin + 1 : nslots;
    if (independent && !ctl.owner[begin]) return;

    if constexpr (!independent) {
        if (g.tokens > 8)
            for (int t = 0; t < g.tokens; ++t) sums[t * Rows + tid] = 0.f;
    }
    if (tid < Stages) tcgen05::mbar_init(&ctl.barrier[tid], 1);
    tcgen05::fence_async_smem();
    if (warp == 0) {
        tcgen05::tmem_alloc(&ctl.tmem, 32);
        tcgen05::tmem_relinquish_alloc_permit();
    }
    __syncthreads();
    unsigned phases = 0;
    for (int owner = begin; owner < end; ++owner) {
        if (!ctl.owner[owner]) continue;
        const int expert = ctl.expert[owner];
        if (tid < Tokens) {
            unsigned mask = 0;
            if (tid < g.tokens) {
#pragma unroll
                for (int j = 0; j < Top; ++j) mask |= unsigned(ctl.expert[tid * Top + j] == expert) << j;
            }
            ctl.slots[tid] = mask;
        }
        __syncthreads();
        dot<NV, up>(stages, ctl, g, expert, rows, k, phases);
        // TMEM lanes are weight rows. Each lane reads eight token columns.
        // Gate/up rows are interleaved pairs in the checkpoint.
        for (int t0 = 0; t0 < g.tokens; t0 += 8) {
            float v[8];
            tcgen05::ld_32x32b_x8(v, tcgen05::tmem_addr(ctl.tmem + t0, warp * 32));
            tcgen05::wait_ld();
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int t = t0 + j;
                unsigned slots = ctl.slots[t];
                if (!slots) continue;
                float value = v[j];
                if constexpr (up) {
                    const float gate = prefill::round_bf16(value);
                    const float u = __shfl_xor_sync(0xffffffffu, gate, 1);
                    if ((tid & 1) || row >= rows) continue;
                    value = tanhf(gate / 4.f) * 4.f * (1.f / (1.f + expf(-gate))) * (tanhf(u / 25.f) * 25.f);
                }
                while (slots) {
                    const int sl = t * Top + __ffs(slots) - 1;
                    slots &= slots - 1;
                    if constexpr (up) {
                        g.bf16[size_t(sl) * g.intermediate + row / 2] = __float2bfloat16_rn(value);
                    } else {
                        if (g.dots) g.dots[size_t(sl) * H + row] = value;
                        if constexpr (!independent) {
                            const float product = __fmul_rn(ctl.weights[sl], value);
                            // The narrow fallback reduces in slot order. The wide
                            // fallback reduces in first-occurrence expert order.
                            if (g.tokens <= 8) sums[sl * Rows + tid] = product;
                            else sums[t * Rows + tid] = __fadd_rn(sums[t * Rows + tid], product);
                        }
                    }
                }
            }
        }
        tcgen05::fence_before_thread_sync();
        __syncthreads();
    }
    tcgen05::fence_after_thread_sync();
    if (warp == 0) tcgen05::tmem_dealloc(ctl.tmem, 32);

    if constexpr (!independent) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        for (int t = 0; t < g.tokens; ++t) {
            float sum = 0.f;
            if (g.tokens <= 8) {
#pragma unroll
                for (int j = 0; j < Top; ++j) sum = __fadd_rn(sum, sums[(t * Top + j) * Rows + tid]);
            } else sum = sums[t * Rows + tid];
            const int dst = t * H + row;
            if (g.out) g.out[dst] = sum;
            if (g.bf16) g.bf16[dst] = __float2bfloat16_rn(sum);
        }
    }
#endif
}

constexpr int Devices = 64;
std::atomic<int> policy[Devices]{};  // 0 unknown, 1 disabled, 2 enabled

bool read_policy() {
    if (!tcgen05::kernel_ready(decode_kernel<true, Mode::Up>)) return false;
    const char* env = std::getenv("INGINE_SM100_DECODE_MOE_TCGEN05");
    const std::string_view value = env ? env : "";
    if (value.empty() || value == "auto" || value == "1") return true;
    if (value == "0") return false;
    throw std::invalid_argument("INGINE_SM100_DECODE_MOE_TCGEN05 must be auto, 1 or 0");
}

template <bool NV, Mode mode>
void launch(const Args& g, bool pdl, cudaStream_t stream) {
    constexpr bool independent = mode == Mode::Up || mode == Mode::Dots;
    constexpr int fixed = Stages * sizeof(Stage<NV>) + sizeof(Control);
    constexpr int max_bytes = fixed + (independent ? 0 : 8 * Top * Rows * sizeof(float));
    const int extra = independent ? 0 : g.tokens * (g.tokens <= 8 ? Top : 1) * Rows * sizeof(float);
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    static std::atomic<bool> configured[Devices]{};
    if (dev >= Devices || !configured[dev].load(std::memory_order_acquire)) {
        CUDA_CHECK(cudaFuncSetAttribute(decode_kernel<NV, mode>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_bytes));
        if (dev < Devices) configured[dev].store(true, std::memory_order_release);
    }
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    const int rows = mode == Mode::Up ? 2 * g.intermediate : H;
    cfg.gridDim = dim3((rows + Rows - 1) / Rows, independent ? Top * g.tokens : 1);
    cfg.blockDim = dim3(Rows);
    cfg.dynamicSmemBytes = fixed + extra;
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
