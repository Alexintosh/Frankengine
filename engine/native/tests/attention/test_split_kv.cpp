// Forced-cluster vs forced-split decode through the production launcher and captured graphs.
#include "kernels/attn/attn.h"
#include "kernels/attn/split_kv.h"
#include "kernels/common/kv12.cuh"
#include "kernels/oracle.h"
#include "model/tp_layout.h"

#include <array>
#include <bit>
#include <string>
#include <string_view>
#include <utility>

namespace attn = ingine::kernels::attn;
namespace kv12 = ingine::kernels::kv12;
using namespace ingine::test;

namespace {

enum class Format { bf16, fp8, q4, kv12 };
constexpr int D = 128;
constexpr const char* toggle = "INGINE_ATTN_SPLIT_KV";

void repeat_prefix(DeviceArray<uint8_t>& buf, const std::vector<uint8_t>& prefix, cudaStream_t s) {
    if (prefix.empty()) return;
    buf.upload(prefix);
    for (size_t filled = prefix.size(); filled < buf.count; filled *= 2) {
        const size_t n = std::min(filled, buf.count - filled);
        INGINE_TEST_CUDA(cudaMemcpyAsync(buf.get() + filled, buf.get(), n, cudaMemcpyDeviceToDevice, s));
    }
}

struct Cache {
    size_t row_bytes, side_bytes;
    DeviceArray<uint8_t> data, side;

    Cache(Format fmt, int hkv, int rows, Rng& rng, cudaStream_t s)
        : row_bytes(hkv * (fmt == Format::bf16 ? 256 : fmt == Format::fp8 ? 128 : fmt == Format::q4 ? 64 : sizeof(kv12::Head))),
          side_bytes(hkv * (fmt == Format::q4 ? 4 : fmt == Format::kv12 ? sizeof(kv12::Spill) : 0)),
          data(rows * row_bytes), side(rows * side_bytes) {
        // A prime period varies the contents across tile and split boundaries.
        const int seed_rows = std::min(rows, 257);
        std::vector<uint8_t> values(seed_rows * row_bytes), scales(seed_rows * side_bytes);
        for (int h = 0; h < seed_rows * hkv; ++h) {
            if (fmt == Format::q4) {
                for (int i = 0; i < 64; ++i) values[h * 64 + i] = uint8_t(rng.next());
                for (int i = 0; i < 2; ++i) {
                    const uint16_t scale = 0x3000 + (rng.next() & 1023); // FP16 in [0.125, 0.25)
                    std::memcpy(scales.data() + h * 4 + i * 2, &scale, 2);
                }
                continue;
            }
            uint16_t bits[D];
            for (int d = 0; d < D; ++d) {
                float x = float(rng.uniform(-1.5, 1.5));
                if (fmt == Format::kv12 && h % 3 == 0 && d < 18) x *= 0x1p-24f; // exercise raw/spill heads
                bits[d] = std::bit_cast<uint16_t>(float_to_bf16(x));
                if (fmt == Format::fp8) values[h * D + d] = float_to_e4m3(x);
            }
            if (fmt == Format::bf16) std::memcpy(values.data() + h * sizeof(bits), bits, sizeof(bits));
            if (fmt == Format::kv12) {
                kv12::Head head{};
                kv12::Spill spill{};
                kv12::pack(bits, head, spill);
                std::memcpy(values.data() + h * sizeof(head), &head, sizeof(head));
                std::memcpy(scales.data() + h * sizeof(spill), &spill, sizeof(spill));
            }
        }
        repeat_prefix(data, values, s);
        repeat_prefix(side, scales, s);
    }

    void reset_tail(int pos, cudaStream_t s) {
        for (auto [buf, stride] : {std::pair{&data, row_bytes}, std::pair{&side, side_bytes}}) {
            const size_t off = size_t(pos) * stride;
            if (stride) INGINE_TEST_CUDA(cudaMemsetAsync(buf->get() + off, 0x7f, buf->count - off, s));
        }
    }

    std::vector<uint8_t> tail(int pos, int end) const {
        std::vector<uint8_t> bytes;
        for (auto [buf, stride] : {std::pair{&data, row_bytes}, std::pair{&side, side_bytes}}) {
            if (!stride) continue;
            const size_t off = size_t(pos) * stride, n = buf->count - off, begin = bytes.size();
            bytes.resize(begin + n);
            INGINE_TEST_CUDA(cudaMemcpy(bytes.data() + begin, buf->get() + off, n, cudaMemcpyDeviceToHost));
            // Rejected/future rows, including the guard past capacity, must retain the poison.
            INGINE_CHECK(std::all_of(bytes.begin() + begin + size_t(end - pos) * stride, bytes.end(),
                                     [](uint8_t v) { return v == 0x7f; }));
        }
        return bytes;
    }
};

struct Graph {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    Graph(const attn::DecodeArgs& a, cudaStream_t s, int nodes) {
        INGINE_TEST_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        attn::attn_decode(a, s);
        INGINE_TEST_CUDA(cudaStreamEndCapture(s, &graph));
        size_t count;
        INGINE_TEST_CUDA(cudaGraphGetNodes(graph, nullptr, &count));
        INGINE_CHECK(count == size_t(nodes));
        if (nodes == 2) {
            cudaGraphNode_t scan, reduce;
            cudaGraphEdgeData edge{};
            size_t edges = 1;
            INGINE_TEST_CUDA(cudaGraphGetEdges(graph, &scan, &reduce, &edge, &edges));
            INGINE_CHECK(edges == 1 && edge.type == cudaGraphDependencyTypeDefault &&
                         edge.from_port == 0 && edge.to_port == 0);
            int device, sms;
            INGINE_TEST_CUDA(cudaGetDevice(&device));
            INGINE_TEST_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
            cudaKernelNodeParams params{};
            INGINE_TEST_CUDA(cudaGraphKernelNodeGetParams(scan, &params));
            INGINE_CHECK(int(params.gridDim.x) == attn::split_kv::splits(sms, a.hkv) && int(params.gridDim.y) == a.hkv);
            INGINE_TEST_CUDA(cudaGraphKernelNodeGetParams(reduce, &params));
            INGINE_CHECK(int(params.gridDim.x) == 3 * a.M && int(params.gridDim.y) == a.hkv);
        }
        INGINE_TEST_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    }
    ~Graph() {
        INGINE_TEST_CUDA(cudaGraphExecDestroy(exec));
        INGINE_TEST_CUDA(cudaGraphDestroy(graph));
    }
};

void benchmark(const Graph& graph, int m, int pos, int hkv, cudaStream_t s) {
    cudaEvent_t start, end;
    INGINE_TEST_CUDA(cudaEventCreate(&start));
    INGINE_TEST_CUDA(cudaEventCreate(&end));
    INGINE_TEST_CUDA(cudaGraphLaunch(graph.exec, s));
    std::array<float, 9> samples;
    constexpr int iterations = 8;
    for (float& us : samples) {
        INGINE_TEST_CUDA(cudaEventRecord(start, s));
        for (int i = 0; i < iterations; ++i) INGINE_TEST_CUDA(cudaGraphLaunch(graph.exec, s));
        INGINE_TEST_CUDA(cudaEventRecord(end, s));
        INGINE_TEST_CUDA(cudaEventSynchronize(end));
        INGINE_TEST_CUDA(cudaEventElapsedTime(&us, start, end));
        us *= 1000.f / iterations;
    }
    std::sort(samples.begin(), samples.end());
    const float us = samples[samples.size() / 2];
    std::printf("FP8 M=%d pos=%d hkv=%d mode=%s median_us=%.2f KV_GB/s=%.2f\n",
                m, pos, hkv, std::getenv(toggle), us, 2.0 * pos * hkv * D / (us * 1000.0));
    INGINE_TEST_CUDA(cudaEventDestroy(start));
    INGINE_TEST_CUDA(cudaEventDestroy(end));
}

struct Snapshot {
    std::vector<uint8_t> k, v;
    std::vector<float> ck, cv;
    std::vector<__nv_bfloat16> out;
};

void run_case(int m, int pos, int hkv, Format fmt, cudaStream_t s, bool bench) {
    Rng rng(919);
    const ingine::model::TpLayout layout(8 / hkv);
    const int channels = hkv * D, cap = pos + 2 * m;
    Cache k(fmt, hkv, cap + 1, rng, s), v(fmt, hkv, cap + 1, rng, s);
    const auto first = randn_bf16(rng, m * layout.projection_stride(true), .75);
    const auto second = randn_bf16(rng, first.size(), .75);
    const auto ck0 = randn_bf16(rng, 3 * channels, .5), cv0 = randn_bf16(rng, 3 * channels, .5);
    DeviceArray<float> proj(first), qs(randn_bf16(rng, 3 * channels, .9)), rs(randn_bf16(rng, 3 * hkv * 16, .8)),
        rp(randn_bf16(rng, 16 * 1024, .25)), kw(randn_bf16(rng, 4 * channels, .3)),
        vw(randn_bf16(rng, 4 * channels, .3)), ck(ck0), cv(cv0);
    DeviceArray<int64_t> dp(1);
    DeviceArray<__nv_bfloat16> out(m * 3 * channels);
    DeviceArray<uint8_t> ws(attn::workspace_bytes(m, hkv));
    INGINE_CHECK(ws.count == attn::split_kv::bytes(m, attn::split_kv::max_splits, hkv));
    attn::DecodeArgs a;
    a.M = m; a.hkv = hkv; a.cache_rows = cap; a.pos = dp.get(); a.log_scaling = true;
    a.proj = proj.get(); a.q_scale = qs.get(); a.r_scale = rs.get(); a.rel_proj = rp.get();
    a.k_conv = kw.get(); a.v_conv = vw.get(); a.conv_k_state = ck.get(); a.conv_v_state = cv.get();
    a.k_cache = k.data.get(); a.v_cache = v.data.get(); a.k_scale = k.side.get(); a.v_scale = v.side.get();
    a.cache_fp8 = fmt == Format::fp8; a.cache_q4 = fmt == Format::q4; a.cache_kv12 = fmt == Format::kv12;
    a.workspace = ws.get(); a.workspace_size = ws.count; a.out = out.get();

    std::array<Snapshot, 2> ref;
    const int first_mode = bench && attn::split_kv::parse_mode(std::getenv(toggle)) == attn::split_kv::Mode::split ? 1 : 0;
    for (int mode = first_mode; mode <= 1; ++mode) {
        INGINE_CHECK(setenv(toggle, mode ? "1" : "0", 1) == 0);
        proj.upload(first); ck.upload(ck0); cv.upload(cv0); dp.upload({pos});
        k.reset_tail(pos, s); v.reset_tail(pos, s);
        INGINE_TEST_CUDA(cudaMemsetAsync(ws.get(), 0xff, ws.count, s));
        Graph graph(a, s, mode + 1);
        if (bench) { benchmark(graph, m, pos, hkv, s); return; }
        for (int step = 0; step < 2; ++step) {
            if (step) { dp.upload({pos + m}); proj.upload(second); }
            INGINE_TEST_CUDA(cudaMemsetAsync(out.get(), mode ? 0xff : 0x7f, out.count * 2, s));
            INGINE_TEST_CUDA(cudaGraphLaunch(graph.exec, s));
            INGINE_TEST_CUDA(cudaStreamSynchronize(s));
            const int begin = std::max(0, pos - 1), end = pos + (step + 1) * m;
            Snapshot got{k.tail(begin, end), v.tail(begin, end),
                         ck.download(), cv.download(), out.download()};
            if (!mode) { ref[step] = std::move(got); continue; }
            const auto& expected = ref[step];
            INGINE_CHECK(got.k == expected.k && got.v == expected.v);
            INGINE_CHECK(got.ck == expected.ck && got.cv == expected.cv);
            // Both grids assign all keys to their owner when the context fits the first tile.
            if (pos + step * m < 32)
                INGINE_CHECK(std::memcmp(got.out.data(), expected.out.data(), got.out.size() * 2) == 0);
            for (size_t i = 0; i < got.out.size(); ++i) {
                const float x = bf16_to_float(expected.out[i]), y = bf16_to_float(got.out[i]);
                // Regrouped FP32 partials can cross a BF16 boundary before the final gate rounding.
                const float tol = std::max(2e-6f, std::ldexp(1.f, std::ilogb(std::max(std::abs(x), 1e-12f)) - 6));
                if (!(std::isfinite(x) && std::isfinite(y) && std::abs(x - y) <= tol)) {
                    std::fprintf(stderr, "M=%d pos=%d hkv=%d format=%d step=%d output[%zu]: %g vs %g\n",
                                 m, pos, hkv, int(fmt), step, i, y, x);
                    std::exit(1);
                }
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return kSkip;
    cudaStream_t stream;
    INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const bool bench = argc > 1 && std::string_view(argv[1]) == "--bench";
    if (bench) {
        const auto mode = attn::split_kv::parse_mode(std::getenv(toggle));
        INGINE_CHECK(mode != attn::split_kv::Mode::automatic);
        const int hkv = argc > 2 ? std::stoi(argv[2]) : 4;
        INGINE_CHECK(hkv == 4 || hkv == 8);
        for (int m : {1, 4, 8}) run_case(m, 1040236, hkv, Format::fp8, stream, true);
    } else {
        const bool smoke = argc == 2 && std::string_view(argv[1]) == "--smoke";
        INGINE_CHECK(smoke || argc == 1);
        const std::vector<int> positions = smoke ? std::vector<int>{0, 2051} :
            std::vector<int>{0, 7, 1023, 4096, 65536, 131072};
        for (int hkv : {4, 8})
            for (Format fmt : {Format::bf16, Format::fp8, Format::q4, Format::kv12}) {
                for (int m : {1, 4, 8})
                    for (int pos : positions) run_case(m, pos, hkv, fmt, stream, false);
                if (!smoke)
                    for (int m : {2, 3, 5, 6, 7}) run_case(m, 2051, hkv, fmt, stream, false);
            }
        std::puts("PASS split-KV outputs, appended cache, convolution state and advancing graph replay");
    }
    INGINE_TEST_CUDA(cudaStreamDestroy(stream));
}
