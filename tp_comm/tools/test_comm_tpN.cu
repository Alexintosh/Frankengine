#include "check_common.cuh"

#include <exception>
#include <thread>

namespace inkling::comm::tools {
namespace {

constexpr std::size_t kVocab = 200058;
constexpr std::size_t kRows = 3;
constexpr std::size_t kStride = kVocab + 13;
constexpr std::size_t kF32Count = 265;
constexpr std::size_t kBf16Count = 263;
constexpr std::size_t kSmallBytes = 37;
constexpr std::size_t kTokenBytes = 27;
constexpr float kPadding = -23456.f;
constexpr unsigned kReplays = 3;

GatherLayout gather_layout(int ranks, std::size_t stride) {
    GatherLayout layout{kRows, {}, stride};
    for (int r = 0; r < ranks; ++r)
        layout.columns_per_rank[r] = kVocab / ranks + (static_cast<std::size_t>(r) < kVocab % ranks);
    if (ranks > 1) {
        // Keep the split uneven even when the vocabulary divides evenly.
        layout.columns_per_rank[0] -= 2;
        layout.columns_per_rank[ranks - 1] += 2;
    }
    return layout;
}

std::size_t first_column(const GatherLayout& layout, int rank) {
    std::size_t first = 0;
    for (int r = 0; r < rank; ++r) first += layout.columns_per_rank[r];
    return first;
}

float f32_input(unsigned iteration, int rank, std::size_t i) {
    const auto value = static_cast<int>((i * 13 + iteration * 11 + rank * 7) % 119) - 59;
    return value * 0.125f;
}

Bf16 bf16_input(unsigned iteration, int rank, std::size_t i) {
    const auto value = static_cast<int>((i * 17 + iteration * 31 + rank * 159) % 509) - 251;
    return __float2bfloat16_rn(value * 0.0625f);
}

std::byte byte_input(unsigned iteration, int rank, std::size_t i) {
    return static_cast<std::byte>(pattern(iteration + 1, i, rank) & 255u);
}

float row_input(unsigned iteration, std::size_t row, std::size_t column) {
    return static_cast<float>(row * 1000000 + column * 2 + iteration);
}

template <class T, class Expected>
void verify_buffer(const DeviceBuffer<T>& buffer, Expected expected, const char* message) {
    const auto values = buffer.read();
    for (std::size_t i = 0; i < values.size(); ++i)
        if (values[i] != expected(i))
            throw std::runtime_error(std::string(message) + " at element " + std::to_string(i));
}

template <class T, class Value>
void fill_buffer(DeviceBuffer<T>& buffer, Value value) {
    std::vector<T> values(buffer.span().size);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = value(i);
    buffer.write(values);
}

class RankTest {
public:
    RankTest(CommBackend& comm, const GatherLayout& packed, const GatherLayout& strided)
        : comm_(comm), packed_(packed), strided_(strided),
          local_(kRows * packed.columns_per_rank[comm.rank()]) {
        if (comm_.rank() == 0) packed_output_ = std::make_unique<DeviceBuffer<float>>(kRows * kVocab);
        if (comm_.rank() == comm_.world_size() - 1)
            strided_output_ = std::make_unique<DeviceBuffer<float>>(kRows * kStride);
    }

    void upload(unsigned iteration) {
        const int rank = comm_.rank();
        const auto f32_value = [&](std::size_t i) { return f32_input(iteration, rank, i); };
        const auto bf16_value = [&](std::size_t i) { return bf16_input(iteration, rank, i); };
        const auto bytes = [&](std::size_t i) { return byte_input(iteration, rank, i); };
        fill_buffer(f32_src_, f32_value);
        fill_buffer(f32_alias_, f32_value);
        fill_buffer(bf16_src_, bf16_value);
        fill_buffer(bf16_alias_, bf16_value);
        fill_buffer(small_src_, bytes);
        fill_buffer(first_tokens_, bytes);
        fill_buffer(last_tokens_, bytes);
        const auto first = first_column(packed_, rank);
        const auto width = packed_.columns_per_rank[rank];
        fill_buffer(local_, [&](std::size_t i) { return row_input(iteration, i / width, first + i % width); });
        if (strided_output_) fill_buffer(*strided_output_, [](std::size_t) { return kPadding; });
    }

    void enqueue() {
        const int last = comm_.world_size() - 1;
        comm_.allreduce_f32(f32_src_.input(), f32_dst_.span(), {17, 0}, stream_);
        comm_.allreduce_f32(f32_alias_.input(), f32_alias_.span(), {17, 1}, stream_);
        comm_.allreduce_bf16(bf16_src_.input(), bf16_dst_.span(), {17, 2}, stream_);
        comm_.allreduce_bf16(bf16_alias_.input(), bf16_alias_.span(), {17, 3}, stream_);
        comm_.allgather_small(small_src_.input_bytes(), small_dst_.bytes(), {17, 4}, stream_);
        comm_.broadcast_tokens(first_tokens_.bytes(), 0, {17, 5}, stream_);
        comm_.broadcast_tokens(last_tokens_.bytes(), last, {17, 6}, stream_);
        comm_.gather_rows_to_root(local_.input(), destination(packed_output_), packed_, 0, {17, 7}, stream_);
        comm_.gather_rows_to_root(local_.input(), destination(strided_output_), strided_, last, {17, 8}, stream_);
    }

    void capture() { graph_ = std::make_unique<Graph>(stream_, [this] { enqueue(); }); }
    void replay() { graph_->launch(stream_); }
    void wait() { CUDA(cudaStreamSynchronize(stream_)); }

    void verify(unsigned iteration) {
        check_health(comm_);
        const int ranks = comm_.world_size();
        if (ranks > 1)
            check(comm_.stats().completed == (iteration + 1) * 9, "unexpected collective completion count");
        const auto sum_f32 = [&](std::size_t i) {
            float sum = f32_input(iteration, 0, i);
            for (int r = 1; r < ranks; ++r) sum += f32_input(iteration, r, i);
            return sum;
        };
        const auto sum_bf16 = [&](std::size_t i) {
            float sum = __bfloat162float(bf16_input(iteration, 0, i));
            for (int r = 1; r < ranks; ++r) sum += __bfloat162float(bf16_input(iteration, r, i));
            return __float2bfloat16_rn(sum);
        };
        verify_buffer(f32_dst_, sum_f32, "FP32 allreduce");
        verify_buffer(f32_alias_, sum_f32, "in-place FP32 allreduce");
        verify_buffer(bf16_dst_, sum_bf16, "BF16 allreduce");
        verify_buffer(bf16_alias_, sum_bf16, "in-place BF16 allreduce");
        verify_buffer(small_dst_, [&](std::size_t i) {
            return byte_input(iteration, i / kSmallBytes, i % kSmallBytes);
        }, "rank-order allgather");
        verify_buffer(first_tokens_, [&](std::size_t i) {
            return byte_input(iteration, 0, i);
        }, "broadcast from rank 0");
        verify_buffer(last_tokens_, [&](std::size_t i) {
            return byte_input(iteration, ranks - 1, i);
        }, "broadcast from last rank");
        if (packed_output_) verify_buffer(*packed_output_, [&](std::size_t i) {
            return row_input(iteration, i / kVocab, i % kVocab);
        }, "packed gather");
        if (strided_output_) verify_buffer(*strided_output_, [&](std::size_t i) {
            const auto col = i % kStride;
            return col < kVocab ? row_input(iteration, i / kStride, col) : kPadding;
        }, "strided gather or padding");
    }

private:
    static MutableDeviceBytes destination(const std::unique_ptr<DeviceBuffer<float>>& buffer) {
        return buffer ? buffer->bytes() : MutableDeviceBytes{};
    }

    CommBackend& comm_;
    GatherLayout packed_;
    GatherLayout strided_;
    Stream stream_;
    DeviceBuffer<float> f32_src_{kF32Count};
    DeviceBuffer<float> f32_dst_{kF32Count};
    DeviceBuffer<float> f32_alias_{kF32Count};
    DeviceBuffer<Bf16> bf16_src_{kBf16Count};
    DeviceBuffer<Bf16> bf16_dst_{kBf16Count};
    DeviceBuffer<Bf16> bf16_alias_{kBf16Count};
    DeviceBuffer<std::byte> small_src_{kSmallBytes};
    DeviceBuffer<std::byte> small_dst_{kSmallBytes * static_cast<std::size_t>(comm_.world_size())};
    DeviceBuffer<std::byte> first_tokens_{kTokenBytes};
    DeviceBuffer<std::byte> last_tokens_{kTokenBytes};
    DeviceBuffer<float> local_;
    std::unique_ptr<DeviceBuffer<float>> packed_output_;
    std::unique_ptr<DeviceBuffer<float>> strided_output_;
    std::unique_ptr<Graph> graph_;
};

void test(int ranks) {
    const auto packed = gather_layout(ranks, 0);
    const auto strided = gather_layout(ranks, kStride);
    const auto max_cols = *std::max_element(packed.columns_per_rank.begin(), packed.columns_per_rank.end());
    const CommPlan plan{kRows * max_cols * sizeof(float), 1, 2, 3};
    std::array<std::unique_ptr<CommBackend>, kMaxRanks> comms;
    std::array<std::exception_ptr, kMaxRanks> failures;
    std::vector<std::thread> setup;
    for (int rank = 0; rank < ranks; ++rank) {
        setup.emplace_back([&, rank] {
            try {
                CommOptions options;
                options.world_size = ranks;
                options.rank = rank;
                options.backend = "loopback";
                comms[rank] = make_comm_backend(plan, options);
            } catch (...) {
                failures[rank] = std::current_exception();
            }
        });
    }
    for (auto& thread : setup) thread.join();
    for (int rank = 0; rank < ranks; ++rank)
        if (failures[rank]) std::rethrow_exception(failures[rank]);

    std::vector<std::unique_ptr<RankTest>> tests;
    for (int rank = 0; rank < ranks; ++rank)
        tests.push_back(std::make_unique<RankTest>(*comms[rank], packed, strided));

    for (unsigned iteration = 0; iteration <= kReplays; ++iteration) {
        for (auto& rank : tests) rank->upload(iteration);
        for (auto& rank : tests) {
            if (iteration == 0) rank->enqueue();
            else rank->replay();
        }
        for (auto& rank : tests) rank->wait();
        for (auto& rank : tests) rank->verify(iteration);
        if (iteration == 0)
            for (auto& rank : tests) rank->capture();
    }
    std::printf("TP=%d passed eager and %u graph replays\n", ranks, kReplays);
}

}  // namespace
}  // namespace inkling::comm::tools

int main() {
    using namespace inkling::comm::tools;
    try {
        int devices = 0;
        const auto result = cudaGetDeviceCount(&devices);
        if (result == cudaErrorNoDevice || result == cudaErrorInsufficientDriver ||
            result == cudaErrorStubLibrary || (result == cudaSuccess && devices == 0)) {
            std::fprintf(stderr, "test_comm_tpN requires one working CUDA GPU and driver\n");
            return 77;
        }
        CUDA(result);
        CUDA(cudaSetDevice(0));
        for (int ranks : {1, 2, 4, 8}) test(ranks);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "test_comm_tpN: %s\n", error.what());
        return 1;
    }
}
