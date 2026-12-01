#include "intra_node_backend.h"
#include "intra_node_kernels.cuh"
#include "roce_uma_detail.h"

#include <numeric>
#include <string>

namespace inkling::comm::detail {
bool nvls_supported(CUdevice device) noexcept {
    int multicast = 0;
    int vmm = 0;
    int posix_fd = 0;
    return cuDeviceGetAttribute(&multicast, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, device) == CUDA_SUCCESS &&
           multicast != 0 &&
           cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device) ==
               CUDA_SUCCESS &&
           vmm != 0 &&
           cuDeviceGetAttribute(&posix_fd, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, device) ==
               CUDA_SUCCESS &&
           posix_fd != 0;
}

namespace {

template <bool Bf16Reduction>
__global__ void multicast_reduce(PeerSlots slots, unsigned char* multicast, std::size_t slot_bytes,
                                 std::size_t bytes, int rank, int ranks) {
    if (acquire(&slots.control[rank]->failed_epoch)) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    fence_alias();
    const auto vectors = bytes / kVectorBytes + (bytes % kVectorBytes != 0);
    // Each vector has one writer. The multicast store distributes that vector
    // to the output half of every rank's allocation.
    for (auto v = rank + thread_index() * ranks; v < vectors; v += thread_stride() * ranks) {
        const auto* src = multicast + v * kVectorBytes;
        auto* dst = multicast + slot_bytes + v * kVectorBytes;
        if constexpr (Bf16Reduction) {
            unsigned x, y, z, w;
            asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 "
                         "{%0, %1, %2, %3}, [%4];"
                         : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(src) : "memory");
            asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
        } else {
            float a, b, c, d;
            asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 "
                         "{%0, %1, %2, %3}, [%4];"
                         : "=f"(a), "=f"(b), "=f"(c), "=f"(d) : "l"(src) : "memory");
            asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
        }
    }
    fence_alias();
#else
    (void)multicast;
    using T = std::conditional_t<Bf16Reduction, Bf16, float>;
    auto* out = reinterpret_cast<T*>(slots.data[rank] + slot_bytes);
    for (auto i = thread_index(); i < bytes / sizeof(T); i += thread_stride())
        out[i] = rank_order_sum<T>(slots, ranks, i);
#endif
}

struct GranularityReport {
    std::size_t granularity;
    int ok;
};

bool all_ok(const std::array<int, kMaxRanks>& flags, int ranks) {
    for (int r = 0; r < ranks; ++r)
        if (!flags[r]) return false;
    return true;
}

}  // namespace

MulticastBuffer::~MulticastBuffer() { reset(); }

void MulticastBuffer::reset() noexcept {
    mapping_.reset();
    if (bound_) cuMulticastUnbind(handle_.get(), device_, 0, bytes_);
    bound_ = false;
    handle_.reset();
    bytes_ = 0;
    alignment_ = 0;
}

bool MulticastBuffer::create(const IntraNodeBootstrap& bootstrap, CUdevice device, int rank, int ranks,
                             std::size_t slot_bytes, std::size_t allocation_granularity, bool required) {
    reset();
    device_ = device;
    CUmulticastObjectProp properties{};
    properties.numDevices = ranks;
    properties.size = product(slot_bytes, 2);
    properties.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

    std::size_t multicast_granularity = 0;
    std::string local_error;
    int local_ok = 1;
    try {
        INKLING_DRIVER(cuMulticastGetGranularity(&multicast_granularity, &properties,
                                                CU_MULTICAST_GRANULARITY_MINIMUM));
    } catch (const std::exception& error) {
        local_ok = 0;
        local_error = error.what();
    }
    const auto local_gran = local_ok ? std::lcm(multicast_granularity, allocation_granularity) : allocation_granularity;
    const auto reports = bootstrap.allgather(GranularityReport{local_gran, local_ok});
    bool group_ok = true;
    alignment_ = 1;
    for (int r = 0; r < ranks; ++r) {
        group_ok = group_ok && reports.values[r].ok != 0;
        if (reports.values[r].granularity)
            alignment_ = std::lcm(alignment_, reports.values[r].granularity);
    }
    if (!group_ok) {
        reset();
        if (required)
            throw std::runtime_error(local_error.empty() ? "NVLS multicast granularity query failed on peer"
                                                         : local_error);
        return false;
    }
    properties.size = bytes_ = round_up(properties.size, alignment_);

    UniqueFd exported;
    local_ok = 1;
    local_error.clear();
    if (rank == 0) {
        try {
            handle_.create_multicast(properties);
            exported = handle_.export_fd();
        } catch (const std::exception& error) {
            local_ok = 0;
            local_error = error.what();
        }
    }
    const auto handles = bootstrap.allgather(local_ok, exported.get());
    if (!handles.values[0]) {
        reset();
        if (required)
            throw std::runtime_error(local_error.empty() ? "NVLS multicast creation failed on rank 0" : local_error);
        return false;
    }

    local_ok = 1;
    local_error.clear();
    try {
        if (rank != 0) handle_.import_fd(handles.fds[0].get());
        INKLING_DRIVER(cuMulticastAddDevice(handle_.get(), device_));
    } catch (const std::exception& error) {
        local_ok = 0;
        local_error = error.what();
    }
    // Bind and map can block in the driver until the entire team has joined.
    const auto joined = bootstrap.allgather(local_ok);
    if (!all_ok(joined.values, ranks)) {
        reset();
        if (required)
            throw std::runtime_error(local_error.empty() ? "NVLS multicast device join failed on peer" : local_error);
        return false;
    }
    return true;
}

bool MulticastBuffer::bind(const IntraNodeBootstrap& bootstrap, const VmmHandle& allocation, bool required) {
    int local_ok = 1;
    std::string local_error;
    try {
        INKLING_DRIVER(cuMulticastBindMem(handle_.get(), 0, allocation.get(), 0, bytes_, 0));
        bound_ = true;
    } catch (const std::exception& error) {
        local_ok = 0;
        local_error = error.what();
    }
    const auto bound = bootstrap.allgather(local_ok);
    if (!all_ok(bound.values, bootstrap.world_size())) {
        reset();
        if (required)
            throw std::runtime_error(local_error.empty() ? "NVLS multicast bind failed on peer" : local_error);
        return false;
    }

    local_ok = 1;
    local_error.clear();
    try {
        mapping_.map(handle_, bytes_, alignment_, device_);
    } catch (const std::exception& error) {
        local_ok = 0;
        local_error = error.what();
    }
    const auto mapped = bootstrap.allgather(local_ok);
    if (!all_ok(mapped.values, bootstrap.world_size())) {
        reset();
        if (required)
            throw std::runtime_error(local_error.empty() ? "NVLS multicast map failed on peer" : local_error);
        return false;
    }
    return true;
}

void preload_nvls_kernels() {
    cudaFuncAttributes attr{};
    INKLING_CUDA(cudaFuncGetAttributes(&attr, multicast_reduce<true>));
    INKLING_CUDA(cudaFuncGetAttributes(&attr, multicast_reduce<false>));
}

void launch_multicast_reduce(PeerSlots slots, unsigned char* multicast, std::size_t slot_bytes,
                             std::size_t bytes, bool bf16, int rank, int ranks, cudaStream_t stream) {
    const auto blocks = peer_blocks(bytes / kVectorBytes / ranks + 1);
    if (bf16)
        multicast_reduce<true><<<blocks, kPeerThreads, 0, stream>>>(
            slots, multicast, slot_bytes, bytes, rank, ranks);
    else
        multicast_reduce<false><<<blocks, kPeerThreads, 0, stream>>>(
            slots, multicast, slot_bytes, bytes, rank, ranks);
}

std::unique_ptr<CommBackend> make_nvls_backend(const CommPlan& plan, const CommOptions& options) {
    return make_intra_node_backend(plan, options, IntraNodeTransport::nvls, false);
}

}  // namespace inkling::comm::detail
