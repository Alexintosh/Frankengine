#pragma once

#include "inkling_comm/comm_backend.h"

#include <cuda_runtime.h>

#include <type_traits>

namespace inkling::comm::detail {

struct alignas(128) PeerControl {
    std::uint64_t phase;
    std::uint64_t signature;
    std::uint64_t host_failed;
    std::uint64_t failed_epoch;
    std::uint64_t completed;
    CollectiveSite failed_site;
    int failure_reason;
};

struct PeerSlots {
    unsigned char* data[kMaxRanks]{};
    PeerControl* control[kMaxRanks]{};
};

enum class PeerFailure : int { timeout = 1, mismatch, remote };

inline constexpr unsigned kPeerThreads = 256;

inline unsigned peer_blocks(std::size_t work) {
    constexpr unsigned max_blocks = 256;
    const auto blocks = work / kPeerThreads + (work % kPeerThreads != 0);
    return blocks < max_blocks ? static_cast<unsigned>(blocks ? blocks : 1) : max_blocks;
}

__device__ inline std::uint64_t acquire(const std::uint64_t* address) {
    std::uint64_t value;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
    return value;
}

__device__ inline void release(std::uint64_t* address, std::uint64_t value) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(address), "l"(value) : "memory");
}

__device__ inline void fence_alias() {
    asm volatile("fence.proxy.alias;" ::: "memory");
}

__device__ inline std::size_t thread_index() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ inline std::size_t thread_stride() {
    return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}

template <class T>
__device__ float read_as_float(const unsigned char* data, std::size_t index) {
    if constexpr (std::is_same_v<T, Bf16>)
        return __bfloat162float(__ushort_as_bfloat16(
            __ldcg(reinterpret_cast<const unsigned short*>(data) + index)));
    else
        return __ldcg(reinterpret_cast<const float*>(data) + index);
}

template <class T>
__device__ T rank_order_sum(const PeerSlots& slots, int ranks, std::size_t index) {
    float value = read_as_float<T>(slots.data[0], index);
    for (int rank = 1; rank < ranks; ++rank)
        value = __fadd_rn(value, read_as_float<T>(slots.data[rank], index));
    if constexpr (std::is_same_v<T, Bf16>) return __float2bfloat16_rn(value);
    else return value;
}

void launch_multicast_reduce(PeerSlots slots, unsigned char* multicast, std::size_t slot_bytes,
                             std::size_t bytes, bool bf16, int rank, int ranks, cudaStream_t stream);

}  // namespace inkling::comm::detail
