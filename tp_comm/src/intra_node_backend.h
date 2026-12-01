#pragma once

#include "intra_node_bootstrap.h"

#include <cuda.h>

namespace inkling::comm::detail {

std::unique_ptr<CommBackend> make_p2p_backend(const CommPlan& plan, const CommOptions& options,
                                             bool loopback);
std::unique_ptr<CommBackend> make_nvls_backend(const CommPlan& plan, const CommOptions& options);
bool nvls_supported(CUdevice device) noexcept;
void preload_nvls_kernels();

void driver_check(CUresult result, const char* operation);
#define INKLING_DRIVER(operation) ::inkling::comm::detail::driver_check((operation), #operation)

inline constexpr std::size_t kVectorBytes = 16;
std::size_t round_up(std::size_t size, std::size_t alignment);

class VmmHandle {
public:
    VmmHandle() = default;
    ~VmmHandle();
    VmmHandle(const VmmHandle&) = delete;
    VmmHandle& operator=(const VmmHandle&) = delete;
    void allocate(std::size_t bytes, const CUmemAllocationProp& properties);
    void create_multicast(const CUmulticastObjectProp& properties);
    void import_fd(int fd);
    void reset() noexcept;
    UniqueFd export_fd() const;
    CUmemGenericAllocationHandle get() const noexcept { return value_; }

private:
    CUmemGenericAllocationHandle value_ = 0;
    bool valid_ = false;
};

class VmmMapping {
public:
    VmmMapping() = default;
    ~VmmMapping();
    VmmMapping(const VmmMapping&) = delete;
    VmmMapping& operator=(const VmmMapping&) = delete;
    void map(const VmmHandle& handle, std::size_t bytes, std::size_t alignment, CUdevice device);
    void reset() noexcept;
    unsigned char* data() const noexcept { return reinterpret_cast<unsigned char*>(address_); }

private:
    CUdeviceptr address_ = 0;
    std::size_t bytes_ = 0;
    bool mapped_ = false;
};

class MulticastBuffer {
public:
    ~MulticastBuffer();
    bool create(const IntraNodeBootstrap& bootstrap, CUdevice device, int rank, int ranks,
                std::size_t slot_bytes, std::size_t allocation_granularity, bool required);
    bool bind(const IntraNodeBootstrap& bootstrap, const VmmHandle& allocation, bool required);
    void reset() noexcept;
    std::size_t size() const noexcept { return bytes_; }
    unsigned char* data() const noexcept { return mapping_.data(); }

private:
    VmmHandle handle_;
    VmmMapping mapping_;
    CUdevice device_ = 0;
    std::size_t bytes_ = 0;
    std::size_t alignment_ = 0;
    bool bound_ = false;
};

std::unique_ptr<CommBackend> make_intra_node_backend(const CommPlan& plan, const CommOptions& options,
                                                    IntraNodeTransport transport, bool loopback);

}  // namespace inkling::comm::detail
