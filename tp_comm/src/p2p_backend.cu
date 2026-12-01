#include "intra_node_backend.h"
#include "intra_node_kernels.cuh"
#include "roce_uma_detail.h"

#include <condition_variable>
#include <map>
#include <mutex>
#include <numeric>

namespace inkling::comm::detail {

void driver_check(CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS) return;
    const char* name = nullptr;
    const char* description = nullptr;
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &description);
    throw std::runtime_error(std::string(operation) + ": " + (name ? name : "CUDA driver error") +
                             (description ? std::string(": ") + description : ""));
}

std::size_t round_up(std::size_t size, std::size_t alignment) {
    const auto remainder = size % alignment;
    return remainder ? sum(size, alignment - remainder) : size;
}

VmmHandle::~VmmHandle() { reset(); }

void VmmHandle::reset() noexcept {
    if (valid_) cuMemRelease(value_);
    value_ = 0;
    valid_ = false;
}

void VmmHandle::allocate(std::size_t bytes, const CUmemAllocationProp& properties) {
    reset();
    INKLING_DRIVER(cuMemCreate(&value_, bytes, &properties, 0));
    valid_ = true;
}

void VmmHandle::create_multicast(const CUmulticastObjectProp& properties) {
    reset();
    INKLING_DRIVER(cuMulticastCreate(&value_, &properties));
    valid_ = true;
}

void VmmHandle::import_fd(int fd) {
    reset();
    require(fd >= 0, "missing CUDA shareable file descriptor");
    INKLING_DRIVER(cuMemImportFromShareableHandle(
        &value_, reinterpret_cast<void*>(static_cast<std::intptr_t>(fd)),
        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
    valid_ = true;
}

UniqueFd VmmHandle::export_fd() const {
    int fd = -1;
    INKLING_DRIVER(cuMemExportToShareableHandle(&fd, value_, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
    return UniqueFd(fd);
}

VmmMapping::~VmmMapping() { reset(); }

void VmmMapping::reset() noexcept {
    if (mapped_) cuMemUnmap(address_, bytes_);
    if (address_) cuMemAddressFree(address_, bytes_);
    mapped_ = false;
    address_ = 0;
}

void VmmMapping::map(const VmmHandle& handle, std::size_t bytes, std::size_t alignment, CUdevice device) {
    reset();
    bytes_ = bytes;
    INKLING_DRIVER(cuMemAddressReserve(&address_, bytes_, alignment, 0, 0));
    INKLING_DRIVER(cuMemMap(address_, bytes_, 0, handle.get(), 0));
    mapped_ = true;
    const CUmemAccessDesc access{{CU_MEM_LOCATION_TYPE_DEVICE, device}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    driver_check(cuMemSetAccess(address_, bytes_, &access, 1),
                 "cuMemSetAccess (intra-node backend requires direct access to every peer GPU)");
}

struct PeerDeviceIdentity {
    CUuuid uuid;
    int multicast;
};

struct PeerAllocationLayout {
    std::size_t total_bytes;
    std::size_t alignment;
    std::size_t control_offset;
};

namespace {

class DeviceScope {
public:
    explicit DeviceScope(int device) {
        INKLING_CUDA(cudaGetDevice(&previous_));
        changed_ = previous_ != device;
        if (changed_) INKLING_CUDA(cudaSetDevice(device));
    }
    ~DeviceScope() { if (changed_) cudaSetDevice(previous_); }

private:
    int previous_ = 0;
    bool changed_ = false;
};

void clear_control(PeerControl* control) {
    cudaStream_t stream;
    INKLING_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto result = cudaMemsetAsync(control, 0, sizeof(PeerControl), stream);
    if (result == cudaSuccess) result = cudaStreamSynchronize(stream);
    const auto destroy = cudaStreamDestroy(stream);
    INKLING_CUDA(result);
    INKLING_CUDA(destroy);
}

class LoopbackAllocation {
public:
    explicit LoopbackAllocation(std::size_t bytes) { INKLING_CUDA(cudaMalloc(&data, bytes)); }
    ~LoopbackAllocation() { cudaFree(data); }

    unsigned char* data = nullptr;
};

struct LoopbackGroup {
    LoopbackGroup(const CommPlan& p, const CommOptions& o)
        : plan(p), ranks(o.world_size), cuda_device(o.cuda_device) {}

    CommPlan plan;
    int ranks;
    int cuda_device;
    int ready = 0;
    const char* error = nullptr;
    std::array<std::unique_ptr<LoopbackAllocation>, kMaxRanks> allocations;
    std::mutex mutex;
    std::condition_variable changed;
};

bool same_plan(const CommPlan& a, const CommPlan& b) {
    return a.layout_hash == b.layout_hash && a.checkpoint_hash == b.checkpoint_hash &&
           a.schedule_hash == b.schedule_hash && a.max_payload_bytes == b.max_payload_bytes;
}

std::shared_ptr<LoopbackGroup> join_loopback(const CommPlan& plan, const CommOptions& options,
                                            std::size_t control_offset, PeerSlots& slots) {
    static std::mutex mutex;
    static std::map<std::pair<std::string, std::uint16_t>, std::weak_ptr<LoopbackGroup>> groups;
    const auto deadline = Clock::now() + options.bootstrap_timeout;
    std::shared_ptr<LoopbackGroup> group;
    {
        const std::lock_guard lock(mutex);
        for (auto it = groups.begin(); it != groups.end();) {
            if (it->second.expired()) it = groups.erase(it);
            else ++it;
        }
        auto& entry = groups[{options.bootstrap_dir, options.rendezvous_port}];
        group = entry.lock();
        if (!group) entry = group = std::make_shared<LoopbackGroup>(plan, options);
    }

    auto allocation = std::make_unique<LoopbackAllocation>(sum(control_offset, sizeof(PeerControl)));
    clear_control(reinterpret_cast<PeerControl*>(allocation->data + control_offset));

    std::unique_lock lock(group->mutex);
    if (group->ranks != options.world_size || group->cuda_device != options.cuda_device ||
        !same_plan(group->plan, plan) || group->allocations[options.rank]) {
        group->error = "loopback requires matching CommPlans and distinct ranks on one GPU";
    } else {
        group->allocations[options.rank] = std::move(allocation);
        ++group->ready;
    }
    group->changed.notify_all();
    if (!group->changed.wait_until(lock, deadline, [&] {
            return group->error || group->ready == group->ranks;
        })) {
        group->error = "loopback bootstrap timed out";
        group->changed.notify_all();
    }
    if (group->error) throw std::runtime_error(group->error);

    for (int r = 0; r < group->ranks; ++r) {
        slots.data[r] = group->allocations[r]->data;
        slots.control[r] = reinterpret_cast<PeerControl*>(slots.data[r] + control_offset);
    }
    return group;
}

class PeerMappings {
public:
    void create(const CommPlan& plan, const CommOptions& options, IntraNodeTransport transport,
                std::size_t slot_bytes, PeerSlots& slots) {
        INKLING_DRIVER(cuInit(0));
        INKLING_CUDA(cudaFree(0));
        IntraNodeBootstrap bootstrap(plan, options, transport);
        CUdevice device;
        INKLING_DRIVER(cuDeviceGet(&device, options.cuda_device));
        PeerDeviceIdentity local_device{};
        INKLING_DRIVER(cuDeviceGetUuid(&local_device.uuid, device));
        local_device.multicast = nvls_supported(device);
        const auto devices = bootstrap.allgather(local_device);
        bool all_multicast = true;
        for (int a = 0; a < options.world_size; ++a) {
            const auto& peer = devices.values[a];
            all_multicast = all_multicast && peer.multicast;
            for (int b = 0; b < a; ++b) {
                if (std::equal(std::begin(peer.uuid.bytes), std::end(peer.uuid.bytes),
                               std::begin(devices.values[b].uuid.bytes)))
                    throw std::invalid_argument("intra-node P2P and NVLS require distinct GPUs; use loopback on one GPU");
            }
        }
        if (transport == IntraNodeTransport::nvls && !all_multicast)
            throw std::runtime_error(
                "nvls requires multicast, VMM and POSIX FD handle support on every GPU");
        const bool require_multicast = transport == IntraNodeTransport::nvls;
        bool use_multicast = require_multicast ||
                             (transport == IntraNodeTransport::automatic && all_multicast);

        CUmemAllocationProp properties{};
        properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        properties.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
        std::size_t granularity = 0;
        INKLING_DRIVER(cuMemGetAllocationGranularity(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM));

        if (use_multicast) {
            use_multicast = multicast_.create(bootstrap, device, options.rank, options.world_size,
                                              slot_bytes, granularity, require_multicast);
        }

        const auto control_offset = round_up(std::max(slot_bytes, multicast_.size()), alignof(PeerControl));
        const auto bytes = round_up(sum(control_offset, sizeof(PeerControl)), granularity);
        local_allocation_.allocate(bytes, properties);
        mappings_[options.rank].map(local_allocation_, bytes, granularity, device);
        auto* local = mappings_[options.rank].data();
        clear_control(reinterpret_cast<PeerControl*>(local + control_offset));
        if (use_multicast && multicast_.size())
            multicast_.bind(bootstrap, local_allocation_, require_multicast);

        const auto exported = local_allocation_.export_fd();
        const auto allocations = bootstrap.allgather(PeerAllocationLayout{bytes, granularity, control_offset},
                                                     exported.get());
        for (int r = 0; r < options.world_size; ++r) {
            const auto& remote = allocations.values[r];
            if (r != options.rank) {
                require(remote.total_bytes % granularity == 0,
                        "remote VMM allocation size is incompatible with local granularity");
                VmmHandle imported;
                imported.import_fd(allocations.fds[r].get());
                mappings_[r].map(imported, remote.total_bytes, std::lcm(remote.alignment, granularity), device);
            }
            slots.data[r] = mappings_[r].data();
            slots.control[r] = reinterpret_cast<PeerControl*>(slots.data[r] + remote.control_offset);
        }
        // Every rank holds a reference to every allocation before exporters leave.
        bootstrap.allgather(std::uint8_t{0});
    }

    unsigned char* multicast() const noexcept { return multicast_.data(); }

private:
    VmmHandle local_allocation_;
    std::array<VmmMapping, kMaxRanks> mappings_;
    MulticastBuffer multicast_;
};

__device__ std::uint64_t global_time() {
    std::uint64_t ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}

__device__ void fail(PeerControl* local, std::uint64_t epoch, CollectiveSite site, PeerFailure reason) {
    local->failed_site = site;
    local->failure_reason = static_cast<int>(reason);
    release(&local->failed_epoch, epoch);
}

// The low bit reverses sense between ready and finished. The higher bits
// distinguish successive collectives, including reuse of a captured graph.
template <bool Ready>
__global__ void peer_barrier(PeerSlots slots, int rank, int ranks, std::uint64_t signature,
                             CollectiveSite site, std::uint64_t timeout_ns) {
    auto* local = slots.control[rank];
    if (acquire(&local->failed_epoch)) return;
    const auto phase = local->phase + 1;
    const auto epoch = (phase + 1) / 2;
    if constexpr (Ready) local->signature = signature;
    release(&local->phase, phase);

    const auto start = global_time();
    for (int r = 0; r < ranks; ++r) {
        if (r == rank) continue;
        const auto* peer = slots.control[r];
        for (;;) {
            if (acquire(&peer->failed_epoch)) {
                fail(local, epoch, site, PeerFailure::remote);
                return;
            }
            if (acquire(&peer->phase) >= phase) break;
            if (global_time() - start >= timeout_ns) {
                fail(local, epoch, site, PeerFailure::timeout);
                return;
            }
            __nanosleep(128);
        }
        if constexpr (Ready) {
            if (acquire(&peer->signature) != signature) {
                fail(local, epoch, site, PeerFailure::mismatch);
                return;
            }
        }
    }
    if constexpr (!Ready) local->completed = epoch;
}

__device__ void copy_payload(unsigned char* dst, const unsigned char* src, std::size_t bytes,
                             std::size_t padded_bytes) {
    std::size_t copied = 0;
    if ((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src)) % kVectorBytes == 0) {
        const auto vectors = bytes / kVectorBytes;
        auto* out = reinterpret_cast<uint4*>(dst);
        const auto* in = reinterpret_cast<const uint4*>(src);
        for (auto i = thread_index(); i < vectors; i += thread_stride()) out[i] = __ldcg(in + i);
        copied = vectors * kVectorBytes;
    }
    for (auto i = copied + thread_index(); i < padded_bytes; i += thread_stride())
        dst[i] = i < bytes ? __ldcg(src + i) : 0;
}

__global__ void pack(PeerSlots slots, int rank, const unsigned char* src, std::size_t bytes,
                     std::size_t padded_bytes, bool multicast) {
    if (acquire(&slots.control[rank]->failed_epoch)) return;
    copy_payload(slots.data[rank], src, bytes, padded_bytes);
    if (multicast) fence_alias();
}

template <class T>
__global__ void reduce(PeerSlots slots, int rank, int ranks, T* dst, std::size_t count) {
    if (acquire(&slots.control[rank]->failed_epoch)) return;
    for (auto i = thread_index(); i < count; i += thread_stride())
        dst[i] = rank_order_sum<T>(slots, ranks, i);
}

__global__ void copy_from_slot(PeerSlots slots, int rank, int root, unsigned char* dst,
                               std::size_t bytes, std::size_t offset, bool multicast) {
    if (acquire(&slots.control[rank]->failed_epoch)) return;
    if (multicast) fence_alias();
    copy_payload(dst, slots.data[root] + offset, bytes, bytes);
}

__global__ void allgather(PeerSlots slots, int rank, unsigned char* dst, std::size_t bytes) {
    if (acquire(&slots.control[rank]->failed_epoch)) return;
    copy_payload(dst + blockIdx.y * bytes, slots.data[blockIdx.y], bytes, bytes);
}

struct GatherShape {
    std::size_t rows;
    std::size_t stride;
    std::size_t width[kMaxRanks];
    std::size_t offset[kMaxRanks];
};

__global__ void gather(PeerSlots slots, int root, unsigned char* dst, GatherShape shape) {
    if (acquire(&slots.control[root]->failed_epoch)) return;
    const int r = blockIdx.y;
    const auto width = shape.width[r];
    const auto count = shape.rows * width;
    if (reinterpret_cast<std::uintptr_t>(dst) % alignof(float) == 0) {
        const auto* local = reinterpret_cast<const float*>(slots.data[r]);
        auto* output = reinterpret_cast<float*>(dst);
        for (auto i = thread_index(); i < count; i += thread_stride()) {
            const auto offset = (i / width) * shape.stride + shape.offset[r] + i % width;
            output[offset] = __ldcg(local + i);
        }
    } else {
        for (auto i = thread_index(); i < count * sizeof(float); i += thread_stride()) {
            const auto element = i / sizeof(float);
            const auto offset = (element / width) * shape.stride + shape.offset[r] + element % width;
            dst[offset * sizeof(float) + i % sizeof(float)] = __ldcg(slots.data[r] + i);
        }
    }
}

void preload_peer_kernels() {
    cudaFuncAttributes attr{};
    INKLING_CUDA(cudaFuncGetAttributes(&attr, peer_barrier<true>));
    INKLING_CUDA(cudaFuncGetAttributes(&attr, peer_barrier<false>));
    INKLING_CUDA(cudaFuncGetAttributes(&attr, pack));
    INKLING_CUDA(cudaFuncGetAttributes(&attr, reduce<float>));
    INKLING_CUDA(cudaFuncGetAttributes(&attr, reduce<Bf16>));
    INKLING_CUDA(cudaFuncGetAttributes(&attr, copy_from_slot));
    INKLING_CUDA(cudaFuncGetAttributes(&attr, allgather));
    INKLING_CUDA(cudaFuncGetAttributes(&attr, gather));
    preload_nvls_kernels();
}

using Byte = unsigned char;

template <class... Fields>
std::uint64_t signature(Kind kind, CollectiveSite site, Fields... fields) {
    std::uint64_t hash = 14695981039346656037ull;
    const auto feed = [&hash](std::uint64_t value) {
        hash = (hash ^ value) * 1099511628211ull;
    };
    feed(static_cast<std::uint8_t>(kind));
    feed(site.schedule_id);
    feed(site.op_index);
    (feed(fields), ...);
    return hash;
}

class IntraNodeCommBackend final : public CommBackend {
public:
    IntraNodeCommBackend(const CommPlan& plan, const CommOptions& options, IntraNodeTransport transport,
                         bool loopback)
        : rank_(options.rank), ranks_(options.world_size), device_(options.cuda_device),
          capacity_(plan.max_payload_bytes), slot_bytes_(round_up(capacity_, kVectorBytes)),
          timeout_ns_(std::chrono::duration_cast<std::chrono::nanoseconds>(options.timeout).count()) {
        if (loopback) {
            int concurrent = 0;
            INKLING_CUDA(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentKernels, device_));
            require(concurrent, "loopback requires a CUDA device with concurrent kernels");
            loopback_ = join_loopback(plan, options, round_up(slot_bytes_, alignof(PeerControl)), slots_);
        } else {
            mappings_.create(plan, options, transport, slot_bytes_, slots_);
        }
        INKLING_CUDA(cudaStreamCreateWithFlags(&control_stream_, cudaStreamNonBlocking));
        preload_peer_kernels();
    }

    ~IntraNodeCommBackend() override {
        if (control_stream_) {
            int previous = -1;
            const bool restore = cudaGetDevice(&previous) == cudaSuccess && previous != device_;
            if (restore) cudaSetDevice(device_);
            cudaStreamDestroy(control_stream_);
            if (restore) cudaSetDevice(previous);
        }
    }

    int rank() const noexcept override { return rank_; }
    int world_size() const noexcept override { return ranks_; }

    void allreduce_bf16(DeviceSpan<const Bf16> src, DeviceSpan<Bf16> dst,
                        CollectiveSite site, cudaStream_t stream) override {
        allreduce(src, dst, Kind::bf16, site, stream);
    }

    void allreduce_f32(DeviceSpan<const float> src, DeviceSpan<float> dst,
                       CollectiveSite site, cudaStream_t stream) override {
        allreduce(src, dst, Kind::f32, site, stream);
    }

    void allgather_small(DeviceBytes src, MutableDeviceBytes dst,
                         CollectiveSite site, cudaStream_t stream) override {
        valid_span(src);
        valid_span(dst);
        require(dst.size >= product(src.size, ranks_), "allgather destination is too small");
        stage(reinterpret_cast<const Byte*>(src.data), src.size, false, stream);
        ready(signature(Kind::allgather, site, src.size), site, stream);
        if (src.size)
            allgather<<<dim3(peer_blocks(src.size / kVectorBytes), ranks_), kPeerThreads, 0, stream>>>(
                slots_, rank_, reinterpret_cast<Byte*>(dst.data), src.size);
        finish(site, stream);
    }

    void broadcast_tokens(MutableDeviceBytes record, int root,
                          CollectiveSite site, cudaStream_t stream) override {
        valid_span(record);
        require(root >= 0 && root < ranks_, "invalid collective root");
        check_capacity(record.size);
        auto* data = reinterpret_cast<Byte*>(record.data);
        if (rank_ == root) stage(data, record.size, false, stream);
        ready(signature(Kind::broadcast, site, record.size, root), site, stream);
        if (rank_ != root && record.size)
            copy_from_slot<<<peer_blocks(record.size / kVectorBytes), kPeerThreads, 0, stream>>>(
                slots_, rank_, root, data, record.size, 0, false);
        finish(site, stream);
    }

    void gather_rows_to_root(DeviceSpan<const float> local, MutableDeviceBytes dst,
                             const GatherLayout& layout, int root,
                             CollectiveSite site, cudaStream_t stream) override {
        const auto sizes = row_sizes(layout, ranks_);
        validate_gather(local, dst, sizes, rank_, root, ranks_);
        GatherShape shape{};
        shape.rows = layout.rows;
        shape.stride = sizes.stride;
        std::size_t offset = 0;
        std::size_t max_bytes = 0;
        auto hash = signature(Kind::gather_rows, site, layout.rows, sizes.stride, root);
        for (int r = 0; r < ranks_; ++r) {
            shape.width[r] = layout.columns_per_rank[r];
            shape.offset[r] = offset;
            offset += shape.width[r];
            hash = (hash ^ shape.width[r]) * 1099511628211ull;
            max_bytes = std::max(max_bytes, sizes.rank_bytes[r]);
        }
        check_capacity(max_bytes);
        stage(reinterpret_cast<const Byte*>(local.data), sizes.rank_bytes[rank_], false, stream);
        ready(hash, site, stream);
        if (rank_ == root && max_bytes)
            gather<<<dim3(peer_blocks(max_bytes / sizeof(float)), ranks_), kPeerThreads, 0, stream>>>(
                slots_, root, reinterpret_cast<Byte*>(dst.data), shape);
        finish(site, stream);
    }

    CommStatus status() const override {
        const auto control = read_control();
        if (!control.failed_epoch) return {};
        const char* message = "intra-node collective failed";
        switch (static_cast<PeerFailure>(control.failure_reason)) {
        case PeerFailure::timeout: message = "intra-node device barrier timed out"; break;
        case PeerFailure::mismatch: message = "intra-node collective site or shape mismatch"; break;
        case PeerFailure::remote: message = "intra-node peer reported a collective failure"; break;
        }
        return {false, control.failed_epoch, control.failed_site, message};
    }

    CommStats stats() const override {
        CommStats stats;
        stats.completed = read_control().completed;
        return stats;
    }

    CommTrace last_trace() const override { return {}; }

    DeviceHealth device_health() const noexcept override {
        return {&slots_.control[rank_]->host_failed, &slots_.control[rank_]->failed_epoch};
    }

private:
    template <class T>
    void allreduce(DeviceSpan<const T> src, DeviceSpan<T> dst, Kind kind,
                   CollectiveSite site, cudaStream_t stream) {
        valid_span(src);
        valid_span(dst);
        require(dst.size >= src.size, "allreduce destination is too small");
        const auto bytes = product(src.size, sizeof(T));
        auto* multicast = mappings_.multicast();
        stage(reinterpret_cast<const Byte*>(src.data), bytes, multicast != nullptr, stream);
        ready(signature(kind, site, bytes), site, stream);
        if (multicast && bytes) {
            launch_multicast_reduce(slots_, multicast, slot_bytes_, bytes, kind == Kind::bf16,
                                    rank_, ranks_, stream);
            finish(site, stream);
            copy_from_slot<<<peer_blocks(bytes / kVectorBytes), kPeerThreads, 0, stream>>>(
                slots_, rank_, rank_, reinterpret_cast<Byte*>(dst.data), bytes, slot_bytes_, true);
            INKLING_CUDA(cudaGetLastError());
        } else {
            if (bytes)
                reduce<<<peer_blocks(src.size), kPeerThreads, 0, stream>>>(slots_, rank_, ranks_, dst.data, src.size);
            finish(site, stream);
        }
    }

    void check_capacity(std::size_t bytes) const {
        require(bytes <= capacity_, "collective payload exceeds CommPlan capacity");
    }

    void stage(const Byte* src, std::size_t bytes, bool multicast, cudaStream_t stream) {
        check_capacity(bytes);
        if (!bytes) return;
        const auto padded = multicast ? round_up(bytes, kVectorBytes) : bytes;
        pack<<<peer_blocks(padded / kVectorBytes), kPeerThreads, 0, stream>>>(
            slots_, rank_, src, bytes, padded, multicast);
    }

    void ready(std::uint64_t hash, CollectiveSite site, cudaStream_t stream) {
        peer_barrier<true><<<1, 1, 0, stream>>>(slots_, rank_, ranks_, hash, site, timeout_ns_);
    }

    void finish(CollectiveSite site, cudaStream_t stream) {
        peer_barrier<false><<<1, 1, 0, stream>>>(slots_, rank_, ranks_, 0, site, timeout_ns_);
        INKLING_CUDA(cudaGetLastError());
    }

    PeerControl read_control() const {
        DeviceScope device(device_);
        PeerControl control{};
        INKLING_CUDA(cudaMemcpyAsync(&control, slots_.control[rank_], sizeof(control),
                                     cudaMemcpyDeviceToHost, control_stream_));
        INKLING_CUDA(cudaStreamSynchronize(control_stream_));
        return control;
    }

    int rank_;
    int ranks_;
    int device_;
    std::size_t capacity_;
    std::size_t slot_bytes_;
    std::uint64_t timeout_ns_;
    cudaStream_t control_stream_ = nullptr;
    PeerSlots slots_{};
    std::shared_ptr<LoopbackGroup> loopback_;
    PeerMappings mappings_;
};

}  // namespace

std::unique_ptr<CommBackend> make_intra_node_backend(const CommPlan& plan, const CommOptions& options,
                                                    IntraNodeTransport transport, bool loopback) {
    require(options.world_size == 2 || options.world_size == 4 || options.world_size == 8,
            "intra-node backend requires world size 2, 4 or 8");
    require(plan.max_payload_bytes > 0, "intra-node backend requires a nonzero CommPlan capacity");
    require(options.timeout >= std::chrono::milliseconds(1) && options.timeout <= std::chrono::minutes(1),
            "intra-node timeout must be between 1 and 60000 ms");
    require(options.bootstrap_timeout >= std::chrono::milliseconds(1) &&
            options.bootstrap_timeout <= std::chrono::minutes(1),
            "intra-node bootstrap timeout must be between 1 and 60000 ms");
    return std::make_unique<IntraNodeCommBackend>(plan, options, transport, loopback);
}

std::unique_ptr<CommBackend> make_p2p_backend(const CommPlan& plan, const CommOptions& options, bool loopback) {
    return make_intra_node_backend(plan, options, IntraNodeTransport::p2p, loopback);
}

}  // namespace inkling::comm::detail
