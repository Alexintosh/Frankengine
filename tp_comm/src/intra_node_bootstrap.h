#pragma once

#include "inkling_comm/comm_backend.h"

#include <type_traits>

namespace inkling::comm::detail {

class UniqueFd {
public:
    explicit UniqueFd(int fd = -1) noexcept : fd_(fd) {}
    ~UniqueFd();
    UniqueFd(UniqueFd&& other) noexcept;
    UniqueFd& operator=(UniqueFd&& other) noexcept;

    int get() const noexcept { return fd_; }
    explicit operator bool() const noexcept { return fd_ >= 0; }

private:
    int fd_;
};

enum class IntraNodeTransport : std::uint32_t { p2p = 1, nvls = 2, automatic = 3 };

// Established connections carry setup messages in collective order. The
// deadline covers the entire startup, including CUDA calls between exchanges.
class IntraNodeBootstrap {
public:
    IntraNodeBootstrap(const CommPlan& plan, const CommOptions& options, IntraNodeTransport transport);
    IntraNodeBootstrap(const IntraNodeBootstrap&) = delete;
    IntraNodeBootstrap& operator=(const IntraNodeBootstrap&) = delete;

    int world_size() const noexcept { return ranks_; }

    template <class T>
    struct Exchange {
        std::array<T, kMaxRanks> values{};
        std::array<UniqueFd, kMaxRanks> fds;
    };

    // T is a fixed-size wire record shared by ranks running the same build.
    // The returned descriptors belong to the caller, including a duplicate of
    // its local descriptor if supplied.
    template <class T>
    Exchange<T> allgather(const T& value, int fd = -1) const {
        static_assert(std::is_trivially_copyable_v<T>);
        Exchange<T> result;
        exchange(&value, sizeof(value), fd, result.values.data(), result.fds);
        return result;
    }

private:
    using Deadline = std::chrono::steady_clock::time_point;
    struct SocketPath {
        std::string value;
        bool bound = false;
        ~SocketPath();
    };

    void exchange(const void* value, std::size_t bytes, int fd, void* values,
                  std::array<UniqueFd, kMaxRanks>& fds) const;

    int rank_;
    int ranks_;
    Deadline deadline_;
    SocketPath path_;
    std::array<UniqueFd, kMaxRanks> peers_;
};

}  // namespace inkling::comm::detail
