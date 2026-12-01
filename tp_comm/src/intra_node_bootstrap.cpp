#include "intra_node_bootstrap.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace inkling::comm::detail {
namespace {

using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;

[[noreturn]] void socket_error(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

[[noreturn]] void bootstrap_timeout() {
    throw std::runtime_error("intra-node bootstrap timed out");
}

void wait_for(int fd, short events, Deadline deadline) {
    for (;;) {
        const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
        if (remaining.count() <= 0) bootstrap_timeout();
        const int timeout = static_cast<int>(std::min<std::int64_t>(remaining.count(),
                                                                   std::numeric_limits<int>::max()));
        pollfd waiter{fd, events, 0};
        const int ready = poll(&waiter, 1, timeout);
        if (ready > 0) return;  // Let the socket call report a hangup or error.
        if (ready < 0 && errno != EINTR) socket_error("poll intra-node socket");
    }
}

void configure_socket(int fd) {
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) < 0 || fcntl(fd, F_SETFL, O_NONBLOCK) < 0)
        socket_error("configure intra-node socket");
#ifdef SO_NOSIGPIPE
    const int enabled = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, sizeof(enabled)) < 0)
        socket_error("set SO_NOSIGPIPE");
#endif
}

UniqueFd new_socket() {
    UniqueFd fd(socket(AF_UNIX, SOCK_STREAM, 0));
    if (!fd) socket_error("create intra-node socket");
    configure_socket(fd.get());
    return fd;
}

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

bool retry_io() { return errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK; }

template <class Transfer>
ssize_t socket_io(int fd, short events, Deadline deadline, Transfer transfer, const char* operation) {
    for (;;) {
        wait_for(fd, events, deadline);
        const auto n = transfer();
        if (n > 0) return n;
        if (n == 0) throw std::runtime_error("intra-node bootstrap peer disconnected");
        if (!retry_io()) socket_error(operation);
    }
}

void send_bytes(int fd, const void* data, std::size_t bytes, Deadline deadline) {
    auto* cursor = static_cast<const char*>(data);
    while (bytes) {
        const auto n = socket_io(fd, POLLOUT, deadline, [&] {
            return send(fd, cursor, bytes, kSendFlags);
        }, "send intra-node bootstrap bytes");
        cursor += n;
        bytes -= n;
    }
}

void receive_bytes(int fd, void* data, std::size_t bytes, Deadline deadline) {
    auto* cursor = static_cast<char*>(data);
    while (bytes) {
        const auto n = socket_io(fd, POLLIN, deadline, [&] {
            return recv(fd, cursor, bytes, 0);
        }, "receive intra-node bootstrap bytes");
        cursor += n;
        bytes -= n;
    }
}

void send_frame(int socket, const void* data, std::size_t bytes, int fd, Deadline deadline) {
    // Attach ancillary data to exactly one byte on the stream. Subsequent
    // reads can therefore handle partial payloads without losing descriptors.
    char marker = fd >= 0;
    iovec iov{&marker, 1};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr message{};
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    if (fd >= 0) {
        message.msg_control = control;
        message.msg_controllen = sizeof(control);
        auto* header = CMSG_FIRSTHDR(&message);
        header->cmsg_level = SOL_SOCKET;
        header->cmsg_type = SCM_RIGHTS;
        header->cmsg_len = CMSG_LEN(sizeof(fd));
        std::memcpy(CMSG_DATA(header), &fd, sizeof(fd));
    }
    socket_io(socket, POLLOUT, deadline, [&] {
        return sendmsg(socket, &message, kSendFlags);
    }, "send intra-node bootstrap descriptor");
    send_bytes(socket, data, bytes, deadline);
}

UniqueFd receive_frame(int socket, void* data, std::size_t bytes, Deadline deadline) {
    char marker = 0;
    iovec iov{&marker, 1};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr message{};
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    message.msg_control = control;
#ifdef MSG_CMSG_CLOEXEC
    constexpr int flags = MSG_CMSG_CLOEXEC;
#else
    constexpr int flags = 0;
#endif
    socket_io(socket, POLLIN, deadline, [&] {
        message.msg_controllen = sizeof(control);
        return recvmsg(socket, &message, flags);
    }, "receive intra-node bootstrap descriptor");

    UniqueFd fd;
    bool valid = !(message.msg_flags & MSG_CTRUNC);
    for (auto* header = CMSG_FIRSTHDR(&message); header; header = CMSG_NXTHDR(&message, header)) {
        if (header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS ||
            header->cmsg_len < CMSG_LEN(0)) {
            valid = false;
            continue;
        }
        const auto length = header->cmsg_len - CMSG_LEN(0);
        if (length != sizeof(int) || fd) valid = false;
        for (std::size_t i = 0; i + sizeof(int) <= length; i += sizeof(int)) {
            int received = -1;
            std::memcpy(&received, CMSG_DATA(header) + i, sizeof(received));
            UniqueFd owned(received);
            if (!fd) fd = std::move(owned);
        }
    }
    if (!valid || marker != static_cast<char>(static_cast<bool>(fd)))
        throw std::runtime_error("invalid intra-node bootstrap descriptor frame");
#ifndef MSG_CMSG_CLOEXEC
    if (fd && fcntl(fd.get(), F_SETFD, FD_CLOEXEC) < 0) socket_error("configure received descriptor");
#endif
    receive_bytes(socket, data, bytes, deadline);
    return fd;
}

UniqueFd accept_peer(int listener, Deadline deadline) {
    for (;;) {
        wait_for(listener, POLLIN, deadline);
        UniqueFd peer(accept(listener, nullptr, nullptr));
        if (peer) {
            configure_socket(peer.get());
            return peer;
        }
        if (!retry_io()) socket_error("accept intra-node peer");
    }
}

UniqueFd connect_to_root(const sockaddr_un& address, Deadline deadline) {
    while (Clock::now() < deadline) {
        auto peer = new_socket();
        if (connect(peer.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0)
            return peer;
        int error = errno;
        if (error == EINPROGRESS) {
            wait_for(peer.get(), POLLOUT, deadline);
            socklen_t bytes = sizeof(error);
            if (getsockopt(peer.get(), SOL_SOCKET, SO_ERROR, &error, &bytes) < 0)
                socket_error("query intra-node connection");
            if (!error) return peer;
        }
        if (error != ENOENT && error != ECONNREFUSED && error != EAGAIN && error != EWOULDBLOCK &&
            error != EINTR) {
            errno = error;
            socket_error("connect to intra-node rank 0");
        }
        std::this_thread::sleep_until(std::min(deadline, Clock::now() + std::chrono::milliseconds(10)));
    }
    bootstrap_timeout();
}

struct PlanHello {
    std::uint64_t magic = 0x494e4b4c494e4701ull;
    std::uint64_t layout_hash;
    std::uint64_t checkpoint_hash;
    std::uint64_t schedule_hash;
    std::uint64_t max_payload_bytes;
    std::uint32_t rank;
    std::uint32_t world_size;
    IntraNodeTransport transport;
    std::uint32_t reserved = 0;
};

const char* mismatch(const PlanHello& local, const PlanHello& peer) {
    if (peer.magic != local.magic) return "protocol version";
    if (peer.world_size != local.world_size) return "world_size";
    if (peer.transport != local.transport) return "backend";
    if (peer.layout_hash != local.layout_hash) return "layout_hash";
    if (peer.checkpoint_hash != local.checkpoint_hash) return "checkpoint_hash";
    if (peer.schedule_hash != local.schedule_hash) return "schedule_hash";
    if (peer.max_payload_bytes != local.max_payload_bytes) return "max_payload_bytes";
    return nullptr;
}

}  // namespace

UniqueFd::~UniqueFd() { if (fd_ >= 0) close(fd_); }
UniqueFd::UniqueFd(UniqueFd&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
UniqueFd& UniqueFd::operator=(UniqueFd&& other) noexcept {
    if (this != &other) {
        if (fd_ >= 0) close(fd_);
        fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
}

IntraNodeBootstrap::SocketPath::~SocketPath() { if (bound) unlink(value.c_str()); }

IntraNodeBootstrap::IntraNodeBootstrap(const CommPlan& plan, const CommOptions& options,
                                       IntraNodeTransport transport)
    : rank_(options.rank), ranks_(options.world_size),
      deadline_(Clock::now() + options.bootstrap_timeout) {
    if ((ranks_ != 2 && ranks_ != 4 && ranks_ != 8) || rank_ < 0 || rank_ >= ranks_)
        throw std::invalid_argument("invalid intra-node bootstrap rank or world size");
    if (options.bootstrap_dir.empty() || !options.rendezvous_port)
        throw std::invalid_argument("intra-node bootstrap requires a directory and port");
    path_.value = options.bootstrap_dir + "/tp-" + std::to_string(options.rendezvous_port) + ".sock";
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (path_.value.size() >= sizeof(address.sun_path))
        throw std::invalid_argument("intra-node bootstrap socket path is too long");
    std::memcpy(address.sun_path, path_.value.c_str(), path_.value.size() + 1);

    PlanHello hello{PlanHello{}.magic, plan.layout_hash, plan.checkpoint_hash, plan.schedule_hash,
                    plan.max_payload_bytes, static_cast<std::uint32_t>(rank_),
                    static_cast<std::uint32_t>(ranks_), transport};
    std::array<char, 128> verdict{};
    if (rank_ == 0) {
        if (mkdir(options.bootstrap_dir.c_str(), 0700) < 0 && errno != EEXIST)
            socket_error("create intra-node bootstrap directory");
        auto listener = new_socket();
        if (bind(listener.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) < 0) {
            if (errno != EADDRINUSE) socket_error("bind intra-node bootstrap socket");
            auto probe = new_socket();
            const int connected = connect(probe.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address));
            const int probe_error = connected < 0 ? errno : 0;
            if (connected == 0 || (probe_error != ECONNREFUSED && probe_error != ENOENT)) {
                errno = EADDRINUSE;
                socket_error("bind intra-node bootstrap socket");
            }
            unlink(path_.value.c_str());
            if (bind(listener.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) < 0)
                socket_error("bind intra-node bootstrap socket");
        }
        path_.bound = true;
        if (chmod(path_.value.c_str(), 0600) < 0 || listen(listener.get(), SOMAXCONN) < 0)
            socket_error("listen on intra-node bootstrap socket");

        // Keep accepting until all ranks are represented, even after a plan
        // mismatch, so every participant receives the same diagnostic.
        for (int connected = 1; connected < ranks_; ++connected) {
            auto peer = accept_peer(listener.get(), deadline_);
            PlanHello remote{};
            receive_bytes(peer.get(), &remote, sizeof(remote), deadline_);
            if (remote.rank == 0 || remote.rank >= static_cast<unsigned>(ranks_) || peers_[remote.rank])
                throw std::runtime_error("invalid or duplicate rank in intra-node bootstrap");
            if (const char* field = mismatch(hello, remote); field && !verdict[0])
                std::snprintf(verdict.data(), verdict.size(), "intra-node CommPlan mismatch: %s on rank %u",
                              field, remote.rank);
            peers_[remote.rank] = std::move(peer);
        }
        for (int r = 1; r < ranks_; ++r)
            send_bytes(peers_[r].get(), verdict.data(), verdict.size(), deadline_);
    } else {
        peers_[0] = connect_to_root(address, deadline_);
        send_bytes(peers_[0].get(), &hello, sizeof(hello), deadline_);
        receive_bytes(peers_[0].get(), verdict.data(), verdict.size(), deadline_);
    }
    if (verdict[0]) throw std::runtime_error(verdict.data());
}

void IntraNodeBootstrap::exchange(const void* value, std::size_t bytes, int fd, void* values,
                                  std::array<UniqueFd, kMaxRanks>& fds) const {
    auto* data = static_cast<char*>(values);
    if (rank_ == 0) {
        std::memcpy(data, value, bytes);
        if (fd >= 0) {
            fds[0] = UniqueFd(fcntl(fd, F_DUPFD_CLOEXEC, 0));
            if (!fds[0]) socket_error("duplicate local bootstrap descriptor");
        }
        for (int r = 1; r < ranks_; ++r)
            fds[r] = receive_frame(peers_[r].get(), data + r * bytes, bytes, deadline_);
        for (int r = 1; r < ranks_; ++r)
            for (int source = 0; source < ranks_; ++source)
                send_frame(peers_[r].get(), data + source * bytes, bytes, fds[source].get(), deadline_);
    } else {
        send_frame(peers_[0].get(), value, bytes, fd, deadline_);
        for (int r = 0; r < ranks_; ++r)
            fds[r] = receive_frame(peers_[0].get(), data + r * bytes, bytes, deadline_);
    }
}

}  // namespace inkling::comm::detail
