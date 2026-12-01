#include "../src/intra_node_bootstrap.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>

#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

namespace inkling::comm::detail {
namespace {

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

struct TempDirectory {
    char path[40] = "/tmp/inkling-bootstrap-XXXXXX";

    TempDirectory() { check(mkdtemp(path), "cannot create bootstrap test directory"); }
    ~TempDirectory() { rmdir(path); }
};

constexpr CommPlan kPlan{16384, 1, 2, 3};
constexpr auto kTransport = IntraNodeTransport::p2p;

bool run_rank(const CommOptions& options, bool mismatch) {
    try {
        auto plan = kPlan;
        if (mismatch && options.rank == 2) ++plan.schedule_hash;
        IntraNodeBootstrap bootstrap(plan, options, kTransport);
        check(!mismatch, "bootstrap accepted mismatched schedule hashes");

        auto path = options.bootstrap_dir + "/payload-XXXXXX";
        const UniqueFd local(mkstemp(path.data()));
        check(local && unlink(path.c_str()) == 0, "cannot create bootstrap test descriptor");
        const int payload = options.rank * 123 + 23;
        check(write(local.get(), &payload, sizeof(payload)) == sizeof(payload), "cannot write test payload");
        const auto all = bootstrap.allgather(payload, local.get());
        const auto raw = bootstrap.allgather(payload + 1);
        for (int r = 0; r < options.world_size; ++r) {
            check(all.values[r] == r * 123 + 23, "bootstrap changed descriptor rank order");
            int received = 0;
            check(pread(all.fds[r].get(), &received, sizeof(received), 0) == sizeof(received) &&
                  received == all.values[r], "bootstrap descriptor does not match sender");
            const int flags = fcntl(all.fds[r].get(), F_GETFD);
            check(flags >= 0 && (flags & FD_CLOEXEC), "bootstrap descriptor lacks close-on-exec");
            check(raw.values[r] == r * 123 + 24 && !raw.fds[r], "incorrect raw bootstrap exchange");
        }
        return true;
    } catch (const std::exception& error) {
        if (mismatch && std::string_view(error.what()).find("schedule_hash") != std::string_view::npos)
            return true;
        std::fprintf(stderr, "bootstrap rank %d: %s\n", options.rank, error.what());
        return false;
    }
}

void run_group(CommOptions options, int ranks, bool mismatch) {
    options.world_size = ranks;
    std::array<pid_t, kMaxRanks> children{};
    bool ok = true;
    for (int rank = 1; rank < ranks; ++rank) {
        const auto pid = fork();
        if (pid == 0) {
            options.rank = rank;
            _exit(run_rank(options, mismatch) ? 0 : 1);
        }
        if (pid < 0) {
            ok = false;
            break;
        }
        children[rank] = pid;
    }

    ok = ok && run_rank(options, mismatch);
    for (int rank = 1; rank < ranks && children[rank]; ++rank) {
        int status = 0;
        pid_t waited;
        do {
            waited = waitpid(children[rank], &status, 0);
        } while (waited < 0 && errno == EINTR);
        ok = ok && waited == children[rank] && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    check(ok, "intra-node bootstrap group failed");
}

void run() {
    TempDirectory dir;
    CommOptions options;
    options.bootstrap_dir = dir.path;
    options.bootstrap_timeout = std::chrono::seconds(3);
    for (int ranks : {2, 4, 8}) run_group(options, ranks, false);
    run_group(options, 4, true);

    options.world_size = 2;
    options.bootstrap_timeout = std::chrono::milliseconds(75);
    try {
        IntraNodeBootstrap bootstrap(kPlan, options, kTransport);
        throw std::runtime_error("bootstrap accepted an absent rank");
    } catch (const std::exception& error) {
        if (std::string_view(error.what()).find("timed out") == std::string_view::npos) throw;
    }
    const auto socket_path = options.bootstrap_dir + "/tp-" + std::to_string(options.rendezvous_port) + ".sock";
    check(access(socket_path.c_str(), F_OK) < 0 && errno == ENOENT, "bootstrap left its socket behind");

    // Stale socket recovery after crash (unbound/unclosed AF_UNIX path left on disk).
    {
        UniqueFd stale(socket(AF_UNIX, SOCK_STREAM, 0));
        check(static_cast<bool>(stale), "cannot create stale socket");
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path, socket_path.c_str(), socket_path.size() + 1);
        check(bind(stale.get(), reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0,
              "cannot bind stale socket");
    }
    check(access(socket_path.c_str(), F_OK) == 0, "stale socket disappeared unexpectedly");
    options.bootstrap_timeout = std::chrono::seconds(3);
    run_group(options, 2, false);
    check(access(socket_path.c_str(), F_OK) < 0 && errno == ENOENT, "bootstrap left recovered socket behind");

    std::puts("Passed bootstrap descriptor exchange, plan mismatch, timeout, stale recovery and cleanup");
}

}  // namespace
}  // namespace inkling::comm::detail

int main() {
    try {
        inkling::comm::detail::run();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "test_intra_node_bootstrap: %s\n", error.what());
        return 1;
    }
}
