#pragma once

#include "ingine/generator.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ingine::serve {

class TpControl {
 public:
  explicit TpControl(int fd) : fd_(fd), outputs_{fd}, is_socket_(true) {
    if (fd < 0) throw std::runtime_error("TP control socket failed");
    configure_peer(fd);
  }
  explicit TpControl(std::vector<int> outputs) : outputs_(std::move(outputs)), is_socket_(true) {
    auto close_all = [&] {
      for (const int peer : outputs_)
        if (peer >= 0) close(peer);
      outputs_.clear();
      fd_ = -1;
    };
    if (outputs_.empty()) throw std::invalid_argument("TP control requires at least one peer");
    for (const int peer : outputs_) {
      if (peer < 0) {
        close_all();
        throw std::runtime_error("TP control peer socket failed");
      }
      configure_peer(peer);
    }
    fd_ = outputs_[0];
  }
  TpControl(int input, int output) : outputs_(1, -1), is_socket_(false) {
    fd_ = dup(input);
    outputs_[0] = dup(output);
    if (fd_ < 0 || outputs_[0] < 0) {
      if (fd_ >= 0) close(fd_);
      if (outputs_[0] >= 0) close(outputs_[0]);
      throw std::runtime_error("cannot duplicate TP control descriptors");
    }
  }
  ~TpControl() {
    for (const int peer : outputs_)
      if (peer >= 0 && peer != fd_) close(peer);
    if (fd_ >= 0) close(fd_);
  }
  TpControl(const TpControl&) = delete;
  int fd() const { return fd_; }

  void send_frame(const std::string& body) {
    if (body.size() > kLimit) throw std::invalid_argument("TP control request too large");
    const uint32_t size = htonl(body.size());
    for (const int peer : outputs_) {
      send_bytes(peer, &size, sizeof(size), is_socket_);
      send_bytes(peer, body.data(), body.size(), is_socket_);
    }
  }

  // Best-effort fan-out of the empty shutdown frame so one disconnected worker
  // does not leave surviving workers hanging or exiting with an unexpected EOF.
  void send_shutdown() noexcept {
    const uint32_t size = 0;
    for (const int peer : outputs_) {
      try {
        send_bytes(peer, &size, sizeof(size), is_socket_);
      } catch (const std::exception&) {
      }
    }
  }

  std::string receive_frame() {
    uint32_t size;
    read_bytes(&size, sizeof(size));
    size = ntohl(size);
    if (size > kLimit) throw std::runtime_error("TP control frame too large");
    std::string body(size, '\0');
    read_bytes(body.data(), size);
    return body;
  }

 private:
  static constexpr size_t kLimit = 16 << 20;
  static void configure_peer(int fd) {
    const int on = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#endif
  }
  static void send_bytes(int fd, const void* data, size_t size, bool is_socket) {
    auto* bytes = static_cast<const char*>(data);
    while (size) {
#ifdef MSG_NOSIGNAL
      const auto n = is_socket ? send(fd, bytes, size, MSG_NOSIGNAL) : write(fd, bytes, size);
#else
      (void)is_socket;
      const auto n = write(fd, bytes, size);
#endif
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) throw std::runtime_error("TP control write failed");
      bytes += n;
      size -= n;
    }
  }
  void read_bytes(void* data, size_t size) {
    auto* bytes = static_cast<char*>(data);
    while (size) {
      const auto n = read(fd_, bytes, size);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) throw std::runtime_error("TP control disconnected");
      bytes += n;
      size -= n;
    }
  }
  int fd_ = -1;
  std::vector<int> outputs_;
  bool is_socket_ = false;
};

namespace detail {
struct TpControlHello {
  uint32_t magic;
  uint32_t world_size;
  uint32_t rank;
};
inline constexpr uint32_t kTpControlHelloMagic = 0x494e4b43u;

inline bool poll_fd_until(int fd, short events, std::chrono::steady_clock::time_point deadline) {
  for (;;) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return false;
    const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    const int timeout = static_cast<int>(std::min<int64_t>(std::max<int64_t>(rem_ms, 1), std::numeric_limits<int>::max()));
    pollfd pfd{fd, events, 0};
    const int rc = poll(&pfd, 1, timeout);
    if (rc > 0) return true;
    if (rc == 0) return false;
    if (errno != EINTR) throw std::runtime_error("TP control poll failed");
  }
}

inline void send_hello(int fd, const TpControlHello& hello) {
  const auto* bytes = reinterpret_cast<const char*>(&hello);
  size_t left = sizeof(hello);
  while (left) {
#ifdef MSG_NOSIGNAL
    const auto n = send(fd, bytes, left, MSG_NOSIGNAL);
#else
    const auto n = write(fd, bytes, left);
#endif
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw std::runtime_error("TP control handshake write failed");
    bytes += n;
    left -= n;
  }
}

inline bool recv_hello(int fd, TpControlHello& hello, std::chrono::steady_clock::time_point deadline) {
  auto* bytes = reinterpret_cast<char*>(&hello);
  size_t left = sizeof(hello);
  while (left) {
    if (!poll_fd_until(fd, POLLIN, deadline)) return false;
    const auto n = read(fd, bytes, left);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    bytes += n;
    left -= n;
  }
  return true;
}
}  // namespace detail

inline std::unique_ptr<TpControl> connect_tp_control(int rank, int world_size = 2) {
  if ((world_size != 2 && world_size != 4 && world_size != 8) || rank < 0 || rank >= world_size)
    throw std::invalid_argument("TP control requires size 2, 4, or 8 and rank in [0, size)");
  const auto* ip = std::getenv("INKLING_SERVE_CTRL_HOST");
  const auto* port_env = std::getenv("INKLING_SERVE_CTRL_PORT");
  const auto* timeout_env = std::getenv("INKLING_SERVE_CTRL_TIMEOUT_MS");
  const int port = port_env ? std::stoi(port_env) : 29621;
  const int timeout_ms = timeout_env ? std::stoi(timeout_env) : 60000;
  if (timeout_ms < 1) throw std::invalid_argument("invalid TP control timeout");
  const char* default_host = world_size > 2 ? "127.0.0.1" : "10.42.101.1";
  sockaddr_in address{};
  address.sin_family = AF_INET;
  if (port < 1 || port > 65535 || inet_pton(AF_INET, ip ? ip : default_host, &address.sin_addr) != 1)
    throw std::invalid_argument("invalid TP control address");
  address.sin_port = htons(port);
  const auto* endpoint = reinterpret_cast<const sockaddr*>(&address);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  if (rank == 0) {
    TpControl listener(::socket(AF_INET, SOCK_STREAM, 0));
    const int on = 1;
    setsockopt(listener.fd(), SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    const int workers = world_size - 1;
    if (bind(listener.fd(), endpoint, sizeof(address)) || listen(listener.fd(), std::max(workers, 16)))
      throw std::runtime_error("cannot listen on TP control address");
    std::vector<int> peers(workers, -1);
    int connected = 0;
    try {
      while (connected < workers) {
        if (!detail::poll_fd_until(listener.fd(), POLLIN, deadline))
          throw std::runtime_error("timed out waiting for TP control workers");
        const int peer = accept(listener.fd(), nullptr, nullptr);
        if (peer < 0 && errno == EINTR) continue;
        if (peer < 0) throw std::runtime_error("cannot accept TP control worker");
        detail::TpControlHello hello{};
        if (!detail::recv_hello(peer, hello, deadline)) {
          close(peer);
          continue;
        }
        const uint32_t magic = ntohl(hello.magic);
        const uint32_t peer_world = ntohl(hello.world_size);
        const uint32_t peer_rank = ntohl(hello.rank);
        if (magic != detail::kTpControlHelloMagic || peer_world != uint32_t(world_size) ||
            peer_rank == 0 || peer_rank >= uint32_t(world_size) || peers[peer_rank - 1] >= 0) {
          close(peer);
          throw std::runtime_error("invalid or duplicate TP control worker handshake");
        }
        peers[peer_rank - 1] = peer;
        ++connected;
      }
      return std::make_unique<TpControl>(std::move(peers));
    } catch (...) {
      for (const int peer : peers)
        if (peer >= 0) close(peer);
      throw;
    }
  }
  while (std::chrono::steady_clock::now() < deadline) {
    // A failed connect can leave the socket in an unspecified state.
    auto socket = std::make_unique<TpControl>(::socket(AF_INET, SOCK_STREAM, 0));
    if (connect(socket->fd(), endpoint, sizeof(address)) == 0) {
      const detail::TpControlHello hello{htonl(detail::kTpControlHelloMagic), htonl(uint32_t(world_size)),
                                         htonl(uint32_t(rank))};
      detail::send_hello(socket->fd(), hello);
      return socket;
    }
    if (errno != ECONNREFUSED && errno != EINTR) break;
    usleep(100000);
  }
  throw std::runtime_error("cannot connect to TP control address");
}

class TpGenerator final : public model::Generator {
 public:
  TpGenerator(std::unique_ptr<model::Generator> inner, std::unique_ptr<TpControl> socket)
      : inner_(std::move(inner)), socket_(std::move(socket)) {}
  ~TpGenerator() override { socket_->send_shutdown(); }
  std::string model_id() const override { return inner_->model_id(); }
  int max_model_len() const override { return inner_->max_model_len(); }
  model::GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens, const model::Sampling& sample,
                                std::span<const int32_t> stops,
                                const std::function<bool(std::span<const int32_t>)>& emit) override {
    nlohmann::json request = {{"prompt", std::vector<int32_t>(prompt.begin(), prompt.end())},
                              {"limit", max_new_tokens}, {"temperature", sample.temperature},
                              {"top_p", sample.top_p}, {"top_k", sample.top_k},
                              {"thinking_enabled", sample.thinking_enabled}, {"stops", std::vector<int32_t>(stops.begin(), stops.end())}};
    if (sample.seed) request["seed"] = *sample.seed;
    socket_->send_frame(request.dump());
    return inner_->generate(prompt, max_new_tokens, sample, stops, emit);
  }
  int max_batch() const override { return inner_->max_batch(); }
  int batch_max_ctx() const override { return inner_->batch_max_ctx(); }
  int batch_spec() const override { return inner_->batch_spec(); }
  int reusable_prefix(int slot, std::span<const int32_t> prompt) const override {
    return reusable_prefix(slot, prompt, true);
  }
  int reusable_prefix(int slot, std::span<const int32_t> prompt, bool thinking_enabled) const override {
    return inner_->reusable_prefix(slot, prompt, thinking_enabled);
  }

  model::PrefillChunkResult prefill_slot_chunk(int slot, std::span<const int32_t> prompt, int offset,
                                              model::BatchSampling& sampling, int stop_at = 0) override {
    socket_->send_frame(nlohmann::json{
        {"op", "prefill"}, {"slot", slot}, {"offset", offset}, {"stop_at", stop_at},
        {"prompt", std::vector<int32_t>(prompt.begin(), prompt.end())},
        {"temperature", sampling.params.temperature}, {"thinking_enabled", sampling.params.thinking_enabled}}.dump());
    return inner_->prefill_slot_chunk(slot, prompt, offset, sampling, stop_at);
  }

  bool supports_batch_short_prefill() const override { return inner_->supports_batch_short_prefill(); }

  std::vector<model::PrefillChunkResult> prefill_batch_short(
      std::span<const model::BatchPrefillSlot> slots, int max_steps = 0) override {
    auto packed = nlohmann::json::array();
    for (const auto& input : slots) {
      if (!input.sampling) throw std::invalid_argument("missing short batch sampling");
      const auto& sample = input.sampling->params;
      packed.push_back({{"slot", input.slot}, {"offset", input.offset},
                        {"prompt", std::vector<int32_t>(input.prompt.begin(), input.prompt.end())},
                        {"temperature", sample.temperature}, {"top_p", sample.top_p}, {"top_k", sample.top_k},
                        {"thinking_enabled", sample.thinking_enabled}});
    }
    socket_->send_frame(nlohmann::json{{"op", "prefill_batch_short"}, {"max_steps", max_steps},
                                      {"slots", std::move(packed)}}.dump());
    return inner_->prefill_batch_short(slots, max_steps);
  }

  bool clone_slot(int src_slot, int dst_slot) override {
    return clone_slot(src_slot, dst_slot, true);
  }

  bool clone_slot(int src_slot, int dst_slot, bool thinking_enabled) override {
    socket_->send_frame(nlohmann::json{{"op", "clone"}, {"src", src_slot}, {"dst", dst_slot},
                                      {"thinking_enabled", thinking_enabled}}.dump());
    return inner_->clone_slot(src_slot, dst_slot, thinking_enabled);
  }

  std::vector<int32_t> decode_batch_step(std::span<const model::BatchSlotStep> rows) override {
    auto packed = nlohmann::json::array();
    for (const auto& row : rows)
      packed.push_back({row.slot, row.token, row.sampling->params.temperature,
                        row.sampling->params.thinking_enabled});
    socket_->send_frame(nlohmann::json{{"op", "decode"}, {"rows", packed}}.dump());
    return inner_->decode_batch_step(rows);
  }

  std::vector<std::vector<int32_t>> decode_batch_step_multi(std::span<const model::BatchSlotStep> rows) override {
    auto packed = nlohmann::json::array();
    for (const auto& row : rows)
      packed.push_back({row.slot, row.token, row.sampling->params.temperature,
                        row.sampling->params.thinking_enabled});
    socket_->send_frame(nlohmann::json{{"op", "decode_multi"}, {"rows", packed}}.dump());
    return inner_->decode_batch_step_multi(rows);
  }

  bool promote_solo_to_batch(int slot, int32_t pending_token) override {
    socket_->send_frame(nlohmann::json{{"op", "promote"}, {"slot", slot}, {"token", pending_token}}.dump());
    return inner_->promote_solo_to_batch(slot, pending_token);
  }

  void release_slot(int slot) override {
    socket_->send_frame(nlohmann::json{{"op", "release"}, {"slot", slot}}.dump());
    inner_->release_slot(slot);
  }

  model::GenerateStats generate_interruptible(
      const model::Prompt& prompt, int limit, model::BatchSampling& sampling,
      std::span<const int32_t> stops,
      const std::function<bool(std::span<const int32_t>)>& emit) override {
    const auto& sample = sampling.params;
    socket_->send_frame(nlohmann::json{
        {"op", "solo"}, {"prompt", std::vector<int32_t>(prompt.ids.begin(), prompt.ids.end())},
        {"limit", limit}, {"temperature", sample.temperature}, {"top_p", sample.top_p},
        {"top_k", sample.top_k}, {"seed", sampling.seed}, {"thinking_enabled", sample.thinking_enabled},
        {"stops", std::vector<int32_t>(stops.begin(), stops.end())}}.dump());
    return inner_->generate_interruptible(prompt, limit, sampling, stops, emit);
  }

 private:
  std::unique_ptr<model::Generator> inner_;
  std::unique_ptr<TpControl> socket_;
};

inline void run_tp_worker(model::Generator& generator, TpControl& socket) {
  for (;;) {
    const auto body = socket.receive_frame();
    if (body.empty()) return;
    const auto request = nlohmann::json::parse(body);
    const auto op = request.value("op", "");
    if (op == "release") {
      generator.release_slot(request.at("slot").get<int>());
      continue;
    }
    if (op == "promote") {
      generator.promote_solo_to_batch(request.at("slot").get<int>(), request.at("token").get<int32_t>());
      continue;
    }
    if (op == "clone") {
      generator.clone_slot(request.at("src").get<int>(), request.at("dst").get<int>(),
                           request.value("thinking_enabled", true));
      continue;
    }
    if (op == "decode_multi" || op == "decode") {
      const auto& packed = request.at("rows");
      std::vector<model::BatchSampling> samples(packed.size());
      std::vector<model::BatchSlotStep> rows;
      rows.reserve(packed.size());
      for (std::size_t i = 0; i < packed.size(); ++i) {
        const auto& row = packed.at(i);
        samples[i].params.temperature = row.at(2).get<float>();
        // Older senders only include the slot, token and temperature.
        samples[i].params.thinking_enabled = row.size() <= 3 || row.at(3).get<bool>();
        rows.push_back({row.at(0).get<int>(), row.at(1).get<int32_t>(), &samples[i]});
      }
      if (op == "decode_multi") generator.decode_batch_step_multi(rows);
      else generator.decode_batch_step(rows);
      continue;
    }
    if (op == "prefill_batch_short") {
      const auto& packed = request.at("slots");
      std::vector<std::vector<int32_t>> prompts(packed.size());
      std::vector<model::BatchSampling> samples(packed.size());
      std::vector<model::BatchPrefillSlot> slots;
      slots.reserve(packed.size());
      for (std::size_t i = 0; i < packed.size(); ++i) {
        const auto& input = packed.at(i);
        prompts[i] = input.at("prompt").get<std::vector<int32_t>>();
        auto& sample = samples[i].params;
        sample.temperature = input.at("temperature").get<float>();
        sample.top_p = input.at("top_p").get<float>();
        sample.top_k = input.at("top_k").get<int>();
        sample.thinking_enabled = input.value("thinking_enabled", true);
        slots.push_back({input.at("slot").get<int>(), prompts[i], input.at("offset").get<int>(), &samples[i]});
      }
      try {
        generator.prefill_batch_short(slots, request.at("max_steps").get<int>());
      } catch (const std::invalid_argument&) {
        // Rank 0 rejects the same invalid batch before entering a collective.
      }
      continue;
    }
    if (op == "prefill") {
      model::BatchSampling sample;
      sample.params.temperature = request.at("temperature").get<float>();
      sample.params.thinking_enabled = request.value("thinking_enabled", true);
      try {
        generator.prefill_slot_chunk(request.at("slot").get<int>(),
                                     request.at("prompt").get<std::vector<int32_t>>(),
                                     request.at("offset").get<int>(), sample,
                                     request.value("stop_at", 0));
      } catch (const std::invalid_argument&) {
        // Rank 0 rejects the same invalid prompt before entering a collective.
      }
      continue;
    }
    const auto prompt = request.at("prompt").get<std::vector<int32_t>>();
    const auto stops = request.at("stops").get<std::vector<int32_t>>();
    model::Sampling sampling;
    sampling.temperature = request.at("temperature").get<float>();
    sampling.top_p = request.at("top_p").get<float>();
    sampling.top_k = request.at("top_k").get<int>();
    sampling.thinking_enabled = request.value("thinking_enabled", true);
    if (request.contains("seed")) sampling.seed = request.at("seed").get<uint64_t>();
    try {
      const int limit = request.at("limit").get<int>();
      if (op == "solo") {
        model::BatchSampling state{sampling, sampling.seed.value_or(0)};
        generator.generate_interruptible({prompt, {}}, limit, state, stops, [](auto) { return true; });
      } else {
        generator.generate(prompt, limit, sampling, stops, [](auto) { return true; });
      }
    } catch (const std::invalid_argument&) {
      // Both generators apply the same context-limit checks before entering collectives.
    }
  }
}

}  // namespace ingine::serve
