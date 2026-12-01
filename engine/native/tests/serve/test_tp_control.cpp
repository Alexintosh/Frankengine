#include "../../apps/serve/tp_control.h"

#include <cstdio>
#include <exception>
#include <thread>

namespace {

using namespace ingine::model;
using ingine::serve::TpControl;
using ingine::serve::TpGenerator;

struct PrefillInput {
  int slot, offset;
  std::vector<int32_t> prompt;
  float temperature, top_p;
  int top_k;
  bool thinking_enabled;

  bool operator==(const PrefillInput&) const = default;
};

struct PrefillCall {
  int max_steps;
  std::vector<PrefillInput> inputs;

  bool operator==(const PrefillCall&) const = default;
};

class RecordingGenerator final : public Generator {
 public:
  std::string model_id() const override { return "recording"; }
  int max_model_len() const override { return 4096; }
  GenerateStats generate(std::span<const int32_t>, int, const Sampling& sample, std::span<const int32_t>,
                         const std::function<bool(std::span<const int32_t>)>&) override {
    thinking.emplace_back("generate", sample.thinking_enabled);
    return {};
  }
  GenerateStats generate_interruptible(const Prompt&, int, BatchSampling& sample, std::span<const int32_t>,
                                       const std::function<bool(std::span<const int32_t>)>&) override {
    thinking.emplace_back("solo", sample.params.thinking_enabled);
    return {};
  }
  PrefillChunkResult prefill_slot_chunk(int, std::span<const int32_t>, int offset,
                                        BatchSampling& sample, int) override {
    thinking.emplace_back("prefill", sample.params.thinking_enabled);
    return {offset, 0, std::nullopt};
  }
  bool clone_slot(int, int, bool thinking_enabled) override {
    thinking.emplace_back("clone", thinking_enabled);
    return true;
  }
  std::vector<int32_t> decode_batch_step(std::span<const BatchSlotStep> rows) override {
    for (const auto& row : rows) thinking.emplace_back("decode", row.sampling->params.thinking_enabled);
    return {};
  }
  std::vector<std::vector<int32_t>> decode_batch_step_multi(std::span<const BatchSlotStep> rows) override {
    for (const auto& row : rows) thinking.emplace_back("decode_multi", row.sampling->params.thinking_enabled);
    return {};
  }
  bool supports_batch_short_prefill() const override { return true; }

  std::vector<PrefillChunkResult> prefill_batch_short(std::span<const BatchPrefillSlot> slots, int max_steps) override {
    PrefillCall call{max_steps, {}};
    std::vector<PrefillChunkResult> results;
    bool invalid = false;
    for (const auto& slot : slots) {
      const auto& sample = slot.sampling->params;
      call.inputs.push_back({slot.slot, slot.offset, {slot.prompt.begin(), slot.prompt.end()},
                             sample.temperature, sample.top_p, sample.top_k, sample.thinking_enabled});
      invalid |= sample.top_k != 0 || sample.top_p < 1.f;
      results.push_back({int(slot.prompt.size()), slot.offset, slot.prompt.back()});
    }
    calls.push_back(std::move(call));
    if (invalid) throw std::invalid_argument("short prefill sampling");
    return results;
  }

  std::vector<PrefillCall> calls;
  std::vector<std::pair<std::string, bool>> thinking;
};

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void configure_loopback() {
  TpControl reservation(socket(AF_INET, SOCK_STREAM, 0));
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  auto* endpoint = reinterpret_cast<sockaddr*>(&address);
  socklen_t len = sizeof(address);
  check(bind(reservation.fd(), endpoint, len) == 0, "could not reserve a TP control port");
  check(getsockname(reservation.fd(), endpoint, &len) == 0, "could not read TP control port");
  const auto port = std::to_string(ntohs(address.sin_port));
  check(setenv("INKLING_SERVE_CTRL_HOST", "127.0.0.1", 1) == 0, "could not set TP control host");
  check(setenv("INKLING_SERVE_CTRL_PORT", port.c_str(), 1) == 0, "could not set TP control port");
}

void stdio_round_trip() {
  int fds[2];
  check(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair failed");
  TpControl root(fds[0], fds[0]), worker(fds[1], fds[1]);
  close(fds[0]);
  close(fds[1]);
  root.send_frame("stdio request");
  check(worker.receive_frame() == "stdio request", "stdio worker missed the frame");
  worker.send_frame("stdio reply");
  check(root.receive_frame() == "stdio reply", "stdio root missed the reply");
}

void round_trip(int world_size) {
  configure_loopback();
  using ingine::serve::connect_tp_control;
  auto connect = [&](int rank) {
    return world_size == 2 ? connect_tp_control(rank) : connect_tp_control(rank, world_size);
  };

  struct Worker {
    RecordingGenerator generator;
    std::exception_ptr error;
  };
  std::vector<Worker> workers(world_size - 1);
  std::vector<std::jthread> threads;
  threads.reserve(workers.size());
  for (int rank = 1; rank < world_size; ++rank) {
    threads.emplace_back([&, rank] {
      auto& worker = workers[rank - 1];
      try {
        auto socket = connect(rank);
        ingine::serve::run_tp_worker(worker.generator, *socket);
      } catch (...) {
        worker.error = std::current_exception();
      }
    });
  }

  auto control = connect(0);
  TpControl* wire = control.get();
  auto root = std::make_unique<RecordingGenerator>();
  RecordingGenerator* local = root.get();
  std::vector<PrefillCall> local_calls;
  std::vector<std::pair<std::string, bool>> local_thinking;
  {
    TpGenerator generator(std::move(root), std::move(control));
    check(generator.supports_batch_short_prefill(), "TP wrapper hid short-prefill capability");
    BatchSampling greedy, sampled;
    greedy.params.temperature = 0.f;
    greedy.params.thinking_enabled = false;
    sampled.params.temperature = 0.625f;
    sampled.params.top_p = 0.875f;
    sampled.params.top_k = 17;
    const std::vector<int32_t> a{1, 2, 3, 4}, b{42, 43};
    const BatchPrefillSlot slots[]{{3, a, 2, &greedy}, {1, b, 0, &sampled}};
    bool invalid = false;
    try {
      generator.prefill_batch_short(slots, 1);
    } catch (const std::invalid_argument&) {
      invalid = true;
    }
    check(invalid, "local generator did not receive invalid sampling parameters");

    sampled.params.top_p = 1.f;
    sampled.params.top_k = 0;
    const auto results = generator.prefill_batch_short(slots);
    check(results.size() == 2 && results[0].offset == 4 && results[0].reused_tokens == 2 &&
              results[0].token == 4 && results[1].offset == 2 && results[1].token == 43,
          "incorrect local short-prefill results");
    local_calls = std::move(local->calls);
    const auto emit = [](auto) { return true; };
    generator.generate(a, 1, greedy.params, {}, emit);
    generator.generate_interruptible({a, {}}, 1, greedy, {}, emit);
    generator.prefill_slot_chunk(0, a, 0, greedy);
    generator.clone_slot(0, 1, false);
    const BatchSlotStep rows[]{{0, 1, &greedy}, {1, 2, &sampled}};
    generator.decode_batch_step(rows);
    generator.decode_batch_step_multi(rows);
    local_thinking = std::move(local->thinking);

    wire->send_frame(R"({"op":"decode","rows":[[0,1,0.0]]})");
    wire->send_frame(R"({"prompt":[1],"limit":1,"temperature":0.0,"top_p":1.0,"top_k":0,"stops":[]})");
    local_thinking.emplace_back("decode", true);
    local_thinking.emplace_back("generate", true);
  }

  for (auto& thread : threads) thread.join();
  for (const auto& worker : workers) {
    if (worker.error) std::rethrow_exception(worker.error);
    check(worker.generator.calls.size() == 2 && worker.generator.calls == local_calls,
          "worker short-prefill inputs differ from rank 0");
    check(!worker.generator.calls.back().inputs.front().thinking_enabled, "short prefill dropped thinking=false");
    check(worker.generator.thinking == local_thinking, "worker thinking flags differ from rank 0");
  }
}

}  // namespace

int main() {
  try {
    stdio_round_trip();
    for (const int world_size : {2, 4, 8}) round_trip(world_size);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  return 0;
}
