// Compare a real prompt admission to the existing all-row verifier, including the data consumed
// by the next draft. Keep D2D snapshots so checking the compact path adds no per-slice host waits.
#include "common/test_util.h"
#include "model/batch.h"
#include "model/batch_engine.h"
#include "model/batch_drafter.h"
#include "model/batch_dflash2.h"
#include "model/runtime.h"

#include <numeric>
#include <string_view>

namespace {
using namespace ingine;
using namespace ingine::model;
using namespace ingine::test;

struct Result {
  std::vector<int> first, proposals;
  std::vector<std::uint16_t> taps;
  std::vector<std::vector<std::byte>> caches;
};

Result admit(const Weights& w, const Ablation& abl, BatchDFlash2* draft, BatchDrafter* dspark,
             std::span<const int> lengths,
             float temp, bool compact, cudaStream_t stream) {
  const int n = int(lengths.size()), total = std::accumulate(lengths.begin(), lengths.end(), 0);
  const int ctx = *std::max_element(lengths.begin(), lengths.end()) + 8;
  auto state = make_batch_state(n, ctx, true);
  BatchDecoder dec(w, abl, state, n, stream, 8);
  constexpr int tap_width = NUM_TAPS * HIDDEN;
  DeviceBuffer snapshots(std::size_t(total) * tap_width * 2), gathered(std::size_t(n) * 8 * tap_width * 2);
  std::vector<int> identity(n * 8);
  std::iota(identity.begin(), identity.end(), 0);
  DeviceArray<int> indices(identity);
  Result result;
  result.first.resize(n);
  std::vector<std::pair<int, const int*>> pending;
  int written = 0;
  for (int sl = 0; sl < n; ++sl) {
    reset_slot(state, sl, stream);
    if (draft) draft->reset_slot(sl);
    if (dspark) dspark->reset_slot(sl);
  }
  for (int offset = 0; offset < ctx - 8; offset += 8) {
    std::vector<int> slots, m, tok, finish, finished_slots;
    std::vector<std::int64_t> pos;
    std::vector<float> temps;
    for (int j = 0; j < n; ++j) {
      const int sl = n - 1 - j;
      const int count = std::min(8, lengths[sl] - offset);
      if (count <= 0) continue;
      slots.push_back(sl);
      m.push_back(count);
      pos.push_back(offset);
      temps.push_back(temp);
      for (int k = 0; k < count; ++k) tok.push_back(113 + 211 * sl + offset + k);
      if (offset + count == lengths[sl]) {
        finish.push_back(int(tok.size()) - 1);
        finished_slots.push_back(sl);
      }
    }
    const int lanes = int(m.size()), T = int(tok.size());
    const std::uint64_t seed = 271828 + offset;
    const __nv_bfloat16* taps = dec.taps();
    if (compact) {
      const auto got = dec.prompt_step(lanes, m.data(), tok.data(), slots.data(), pos.data(), temps.data(), seed, finish);
      for (std::size_t i = 0; i < finish.size(); ++i)
        pending.emplace_back(finished_slots[i], got.data() + i);
    } else {
      const auto got = dec.step(lanes, m.data(), tok.data(), slots.data(), pos.data(), temps.data(), seed);
      for (std::size_t i = 0; i < finish.size(); ++i) result.first[finished_slots[i]] = got[finish[i]];
      dec.accept(m.data());
      auto* dst = static_cast<__nv_bfloat16*>(gathered.p);
      kernels::batch::gather_rows(taps, tap_width, indices.get(), T, dst, stream);
      taps = dst;
    }
    INGINE_TEST_CUDA(cudaMemcpyAsync(static_cast<std::uint16_t*>(snapshots.p) + std::size_t(written) * tap_width,
        taps, std::size_t(T) * tap_width * 2, cudaMemcpyDeviceToDevice, stream));
    written += T;
    if (compact) {
      commit_prompt_taps(dspark, draft, lanes, slots.data(), pos.data(), m.data(), dec);
    } else {
      if (draft) draft->commit(lanes, slots.data(), pos.data(), m.data(), taps);
      if (dspark) dspark->commit(lanes, slots.data(), pos.data(), m.data(), taps);
    }
  }
  if (compact) {
    dec.finish_prompts();
    for (auto [slot, id] : pending) result.first[slot] = *id;
  }
  if (draft || dspark) {
    std::vector<int> slots(n);
    std::iota(slots.begin(), slots.end(), 0);
    std::vector<std::int64_t> pos(lengths.begin(), lengths.end());
    std::vector<float> temps(n, temp);
    const auto* tokens = draft
        ? draft->propose(n, slots.data(), result.first.data(), pos.data(), nullptr, temps.data(), 1776).tokens
        : dspark->draft(n, slots.data(), result.first.data(), pos.data(), temp, 1776, BatchDrafter::GAMMA).tokens;
    result.proposals.resize(n * BatchDFlash2::GAMMA);
    INGINE_TEST_CUDA(cudaMemcpyAsync(result.proposals.data(), tokens, result.proposals.size() * sizeof(int),
                                     cudaMemcpyDeviceToHost, stream));
  }
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
  result.taps.resize(snapshots.bytes / 2);
  snapshots.copy_to_host(result.taps.data(), snapshots.bytes);
  for (const auto& b : state.storage) {
    auto& bytes = result.caches.emplace_back(b.bytes);
    b.copy_to_host(bytes.data(), b.bytes);
  }
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  if (skip_without_gpu()) return kSkip;
  const char* env = std::getenv("INGINE_MODEL_DIR");
  const std::filesystem::path dir = env && *env ? env : INGINE_MODEL_DIR;
  const char* df = std::getenv("INKLING_DFLASH2_DIR");
  const auto checkpoint = df && *df ? std::filesystem::path(df) : dir.parent_path() / "Inkling-2-Mini-DFlash2";
  const bool with_draft = argc == 2 && std::string_view(argv[1]) == "--draft";
  const bool with_dspark = argc == 2 && std::string_view(argv[1]) == "--dspark";
  if (!exists(dir / "config.json") || (with_draft && !exists(checkpoint / "model.safetensors")) ||
      (with_dspark && !exists(dir / "mtp.safetensors"))) {
    std::puts("skip: missing target or requested draft checkpoint");
    return kSkip;
  }
  cudaStream_t stream;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  {
    const auto w = load_weights(dir, !with_dspark, stream, !with_dspark);
    const auto abl = load_ablation({});
    std::unique_ptr<BatchDrafter> dspark;
    if (with_dspark) dspark = std::make_unique<BatchDrafter>(dir, w, 6, 264, 6, stream);
    std::unique_ptr<BatchDFlash2> draft;
    if (with_draft) draft = std::make_unique<BatchDFlash2>(checkpoint, w, 6, 6, stream);
    auto check_case = [&](const std::vector<int>& lengths, bool use_tc_moe) {
      // batch/moe.cu selects J in {4, 2, 1} per tile width, so T > 16 with skewed experts
      // can split one expert across tiles of different J under atomicAdd scatter order.
      // Run T <= 13 cases on default batch/moe.cu and the 6-lane 256-tok page-rollover case
      // on deterministic native TC MoE (fixed K-reduction tree per row).
      if (use_tc_moe) setenv("INGINE_BATCH_TC_MOE", "1", 1);
      else unsetenv("INGINE_BATCH_TC_MOE");
      for (float temp : {0.f, 0.83f}) {
        auto full = admit(w, abl, draft.get(), dspark.get(), lengths, temp, false, stream);
        auto compact = admit(w, abl, draft.get(), dspark.get(), lengths, temp, true, stream);
        INGINE_CHECK(full.first == compact.first);
        INGINE_CHECK(full.taps == compact.taps);
        INGINE_CHECK(full.caches == compact.caches);
        INGINE_CHECK(full.proposals == compact.proposals);
      }
    };
    const char* saved_tc = std::getenv("INGINE_BATCH_TC_MOE");
    const std::string saved_tc_val = saved_tc ? saved_tc : "";
    const bool had_tc = saved_tc != nullptr;
    try {
      check_case({1, 9}, false);
      check_case({1, 3, 7, 2}, false);
      check_case({1, 7, 18, 33, 35, 256}, true);
    } catch (...) {
      if (had_tc) setenv("INGINE_BATCH_TC_MOE", saved_tc_val.c_str(), 1);
      else unsetenv("INGINE_BATCH_TC_MOE");
      throw;
    }
    if (had_tc) setenv("INGINE_BATCH_TC_MOE", saved_tc_val.c_str(), 1);
    else unsetenv("INGINE_BATCH_TC_MOE");
  }
  INGINE_TEST_CUDA(cudaStreamDestroy(stream));
}
