#include "common/scoped_env.h"
#include "kernels/draft/shortlist.h"
#include "kernels/draft/gemm.h"
#include "kernels/dense/dense.h"
#include "kernels/prefill/prefill.h"
#include "model/batch_dflash2.h"
#include "model/batch_profile.h"
#include "model/runtime.h"

#include <algorithm>
#include <array>
#include <numeric>

namespace {
using namespace ingine;
using namespace ingine::model;
using namespace ingine::test;

template <class T>
std::vector<T> read(const T* src, size_t count, cudaStream_t stream) {
  std::vector<T> host(count);
  INGINE_TEST_CUDA(cudaMemcpyAsync(host.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
  return host;
}

// Two distinct BF16 inputs map to one row-scaled E4M3 code. The resulting V bytes differ
// even for weights that dequantize exactly, independently of GEMM accumulation order.
void commit_rounding_example() {
  constexpr int width = 64, columns = 16;
  std::vector<__nv_bfloat16> a(width, float_to_bf16(0)), w(columns * width, float_to_bf16(0));
  a[0] = float_to_bf16(1.f + 1.f / 128);
  a[1] = float_to_bf16(1.f);
  w[0] = float_to_bf16(1.f);
  w[1] = float_to_bf16(-1.f);
  DeviceArray<__nv_bfloat16> input(a), weight(w), mirror(w.size()), legacy(columns), fused(columns);
  DeviceArray<uint8_t> qa(width), qw(w.size());
  DeviceArray<float> sa(1), sw(columns);
  kernels::dense::fp8_rows(weight.get(), columns, width, qw.get(), sw.get(), nullptr);
  kernels::dense::dequant_rows(qw.get(), sw.get(), columns, width, mirror.get(), nullptr);
  kernels::draft::Bf16Gemm gemm;
  gemm.run(input.get(), 1, mirror.get(), columns, width, legacy.get(), nullptr);
  kernels::prefill::quantize_fp8_rows(input.get(), width, 1, width, qa.get(), sa.get(), nullptr);
  kernels::prefill::fp8_dense_gemm(qa.get(), sa.get(), width, qw.get(), sw.get(), width, fused.get(),
                                   columns, false, 1, columns, width, nullptr);
  INGINE_CHECK(bf16_to_float(legacy.download()[0]) == 1.f / 128);
  INGINE_CHECK(bf16_to_float(fused.download()[0]) == 0.f);
}

struct Prediction {
  std::vector<int> tokens, ids, picked;
  std::vector<float> confidence, probabilities;
  bool operator==(const Prediction&) const = default;
};
struct Result {
  std::vector<Prediction> drafts;
  std::array<std::vector<std::byte>, 4> rings;
};

constexpr int W = BatchDFlash2::WINDOW, G = BatchDFlash2::GAMMA;
constexpr std::array<int, 2> slots{1, 0}, counts{259, 9};
constexpr std::array<int64_t, 2> starts{W - 2, 2 * W - 4};

Result collect(const std::filesystem::path& dir, const Weights& w, const __nv_bfloat16* taps,
               cudaStream_t s, bool ops, bool commit, bool graph, bool shortlist, bool conv = false) {
  ScopedEnv op("INGINE_BATCH_DFLASH2_FUSED_OPS", ops ? "1" : "0");
  ScopedEnv cm("INGINE_BATCH_DFLASH2_FUSED_COMMIT", commit ? "1" : "0");
  ScopedEnv gr("INGINE_BATCH_DFLASH2_GRAPH", graph ? "1" : "0");
  ScopedEnv sl("INGINE_BATCH_DFLASH2_SHORTLIST", shortlist ? "1" : "0");
  ScopedEnv cv("INGINE_BATCH_DFLASH2_FP8_CONV_PROJ", conv ? "1" : "0");
  BatchProfile profile;
  BatchDFlash2 draft(dir, w, 2, 2, s, BatchDFlash2::Precision::MXFP8, true, nullptr, nullptr, &profile);
  draft.commit(2, slots.data(), starts.data(), counts.data(), taps);
  Result r;
  for (int slot : slots) for (bool keys : {false, true}) {
    const auto ring = draft.slot_ring(slot, keys);
    r.rings[2 * slot + keys] = read(ring.data(), ring.size(), s);
  }
  const std::array<int64_t, 2> positions{starts[0] + counts[0], starts[1] + counts[1]};
  const std::array<int, 2> budgets{3, G};
  for (int round = 0; round < 4; ++round) {
    const std::array<int, 2> anchors{97 + round, 528 + round};
    const std::array<float, 2> temps{round % 2 ? 0.85f : 0.f, round % 2 ? 0.f : 0.73f};
    auto out = draft.propose(2, slots.data(), anchors.data(), positions.data(), budgets.data(), temps.data(), 117 + round);
    r.drafts.push_back({read(out.tokens, 2 * G, s), read(out.support_ids, 2 * G * 16, s),
                        read(out.support_picked, 2 * G, s), read(out.conf, 2 * G, s),
                        read(out.support_probs, 2 * G * 16, s)});
    const auto& result = r.drafts.back();
    for (int seq = 0; seq < 2; ++seq) for (int edge = 0; edge < budgets[seq]; ++edge) {
      const int row = seq * G + edge;
      const int picked = result.picked[row];
      INGINE_CHECK(picked >= 0 && picked < 16 && result.tokens[row] == result.ids[row * 16 + picked]);
      float sum = 0.f;
      for (int i = 0; i < 16; ++i) {
        const int idx = row * 16 + i;
        INGINE_CHECK(result.ids[idx] >= 0 && result.ids[idx] < UNPADDED_VOCAB);
        INGINE_CHECK(std::isfinite(result.probabilities[idx]) && result.probabilities[idx] >= 0.f);
        sum += result.probabilities[idx];
      }
      INGINE_CHECK(std::abs(sum - 1.f) < 1e-4f);
    }
  }
  if (graph) INGINE_CHECK(profile.phases[profile.phase].graph_hits["dflash2"] >= 2);
  return r;
}

void compare_commit(const Result& ref, const Result& packed) {
  size_t differences = 0;
  for (int seq = 0; seq < 2; ++seq) for (int kind = 0; kind < 2; ++kind) {
    const int key = 2 * slots[seq] + kind;
    double error = 0., energy = 0.;
    for (size_t i = 0; i < ref.rings[key].size(); ++i) {
      const int row = int((i / KV_DIM) % W);
      const int offset = (row - int(starts[seq] % W) + W) % W;
      const auto a = ref.rings[key][i], b = packed.rings[key][i];
      // Include nonzero, zero-tap, untouched, wrapped and cross-tile rows in the same comparison.
      if (offset >= counts[seq] || (seq == 0 && offset % 23 == 0))
        INGINE_CHECK(a == b);
      differences += a != b;
      const double x = e4m3_to_float(std::to_integer<uint8_t>(a)), y = e4m3_to_float(std::to_integer<uint8_t>(b));
      INGINE_CHECK(std::isfinite(x) && std::isfinite(y));
      error += (x - y) * (x - y);
      energy += x * x;
    }
    INGINE_CHECK(energy > 0. && error / energy < 0.02);
  }
  std::printf("FP8 activation commit vs BF16 reference: %zu different E4M3 bytes\n", differences);
}
}  // namespace

int main() {
  if (skip_without_gpu()) return kSkip;
  commit_rounding_example();
  const char* target_env = std::getenv("INGINE_MODEL_DIR"), *draft_env = std::getenv("INKLING_DFLASH2_DIR");
  std::filesystem::path target = target_env ? target_env : INGINE_MODEL_DIR;
  std::filesystem::path dir = draft_env ? std::filesystem::path(draft_env) : target.parent_path() / "Inkling-2-Mini-DFlash2";
  if (!exists(target / "config.json") || !exists(dir / "model.safetensors")) return kSkip;
  cudaStream_t s;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  const auto w = load_weights(target, true, s, true);
  INGINE_CHECK(w.unembed_nvfp4.rows == UNPADDED_VOCAB);
  {
    kernels::draft::DFlash2DraftHead head(w.unembed_nvfp4, s, true, "1");
    const int rows = head.matrix().rows;
    INGINE_CHECK(rows < UNPADDED_VOCAB && head.token_ids());
    const auto map = read(head.token_ids(), rows, s);
    INGINE_CHECK(map.front() >= 0 && map.back() < UNPADDED_VOCAB && std::is_sorted(map.begin(), map.end()));
    std::vector<int> index(rows + 2);
    std::iota(index.begin(), index.end(), 0);
    index[rows] = -1;
    DeviceArray<int> ids(index);
    head.remap_ids(ids.get(), rows + 2, s);
    const auto remapped = read(ids.get(), rows + 2, s);
    INGINE_CHECK(std::equal(map.begin(), map.end(), remapped.begin()));
    INGINE_CHECK(remapped[rows] == -1 && remapped[rows + 1] == -1);
  }
  Rng rng(674);
  std::vector<__nv_bfloat16> taps(size_t(counts[0] + counts[1]) * NUM_TAPS * HIDDEN);
  for (size_t i = 0; i < taps.size(); ++i) {
    const size_t row = i / (NUM_TAPS * HIDDEN);
    taps[i] = float_to_bf16(row < counts[0] && row % 23 == 0 ? 0.f : float(rng.uniform(-0.5, 0.5)));
  }
  const DeviceArray<__nv_bfloat16> device(taps);
  const auto baseline = collect(dir, w, device.get(), s, false, false, false, false);
  const auto fused = collect(dir, w, device.get(), s, true, false, true, false);
  INGINE_CHECK(baseline.drafts == fused.drafts && baseline.rings == fused.rings);
  const auto packed = collect(dir, w, device.get(), s, true, true, false, true, true);
  compare_commit(baseline, packed);
  INGINE_CHECK(collect(dir, w, device.get(), s, true, true, true, true, true).drafts == packed.drafts);
  INGINE_TEST_CUDA(cudaStreamDestroy(s));
}
