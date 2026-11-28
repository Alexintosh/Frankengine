#include "common/test_util.h"
#include "prefill/prefill_test.h"
#include "kernels/prefill/prefill.h"
#include "model/batch.h"
#include "model/runtime.h"
#include "model/tp_runtime.h"

#include <algorithm>
#include <array>

namespace {
using namespace ingine;
using namespace ingine::model;
using namespace ingine::test;
namespace pk = kernels::prefill;

std::vector<std::uint8_t> bytes(const Tensor& t) {
  std::vector<std::uint8_t> data(t.bytes());
  INGINE_TEST_CUDA(cudaMemcpy(data.data(), t.data, data.size(), cudaMemcpyDeviceToHost));
  return data;
}

void transfer(int tp, int ctx, bool q4) {
  const TpLayout layout(tp);
  auto arena = make_batch_state(3, ctx, false, layout, q4, false, {}, true);
  auto src = arena.view(0), dst = arena.view(1), guard = arena.view(2);
  auto solo = make_state(ctx + 5, false, layout, q4, false, {}, true);
  INGINE_CHECK(src.k_ring.dtype == DType::FP8_E4M3FN && src.ring_pos.dtype == DType::I64);
  INGINE_CHECK(src.k_ring.bytes() == size_t(NUM_SLIDING_VISITS) * std::min(ctx, WINDOW) * layout.kv_dim_local);
  INGINE_CHECK(dst.k_ring.data == ptr<char>(src.k_ring) + src.k_ring.bytes());
  const int len = std::min(ctx, 37);
  for (auto member : {&State::k_ring, &State::v_ring, &State::ring_pos, &State::conv_k, &State::conv_v,
                      &State::conv_attn, &State::conv_mlp, &State::k_full, &State::v_full,
                      &State::k_full_scale, &State::v_full_scale}) {
    const auto& t = src.*member;
    if (!t.data) continue;
    // Row- and visit-dependent patterns detect wrong pitches between short batch and solo arenas.
    std::vector<uint8_t> pattern(t.bytes());
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = uint8_t(i * 31 + (i >> 6) + (i >> 14));
    INGINE_TEST_CUDA(cudaMemcpy(t.data, pattern.data(), pattern.size(), cudaMemcpyHostToDevice));
    INGINE_TEST_CUDA(cudaMemset((guard.*member).data, 0x59, t.bytes()));
  }
  copy_state_prefix(src, solo, len, nullptr);
  copy_state_prefix(solo, dst, len, nullptr);
  for (auto member : {&State::k_ring, &State::v_ring, &State::ring_pos, &State::conv_k, &State::conv_v,
                      &State::conv_attn, &State::conv_mlp, &State::k_full, &State::v_full,
                      &State::k_full_scale, &State::v_full_scale}) {
    if (!(src.*member).data) continue;
    const auto canary = bytes(guard.*member);
    INGINE_CHECK(std::all_of(canary.begin(), canary.end(), [](auto b) { return b == 0x59; }));
    const auto expected = bytes(src.*member), actual = bytes(dst.*member);
    if (member == &State::k_full || member == &State::v_full ||
        member == &State::k_full_scale || member == &State::v_full_scale) {
      const auto& t = src.*member;
      for (int v = 0; v < src.loopcd.full_visits(); ++v) {
        const size_t offset = size_t(v) * t.nb[3], width = size_t(len) * t.nb[2];
        INGINE_CHECK(std::equal(expected.begin() + offset, expected.begin() + offset + width, actual.begin() + offset));
      }
    } else INGINE_CHECK(actual == expected);
  }
  copy_state_prefix(src, dst, len, nullptr);
  INGINE_CHECK(bytes(src.k_ring) == bytes(dst.k_ring));
}

void check_ring_prefill(int tp) {
  const TpLayout layout(tp);
  constexpr int T = 19, start = 2040;
  const int kv = layout.kv_dim_local, ld = layout.projection_rows(false);
  const int kcol = layout.weight_offset(SEG_K), vcol = layout.weight_offset(SEG_V);
  Rng rng(365);
  std::vector<__nv_bfloat16> inputs(size_t(T) * ld);
  for (auto& x : inputs) x = float_to_bf16(float(rng.uniform(-2, 2)));
  DeviceArray<__nv_bfloat16> proj(inputs), q(T * layout.q_dim_local), rel(T * layout.hq_local * 16);
  DeviceArray<float> scale(std::vector<float>(layout.q_dim_local, 1.f));
  DeviceArray<float> weights(std::vector<float>(4 * kv, 0.25f));
  std::array<std::vector<uint8_t>, 2> reference;
  std::array<std::vector<uint8_t>, 2> expected;
  for (int variant = 0; variant < 4; ++variant) {
    const bool direct = (variant & 1) != 0, split = variant >= 2;
    DeviceArray<uint8_t> k_ring(size_t(WINDOW) * kv), v_ring(k_ring.count);
    DeviceArray<int64_t> positions(std::vector<int64_t>(WINDOW, -1));
    DeviceArray<float> ck(3 * kv), cv(3 * kv);
    DeviceArray<__nv_bfloat16> krows(size_t(WINDOW + T) * kv), vrows(krows.count);
    DeviceArray<int> tags(WINDOW + T);
    for (int t = 0; t < T;) {
      const int n = split ? std::min(7, T - t) : T;
      pk::AttnPrepParams p;
      p.T = n; p.pos0 = start + t; p.hkv = layout.hkv_local; p.ld = ld;
      p.proj = proj.get() + t * ld;
      p.q_scale = p.r_scale = scale.get();
      p.k_w = p.v_w = weights.get();
      p.conv_k = ck.get(); p.conv_v = cv.get(); p.q = q.get(); p.rel = rel.get();
      p.k_out = krows.get() + size_t(WINDOW) * kv;
      p.v_out = vrows.get() + size_t(WINDOW) * kv;
      p.ring_fp8 = true;
      if (direct) {
        p.v_fp16 = true;
        p.k_ring = k_ring.get(); p.v_ring = v_ring.get(); p.ring_pos = positions.get();
      }
      if (variant == 0) {
        // Independent BF16 prep reference, before the direct or deferred E4M3 stores.
        p.ring_fp8 = false;
        pk::attn_prep(p, nullptr);
        for (int kind = 0; kind < 2; ++kind) {
          expected[kind].resize(k_ring.count);
          std::vector<__nv_bfloat16> values(size_t(n) * kv);
          INGINE_TEST_CUDA(cudaMemcpy(values.data(), kind ? p.v_out : p.k_out,
                                      values.size() * sizeof(values[0]), cudaMemcpyDeviceToHost));
          for (int row = 0; row < n; ++row) for (int c = 0; c < kv; ++c) {
            const float x = bf16_to_float(values[size_t(row) * kv + c]);
            const uint8_t code = ingine::test::prefill::e4m3_bits(x);
            INGINE_CHECK(std::abs(e4m3_to_float(code) - x) <= std::abs(x) / 16.f + 0x1p-10f);
            expected[kind][size_t((p.pos0 + row) % WINDOW) * kv + c] = code;
          }
        }
        p.ring_fp8 = true;
      }
      pk::attn_prep(p, nullptr);
      if (!direct)
        pk::ring_update(krows.get(), vrows.get(), p.pos0, n, k_ring.get(), v_ring.get(), positions.get(),
                        nullptr, p.hkv, true);
      pk::kv_conv_state_update(ck.get(), cv.get(), p.proj + kcol, p.proj + vcol, ld, n, kv, nullptr);
      t += n;
    }
    const std::array result{k_ring.download(), v_ring.download()};
    for (int kind = 0; kind < 2; ++kind) {
      for (size_t i = 0; i < result[kind].size(); ++i)
        INGINE_CHECK(e4m3_to_float(result[kind][i]) == e4m3_to_float(expected[kind][i]));
    }
    if (variant == 0) reference = result;
    else INGINE_CHECK(result == reference);
    pk::ring_gather(k_ring.get(), v_ring.get(), positions.get(), start + T, 0, krows.get(), vrows.get(),
                    tags.get(), WINDOW, nullptr, layout.hkv_local, WINDOW, false, true);
    const auto keys = krows.download(), values = vrows.download();
    const auto pos = tags.download();
    for (int i = 0; i < WINDOW; ++i) {
      const int slot = (start + T + i) % WINDOW;
      const int abs = start + T + i - WINDOW;
      INGINE_CHECK(pos[i] == (abs >= start ? abs : -1));
      for (int c = 0; c < kv; ++c) {
        const size_t off = size_t(slot) * kv + c, dst = size_t(i) * kv + c;
        INGINE_CHECK(bf16_to_float(keys[dst]) == e4m3_to_float(result[0][off]));
        INGINE_CHECK(bf16_to_float(values[dst]) == e4m3_to_float(result[1][off]));
      }
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--layout") {
    for (int tp : {1, 2}) for (int format = 0; format < 4; ++format) {
      RuntimeOptions options;
      options.tp.size = tp;
      options.kv_fp8 = format == 1;
      options.kv_q4 = format == 2;
      options.kv_12 = format == 3;
      INGINE_CHECK(!options.kv_ring_fp8);
      const auto bf16 = tp_layout_hash(options);
      options.kv_ring_fp8 = true;
      const auto fp8 = tp_layout_hash(options);
      INGINE_CHECK(fp8 != bf16);
      options.tp.rank = tp - 1;
      INGINE_CHECK(tp_layout_hash(options) == fp8);
      options.kv_ring_fp8 = false;
      INGINE_CHECK(tp_layout_hash(options) == bf16);
    }
    return 0;
  }
  if (skip_without_gpu()) return kSkip;
  for (int tp : {1, 2}) {
    transfer(tp, 37, true);
    transfer(tp, 1025, false);
    check_ring_prefill(tp);
  }
}
