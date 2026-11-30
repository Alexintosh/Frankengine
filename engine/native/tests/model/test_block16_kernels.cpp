#include "common/scoped_env.h"
#include "common/test_util.h"
#include "kernels/attn/attn.h"
#include "kernels/moe/moe.h"
#include "model/model_kernels.h"
#include "model/tp_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <utility>

namespace {
using namespace ingine::test;
using namespace ingine::model;
namespace attn = ingine::kernels::attn;
namespace moe = ingine::kernels::moe;
using Bf = __nv_bfloat16;

std::vector<float> random_values(std::size_t count, Rng& rng, float span) {
  std::vector<float> values(count);
  for (auto& value : values) value = float(rng.uniform(-span, span));
  return values;
}

template <class T>
void check_bytes(const DeviceArray<T>& lhs, const DeviceArray<T>& rhs) {
  const auto a = lhs.download(), b = rhs.download();
  INGINE_CHECK(a.size() == b.size());
  INGINE_CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

void check_moe(int m, bool split_w2) {
  constexpr int H = HIDDEN, E = 16;
  const int inner = split_w2 ? INTER / 2 : INTER;
  Rng rng(6754);
  std::vector<Bf> x(m * H);
  for (auto& value : x) value = float_to_bf16(float(rng.uniform(-0.5, 0.5)));
  std::vector<int> ids(m * TOP_K);
  std::vector<float> weights(ids.size());
  for (int row = 0; row < m; ++row) {
    for (int k = 0; k < TOP_K; ++k) {
      // Experts 8..15 first occur in the high mask word. Slot 127 uses expert 15.
      ids[row * TOP_K + k] = row < 8 ? (row + k) % TOP_K : 8 + (row + k + 1) % TOP_K;
      weights[row * TOP_K + k] = float(k + 1) * (1.f / 36.f);
    }
  }
  const auto packed = [&](std::size_t n) {
    std::vector<std::uint8_t> data(n);
    for (auto& value : data) value = std::uint8_t(rng.next());
    return DeviceArray<std::uint8_t>(data);
  };
  const auto w13 = packed(std::size_t(E) * 2 * inner * H / 2);
  const auto w2 = packed(std::size_t(E) * H * inner / 2);
  const DeviceArray<std::uint8_t> s13(std::vector<std::uint8_t>(std::size_t(E) * 2 * inner * H / 16, 0x38));
  const DeviceArray<std::uint8_t> s2(std::vector<std::uint8_t>(std::size_t(E) * H * inner / 16, 0x38));
  const DeviceArray<float> factors(std::vector<float>(E, 1.f / 128.f)), wts(weights);
  const DeviceArray<int> idx(ids);
  const DeviceArray<Bf> input(x);
  DeviceArray<Bf> wide_act(m * TOP_K * inner), step_act(wide_act.count);
  const auto initial = random_values(3 * H, rng, 0.01f);
  DeviceArray<float> state(initial), step_state(initial), cw(random_values(4 * H, rng, 0.5f));
  DeviceArray<float> out(m * H), step_out(out.count), hist(out.count), step_hist(out.count);
  DeviceArray<float> dots(split_w2 ? std::size_t(m) * TOP_K * H : 1);
  DeviceArray<float> step_dots(dots.count);

  auto run = [&](int first, int width, auto& activation, auto& conv, auto& output, auto& history,
                 auto& expert_dots) {
    auto* act = activation.get() + first * TOP_K * inner;
    const auto* selected = idx.get() + first * TOP_K;
    const auto* router_w = wts.get() + first * TOP_K;
    const auto fmt = moe::Format::NVFP4;
    moe::moe_up(input.get() + first * H, width, selected, w13.get(), s13.get(), factors.get(), fmt,
                act, false, nullptr, inner);
    if (split_w2) {
      auto* scratch = expert_dots.get() + std::size_t(first) * TOP_K * H;
      moe::moe_down_partial(act, width, selected, router_w, w2.get(), s2.get(), factors.get(), fmt, inner,
                            nullptr, output.get() + first * H, scratch, false, nullptr, scratch);
    } else {
      moe::moe_down(act, width, selected, router_w, w2.get(), s2.get(), factors.get(), fmt, cw.get(),
                    conv.get(), output.get() + first * H, history.get() + first * H, false, nullptr);
    }
  };
  run(0, m, wide_act, state, out, hist, dots);
  for (int row = 0; row < m; ++row) run(row, 1, step_act, step_state, step_out, step_hist, step_dots);
  INGINE_TEST_CUDA(cudaStreamSynchronize(nullptr));
  check_bytes(wide_act, step_act);
  const auto actual = out.download(), ref = step_out.download();
  for (std::size_t i = 0; i < actual.size(); ++i)
    INGINE_CHECK(std::abs(actual[i] - ref[i]) < 3e-5f + 0.01f * std::abs(ref[i]));
  if (split_w2) {
    check_bytes(dots, step_dots);
  } else {
    const auto wide_hist = hist.download();
    const auto final_state = state.download();
    const auto ref_hist = step_hist.download();
    for (std::size_t i = 0; i < wide_hist.size(); ++i)
      INGINE_CHECK(std::abs(wide_hist[i] - ref_hist[i]) < 3e-5f + 0.01f * std::abs(ref_hist[i]));
    INGINE_CHECK(std::equal(final_state.begin(), final_state.end(), wide_hist.end() - 3 * H));
  }
}

template <class CacheElem>
void check_attention(int m, bool full) {
  constexpr int Hkv = 4, D = HEAD_DIM, Kv = Hkv * D, Q = 3 * Kv;
  constexpr bool fp8 = sizeof(CacheElem) == 1;
  const TpLayout layout(2);
  const int start = full ? 41 : 2 * WINDOW - 5;
  const int capacity = full ? 64 : WINDOW;
  const int stride = layout.projection_stride(full);
  Rng rng(12346);
  DeviceArray<float> proj(random_values(m * stride, rng, 0.6f));
  DeviceArray<float> scales(std::vector<float>(Q, 1.f));
  DeviceArray<float> rel(random_values(D_REL * REL_EXTENT, rng, 0.2f));
  DeviceArray<float> kw(random_values(4 * Kv, rng, 0.25f)), vw(random_values(4 * Kv, rng, 0.25f));
  const auto conv = random_values(3 * Kv, rng, 0.5f);
  DeviceArray<float> ck(conv), cv(conv), ck1(conv), cv1(conv);
  const auto cache = [&] {
    std::vector<CacheElem> host(std::size_t(capacity) * Kv);
    for (auto& value : host) {
      const auto code = std::uint8_t(((rng.next() & 7) + 0x28) | (rng.next() & 0x80));
      if constexpr (fp8) value = code;
      else value = float_to_bf16(e4m3_to_float(code));
    }
    return host;
  };
  const auto keys = cache(), values = cache();
  DeviceArray<CacheElem> kc(keys), vc(values), kc1(keys), vc1(values);
  std::vector<std::int64_t> tags(WINDOW, -1);
  if (!full)
    for (int pos = start - WINDOW; pos < start; ++pos) tags[pos % WINDOW] = pos;
  DeviceArray<std::int64_t> kp(tags), kp1(tags), positions(m);
  std::vector<std::int64_t> pos(m);
  std::iota(pos.begin(), pos.end(), start);
  positions.upload(pos);
  DeviceArray<std::byte> workspace(attn::workspace_bytes(m, Hkv));
  DeviceArray<Bf> out(m * Q), ref(m * Q);

  attn::DecodeArgs a;
  a.M = m;
  a.hkv = Hkv;
  a.proj = proj.get();
  a.pos = positions.get();
  a.q_scale = a.r_scale = scales.get();
  a.rel_proj = rel.get();
  a.k_conv = kw.get();
  a.v_conv = vw.get();
  a.conv_k_state = ck.get();
  a.conv_v_state = cv.get();
  a.k_cache = kc.get();
  a.v_cache = vc.get();
  a.kpos = kp.get();
  a.cache_fp8 = fp8;
  a.cache_rows = capacity;
  a.window = full ? 0 : WINDOW;
  a.log_scaling = full;
  a.workspace = workspace.get();
  a.workspace_size = workspace.count;
  a.out = out.get();
  attn::attn_decode(a, nullptr);
  INGINE_TEST_CUDA(cudaStreamSynchronize(nullptr));

  a.M = 1;
  a.conv_k_state = ck1.get();
  a.conv_v_state = cv1.get();
  a.k_cache = kc1.get();
  a.v_cache = vc1.get();
  a.kpos = kp1.get();
  for (int row = 0; row < m; ++row) {
    a.proj = proj.get() + row * stride;
    a.pos = positions.get() + row;
    a.out = ref.get() + row * Q;
    attn::attn_decode(a, nullptr);
    // A real decode has intervening kernels before a later attention visit can read the ring.
    INGINE_TEST_CUDA(cudaStreamSynchronize(nullptr));
  }
  check_bytes(ck, ck1);
  check_bytes(cv, cv1);
  check_bytes(kp, kp1);
  check_bytes(kc, kc1);
  check_bytes(vc, vc1);
  const auto actual = out.download(), expected = ref.download();
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const float expected_value = bf16_to_float(expected[i]);
    INGINE_CHECK(std::abs(bf16_to_float(actual[i]) - expected_value) < 0.004f + 0.015f * std::abs(expected_value));
  }
}

void check_verify_inputs_and_acceptance() {
  constexpr int M = 16;
  std::vector<std::int32_t> inputs(M);
  std::iota(inputs.begin(), inputs.end(), 123);
  DeviceArray<std::int64_t> tokens(M), pos(1);
  DeviceArray<std::int32_t> drafts(std::vector<std::int32_t>(inputs.begin() + 1, inputs.end()));
  DeviceArray<VerifyProposal> proposal(1);
  set_verify_inputs_from_device(inputs.front(), WINDOW, M, drafts.get(), tokens.get(), pos.get(), proposal.get(),
                                nullptr, M - 1);
  INGINE_TEST_CUDA(cudaStreamSynchronize(nullptr));
  const auto sent = proposal.download().front();
  INGINE_CHECK(sent.width == M && std::equal(inputs.begin() + 1, inputs.end(), sent.drafts));
  INGINE_CHECK(tokens.download() == std::vector<std::int64_t>(inputs.begin(), inputs.end()));
  INGINE_CHECK(pos.download().front() == WINDOW);

  for (int accepted : {0, 7, 14, 15}) {
    std::vector<std::int32_t> target(inputs.begin() + 1, inputs.end());
    target.push_back(-1);
    target[accepted] = 456;
    DeviceArray<std::int32_t> targets(target);
    DeviceArray<ingine::kernels::draft::AcceptResult> result(1);
    DeviceArray<VerifyRecord> record(1);
    verify_greedy_accept(targets.get(), drafts.get(), M - 1, result.get(), nullptr);
    verify_publish(&proposal.get()->width, &result.get()->accepted, &result.get()->next, tokens.get(), record.get(),
                   nullptr, M - 1);
    INGINE_TEST_CUDA(cudaStreamSynchronize(nullptr));
    const auto received = record.download().front();
    INGINE_CHECK(received.m == M && received.accepted == accepted && received.next == 456);
    INGINE_CHECK(std::equal(inputs.begin() + 1, inputs.end(), received.drafts));
  }
}

void check_rollback(bool fp8) {
  constexpr int M = 16, P = 2 * WINDOW - 5, Kv = 16;
  constexpr int cols[] = {Kv, Kv, HIDDEN, HIDDEN};
  constexpr int visits = NUM_VISITS, rings = NUM_SLIDING_VISITS;
  const int row_bytes = Kv * (fp8 ? 1 : 2);
  const auto buffers = [](int rows) {
    return std::array{DeviceArray<float>(visits * rows * Kv), DeviceArray<float>(visits * rows * Kv),
                      DeviceArray<float>(visits * rows * HIDDEN), DeviceArray<float>(visits * rows * HIDDEN)};
  };
  auto conv = buffers(3), saved = buffers(3), history = buffers(M);
  StatePtrs st{};
  VerifyBackup bk{};
  st.kv_dim = Kv;
  st.kv_ring_fp8 = fp8;
  bk.stride = M;
  const float* hist[4]{};
  const auto initial = [](int t, int v, int j, int c) { return float(t * 500000 + v * 5000 + j * 79 + c); };
  const auto input = [](int t, int v, int row, int c) { return -float(t * 500000 + v * 5000 + row * 79 + c + 1); };
  auto make_conv = [&](int t, int count) {
    const int C = cols[t];
    std::vector<float> values(visits * 3 * C);
    for (int v = 0; v < visits; ++v) {
      auto* rows = values.data() + v * 3 * C;
      for (int j = 0; j < 3; ++j)
        for (int c = 0; c < C; ++c) rows[j * C + c] = initial(t, v, j, c);
      for (int row = 0; row < count; ++row) {
        std::copy_n(rows + C, 2 * C, rows);
        for (int c = 0; c < C; ++c) rows[2 * C + c] = input(t, v, row, c);
      }
    }
    return values;
  };
  std::vector<std::uint8_t> old_bytes(std::size_t(rings) * WINDOW * row_bytes);
  std::vector<std::int64_t> old_pos(rings * WINDOW);
  for (std::size_t i = 0; i < old_bytes.size(); ++i) old_bytes[i] = std::uint8_t(i * 37 + (i >> 5));
  std::iota(old_pos.begin(), old_pos.end(), 0);
  DeviceArray<std::uint8_t> k(old_bytes), v(old_bytes), k_save(rings * M * row_bytes), v_save(k_save.count);
  DeviceArray<std::int64_t> tags(old_pos), saved_tags(rings * M), pos(std::vector<std::int64_t>{P});
  st.k_ring = k.get();
  st.v_ring = v.get();
  st.ring_pos = tags.get();
  bk.k = k_save.get();
  bk.v = v_save.get();
  bk.pos = saved_tags.get();

  for (int t = 0; t < 4; ++t) {
    const int C = cols[t];
    st.conv[t] = conv[t].get();
    bk.conv[t] = saved[t].get();
    hist[t] = history[t].get();
    std::vector<float> rows(history[t].count);
    for (int visit = 0; visit < visits; ++visit)
      for (int r = 0; r < M; ++r)
        for (int c = 0; c < C; ++c) rows[(visit * M + r) * C + c] = input(t, visit, r, c);
    history[t].upload(rows);
  }

  const auto apply_ring = [&](int count, int salt) {
    auto bytes = old_bytes;
    auto positions = old_pos;
    for (int row = 0; row < count; ++row) {
      for (int visit = 0; visit < rings; ++visit) {
        const int slot = visit * WINDOW + (P + row) % WINDOW;
        positions[slot] = P + row;
        for (int c = 0; c < row_bytes; ++c)
          bytes[slot * row_bytes + c] = std::uint8_t(visit * 5 + row * 11 + c + salt);
      }
    }
    return std::pair{bytes, positions};
  };
  const auto [k_after, pos_after] = apply_ring(M, 51);
  const auto v_after = apply_ring(M, 91).first;
  for (int kept : {1, 2, 9, 15, 16}) {
    for (int t = 0; t < 4; ++t) conv[t].upload(make_conv(t, 0));
    k.upload(old_bytes);
    v.upload(old_bytes);
    tags.upload(old_pos);
    verify_save(st, bk, pos.get(), 0, M, nullptr);

    for (int t = 0; t < 4; ++t) conv[t].upload(make_conv(t, M));
    k.upload(k_after);
    v.upload(v_after);
    tags.upload(pos_after);
    DeviceArray<std::int32_t> accepted(std::vector<std::int32_t>{kept - 1});
    verify_rollback(st, bk, hist, pos.get(), 0, accepted.get(), 0, M, nullptr);
    INGINE_TEST_CUDA(cudaStreamSynchronize(nullptr));

    for (int t = 0; t < 4; ++t) INGINE_CHECK(conv[t].download() == make_conv(t, kept));
    const auto [expected_k, expected_pos] = apply_ring(kept, 51);
    INGINE_CHECK(k.download() == expected_k);
    INGINE_CHECK(v.download() == apply_ring(kept, 91).first);
    INGINE_CHECK(tags.download() == expected_pos);
  }
}
}  // namespace

int main() {
  if (skip_without_gpu()) return kSkip;
  for (int width : {12, 16}) {
    check_moe(width, false);
    check_moe(width, true);
    check_attention<Bf>(width, false);
    check_attention<std::uint8_t>(width, false);
    {
      const ScopedEnv split("INGINE_ATTN_SPLIT_KV", "1");
      check_attention<std::uint8_t>(width, true);
    }
    {
      const ScopedEnv cluster("INGINE_ATTN_SPLIT_KV", "0");
      check_attention<Bf>(width, true);
    }
  }
  check_verify_inputs_and_acceptance();
  check_rollback(false);
  check_rollback(true);
  std::puts("PASS model_block16_kernels");
}
