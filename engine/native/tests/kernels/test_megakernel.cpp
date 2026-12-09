#include "common/scoped_env.h"
#include "kernels/megakernel/megakernel.h"
#include "model/model_data.h"
#include "model/runtime.h"
#include "model/dflash2.h"
#include "serve/sse_coalescer.h"
#include "serve/openai.h"
#include "serve/http_transport.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <numeric>

namespace {
using namespace ingine;
using namespace ingine::model;
using namespace ingine::test;
namespace mega = kernels::mega;

void schedule() {
  int full = 0, ring = 0, gates = 0;
  for (int i = 0; i < NUM_VISITS; ++i) {
    auto v = mega::visit(i);
    INGINE_CHECK(v.layer == VISITS[i].layer && v.pass == VISITS[i].pass && v.conv == i);
    INGINE_CHECK(v.full == is_full_layer(v.layer) && v.messages == (v.pass > 0 && is_loop_layer(v.layer)));
    INGINE_CHECK(v.kv == (v.full ? FULL_INDEX[i] : RING_INDEX[i]));
    INGINE_CHECK(v.kv == (v.full ? full++ : ring++));
    gates += v.messages;
  }
  INGINE_CHECK(full == 8 && ring == 40 && gates == 24);
  for (int n : {1, 2, 4, 8}) {
    int vocab = 0, nv = 0, mx = 0;
    for (int r = 0; r < n; ++r) {
      TpLayout tp(n, r);
      const auto shape = mega::verify_layout(tp);
      INGINE_CHECK(shape.qdim == HEADS * HEAD_DIM / n && shape.kvdim == KV_HEADS * HEAD_DIM / n);
      INGINE_CHECK(shape.rows[0] == shape.offsets[SEG_K_DYN] && shape.rows[1] == shape.offsets[NUM_SEGS]);
      INGINE_CHECK(tp.v_begin == vocab && tp.hq_local == 3 * tp.hkv_local);
      vocab = tp.v_end;
      auto a = tp.expert_slice(true), b = tp.expert_slice(false);
      INGINE_CHECK(a.begin == nv && b.begin == mx && a.width <= a.packed && b.width == b.packed);
      INGINE_CHECK(shape.packed_width[0] == b.packed && shape.packed_width[1] == a.packed);
      INGINE_CHECK(a.packed % 32 == 0 && b.packed % 32 == 0);
      nv += a.width;
      mx += b.width;
      for (int s = 0; s < NUM_SEGS; ++s) {
        INGINE_CHECK(shape.weight_offsets[s + 1] - shape.weight_offsets[s] == SEG_ROWS[s] / n);
        INGINE_CHECK(shape.offsets[s + 1] - shape.offsets[s] >= SEG_ROWS[s] / n);
      }
    }
    INGINE_CHECK(vocab == UNPADDED_VOCAB && nv == INTER && mx == INTER);
  }
}

void coalescing() {
  using text::Delta;
  serve::SseCoalescer coalescer(512);
  std::vector<Delta> events;
  auto emit = [&](const Delta& d) { events.push_back(d); };
  const Delta reason{"理由", {}, {}}, word{{}, "café", {}}, tail{{}, " 🌍", {}};
  const Delta announce{{}, {}, text::ToolCallDelta{1, "id1", "lookup", ""}};
  const Delta arg1{{}, {}, text::ToolCallDelta{1, {}, {}, "{\"city\":"}};
  const Delta arg2{{}, {}, text::ToolCallDelta{1, {}, {}, "\"東京\"}"}};
  const Delta other{{}, {}, text::ToolCallDelta{2, {}, {}, "[]"}};
  const Delta restart{{}, {}, text::ToolCallDelta{2, "id2", "redo", "{}"}};
  Delta joined = announce;
  joined.tool_call->arguments = arg1.tool_call->arguments + arg2.tool_call->arguments;
  const std::array first{Delta{}, reason, Delta{}, word, tail, Delta{}, announce, arg1, arg2,
                         other, restart, word, Delta{}, word, Delta{}, Delta{}};
  std::vector<std::pair<std::size_t, std::size_t>> runs;
  auto record = [&](std::span<const Delta> run) {
    runs.emplace_back(run.data() - first.data(), run.size());
  };
  serve::SseCoalescer::for_each_run({}, record);
  INGINE_CHECK(runs.empty());
  serve::SseCoalescer::for_each_run(first, record);
  INGINE_CHECK((runs == decltype(runs){{1, 1}, {3, 2}, {6, 3}, {9, 1}, {10, 1}, {11, 1}, {13, 1}}));

  coalescer.round({}, emit);
  coalescer.round(first, emit);
  INGINE_CHECK((events == std::vector<Delta>{reason, {{}, "café 🌍", {}}, joined, other, restart,
                                               {{}, "cafécafé", {}}}));
  const auto json = [](const Delta& d) { return serve::Json::parse(serve::dump(serve::delta_json(d))); };
  INGINE_CHECK(json(events[0]).at("reasoning_content") == "理由");
  INGINE_CHECK(json(events[1]).at("content") == "café 🌍");
  const auto call = json(events[2]).at("tool_calls").at(0);
  INGINE_CHECK(call.at("index") == 1 && call.at("type") == "function" && call.at("id") == "id1");
  INGINE_CHECK(call.at("function").at("name") == "lookup");
  INGINE_CHECK(serve::Json::parse(call.at("function").at("arguments").get<std::string>()).at("city") == "東京");
  INGINE_CHECK(!json(other).at("tool_calls").at(0).contains("id"));

  events.clear();
  const std::string globe = "🌍";
  coalescer.round(std::array{reason, reason, Delta{{}, globe.substr(0, 2), {}},
                             Delta{{}, globe.substr(2), {}}}, emit);
  INGINE_CHECK(events.size() == 2 && json(events[0]).at("reasoning_content") == "理由理由");
  INGINE_CHECK(json(events[1]).at("content") == globe);

  events.clear();
  Delta buffer = announce;
  coalescer.push(buffer, emit);
  buffer = arg1;
  coalescer.push(buffer, emit);
  buffer.tool_call->arguments = "overwritten";
  coalescer.push(arg2, emit);
  INGINE_CHECK(events.empty());
  coalescer.push(other, emit);
  INGINE_CHECK((events == std::vector<Delta>{joined}));
  coalescer.push(restart, emit);
  INGINE_CHECK((events == std::vector<Delta>{joined, other}));
  buffer = word;
  coalescer.push(buffer, emit);
  buffer.content.clear();
  coalescer.flush(emit);
  INGINE_CHECK((events == std::vector<Delta>{joined, other, restart, word}));

  const Delta mixed{reason.reasoning_content, word.content, announce.tool_call};
  events.clear();
  serve::SseCoalescer::for_each_run(std::span(&mixed, 1), [&](std::span<const Delta> run) {
    INGINE_CHECK(run.size() == 1);
    emit(run.front());
  });
  INGINE_CHECK((events == std::vector<Delta>{reason, word, announce}));
  events.clear();
  coalescer.round(std::span(&mixed, 1), emit);
  INGINE_CHECK((events == std::vector<Delta>{reason, word, announce}));

  for (const auto& pending : {reason, word, joined}) {
    events.clear();
    coalescer.push(pending, emit);
    bool threw = false;
    try {
      coalescer.flush([](const Delta&) { throw serve::ClientDisconnected{}; });
    } catch (const serve::ClientDisconnected&) {
      threw = true;
    }
    coalescer.flush(emit);
    INGINE_CHECK(threw && events.empty());
    coalescer.push(arg2, emit);
    coalescer.flush(emit);
    INGINE_CHECK((events == std::vector<Delta>{arg2}));
  }
}

#ifndef INGINE_MEGAKERNEL_HOST_TEST
template <class T>
std::vector<T> download(const void* ptr, size_t count) {
  std::vector<T> out(count);
  INGINE_TEST_CUDA(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
  return out;
}

template <class T>
double relative_rms(const T* actual, const T* expected, size_t n) {
  double error = 0, energy = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = float(actual[i]), y = float(expected[i]);
    INGINE_CHECK(std::isfinite(x) && std::isfinite(y));
    error += (x - y) * (x - y);
    energy += y * y;
  }
  return std::sqrt(error / std::max(energy, 1.e-12));
}

template <class T>
double near(const T* actual, const T* expected, size_t n, float limit, const char* field = "draft",
            int m = 0, int position = -1, int visit = -1) {
  const double relative = relative_rms(actual, expected, n);
  if (relative > limit)
    std::fprintf(stderr, "%s M=%d position=%d visit=%d relative RMS %.6g exceeds %.6g\n",
                 field, m, position, visit, relative, limit);
  INGINE_CHECK(relative <= limit);
  return relative;
}

// Keep compact summaries before the second launch overwrites the first
// token's convolution state. Values for BF16 and E4M3 are exact in FP32.
struct StateDiff {
  const char* field;
  int visit;
  size_t changed{}, index{};
  double actual{}, reference{};
};

template <class T>
StateDiff state_diff(const char* field, int visit, const T* out, const T* ref, size_t count) {
  StateDiff d{field, visit};
  for (size_t i = 0; i < count; ++i) {
    const double x = static_cast<double>(ref[i]), y = static_cast<double>(out[i]);
    if (x != y) {
      if (!d.changed || std::abs(y - x) > std::abs(d.actual - d.reference)) {
        d.index = i;
        d.actual = y;
        d.reference = x;
      }
      ++d.changed;
    }
  }
  return d;
}

bool compare_logits(const Buffers& actual, const Buffers& reference, int position, const Weights& w, cudaStream_t s,
                    const std::vector<StateDiff>& initial_state) {
  const size_t n = size_t(actual.m) * UNPADDED_VOCAB;
  const auto x = download<float>(actual.logits.data, n), y = download<float>(reference.logits.data, n);
  double total_kl = 0, max_kl = 0;
  int top1_matches = 0;
  for (int r = 0; r < actual.m; ++r) {
    const float* p = y.data() + r * UNPADDED_VOCAB;
    const float* q = x.data() + r * UNPADDED_VOCAB;
    const int best = std::max_element(p, p + UNPADDED_VOCAB) - p;
    const int found = std::max_element(q, q + UNPADDED_VOCAB) - q;
    top1_matches += best == found;
    double zp = 0, zq = 0, mean = 0;
    for (int i = 0; i < UNPADDED_VOCAB; ++i) {
      INGINE_CHECK(std::isfinite(p[i]) && std::isfinite(q[i]));
      double mass = std::exp(double(p[i] - p[best]));
      zp += mass;
      zq += std::exp(double(q[i] - q[found]));
      mean += mass * (p[i] - q[i]);
    }
    const double kl = mean / zp + (q[found] - p[best]) + std::log(zq / zp);
    max_kl = std::max(max_kl, kl);
    total_kl += kl;
  }
  const double mean_kl = total_kl / actual.m;
  std::fprintf(stderr, "verifier M=%d position=%d mean KL %.9g max KL %.9g top1 %d/%d\n",
               actual.m, position, mean_kl, max_kl, top1_matches, actual.m);
  const bool exact_prefix = actual.m != 1 || position > 1 || x == y;
  const bool parity = exact_prefix && mean_kl <= .001 && max_kl <= .25 && top1_matches == actual.m;
  if (!exact_prefix) std::fprintf(stderr, "M=1 position=%d prefix logits differ\n", position);
  if (position == 1 && !parity) {
    for (const auto& d : initial_state) {
      std::fprintf(stderr, "position=0 visit=%d %s changed=%zu", d.visit, d.field, d.changed);
      if (d.changed)
        std::fprintf(stderr, " worst_index=%zu fused=%a reference=%a", d.index, d.actual, d.reference);
      std::fputc('\n', stderr);
    }
  }
  if (!parity) {
    // Re-project the very same normalized hidden state through the discrete
    // head. This isolates head arithmetic from drift earlier in the visit loop.
    DeviceBuffer replay(n * sizeof(float));
    kernels::head::head_nvfp4(ptr<mega::Bf>(actual.xf), actual.m, w.unembed_nvfp4,
                              static_cast<float*>(replay.p), nullptr, nullptr, false, s);
    INGINE_TEST_CUDA(cudaStreamSynchronize(s));
    const auto logits = download<float>(replay.p, n);
    double max_error = 0;
    for (size_t i = 0; i < n; ++i) max_error = std::max(max_error, std::abs(double(x[i]) - logits[i]));
    const size_t channels = size_t(actual.m) * HIDDEN;
    const auto xf = download<mega::Bf>(actual.xf.data, channels);
    const auto ref_xf = download<mega::Bf>(reference.xf.data, channels);
    const double xf_rms = near(xf.data(), ref_xf.data(), channels, INFINITY, "final RMSNorm", actual.m, position);
    std::fprintf(stderr, "final RMSNorm relative RMS %.9g, same-input NVFP4 head max absolute logit difference %.9g\n",
                 xf_rms, max_error);
  }
  return parity;
}

void verifier(const Weights& w, cudaStream_t s) {
  auto abl = load_ablation({});
  auto baseline = make_state(WINDOW + 16, true), fused = make_state(WINDOW + 16, true);
  Decoder reference(w, abl, baseline, false, nullptr, nullptr, nullptr, 16);
  Decoder persistent(w, abl, fused, false, nullptr, nullptr, nullptr, 16);
  DeviceBuffer pos(sizeof(std::int64_t));
  std::int64_t position = 0;
  std::vector<StateDiff> initial_state;
  bool logits_passed = true, histories_passed = true;
  for (int m : {1, 8, 16, 9}) {
    auto x = make_buffers(m), y = make_buffers(m);
    INGINE_TEST_CUDA(cudaDeviceSynchronize());
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    {
      ScopedEnv on("INGINE_SM100_MEGAKERNEL", "1");
      INGINE_TEST_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
      persistent.decode(x, static_cast<std::int64_t*>(pos.p), true, s);
      INGINE_TEST_CUDA(cudaStreamEndCapture(s, &graph));
      size_t nodes = 0;
      INGINE_TEST_CUDA(cudaGraphGetNodes(graph, nullptr, &nodes));
      INGINE_CHECK(nodes == 1);
      INGINE_TEST_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    }
    for (int step = 0; step < (m == 9 ? 4 : 3); ++step) {
      // Cross the ring boundary with a tagged prefix, empty slots, and new
      // speculative rows that replace low slots only after the older queries.
      if (step == 3) position = WINDOW - 4;
      std::vector<std::int64_t> ids(m);
      std::iota(ids.begin(), ids.end(), 1234 + position);
      INGINE_TEST_CUDA(cudaMemcpyAsync(pos.p, &position, sizeof(position), cudaMemcpyHostToDevice, s));
      for (auto* b : {&x, &y})
        INGINE_TEST_CUDA(cudaMemcpyAsync(b->token.data, ids.data(), m * sizeof(ids[0]), cudaMemcpyHostToDevice, s));
      {
        ScopedEnv off("INGINE_SM100_MEGAKERNEL", "0");
        reference.decode(y, static_cast<std::int64_t*>(pos.p), true, s);
      }
      INGINE_TEST_CUDA(cudaGraphLaunch(exec, s));
      INGINE_TEST_CUDA(cudaStreamSynchronize(s));
      const bool parity = compare_logits(x, y, int(position), w, s, initial_state);
      if (!parity && position == 1) {
        // Replay the same graph with the discrete decoder's exact prefix.
        // This separates errors carried by token zero from token one's math.
        ScopedEnv off("INGINE_SM100_MEGAKERNEL", "0");
        const std::int64_t zero = 0, prefix_token = 1234;
        reset_state(baseline, s);
        INGINE_TEST_CUDA(cudaMemcpyAsync(pos.p, &zero, sizeof(zero), cudaMemcpyHostToDevice, s));
        INGINE_TEST_CUDA(cudaMemcpyAsync(y.token.data, &prefix_token, sizeof(prefix_token), cudaMemcpyHostToDevice, s));
        reference.decode(y, static_cast<std::int64_t*>(pos.p), true, s);
        copy_state_prefix(baseline, fused, 1, s);
        INGINE_TEST_CUDA(cudaMemcpyAsync(pos.p, &position, sizeof(position), cudaMemcpyHostToDevice, s));
        INGINE_TEST_CUDA(cudaMemcpyAsync(y.token.data, ids.data(), sizeof(ids[0]), cudaMemcpyHostToDevice, s));
        reference.decode(y, static_cast<std::int64_t*>(pos.p), true, s);
        INGINE_TEST_CUDA(cudaGraphLaunch(exec, s));
        INGINE_TEST_CUDA(cudaStreamSynchronize(s));
        std::fputs("replay with identical reference KV, ring tags and convolution state\n", stderr);
        compare_logits(x, y, int(position), w, s, {});
      }
      logits_passed &= parity;
      auto tt = download<mega::Bf>(x.taps.data, x.taps.bytes() / 2);
      auto tr = download<mega::Bf>(y.taps.data, y.taps.bytes() / 2);
      const double taps_rms = near(tt.data(), tr.data(), tt.size(), .03f, "taps", m, position);
      std::printf("verifier M=%d position=%d taps relative RMS %.6g\n", m, int(position), taps_rms);
      for (auto [name, member] : {std::pair{"hist_attn", &Buffers::hist_attn}, {"hist_mlp", &Buffers::hist_mlp},
                                  {"hist_k", &Buffers::hist_k}, {"hist_v", &Buffers::hist_v}}) {
        auto ref = download<float>((y.*member).data, (y.*member).bytes() / 4);
        auto out = download<float>((x.*member).data, ref.size());
        const float limit = member == &Buffers::hist_mlp && m == 8 ? .015f : .03f;
        const double rms = relative_rms(out.data(), ref.data(), ref.size());
        if (rms > limit) {
          const size_t width = ref.size() / NUM_VISITS;
          for (int v = 0; v < NUM_VISITS; ++v) {
            double local = relative_rms(out.data() + v * width, ref.data() + v * width, width);
            if (local > limit) {
              std::fprintf(stderr, "%s M=%d position=%d aggregate RMS %.6g, first visit above %.4g is %d (%.6g)\n",
                           name, m, int(position), rms, limit, v, local);
              break;
            }
          }
        }
        histories_passed &= rms <= limit;
      }
      const auto ref_pos = download<std::int64_t>(baseline.ring_pos.data, baseline.ring_pos.bytes() / 8);
      const auto out_pos = download<std::int64_t>(fused.ring_pos.data, ref_pos.size());
      INGINE_CHECK(out_pos == ref_pos);
      for (auto [name, member] : {std::pair{"conv_k", &State::conv_k}, {"conv_v", &State::conv_v},
                                  {"conv_attn", &State::conv_attn}, {"conv_mlp", &State::conv_mlp}}) {
        auto ref = download<float>((baseline.*member).data, (baseline.*member).bytes() / sizeof(float));
        auto out = download<float>((fused.*member).data, ref.size());
        if (position == 0) {
          const size_t width = ref.size() / NUM_VISITS;
          for (int v = 0; v < NUM_VISITS; ++v)
            initial_state.push_back(state_diff(name, v, out.data() + v * width, ref.data() + v * width, width));
        }
        near(out.data(), ref.data(), ref.size(), .03f, name, m, position);
      }
      const size_t count = m * KV_DIM;
      for (int v = 0; v < NUM_VISITS; ++v) {
        auto visit = mega::visit(v);
        if (position == 0 && !visit.full) {
          const size_t start = size_t(visit.kv) * WINDOW;
          initial_state.push_back(state_diff("ringpos", v, out_pos.data() + start, ref_pos.data() + start, WINDOW));
        }
        for (bool key : {true, false}) {
          auto cache = [&](const State& st) {
            if (visit.full) return key ? st.k_full_at(visit.kv) : st.v_full_at(visit.kv);
            return key ? st.k_ring_at(visit.kv) : st.v_ring_at(visit.kv);
          };
          auto ref = cache(baseline), out = cache(fused);
          size_t offset = position * KV_DIM;
          if (visit.full) {
            auto rb = download<std::uint8_t>(ptr<std::uint8_t>(ref) + offset, count);
            auto xb = download<std::uint8_t>(ptr<std::uint8_t>(out) + offset, count);
            std::vector<float> r(count), x(count);
            std::transform(rb.begin(), rb.end(), r.begin(), e4m3_to_float);
            std::transform(xb.begin(), xb.end(), x.begin(), e4m3_to_float);
            if (position == 0) initial_state.push_back(state_diff(key ? "full K" : "full V", v, x.data(), r.data(), count));
            near(x.data(), r.data(), count, .05f, key ? "full K" : "full V", m, position, v);
          } else {
            const int slot = int(position % WINDOW);
            for (int row = 0; row < m;) {
              const int start = (slot + row) % WINDOW;
              const int rows = std::min(m - row, WINDOW - start);
              const size_t n = size_t(rows) * KV_DIM;
              auto r = download<mega::Bf>(ptr<mega::Bf>(ref) + size_t(start) * KV_DIM, n);
              auto x = download<mega::Bf>(ptr<mega::Bf>(out) + size_t(start) * KV_DIM, n);
              if (position == 0) initial_state.push_back(state_diff(key ? "ring K" : "ring V", v, x.data(), r.data(), n));
              near(x.data(), r.data(), n, .03f, key ? "ring K" : "ring V", m, position, v);
              row += rows;
            }
          }
        }
      }
      position += m;
    }
    INGINE_TEST_CUDA(cudaGraphExecDestroy(exec));
    INGINE_TEST_CUDA(cudaGraphDestroy(graph));
  }
  INGINE_CHECK(logits_passed && histories_passed);
}

struct DraftResult {
  std::vector<mega::Bf> hidden;
  std::vector<int> tokens, candidates;
  std::vector<float> logits, confidence;
};

void compare_draft(const DraftResult& actual, const DraftResult& ref, int vocab) {
  near(actual.hidden.data(), ref.hidden.data(), ref.hidden.size(), .015f);
  near(actual.logits.data(), ref.logits.data(), ref.logits.size(), .015f);
  INGINE_CHECK(actual.tokens == ref.tokens);
  near(actual.confidence.data(), ref.confidence.data(), ref.confidence.size(), .015f);
  const size_t slots = ref.candidates.size() / 16;
  for (size_t s = 0; s < slots; ++s) {
    const auto* x = actual.logits.data() + s * vocab;
    const auto* y = ref.logits.data() + s * vocab;
    const size_t base = s * 16;
    float prev_val = std::numeric_limits<float>::infinity();
    int prev_id = -1;
    for (size_t k = 0; k < 16; ++k) {
      const auto id = actual.candidates[base + k], expected = ref.candidates[base + k];
      INGINE_CHECK(id >= 0 && id < vocab && expected >= 0 && expected < vocab);
      INGINE_CHECK(std::isfinite(x[id]) && std::isfinite(y[expected]));
      // Head exactness: actual.candidates must be sorted descending (val DESC, id ASC) on actual.logits.
      INGINE_CHECK(x[id] < prev_val + 1.e-5f);
      if (x[id] == prev_val) INGINE_CHECK(id > prev_id);
      prev_val = x[id];
      prev_id = id;
      const auto first = actual.candidates.begin() + base;
      INGINE_CHECK(std::find(first, first + k, id) == first + k);
      // End-to-end parity consistent with the 0.015 relative backbone tolerance.
      const float scale = std::max(std::abs(x[id]), std::abs(y[expected]));
      const float tol = std::max(0.05f, 0.03f * scale);
      INGINE_CHECK(std::abs(x[id] - y[expected]) <= tol);
      if (id != expected) {
        INGINE_CHECK(std::abs(x[id] - x[expected]) <= tol && std::abs(y[id] - y[expected]) <= tol);
      }
    }
    // Verify the 16th candidate beats every unselected token in actual.logits (within 1e-5 tie tol).
    const float cutoff = x[actual.candidates[base + 15]];
    const auto first = actual.candidates.begin() + base;
    for (int v = 0; v < vocab; ++v) {
      if (std::find(first, first + 16, v) == first + 16) INGINE_CHECK(x[v] <= cutoff + 1.e-5f);
    }
  }
}

void drafter(const Weights& w, const std::filesystem::path& path, int width, cudaStream_t s,
             const char* precision, bool raw_head) {
  namespace head = kernels::head;
  const ScopedEnv mode("INKLING_DFLASH2_PRECISION", precision);
  const ScopedEnv fused_head("INGINE_DFLASH2_FUSED_HEAD", raw_head ? "1" : "0");
  const ScopedEnv shortlist("INGINE_DFLASH2_SHORTLIST", "0");
  constexpr int window = 2048;
  // Eager, first capture, same-shape replay, and replay after overwriting ring slots.
  constexpr std::array positions{11, 12, 13, window + 7, window + 13};
  std::vector<mega::Bf> host_taps(positions.back() * NUM_TAPS * HIDDEN), embeds(width * HIDDEN);
  Rng rng(538);
  for (auto* data : {&host_taps, &embeds})
    for (auto& v : *data)
      v = float_to_bf16(float(rng.uniform(-.3, .3)));
  DeviceBuffer taps(host_taps.size() * sizeof(mega::Bf)), rows(embeds.size() * sizeof(mega::Bf));
  taps.copy_from_host(host_taps.data(), taps.bytes);
  rows.copy_from_host(embeds.data(), rows.bytes);
  const int slots = width - 1;
  const auto head_weights = w.unembed_nvfp4;
  DeviceBuffer logits(size_t(slots) * head_weights.rows * sizeof(float));
  DeviceBuffer best(slots * sizeof(head::Candidate));
  DeviceBuffer scratch(head::nvfp4_candidate_workspace(slots, head_weights.rows));
  std::array<DraftResult, positions.size()> reference;
  for (bool on : {false, true}) {
    ScopedEnv flag("INGINE_SM100_DRAFT_MEGAKERNEL", on ? "1" : "0");
    DFlash2 d(path, s, precision == nullptr);
    INGINE_CHECK(d.block_size() == width && d.persistent_draft_enabled() == on);
    d.bind_head(head_weights, ptr<mega::Bf>(w.embed), ptr<float>(w.embed_norm));
    INGINE_CHECK(d.supports_device_loop());  // The graph path has a device position.
    for (size_t step = 0; step < positions.size(); ++step) {
      const int start = d.length();
      d.commit(static_cast<const mega::Bf*>(taps.p) + size_t(start) * NUM_TAPS * HIDDEN,
               positions[step] - start, start);
      INGINE_CHECK(d.length() == positions[step]);
      const auto* normalized = d.forward(static_cast<const mega::Bf*>(rows.p));
      INGINE_TEST_CUDA(cudaStreamSynchronize(s));
      DraftResult result;
      result.hidden = download<mega::Bf>(normalized, slots * HIDDEN);
      const auto* tokens = d.propose(1234 + int(step));
      // propose writes its final normalized rows into the same model-owned buffer.
      // Score every ID with the discrete head so a cutoff mismatch can be checked
      // against both distributions, including IDs just outside either top 16.
      if (raw_head)
        head::head_nvfp4_raw(normalized, slots, head_weights, static_cast<float*>(logits.p),
                             static_cast<head::Candidate*>(best.p), static_cast<head::Candidate*>(scratch.p), s);
      else
        head::project_nvfp4(normalized, slots, HIDDEN, head_weights, static_cast<float*>(logits.p), s);
      INGINE_TEST_CUDA(cudaStreamSynchronize(s));
      result.tokens = download<int>(tokens, slots);
      result.candidates = download<int>(d.candidate_ids(), slots * 16);
      result.logits = download<float>(logits.p, size_t(slots) * head_weights.rows);
      result.confidence = download<float>(d.confidence(), slots);
      if (on) compare_draft(result, reference[step], head_weights.rows);
      else reference[step] = std::move(result);
    }
  }
}
#endif
}  // namespace

int main(int argc, char** argv) {
  schedule();
  coalescing();
  std::puts("PASS schedule, TP layouts, SSE runs, tool arguments, exception recovery and JSON round trips");
  if (argc == 2 && std::string_view(argv[1]) == "--host-only") return 0;
#ifdef INGINE_MEGAKERNEL_HOST_TEST
  return kSkip;
#else
  if (skip_without_gpu()) return kSkip;
  const std::filesystem::path target = INGINE_MODEL_DIR;
  if (!std::filesystem::exists(target / "config.json")) {
    std::puts("SKIP missing verifier checkpoint");
    return kSkip;
  }
  cudaStream_t s;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  auto weights = load_weights(target, true, s, true);
  for (int l = 0; l < LAYERS; ++l)
    INGINE_CHECK((weights.layers[l].experts.fmt == ExpertFormat::NVFP4) == (l < 20));
  verifier(weights, s);
  bool complete = true;
  for (int width : {8, 16}) {
    auto env = std::getenv(width == 8 ? "INKLING_DFLASH2_DIR" : "INKLING_DFLASH2_WIDE_DIR");
    auto dir = env ? std::filesystem::path(env)
                   : target.parent_path() /
                         (width == 8 ? "Inkling-2-Mini-DFlash2" : "Inkling-2-Mini-DFlash2-wide16");
    if (std::filesystem::exists(dir / "config.json")) {
      drafter(weights, dir, width, s, "fp8", false);
      drafter(weights, dir, width, s, nullptr, false);
      drafter(weights, dir, width, s, "hybrid", false);
      drafter(weights, dir, width, s, "fp8", true);
    } else {
      std::printf("SKIP missing DFlash2 width-%d checkpoint\n", width);
      complete = false;
    }
  }
  INGINE_TEST_CUDA(cudaStreamDestroy(s));
  return complete ? 0 : kSkip;
#endif
}
