#include "model/spec.h"

#include "core/device.h"
#include "kernels/draft/dflash2_selector.h"
#include "kernels/draft/draft.h"
#include "model/dflash2.h"
#include "model/dflash2_env.h"
#include "model/model_kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace ingine::model {

namespace kd = kernels::draft;
namespace kh = kernels::head;

namespace {

std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

bool enabled_by_default(const char* name) {
  const char* value = std::getenv(name);
  return !value || std::string_view(value) != "0";
}

struct DFlash2VerifyEma {
  static constexpr int warmup = 3;
  int max_width = kd::BLOCK;
  float accepted = 3.0f;
  int rounds = 0;

  void observe(int count, int eligible) {
    if (eligible == 0) return;
    ++rounds;
    // A full match at a narrow width is right-censored; bias it upward so high-acceptance
    // streams (code/math) ramp promptly back up to BLOCK=8.
    const float observation = count == eligible ? std::min(float(max_width - 1), float(count) + 1.5f) : float(count);
    accepted += 0.30f * (observation - accepted);
  }

  // Unbiased verify width (depends strictly on prior rounds) for exact rejection sampling:
  // keeps prose at M=3..4 (avoiding MoE E_uniq explosion) while scaling code/math up to M=8.
  int sampled_width() const {
    if (rounds < warmup) return 5;
    return std::clamp(int(accepted + 2.25f), 3, max_width);
  }
};

int dflash2_width(const RuntimeOptions& options, int block) {
  if (options.spec_verify_width) return options.spec_verify_width;
  return options.dflash2_adaptive || options.draft_type == "hybrid" ? 0 : block;
}

float dflash2_threshold(const RuntimeOptions& options) {
  return options.draft_type == "hybrid" ? options.hybrid_dflash2_threshold : options.spec_threshold;
}

int sampled_dflash2_width(const Widths& widths, int fixed_width, bool adaptive_ema, const DFlash2VerifyEma& ema) {
  if (fixed_width) return fixed_width;
  const int desired = adaptive_ema ? ema.sampled_width() : ema.max_width;
  return *std::lower_bound(widths.w, widths.w + widths.n, desired);
}

static_assert(sizeof(VerifyRecord::drafts) / sizeof(std::int32_t) == kd::DFLASH2_MAX_SLOTS);

Widths verify_widths(const Runtime& rt, int block) {
  Widths widths;
  for (const int width : rt.verify_widths())
    if (width <= block) widths.w[widths.n++] = width;
  if (widths.n == 0 || widths.w[widths.n - 1] != block)
    throw std::invalid_argument("SpecLoop: the verify grid must contain the draft block width");
  return widths;
}

}  // namespace

DpWidthPolicy dflash2_dp_policy(const RuntimeOptions& options, bool cumulative) {
  DpWidthPolicy dp;
  dp.cumulative = cumulative;
  if (const char* flag = std::getenv("INGINE_DFLASH2_DP_WIDTH")) {
    const std::string_view value(flag);
    if (value != "0" && value != "1")
      throw std::invalid_argument("INGINE_DFLASH2_DP_WIDTH must be 0 or 1");
    dp.enabled = value == "1" && dflash2_threshold(options) > 0.f;
  } else {
    dp.enabled = dflash2_threshold(options) > 0.f;
  }

  int dev = 0, sms = 0;
  if (dp.enabled && (cudaGetDevice(&dev) != cudaSuccess ||
                     cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)) {
    sms = 0;
    (void)cudaGetLastError();
  }
  constexpr std::array<float, 8> high_sm{5.1f, 5.6f, 6.1f, 6.6f, 7.1f, 7.7f, 8.3f, 8.9f};
  constexpr std::array<float, 8> low_sm{21.5f, 25.9f, 30.3f, 34.0f, 37.2f, 39.9f, 43.3f, 45.4f};
  const auto& costs = sms >= 96 ? high_sm : low_sm;
  std::copy(costs.begin(), costs.end(), dp.cost_ms + 1);
  dp.rate = dflash2_env::read_float("INGINE_DFLASH2_DP_RATE", sms >= 96 ? 0.563f : 0.112f);
  dp.gamma = dflash2_env::read_float("INGINE_DFLASH2_DP_GAMMA", dp.gamma);

  constexpr char name[] = "INGINE_DFLASH2_DP_COSTS";
  bool has_wide_costs = false;
  if (const char* csv = std::getenv(name)) {
    std::string_view rest(csv);
    std::array<float, kMaxDecodeWidth> parsed{};
    std::size_t count = 0;
    for (;;) {
      if (count == parsed.size()) throw std::invalid_argument("INGINE_DFLASH2_DP_COSTS requires 7, 8, or 16 costs");
      const auto comma = rest.find(',');
      parsed[count++] = dflash2_env::parse_float(name, rest.substr(0, comma));
      if (comma == std::string_view::npos) break;
      rest.remove_prefix(comma + 1);
    }
    if (count != 7 && count != 8 && count != kMaxDecodeWidth) throw std::invalid_argument("INGINE_DFLASH2_DP_COSTS requires 7, 8, or 16 costs");
    std::copy_n(parsed.begin(), count, dp.cost_ms + (count == 7 ? 2 : 1));
    has_wide_costs = count == kMaxDecodeWidth;
    if (count == 7) {
      const float floor = std::min(0.1f, dp.cost_ms[2]);
      dp.cost_ms[1] = std::max(floor, dp.cost_ms[2] - (dp.cost_ms[3] - dp.cost_ms[2]));
      if (!std::isfinite(dp.cost_ms[1])) throw std::invalid_argument("INGINE_DFLASH2_DP_COSTS extrapolation overflow");
    }
  }
  if (!has_wide_costs) {
    const float step = std::max(0.f, dp.cost_ms[8] - dp.cost_ms[7]);
    for (int width = 9; width <= kMaxDecodeWidth; ++width)
      dp.cost_ms[width] = dp.cost_ms[8] + (width - 8) * step;
  }
  return dp;
}

SpecLoop::SpecLoop(Runtime& rt, Drafter* drafter, DFlash2* dflash2, DFlash2Head* dflash2_head, int dflash2_block)
    : rt_(rt), drafter_(drafter), dflash2_(dflash2), dflash2_head_(dflash2_head),
      neural_block_(dflash2 ? dflash2->block_size() : dflash2_block),
      dflash2_dp_(dflash2 ? dflash2_dp_policy(rt.options(), dflash2->cumulative_confidence()) : DpWidthPolicy{}),
      host_verify_(rt.tp() || dflash2 || rt.options().draft_type == "hybrid" || rt.max_verify_width() != kd::BLOCK),
      dflash2_device_(!rt.tp() && !drafter && dflash2 && dflash2->supports_device_loop() && rt.max_verify_width() == neural_block_ &&
                      !rt.options().spec_trace && !rt.options().spec_audit &&
                      enabled_by_default("INGINE_DFLASH2_DEVICE_LOOP")),
      width_(sizeof(std::int32_t)), record_(sizeof(VerifyRecord)), forced_window_(rt.max_verify_width() * sizeof(std::int32_t)) {
  const bool sharded_dflash2 = dflash2 && dflash2->is_sharded();
  if (drafter && rt.options().tp.rank != 0)
    throw std::invalid_argument("SpecLoop: expected the DSpark drafter on rank 0");
  if (rt.options().tp.rank == 0 && !drafter && !dflash2)
    throw std::invalid_argument("SpecLoop: expected a drafter on rank 0");
  if (rt.options().tp.rank != 0 && dflash2 && !sharded_dflash2)
    throw std::invalid_argument("SpecLoop: unsharded DFlash2 is only valid on rank 0");
  if (drafter && drafter->stream() != rt.stream())
    throw std::invalid_argument("SpecLoop: drafter and runtime streams differ");
  const Widths widths = verify_widths(rt, neural_block_);
  if (rt.options().spec_verify_width > neural_block_)
    throw std::invalid_argument("fixed verify width exceeds the neural draft block");
  if (rt.options().prompt_lookup) prompt_lookup_ = std::make_unique<PromptLookupIndex>();
  if (drafter) {
    // The draft outputs live at fixed addresses. One warm draft names them.
    draft_ = drafter->draft(0, 0, 0.f);
    drafter->reset();
  }
  width_.fill(0);
  if (host_verify_ || prompt_lookup_) proposal_ = DeviceBuffer(sizeof(VerifyProposal));
  if (rt_.tp() || dflash2_)
    host_accept_ = DeviceBuffer(sizeof(kd::AcceptResult));
  if ((dflash2_ && (!rt_.tp() || rt_.options().tp.rank == 0)) ||
      (!rt_.tp() && drafter_ && rt_.max_verify_width() > kd::BLOCK && prompt_lookup_))
    target_tokens_ = DeviceBuffer(rt_.max_verify_width() * sizeof(std::int32_t));
  if (rt.options().spec_audit) {
    const float probe = rt.options().spec_audit_probe_m8;
    if (!(probe >= 0.f && probe <= 1.f)) throw std::invalid_argument("spec_audit_probe_m8 must be in [0, 1]");
    if (dflash2_ && rt.options().tp.rank == 0) audit_record_ = MappedHostBuffer(sizeof(kd::DFlash2Audit));
  }
  if (!host_verify_) {
    const float threshold = rt.options().spec_threshold;
    auto capture = [&](bool certified) {
      return rt.capture_switch(
          [&](cudaStream_t s, cudaGraphConditionalHandle h) {
            verify_select(draft_.conf, draft_.tokens, threshold, widths, rt_.tokens(),
                          static_cast<std::int32_t*>(width_.p), h, s);
          },
          [&](cudaStream_t s, int m) {
            rt_.record_save_verify(m, s);
            rt_.record_step(m, s, certified);
          });
    };
    verify_ = capture(false);
    if (rt_.has_cert_head()) certified_verify_ = capture(true);
  }
  if (dflash2_device_) {
    const int* drafts = dflash2_->tokens_device();
    const float* conf = dflash2_->confidence();
    auto* width = &static_cast<VerifyProposal*>(proposal_.p)->width;
    auto* result = static_cast<kd::AcceptResult*>(host_accept_.p);
    auto* record = static_cast<VerifyRecord*>(record_.device_ptr());
    auto* target = static_cast<std::int32_t*>(target_tokens_.p);
    const bool certified = rt_.has_cert_head();
    verify_ = rt_.capture_switch(
        [&](cudaStream_t s, cudaGraphConditionalHandle h) {
          verify_select_dflash2(conf, drafts, dflash2_threshold(rt_.options()), widths, dflash2_width(rt_.options(), neural_block_),
                               rt_.tokens(), width, h, s, dflash2_dp_, neural_block_ - 1);
        },
        [&](cudaStream_t s, int m) {
          rt_.record_save_verify(m, s);
          rt_.record_step(m, s, certified);
        });
    accept_ = rt_.capture_switch(
        [&](cudaStream_t s, cudaGraphConditionalHandle h) { width_select(width, widths, h, s); },
        [&](cudaStream_t s, int m) {
          const auto& b = rt_.buffers(m);
          if (!certified)
            kh::argmax(static_cast<const float*>(b.logits.data), m, UNPADDED_VOCAB, UNPADDED_VOCAB, target, s);
          verify_greedy_accept(certified ? ptr<const std::int32_t>(b.greedy) : target, drafts, m - 1, result, s);
          rt_.record_rollback(m, &result->accepted, s);
          verify_publish(width, &result->accepted, &result->next, rt_.tokens(), record, s, neural_block_ - 1);
        });
  }
  // Bind the verify outputs at fixed device addresses for the next draft.
  if (drafter || dflash2_device_) {
    kd::RoundInputs round;
    round.nwidths = widths.n;
    for (int i = 0; i < widths.n; ++i) {
      round.widths[i] = widths.w[i];
      round.taps[i] = ptr<const __nv_bfloat16>(rt.buffers(widths.w[i]).taps);
    }
    auto* result = !rt_.tp() && drafter ? drafter->accept_scratch().result
                                         : static_cast<kd::AcceptResult*>(host_accept_.p);
    round.m = host_verify_ ? &static_cast<VerifyProposal*>(proposal_.p)->width
                           : static_cast<const std::int32_t*>(width_.p);
    round.accepted = &result->accepted;
    round.next_greedy = &result->next;
    if (drafter) {
      round.next_sampled = &static_cast<VerifyRecord*>(record_.device_ptr())->next;  // sample_from_probs
      drafter->bind_round(round);
    } else {
      dflash2_->bind_round(round);
    }
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
  CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
}

SpecLoop::~SpecLoop() {
  if (done_) cudaEventDestroy(done_);
}

void SpecLoop::prepare_accept(const Sampling& sampling) {
  const bool forced = !sampling.forced.empty();
  const bool greedy = sampling.temperature <= 0.f || forced;
  const bool certified = certified_verify_ && sampling.temperature <= 0.f;
  const AcceptKey key = greedy ? AcceptKey{true, forced, certified, 0.f, 1.f, 0}
                               : AcceptKey{false, false, false, sampling.temperature, sampling.top_p, sampling.top_k};
  if (accept_ && key == accept_key_) return;
  const Widths widths = verify_widths(rt_, neural_block_);
  const int V = drafter_->vocab();
  const Drafter::AcceptScratch& scratch = drafter_->accept_scratch();
  const kh::SamplingParams params{sampling.temperature, sampling.top_k, sampling.top_p};
  const auto* width = static_cast<const std::int32_t*>(width_.p);
  auto* record = static_cast<VerifyRecord*>(record_.device_ptr());
  // forced replay: the drafts are compared with the forced tokens (the argmax still runs, for the timing)
  const auto* forced_target = forced ? static_cast<const std::int32_t*>(forced_window_.device_ptr()) : nullptr;
  accept_ = GraphExec();
  accept_ = rt_.capture_switch(
      [&](cudaStream_t s, cudaGraphConditionalHandle h) { width_select(width, widths, h, s); },
      [&](cudaStream_t s, int m) {
        // engine._accept over the m verify rows (anchor + m - 1 drafts)
        const float* logits = static_cast<const float*>(rt_.buffers(m).logits.data);
        const int n = m - 1;
        if (greedy) {
          const auto* target = scratch.target;
          if (certified) target = ptr<const int32_t>(rt_.buffers(m).greedy);
          else kh::argmax(logits, m, V, V, scratch.target, s);
          kd::greedy_accept(forced ? forced_target : target, draft_.tokens, n, scratch.result, s);
        } else {
          kh::sampling_probs(logits, m, V, V, params, scratch.probs, s);
          kd::sampled_accept(scratch.probs, draft_.logits, V, draft_.tokens, n, sampling.temperature, draft_.qstats,
                             scratch.uniforms, scratch.ws, scratch.resid, scratch.result, s);
        }
        rt_.record_rollback(m, &scratch.result->accepted, s);
        verify_publish(width, &scratch.result->accepted, greedy ? &scratch.result->next : nullptr, rt_.tokens(), record,
                       s);
      });
  accept_key_ = key;
}

void SpecLoop::generate(std::int32_t token, int max_new_tokens, const Sampling& sampling, kh::SamplerRng& rng,
                        std::span<const std::int32_t> stop_ids,
                        const std::function<bool(std::span<const std::int32_t>)>& on_tokens, GenerateStats& stats,
                        std::vector<std::int32_t>& tokens_in_state) {
  if (dflash2_device_ && !(prompt_lookup_ && sampling.temperature == 0.f) && sampling.forced.empty() &&
      (sampling.temperature <= 0.f || enabled_by_default("INGINE_DFLASH2_EXACT_REJECT"))) {
    generate_dflash2_device(token, max_new_tokens, sampling, rng, stop_ids, on_tokens, stats, tokens_in_state);
    return;
  }
  // Hybrid can switch between greedy and arbitrary sampling settings without
  // recapturing acceptance. The target uses its startup per-width graphs.
  if (host_verify_ || (prompt_lookup_ && sampling.temperature == 0.f)) {
    if (audit_record_.data())
      generate_host_verified<true>(token, max_new_tokens, sampling, rng, stop_ids, on_tokens, stats, tokens_in_state);
    else
      generate_host_verified<false>(token, max_new_tokens, sampling, rng, stop_ids, on_tokens, stats, tokens_in_state);
    return;
  }
  const cudaStream_t stream = rt_.stream();
  int P = int(tokens_in_state.size());  // position of the anchor (sampled, not yet processed)
  if (drafter_->length() != P) throw std::logic_error("SpecLoop: drafter context does not match the state");

  const bool forced = !sampling.forced.empty();
  const bool greedy = sampling.temperature <= 0.f || forced;  // forced: acceptance by equality
  const int V = drafter_->vocab();
  const Drafter::AcceptScratch& scratch = drafter_->accept_scratch();
  auto* record_dev = static_cast<VerifyRecord*>(record_.device_ptr());
  const auto* record = static_cast<const VerifyRecord*>(record_.data());
  prepare_accept(sampling);
  if (sampling.temperature > 0.f) drafter_->set_seed(splitmix64(rng.seed ^ splitmix64(rng.counter++)));

  int emitted = 0, rounds = 0, accepted = 0;
  std::vector<std::int32_t> out{token};
  // the last verify call (none before the first round): its position, width and accepted drafts
  int round_P = -1, round_m = 0, round_acc = 0;
  // forced replay: per round, events around the verify + acceptance and around the next draft
  struct RoundEvents {
    cudaEvent_t e[3];
  };
  std::vector<RoundEvents> events;
  auto record_event = [&](int i) {
    CUDA_CHECK(cudaEventCreate(&events.back().e[i]));
    CUDA_CHECK(cudaEventRecord(events.back().e[i], stream));
  };
  // the first draft; later ones are enqueued by the previous round (they leave the target state alone, so
  // the last one is wasted when the generation ends) and run while the host emits
  drafter_->draft(token, P, sampling.temperature);
  for (;;) {
    const std::int32_t anchor = out.back();

    // emit this round's tokens up to a stop token or the budget
    std::size_t k = 0;
    bool done = false;
    while (k < out.size()) {
      const std::int32_t tok = out[k++];
      ++emitted;
      if (std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end() || emitted == max_new_tokens) {
        done = true;
        break;
      }
    }
    stats.generated_tokens = emitted;
    const bool go_on = on_tokens(std::span<const std::int32_t>(out.data(), k));
    drafter_->note_tokens(std::span<const std::int32_t>(out.data(), k));  // for the drafts after the next one
    if (done || !go_on) {
      // The last emitted token stays unprocessed, as in plain decoding. If the generation ended inside the
      // round's accepted drafts (out[k - 1] with k - 1 < accepted), the state, the drafter and
      // tokens_in_state hold drafts past it: keep the verify call's first k rows (anchor + k - 1 drafts).
      const int keep = int(k) - 1;
      if (round_P >= 0 && keep < round_acc) {
        rt_.rollback(round_P, keep + 1, round_m);
        drafter_->commit(ptr<const __nv_bfloat16>(rt_.buffers(round_m).taps), keep + 1, round_P);
        tokens_in_state.resize(tokens_in_state.size() - std::size_t(round_acc - keep));
      }
      break;
    }

    // verify the confident drafts in the width the device picks, accept, roll back the rejected rows; then
    // commit the accepted rows and draft for the next anchor, all from device values
    const std::int32_t inputs[1] = {anchor};
    rt_.set_inputs(inputs, P);
    if (forced) {  // the forced tokens after the anchor (forced[emitted - 1]); the accept graph reads them
      auto* w = static_cast<std::int32_t*>(forced_window_.data());
      for (int i = 0; i < kd::BLOCK; ++i)
        w[i] = std::size_t(emitted + i) < sampling.forced.size() ? sampling.forced[emitted + i] : 0;
      events.emplace_back();
      record_event(0);
    }
    if (!greedy) kh::uniform(kd::GAMMA, rng, scratch.uniforms, stream);
    (certified_verify_ && sampling.temperature <= 0.f ? certified_verify_ : verify_).launch(stream);
    accept_.launch(stream);
    if (!greedy) kh::sample_from_probs(scratch.resid, 1, V, V, rng, &record_dev->next, stream);
    CUDA_CHECK(cudaEventRecord(done_, stream));
    if (forced) record_event(1);
    drafter_->advance(P);
    if (forced) record_event(2);
    CUDA_CHECK(cudaEventSynchronize(done_));  // the round's only host synchronisation
    VerifyRecord r;
    std::memcpy(&r, record, sizeof r);
    const int acc = r.accepted;
    const int commit = acc + 1;
    round_P = P;
    round_m = r.m;
    round_acc = acc;
    if (forced) {  // the run all 7 drafts would have reached
      int all = 0;
      while (all < kd::GAMMA && std::size_t(emitted + all) < sampling.forced.size() &&
             r.drafts[all] == sampling.forced[emitted + all])
        ++all;
      stats.spec_trace.push_back({r.m, acc, all, 0.f, 0.f});
    }

    drafter_->advanced(commit);
    tokens_in_state.push_back(anchor);
    tokens_in_state.insert(tokens_in_state.end(), r.drafts, r.drafts + acc);
    P += commit;
    ++rounds;
    accepted += acc;
    out.assign(r.drafts, r.drafts + acc);
    out.push_back(r.next);
  }
  if (forced) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (std::size_t i = 0; i < events.size(); ++i) {
      if (i < stats.spec_trace.size()) {
        CUDA_CHECK(cudaEventElapsedTime(&stats.spec_trace[i].verify_ms, events[i].e[0], events[i].e[1]));
        CUDA_CHECK(cudaEventElapsedTime(&stats.spec_trace[i].draft_ms, events[i].e[1], events[i].e[2]));
      }
      for (cudaEvent_t e : events[i].e) cudaEventDestroy(e);
    }
  }
  stats.spec_rounds = rounds;
  stats.spec_accepted = accepted;
}

void SpecLoop::prepare_dflash2_exact() {
  if (dflash2_accept_.p) return;
  constexpr int V = UNPADDED_VOCAB;
  const auto floats = (neural_block_ + 1) * V + neural_block_ - 1 + kd::dflash2_accept_workspace_floats(V);
  dflash2_accept_ = DeviceBuffer(floats * sizeof(float));
}

void SpecLoop::accept_dflash2_exact(const float* logits, int width, const std::int32_t* drafts,
                                   const Sampling& sampling, kh::SamplerRng& rng, kd::AcceptResult* result) {
  constexpr int V = UNPADDED_VOCAB;
  const cudaStream_t stream = rt_.stream();
  auto* probs = static_cast<float*>(dflash2_accept_.p);
  auto* resid = probs + neural_block_ * V;
  auto* uniforms = resid + V;
  auto* ws = uniforms + neural_block_ - 1;
  kh::uniform(neural_block_ - 1, rng, uniforms, stream);
  kh::sampling_probs(logits, width, V, V, {sampling.temperature, sampling.top_k, sampling.top_p}, probs, stream);
  kd::dflash2_exact_accept(probs, V, drafts, width - 1, dflash2_->support_ids(), dflash2_->support_probs(),
                           dflash2_->support_picked(), uniforms, ws, resid, result, stream);
  kh::sample_from_probs(resid, 1, V, V, rng, &result->next, stream);
}

void SpecLoop::generate_dflash2_device(
    std::int32_t token, int max_new_tokens, const Sampling& sampling, kh::SamplerRng& rng,
    std::span<const std::int32_t> stop_ids, const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
    GenerateStats& stats, std::vector<std::int32_t>& tokens_in_state) {
  const cudaStream_t stream = rt_.stream();
  const bool sampled = sampling.temperature > 0.f;
  const float temperature = sampled ? sampling.temperature : 0.f;
  const Widths widths = verify_widths(rt_, neural_block_);
  const int fixed_width = rt_.options().spec_verify_width;
  const bool adaptive_ema = sampled && !fixed_width && enabled_by_default("INGINE_DFLASH2_ADAPTIVE_EMA");
  DFlash2VerifyEma ema{neural_block_};
  auto* proposal = static_cast<VerifyProposal*>(proposal_.p);
  auto* result = static_cast<kd::AcceptResult*>(host_accept_.p);
  auto* record_dev = static_cast<VerifyRecord*>(record_.device_ptr());
  const auto* record_host = static_cast<const VerifyRecord*>(record_.data());
  const int* drafts = dflash2_->tokens_device();
  int position = int(tokens_in_state.size());
  if (dflash2_->length() != position)
    throw std::logic_error("SpecLoop: DFlash2 context does not match the state");
  if (sampled) prepare_dflash2_exact();
  auto proposal_seed = [&] { return sampled ? splitmix64(rng.seed ^ splitmix64(rng.counter)) : 0; };

  std::vector<std::int32_t> out{token};
  int last_width = 0, last_accepted = 0;
  bool proposed = false;
  for (;;) {
    int count = 0;
    bool done = false;
    for (const std::int32_t id : out) {
      ++count;
      ++stats.generated_tokens;
      if (stats.generated_tokens == max_new_tokens ||
          std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end()) {
        done = true;
        break;
      }
    }
    const bool keep_running = on_tokens(std::span(out).first(count));
    if (done || !keep_running) {
      const int keep = count - 1;
      if (keep < last_accepted) {
        const int start = position - last_accepted - 1;
        rt_.rollback(start, keep + 1, last_width);
        dflash2_->trim_advance(ptr<const __nv_bfloat16>(rt_.buffers(last_width).taps), start, keep + 1,
                              last_accepted + 1);
        tokens_in_state.resize(tokens_in_state.size() - (last_accepted - keep));
      }
      break;
    }

    const std::int32_t anchor = out.back();
    if (!proposed) dflash2_->propose(anchor, temperature, proposal_seed());
    // Overlapped proposals use the next counter in advance. Only a proposal
    // that reaches verification consumes it, preserving the host RNG stream.
    if (sampled) {
      ++rng.counter;
      const int m = sampled_dflash2_width(widths, fixed_width, adaptive_ema, ema);
      set_verify_inputs_from_device(anchor, position, m, drafts, rt_.tokens(), rt_.pos(), proposal, stream, neural_block_ - 1);
      rt_.save_verify(position, m);
      const float* logits = rt_.run_step(m);
      if (m > 1) {
        accept_dflash2_exact(logits, m, proposal->drafts, sampling, rng, result);
      } else {
        auto* ids = static_cast<std::int32_t*>(target_tokens_.p);
        kh::sample(logits, m, UNPADDED_VOCAB, UNPADDED_VOCAB,
                   {sampling.temperature, sampling.top_k, sampling.top_p}, rng, ids, stream);
        kd::greedy_accept(ids, proposal->drafts, 0, result, stream);
      }
      rt_.record_rollback(m, &result->accepted, stream);
      verify_publish(&proposal->width, &result->accepted, &result->next, rt_.tokens(), record_dev,
                     stream, neural_block_ - 1);
    } else {
      rt_.set_inputs(std::span(&anchor, 1), position);
      verify_.launch(stream);
      accept_.launch(stream);
    }
    CUDA_CHECK(cudaEventRecord(done_, stream));
    proposed = dflash2_->advance(position, stats.generated_tokens + 1 < max_new_tokens, temperature, proposal_seed());
    CUDA_CHECK(cudaEventSynchronize(done_));

    const VerifyRecord r = *record_host;
    if (adaptive_ema) ema.observe(r.accepted, r.m - 1);
    const int commit = r.accepted + 1;
    dflash2_->advanced(commit);
    tokens_in_state.push_back(anchor);
    tokens_in_state.insert(tokens_in_state.end(), r.drafts, r.drafts + r.accepted);
    position += commit;
    last_width = r.m;
    last_accepted = r.accepted;
    ++stats.spec_rounds;
    stats.spec_accepted += r.accepted;
    out.assign(r.drafts, r.drafts + r.accepted);
    out.push_back(r.next);
  }
}

template <bool Audit>
void SpecLoop::generate_host_verified(std::int32_t token, int max_new_tokens, const Sampling& sampling, kh::SamplerRng& rng,
                           std::span<const std::int32_t> stop_ids,
                           const std::function<bool(std::span<const std::int32_t>)>& on_tokens,
                           GenerateStats& stats, std::vector<std::int32_t>& tokens_in_state) {
  auto* tp = rt_.tp();
  const auto stream = rt_.stream();
  const Widths widths = verify_widths(rt_, neural_block_);
  const auto all_widths = rt_.verify_widths();
  const int verify_capacity = rt_.max_verify_width();
  const bool use_lookup = prompt_lookup_ && sampling.temperature == 0.f;
  if (use_lookup) {
    prompt_lookup_->reset();
    const auto history = std::span(tokens_in_state);
    prompt_lookup_->push_span(history.last(std::min(history.size(), std::size_t(PromptLookupIndex::capacity))));
  }
  const int fixed_width = rt_.options().spec_verify_width;
  const bool forced = !sampling.forced.empty();
  if (fixed_width && std::find(widths.w, widths.w + widths.n, fixed_width) == widths.w + widths.n)
    throw std::invalid_argument("Fixed verify width is outside the configured grid");
  if (fixed_width && !forced && rt_.options().draft_type != "dflash2") throw std::invalid_argument("fixed verify widths require forced replay");
  const bool trace = (drafter_ || dflash2_) && (forced || rt_.options().spec_trace);
  const bool sampled = sampling.temperature > 0.f && !forced;
  const bool flash_root = dflash2_ && (!tp || tp->layout.tp_rank == 0);
  const bool exact_reject = flash_root && sampled && enabled_by_default("INGINE_DFLASH2_EXACT_REJECT");
  const bool adaptive_ema = exact_reject && !fixed_width && enabled_by_default("INGINE_DFLASH2_ADAPTIVE_EMA");
  DFlash2VerifyEma ema{neural_block_};
  if (sampled && drafter_) drafter_->set_seed(splitmix64(rng.seed ^ splitmix64(rng.counter++)));
  int position = int(tokens_in_state.size());
  if (drafter_ && drafter_->length() != position)
    throw std::logic_error("SpecLoop: drafter context does not match the state");
  if (dflash2_ && dflash2_->length() != position)
    throw std::logic_error("SpecLoop: DFlash2 context does not match the state");

  const bool profile_decision = rt_.options().tp.serve && tp && tp->profile;
  // Reuse events for forced replay and optional serving decision profiling.
  struct Events {
    cudaEvent_t e[6]{};
    ~Events() {
      for (auto event : e)
        if (event) cudaEventDestroy(event);
    }
  } events;
  if (trace)
    for (int i = 0; i < 4; ++i) CUDA_CHECK(cudaEventCreate(&events.e[i]));
  if (profile_decision)
    for (int i = 4; i < 6; ++i) CUDA_CHECK(cudaEventCreate(&events.e[i]));
  auto event = [&](int i) {
    if (events.e[i]) CUDA_CHECK(cudaEventRecord(events.e[i], stream));
  };

  auto* proposal = static_cast<VerifyProposal*>(proposal_.p);
  auto* result = !tp && drafter_ ? drafter_->accept_scratch().result
                                 : static_cast<kd::AcceptResult*>(host_accept_.p);
  auto* record_dev = static_cast<VerifyRecord*>(record_.device_ptr());
  const auto* record_host = static_cast<const VerifyRecord*>(record_.data());
  // Domain-separated, request-local counter. No proposal, width, or sampler counter
  // enters the decision. Hashing the prompt gives different schedules across a suite.
  std::uint64_t probe_key = 0;
  bool probed_m8 = false;
  if constexpr (Audit) {
    if (rt_.options().spec_audit_probe_m8 > 0.f) {
      probe_key = splitmix64(rng.seed ^ 0x19ac2f734bd508e6ull);
      for (auto id : tokens_in_state) probe_key = splitmix64(probe_key ^ std::uint32_t(id));
    }
  }
  auto exchange = [&](bool stop, const VerifyProposal* lookup) {
    if (lookup) {
      if (!tp || tp->layout.tp_rank == 0) {
        auto* pinned = static_cast<VerifyProposal*>(proposal_host_.data());
        *pinned = *lookup;
        if (stop) pinned->width = 0;
        CUDA_CHECK(cudaMemcpyAsync(proposal, pinned, sizeof(*proposal), cudaMemcpyHostToDevice, stream));
        if (!tp) return *pinned;
      }
    } else if (drafter_)
      verify_proposal(draft_.conf, draft_.tokens, rt_.options().spec_threshold, widths, stop ? -1 : fixed_width,
                      proposal, stream);
    if (!lookup && flash_root) {
      // The sampled width depends only on past rounds. Gating on the realized
      // draft token's probability would condition q and bias exact rejection.
      int width = exact_reject ? sampled_dflash2_width(widths, fixed_width, adaptive_ema, ema)
                               : dflash2_width(rt_.options(), neural_block_);
      if constexpr (Audit) {
        const double probability = rt_.options().spec_audit_probe_m8;
        probed_m8 = probability > 0 && double(splitmix64(probe_key + stats.spec_rounds) >> 11) * 0x1p-53 < probability;
        if (probed_m8) width = kd::BLOCK;
      }
      const float threshold = dflash2_threshold(rt_.options());
      verify_proposal(dflash2_->confidence(), draft_.tokens, threshold, widths, stop ? -1 : width, proposal, stream,
                      (!sampled && !exact_reject) ? dflash2_dp_ : DpWidthPolicy{}, neural_block_ - 1);
    }
    if (tp) tp->broadcast_proposal(proposal, sizeof(VerifyProposal), stream);
    CUDA_CHECK(cudaMemcpyAsync(proposal_host_.data(), proposal, sizeof(VerifyProposal), cudaMemcpyDeviceToHost,
                               stream));
    if (tp) tp->wait(stream);
    else CUDA_CHECK(cudaStreamSynchronize(stream));
    return *static_cast<const VerifyProposal*>(proposal_host_.data());
  };

  // Both ranks process the same stop IDs and budget. Rank 0 owns callback cancellation and sends a
  // width-zero proposal when the worker would otherwise enter another round.
  std::vector<std::int32_t> out{token};
  if (use_lookup) out.reserve(verify_capacity);
  int last_width = 0, last_accepted = 0;
  if (drafter_ && !use_lookup) {
    event(0);
    drafter_->draft(token, position, sampled ? sampling.temperature : 0.f);
    event(1);
  }
  for (;;) {
    int count = 0;
    bool done = false;
    for (const int32_t id : out) {
      ++count;
      ++stats.generated_tokens;
      if (stats.generated_tokens == max_new_tokens ||
          std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end()) {
        done = true;
        break;
      }
    }
    if constexpr (Audit) {
      if (last_width) {
        auto& row = stats.spec_audit.back();
        row.emitted = count;
        row.trimmed = count < last_accepted + 1;
      }
    }
    const auto emitted = std::span(out).first(count);
    const bool keep_running = on_tokens(emitted);
    const bool stop = done || (!tp && !keep_running);
    if (stop) {
      const int keep = count - 1;  // The last emitted token remains the unprocessed anchor.
      if (keep < last_accepted) {
        const int start = position - last_accepted - 1;
        rt_.rollback(start, keep + 1, last_width);
        if (drafter_ && !use_lookup)
          drafter_->commit(ptr<const __nv_bfloat16>(rt_.buffers(last_width).taps), keep + 1, start);
        tokens_in_state.resize(tokens_in_state.size() - (last_accepted - keep));
      }
    }
    if (drafter_) drafter_->note_tokens(emitted);
    if (last_width && (dflash2_ || (drafter_ && use_lookup))) {
      // Only rows retained by the target enter the next proposal's draft context.
      const int start = position - last_accepted - 1;
      const int kept = int(tokens_in_state.size()) - start;
      const auto* taps = ptr<const __nv_bfloat16>(rt_.buffers(last_width).taps);
      if (dflash2_) dflash2_->commit(taps, kept, start, true);
      else {
        for (int row = 0; row < kept; row += kd::BLOCK)
          drafter_->commit(taps + std::size_t(row) * NUM_TAPS * HIDDEN,
                           std::min(kd::BLOCK, kept - row), start + row);
      }
    }
    if (stop) break;

    const int offset = stats.generated_tokens;
    const int32_t anchor = out.back();
    VerifyProposal lookup{};
    const int lookup_count = use_lookup
        ? prompt_lookup_->lookup(anchor, verify_capacity - 1, rt_.options().prompt_lookup_min_match, lookup.drafts,
                                 UNPADDED_VOCAB)
        : 0;
    if (lookup_count) lookup.width = *std::lower_bound(all_widths.begin(), all_widths.end(), lookup_count + 1);
    probed_m8 = false;
    if (lookup_count) {
      event(0);
      event(1);
    } else {
      // Both ranks finish the same draft collectives before rank 0 can publish cancellation.
      const bool propose_flash = dflash2_ && (keep_running || dflash2_head_ || dflash2_->is_sharded());
      if (propose_flash) {
        event(0);
        draft_.tokens = exact_reject
            ? dflash2_->propose(anchor, sampling.temperature, splitmix64(rng.seed ^ splitmix64(rng.counter++)))
            : dflash2_->propose(anchor);
        event(1);
      } else if (dflash2_head_) {
        dflash2_head_->run();
      }
      if (drafter_ && use_lookup && keep_running) {
        event(0);
        draft_ = drafter_->draft(anchor, position, 0.f);
        event(1);
      }
    }
    const VerifyProposal p = exchange(!keep_running, lookup_count ? &lookup : nullptr);
    if (p.width == 0) break;
    if (std::find(all_widths.begin(), all_widths.end(), p.width) == all_widths.end())
      throw std::runtime_error("SpecLoop: received an unsupported verify width");
    const int m = p.width;
    int32_t inputs[kMaxDecodeWidth] = {anchor};
    std::copy_n(p.drafts, verify_capacity - 1, inputs + 1);
    set_step_inputs(inputs, verify_capacity, position, rt_.tokens(), rt_.pos(), stream);
    const bool certified = rt_.has_cert_head() && sampling.temperature <= 0.f;
    const int32_t* target = tp || certified ? ptr<const int32_t>(rt_.buffers(m).greedy) : nullptr;
    if (forced) {
      auto* w = static_cast<int32_t*>(forced_window_.data());
      for (int i = 0; i < m; ++i)
        w[i] = std::size_t(offset + i) < sampling.forced.size() ? sampling.forced[offset + i] : 0;
      target = static_cast<const int32_t*>(forced_window_.device_ptr());
    }
    event(2);
    rt_.save_verify(position, m);
    const float* logits = rt_.run_step(m, certified);
    if (!tp && !certified && !forced && !sampled) {
      auto* ids = drafter_ && m <= kd::BLOCK ? drafter_->accept_scratch().target
                                              : static_cast<int32_t*>(target_tokens_.p);
      kh::argmax(logits, m, UNPADDED_VOCAB, UNPADDED_VOCAB, ids, stream);
      target = ids;
    }
    const int proposed = lookup_count ? lookup_count : m - 1;
    const int eligible = forced ? std::min(proposed, int(sampling.forced.size()) - offset) : proposed;
    event(4);
    if (sampled) {
      if (drafter_) {
        const auto& scratch = drafter_->accept_scratch();
        const int V = drafter_->vocab();
        const kh::SamplingParams params{sampling.temperature, sampling.top_k, sampling.top_p};
        if (tp && eligible == 0) {
          CUDA_CHECK(cudaMemsetAsync(&result->accepted, 0, sizeof(result->accepted), stream));
          kh::sample(logits, 1, V, V, params, rng, &result->next, stream);
        } else {
          kh::uniform(kd::GAMMA, rng, scratch.uniforms, stream);
          kh::sampling_probs(logits, m, V, V, params, scratch.probs, stream);
          kd::sampled_accept(scratch.probs, draft_.logits, V, draft_.tokens, eligible, sampling.temperature,
                             draft_.qstats, scratch.uniforms, scratch.ws, scratch.resid, result, stream);
          kh::sample_from_probs(scratch.resid, 1, V, V, rng, &result->next, stream);
        }
      } else if (flash_root) {
        constexpr int V = UNPADDED_VOCAB;
        const kh::SamplingParams params{sampling.temperature, sampling.top_k, sampling.top_p};
        if (exact_reject && eligible > 0) {
          prepare_dflash2_exact();
          accept_dflash2_exact(logits, m, proposal->drafts, sampling, rng, result);
        } else {
          auto* ids = static_cast<std::int32_t*>(target_tokens_.p);
          kh::sample(logits, m, V, V, params, rng, ids, stream);
          verify_greedy_accept(ids, proposal->drafts, eligible, result, stream);
        }
      }
      if (tp) tp->broadcast_proposal(result, sizeof(*result), stream);
    } else {
      verify_greedy_accept(target, proposal->drafts, eligible, result, stream);
    }
    event(5);
    rt_.record_rollback(m, &result->accepted, stream);
    verify_publish(&proposal->width, &result->accepted, &result->next, rt_.tokens(), record_dev,
                   stream, verify_capacity - 1);
    event(3);
    if constexpr (Audit) {
      if (!lookup_count) {
        const int32_t* greedy = sampling.temperature <= 0.f ? target : nullptr;
        if (forced && greedy) {
          // Forced acceptance uses the teacher token. Audit the actual target argmax.
          if (tp || certified) greedy = ptr<const int32_t>(rt_.buffers(m).greedy);
          else {
            auto* ids = static_cast<int32_t*>(target_tokens_.p);
            kh::argmax(logits, m, UNPADDED_VOCAB, UNPADDED_VOCAB, ids, stream);
            greedy = ids;
          }
        }
        kd::dflash2_audit(dflash2_->confidence(), exact_reject ? dflash2_->support_ids() : dflash2_->candidate_ids(),
                          eligible, UNPADDED_VOCAB, greedy,
                          exact_reject ? static_cast<const float*>(dflash2_accept_.p) : nullptr,
                          dflash2_->support_probs(), dflash2_->support_picked(),
                          static_cast<kd::DFlash2Audit*>(audit_record_.device_ptr()), stream, neural_block_ - 1);
      }
    }
    CUDA_CHECK(cudaEventRecord(done_, stream));
    // The draft timing events are reused only after the current timings have been read.
    if (drafter_ && !use_lookup && !trace && (!tp || !tp->profile)) drafter_->advance(position);
    CUDA_CHECK(cudaEventSynchronize(done_));
    if (tp) tp->check();

    if (tp && tp->profile) {
      tp->print_verify_profile(m);
      if (profile_decision && drafter_) {
        float elapsed = 0;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, events.e[4], events.e[5]));
        std::printf("verify_decision M=%d sampled=%d ms=%.6f\n", m, sampled, elapsed);
      }
      if (drafter_) {
        drafter_->print_draft_profile(m);
        if (!trace && !use_lookup) drafter_->advance(position);
      }
    }
    const VerifyRecord r = *record_host;
    if constexpr (Audit) {
      const auto& gpu = *static_cast<const kd::DFlash2Audit*>(audit_record_.data());
      auto& row = stats.spec_audit.emplace_back();
      row.round_index = stats.spec_rounds;
      row.position = position;
      row.width = m;
      row.eligible = eligible;
      row.accepted = r.accepted;
      row.probed_m8 = probed_m8;
      row.sampled = sampled;
      row.teacher_forced = forced;
      row.cumulative_confidence = dflash2_->cumulative_confidence();
      row.temperature = sampling.temperature;
      row.draft_slots = lookup_count ? lookup_count : neural_block_ - 1;
      if (lookup_count) {
        row.conf.fill(-1.f);
        row.in_support.fill(-1);
        row.target_mass.fill(-1.f);
        row.overlap.fill(-1.f);
        row.picked_p.fill(-1.f);
        row.picked_q.fill(-1.f);
      } else {
        std::copy_n(gpu.conf, row.draft_slots, row.conf.begin());
        std::copy_n(gpu.in_support, row.draft_slots, row.in_support.begin());
        std::copy_n(gpu.target_mass, row.draft_slots, row.target_mass.begin());
        std::copy_n(gpu.overlap, row.draft_slots, row.overlap.begin());
        std::copy_n(gpu.picked_p, row.draft_slots, row.picked_p.begin());
        std::copy_n(gpu.picked_q, row.draft_slots, row.picked_q.begin());
      }
    }
    if (adaptive_ema) ema.observe(r.accepted, eligible);
    const int commit = r.accepted + 1;
    if (trace) {
      int all = 0;
      while (all < (lookup_count ? lookup_count : neural_block_ - 1) && std::size_t(offset + all) < sampling.forced.size() &&
             r.drafts[all] == sampling.forced[offset + all]) ++all;
      SpecRoundRecord row{m, r.accepted, all, 0.f, 0.f};
      CUDA_CHECK(cudaEventElapsedTime(&row.verify_ms, events.e[2], events.e[3]));
      if (!lookup_count) CUDA_CHECK(cudaEventElapsedTime(&row.draft_ms, events.e[0], events.e[1]));
      CUDA_CHECK(cudaEventElapsedTime(&row.control_ms, events.e[1], events.e[2]));
      stats.spec_trace.push_back(row);
      if (drafter_ && !use_lookup) {
        event(0);
        drafter_->advance(position);
        event(1);
      }
    }
    if (drafter_ && !use_lookup) drafter_->advanced(commit);
    tokens_in_state.push_back(anchor);
    tokens_in_state.insert(tokens_in_state.end(), r.drafts, r.drafts + r.accepted);
    if (use_lookup) prompt_lookup_->push_span(std::span(tokens_in_state).last(commit));
    position += commit;
    last_width = m;
    last_accepted = r.accepted;
    ++stats.spec_rounds;
    stats.spec_accepted += r.accepted;
    out.assign(r.drafts, r.drafts + r.accepted);
    out.push_back(r.next);
  }
  if (drafter_ || dflash2_) {
    CUDA_CHECK(cudaEventRecord(done_, stream));
    CUDA_CHECK(cudaEventSynchronize(done_));
  }
}

}  // namespace ingine::model
