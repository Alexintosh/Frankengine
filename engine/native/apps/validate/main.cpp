// ingine-validate: parity of the C++ model against the Python engine's goldens (tools/goldens_model.py).
//
// Default ("pieces"): for every golden case, runs the C++ Prefiller over the prompt (chunked as the goldens
// were) and the width-1 decode graph for the golden greedy tokens (teacher forced), and reports per stage
// the KL divergence KL(python || c++) over the golden top-256 (+ the remaining mass as one bucket), top-1
// agreement and the largest logit difference among the golden top-256. --generate instead runs the full
// Generator greedily and compares its tokens with the golden greedy continuation; --generate --spec does the
// same with DSpark speculative decoding (greedy speculation must reproduce plain greedy decoding).
// Exit status 0 when the mean KL over all stages is within --max-mean-kl, every stage within --max-kl and top-1
// agreement is at least --min-top1, else 1. The defaults sit at the Python reference's own reproducibility: on
// the long golden prompts, Python against itself (prefill chunk 2048 vs 1536, or flex TF32 vs exact FP32
// attention) already differs by KL 6e-3 .. 8e-2 per stage with top-1 flips at near ties, while a real bug gives
// KL >= 1 on most stages. --generate needs every selected case's greedy tokens to match exactly, so it is meant
// for prompts without near ties (the CTest entries pick the BF16-cache chat and 300-token cases).
// --path N checks long generations, where exact goldens cannot exist: the Generator (with --spec: speculative)
// emits N greedy tokens per case; then a plain runtime prefills the same prompt and is teacher-forced along those
// tokens with the width-1 graph. Every emitted token must be the plain argmax, or lose to it by at most
// --tie-margin logits (speculative verification runs wider kernels whose rounding differs, so near ties may
// resolve differently); without --spec the generator runs the same width-1 kernels and must match exactly.
// With --max-gap-rate R the margin is a rate instead: over all selected cases, at most R tokens per 10,000 may
// lose to the plain argmax by more than --tie-margin (single positions of this model can move by several
// logits between kernel widths, so one long path is not evidence either way). Prints the gap distribution.
// N > 1024 covers the sliding-window ring wrap and the drafter's context buckets.
// --kv-q4 runs the golden comparisons with Q4 caches. --kv-q4-kld runs FP8 and Q4 on the same
// token paths and compares their full distributions in FP64 (7700 rows by default).
#include "ingine/generator.h"

#include "core/arena.h"
#include "core/device.h"
#include "model/prefill.h"
#include "model/runtime.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using ingine::DeviceBuffer;
using namespace ingine::model;

namespace {

// $INGINE_MODEL_DIR, else the installer's download location (as ingine-bench)
fs::path default_model_dir() {
  if (const char* env = std::getenv("INGINE_MODEL_DIR"); env != nullptr && *env != '\0') return env;
  return fs::path(INGINE_REPO_DIR) / "models" / "Inkling-2-Mini";
}

struct Args {
  fs::path model_dir = default_model_dir();
  fs::path ablation;  // --ablation; default: the file the goldens were made with, <golden>/ablation.safetensors
  fs::path golden = fs::path(INGINE_REPO_DIR) / "native" / "tests" / "golden" / "model";
  std::string filter;
  std::optional<int> tp_size, tp_rank;
  std::string tp_wire;
  bool dense_fp8 = false, dense_pico12 = false, head_nvfp4 = false;
  bool generate = false;
  bool kv_fp8 = false, kv_ring_fp8 = false, kv_q4 = false, kv_12 = false, kv_q4_kld = false;
  int kld_tokens = 7700;
  int dflash2_max_ctx = 1536;
  std::string draft_type = "dspark", dflash2_dir;
  bool draft_nvfp4 = false;
  std::string spec_widths = "coarse";
  int generate_tokens = 0;
  int max_batch = 1;
  fs::path generate_trace, greedy_witness, logits_dump;
  float spec_threshold = 0.8f;
  bool spec = false;  // --generate / --path with DSpark speculative decoding
  int path_tokens = 0;        // --path N
  double tie_margin = 0.5;    // --tie-margin X
  double max_gap_rate = -1;   // --max-gap-rate R: tokens per 10,000 above the margin (off: per-case maximum)
  double max_kl = 0.25;
  double max_mean_kl = 0.01;
  double min_top1 = 0.95;
};

void usage() {
  std::printf(
      "usage: ingine-validate [--model-dir DIR] [--ablation FILE] [--golden DIR] [--cases SUBSTR] [--generate [--spec] [--generate-tokens N] [--generate-trace FILE]]\n"
      "                       [--max-batch 1..8] [--spec-widths coarse|fine|fine2] [--draft-nvfp4] [--path N [--spec] [--tie-margin X] [--max-gap-rate R]] [--max-kl X] [--max-mean-kl X]\n"
      "                       [--greedy-witness FILE] [--spec-threshold P]\n"
      "                       [--kv-fp8 | --kv-q4 | --kv-12] [--kv-ring-fp8] [--kv-q4-kld] [--kld-tokens N]\n"
      "                       [--min-top1 F] [--dense-fp8 | --dense-pico12] [--head-nvfp4] [--tp-size N] [--tp-rank N] [--tp-wire bf16|fp32|bf16-moe]\n"
      "--cases takes comma-separated name substrings; --ablation defaults to <golden>/ablation.safetensors, the\n"
      "plain-projection file the goldens of the abliterated model were made with\n");
}

struct Stage {
  double kl = 0, max_diff = 0;
  bool top1 = false;
};

// KL(p || q) with p from the golden top-256 + logsumexp and q from the full C++ row; the mass outside the
// golden top-256 is compared as one bucket.
Stage compare(const nlohmann::json& g, const std::vector<float>& c) {
  double mx = -INFINITY;
  int arg = 0;
  for (std::size_t i = 0; i < c.size(); ++i)
    if (c[i] > mx) mx = c[i], arg = int(i);
  double s = 0;
  for (float v : c) s += std::exp(double(v) - mx);
  const double lse_c = mx + std::log(s);
  const double lse_g = g.at("logsumexp").get<double>();
  const auto& ids = g.at("top_ids");
  const auto& vals = g.at("top_logits");
  Stage st;
  double pin = 0, qin = 0;
  for (std::size_t k = 0; k < ids.size(); ++k) {
    const int id = ids[k].get<int>();
    const double lp = vals[k].get<double>() - lse_g, lq = double(c[std::size_t(id)]) - lse_c;
    const double p = std::exp(lp);
    st.kl += p * (lp - lq);
    pin += p;
    qin += std::exp(lq);
    st.max_diff = std::max(st.max_diff, std::fabs(vals[k].get<double>() - double(c[std::size_t(id)])));
  }
  const double pr = std::max(0.0, 1.0 - pin), qr = std::max(1e-30, 1.0 - qin);
  if (pr > 0) st.kl += pr * std::log(pr / qr);
  st.top1 = arg == ids[0].get<int>();
  return st;
}

nlohmann::json load_json(const fs::path& p) {
  std::ifstream in(p);
  if (!in) throw std::runtime_error("cannot open " + p.string());
  return nlohmann::json::parse(in);
}

struct Totals {
  int stages = 0, top1 = 0;
  double max_kl = 0, sum_kl = 0;
  void add(const Stage& s) {
    ++stages;
    top1 += s.top1;
    sum_kl += s.kl;
    max_kl = std::max(max_kl, s.kl);
  }
};

void run_pieces(const RuntimeOptions& opt, const std::vector<nlohmann::json>& cases, Totals& tot, std::ostream* dump) {
  Runtime rt(opt);
  Prefiller prefiller(rt.weights(), rt.ablation(), opt.prefill_chunk, rt.stream(), rt.tp());
  const bool root = opt.tp.rank == 0;
  DeviceBuffer tokens(std::size_t(opt.prefill_chunk) * 4), logits(root ? std::size_t(UNPADDED_VOCAB) * 4 : 0);
  std::vector<float> host(root ? UNPADDED_VOCAB : 0);
  auto fetch = [&](const float* d) {
    if (root) CUDA_CHECK(cudaMemcpyAsync(host.data(), d, host.size() * 4, cudaMemcpyDeviceToHost, rt.stream()));
    if (rt.tp()) rt.tp()->wait(rt.stream());
    else CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
    if (dump) {
      dump->write(reinterpret_cast<const char*>(host.data()), host.size() * sizeof(float));
      if (!*dump) throw std::runtime_error("cannot write logit dump");
    }
  };
  for (const auto& c : cases) {
    const std::string name = c.at("name");
    const std::vector<std::int32_t> ids = c.at("prompt_ids").get<std::vector<std::int32_t>>();
    reset_state(rt.state(), rt.stream());
    for (int s = 0; s < int(ids.size()); s += opt.prefill_chunk) {
      const int T = std::min(opt.prefill_chunk, int(ids.size()) - s);
      CUDA_CHECK(cudaMemcpyAsync(tokens.p, ids.data() + s, std::size_t(T) * 4, cudaMemcpyHostToDevice, rt.stream()));
      prefiller.run(rt.state(), static_cast<const std::int32_t*>(tokens.p), T, s, static_cast<float*>(logits.p),
                    nullptr, {}, nullptr, !rt.tp() || s + T == int(ids.size()));
    }
    fetch(static_cast<const float*>(logits.p));
    if (!root) {
      for (const auto& step : c.at("decode"))
        fetch(rt.decode_logits(step.at("input_token").get<int32_t>(), step.at("pos").get<int>()));
      continue;
    }
    const Stage pre = compare(c.at("prefill"), host);
    tot.add(pre);
    std::printf("%-22s prefill (%5zu tokens): KL %.3e  top1 %s  max|dlogit| %.4f\n", name.c_str(), ids.size(), pre.kl,
                pre.top1 ? "ok" : "MISS", pre.max_diff);
    double sum_kl = 0, max_kl = 0, max_diff = 0;
    int agree = 0, steps = 0;
    for (const auto& step : c.at("decode")) {
      const float* d = rt.decode_logits(step.at("input_token").get<std::int32_t>(), step.at("pos").get<int>());
      fetch(d);
      const Stage s = compare(step, host);
      tot.add(s);
      sum_kl += s.kl;
      max_kl = std::max(max_kl, s.kl);
      max_diff = std::max(max_diff, s.max_diff);
      agree += s.top1;
      ++steps;
    }
    std::printf("%-22s decode  (%2d steps):     KL mean %.3e max %.3e  top1 %d/%d  max|dlogit| %.4f\n", name.c_str(),
                steps, steps ? sum_kl / steps : 0.0, max_kl, agree, steps, max_diff);
  }
}

// The paths use golden inputs first, then greedy FP8 tokens. Q4 consumes exactly those inputs,
// including when its argmax differs. Keep at most one model copy resident by spooling FP8 rows.
void run_kld(RuntimeOptions opt, const std::vector<nlohmann::json>& cases, std::span<const int> budgets,
             std::vector<double>& divergences, int& top1) {
  const bool root = opt.tp.rank == 0;
  std::unique_ptr<std::FILE, decltype(&std::fclose)> reference(root ? std::tmpfile() : nullptr, std::fclose);
  if (root && !reference) throw std::runtime_error("cannot create temporary FP8 logit file");
  std::vector<std::vector<int32_t>> paths(cases.size());
  for (std::size_t i = 0; i < cases.size(); ++i) {
    if (budgets[i] == 0) continue;
    const std::size_t need = cases[i].at("prompt_ids").size() + std::size_t(budgets[i]);
    if (need > (1u << 30)) throw std::invalid_argument("KLD path exceeds maximum context");
    opt.max_ctx = std::max(opt.max_ctx, int(need));
    paths[i].resize(budgets[i] - 1);
  }

  auto logsumexp = [](const std::vector<float>& row, float max) {
    double sum = 0.0;
    for (const float v : row) {
      if (!std::isfinite(v)) throw std::runtime_error("non-finite logits in Q4 KLD comparison");
      sum += std::exp(double(v) - double(max));
    }
    return double(max) + std::log(sum);
  };

  for (const bool q4 : {false, true}) {
    opt.kv_fp8 = !q4;
    opt.kv_q4 = q4;
    opt.tp.full_logits = true;
    opt.spec = false;
    Runtime rt(opt);
    Prefiller prefill(rt.weights(), rt.ablation(), opt.prefill_chunk, rt.stream(), rt.tp());
    DeviceBuffer input(std::size_t(opt.prefill_chunk) * sizeof(int32_t));
    DeviceBuffer logits(root ? UNPADDED_VOCAB * sizeof(float) : 0);
    DeviceBuffer proposal(rt.tp() ? sizeof(int32_t) : 0);
    std::vector<float> host(root ? UNPADDED_VOCAB : 0), fp8(root && q4 ? UNPADDED_VOCAB : 0);
    if (root && q4 && std::fseek(reference.get(), 0, SEEK_SET) != 0)
      throw std::runtime_error("cannot rewind temporary FP8 logit file");
    for (std::size_t i = 0; i < cases.size(); ++i) {
      if (budgets[i] == 0) continue;
      const auto prompt = cases[i].at("prompt_ids").get<std::vector<int32_t>>();
      const auto& decode = cases[i].at("decode");
      if (prompt.empty()) throw std::invalid_argument("KLD requires a non-empty golden prompt");
      reset_state(rt.state(), rt.stream());
      for (int start = 0; start < int(prompt.size()); start += opt.prefill_chunk) {
        const int rows = std::min(opt.prefill_chunk, int(prompt.size()) - start);
        CUDA_CHECK(cudaMemcpyAsync(input.p, prompt.data() + start, rows * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   rt.stream()));
        prefill.run(rt.state(), static_cast<const int32_t*>(input.p), rows, start, static_cast<float*>(logits.p),
                    nullptr, {}, nullptr, start + rows == int(prompt.size()));
      }
      std::printf("%-22s %s KLD path, %d stages\n", cases[i].at("name").get<std::string>().c_str(),
                  q4 ? "Q4" : "FP8", budgets[i]);
      std::fflush(stdout);
      auto& path = paths[i];
      for (int k = 0; k < budgets[i]; ++k) {
        const float* device = k == 0 ? static_cast<const float*>(logits.p)
                                     : rt.decode_logits(path[k - 1], int(prompt.size()) + k - 1);
        if (root)
          CUDA_CHECK(cudaMemcpyAsync(host.data(), device, host.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                     rt.stream()));
        if (rt.tp()) rt.tp()->wait(rt.stream());
        else CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
        int32_t best = 0;
        if (root) {
          best = int32_t(std::max_element(host.begin(), host.end()) - host.begin());
          if (q4) {
            if (std::fread(fp8.data(), sizeof(float), fp8.size(), reference.get()) != fp8.size())
              throw std::runtime_error("cannot read temporary FP8 logits");
            const auto pbest = std::max_element(fp8.begin(), fp8.end());
            top1 += pbest - fp8.begin() == best;
            const double lp = logsumexp(fp8, *pbest), lq = logsumexp(host, host[best]);
            double kl = 0.0;
            for (std::size_t j = 0; j < fp8.size(); ++j) {
              const double p = double(fp8[j]) - lp, q = double(host[j]) - lq;
              kl += std::exp(p) * (p - q);
            }
            divergences.push_back(std::max(0.0, kl));
          } else if (std::fwrite(host.data(), sizeof(float), host.size(), reference.get()) != host.size()) {
            throw std::runtime_error("cannot write temporary FP8 logits");
          }
        }
        if (q4 || k + 1 == budgets[i]) continue;
        if (std::size_t(k) < decode.size()) {
          path[k] = decode[k].at("input_token").get<int32_t>();
        } else if (rt.tp()) {
          if (root)
            CUDA_CHECK(cudaMemcpyAsync(proposal.p, &best, sizeof(best), cudaMemcpyHostToDevice, rt.stream()));
          rt.tp()->broadcast_proposal(proposal.p, sizeof(best), rt.stream());
          CUDA_CHECK(cudaMemcpyAsync(&path[k], proposal.p, sizeof(best), cudaMemcpyDeviceToHost, rt.stream()));
          rt.tp()->wait(rt.stream());
        } else {
          path[k] = best;
        }
      }
    }
    if (root && !q4 && std::fflush(reference.get()) != 0)
      throw std::runtime_error("cannot flush temporary FP8 logits");
  }
}

// A fresh Generator per case: the golden prompts share prefixes (t300 starts t2100 starts t5000), and a Generator
// that reuses the previous request's prompt checkpoint prefills the rest with other chunk boundaries than the
// goldens and the plain reference runtime, which is a different (equally valid) rounding of the same state.
void run_generate(const RuntimeOptions& opt, const std::vector<nlohmann::json>& cases, const Args& a, Totals& tot) {
  for (const auto& c : cases) {
    auto gen_options = opt;
    if (gen_options.tp.size > 1) gen_options.cold_prefill = true;
    gen_options.max_batch = a.max_batch;
    if (a.max_batch > 1 && gen_options.tp.size > 1) gen_options.tp.serve = true;
    auto gen = make_generator(gen_options);
    const std::string name = c.at("name");
    const std::vector<std::int32_t> ids = c.at("prompt_ids").get<std::vector<std::int32_t>>();
    const std::vector<std::int32_t> want = c.at("greedy_tokens").get<std::vector<std::int32_t>>();
    std::vector<std::int32_t> got;
    Sampling greedy;
    greedy.temperature = 0.f;
    const int tokens = a.generate_tokens ? a.generate_tokens : int(want.size());
    const GenerateStats st = gen->generate(ids, tokens, greedy, {}, [&](std::span<const std::int32_t> t) {
      got.insert(got.end(), t.begin(), t.end());
      return true;
    });
    std::size_t match = 0;
    while (match < want.size() && match < got.size() && want[match] == got[match]) ++match;
    Stage s;
    s.top1 = match == std::min(std::size_t(tokens), want.size()) && got.size() == std::size_t(tokens);
    if (!a.generate_trace.empty() && opt.tp.rank == 0) {
      std::ofstream trace(a.generate_trace, std::ios::app);
      if (!trace) throw std::runtime_error("cannot write generate trace");
      trace << nlohmann::json{{"item", name}, {"output", got}, {"rounds", st.spec_rounds}}.dump() << '\n';
    }
    tot.add(s);
    std::printf("%-22s generate: %zu/%zu greedy tokens match  (prefill %.3f s, decode %.3f s, %d tokens)\n",
                name.c_str(), match, want.size(), st.prefill_seconds, st.decode_seconds, st.generated_tokens);
  }
}

// gap distribution of --path over all cases: emitted tokens that are not the plain argmax, by logit gap
constexpr double kGapEdges[5] = {0.1, 0.25, 0.5, 1.0, 2.0};
struct Gaps {
  std::size_t tokens = 0, other = 0, over[5] = {}, over_margin = 0;
  double max = 0;
};

// --path: see the file header. One stage per case; `top1` is the case's verdict.
void run_path(RuntimeOptions opt, const std::vector<nlohmann::json>& cases, const Args& a, Totals& tot, Gaps& gaps) {
  const int N = a.path_tokens;
  std::size_t longest = 0;
  for (const auto& c : cases) longest = std::max(longest, c.at("prompt_ids").size());
  opt.max_ctx = std::max(opt.max_ctx, int((longest + N + 64 + 4095) / 4096 * 4096));
  std::vector<std::vector<std::int32_t>> emitted(cases.size());
  for (std::size_t i = 0; i < cases.size(); ++i) {
    RuntimeOptions g = opt;
    g.spec = a.spec;
    auto gen = make_generator(g);  // per case (see run_generate); freed before the plain runtime loads
    Sampling greedy;
    greedy.temperature = 0.f;
    const std::vector<std::int32_t> ids = cases[i].at("prompt_ids").get<std::vector<std::int32_t>>();
    const GenerateStats st = gen->generate(ids, N, greedy, {}, [&](std::span<const std::int32_t> t) {
      emitted[i].insert(emitted[i].end(), t.begin(), t.end());
      return true;
    });
    std::printf("%-22s generated %zu tokens at %.1f tok/s%s\n", cases[i].at("name").get<std::string>().c_str(),
                emitted[i].size(), st.decode_seconds > 0 ? st.generated_tokens / st.decode_seconds : 0.0,
                a.spec ? (", " + std::to_string(st.spec_rounds) + " rounds").c_str() : "");
  }
  opt.spec = false;
  Runtime rt(opt);
  Prefiller prefiller(rt.weights(), rt.ablation(), opt.prefill_chunk, rt.stream(), rt.tp());
  const bool root = opt.tp.rank == 0;
  DeviceBuffer tokens(std::size_t(opt.prefill_chunk) * 4), logits(root ? std::size_t(UNPADDED_VOCAB) * 4 : 0);
  std::vector<float> host(UNPADDED_VOCAB);
  auto fetch = [&](const float* d) {
    if (root) CUDA_CHECK(cudaMemcpyAsync(host.data(), d, host.size() * 4, cudaMemcpyDeviceToHost, rt.stream()));
    CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
    if (rt.tp()) rt.tp()->check();
  };
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const std::string name = cases[i].at("name");
    const std::vector<std::int32_t> ids = cases[i].at("prompt_ids").get<std::vector<std::int32_t>>();
    const std::vector<std::int32_t>& out = emitted[i];
    reset_state(rt.state(), rt.stream());
    for (int s = 0; s < int(ids.size()); s += opt.prefill_chunk) {
      const int T = std::min(opt.prefill_chunk, int(ids.size()) - s);
      CUDA_CHECK(cudaMemcpyAsync(tokens.p, ids.data() + s, std::size_t(T) * 4, cudaMemcpyHostToDevice, rt.stream()));
      prefiller.run(rt.state(), static_cast<const std::int32_t*>(tokens.p), T, s, static_cast<float*>(logits.p),
                    nullptr);
    }
    int other = 0, first = -1;
    double worst = 0;
    for (std::size_t k = 0; k < out.size(); ++k) {
      // logits that predict out[k]: the prefill's last row, then the step that consumed out[k - 1]
      fetch(k == 0 ? static_cast<const float*>(logits.p) : rt.decode_logits(out[k - 1], int(ids.size() + k - 1)));
      const int best = int(std::max_element(host.begin(), host.end()) - host.begin());
      if (best == out[k]) continue;
      ++other;
      if (first < 0) first = int(k);
      const double gap = double(host[best]) - double(host[out[k]]);
      worst = std::max(worst, gap);
      for (int e = 0; e < 5; ++e) gaps.over[e] += gap > kGapEdges[e];
      gaps.over_margin += gap > a.tie_margin;
    }
    gaps.tokens += out.size();
    gaps.other += std::size_t(other);
    gaps.max = std::max(gaps.max, worst);
    Stage s;
    const bool margin_ok = a.max_gap_rate >= 0 || worst <= (a.spec ? a.tie_margin : 0.0);
    s.top1 = int(out.size()) == N && margin_ok && other <= (a.spec ? N / 20 : 0);
    s.max_diff = worst;
    tot.add(s);
    std::printf("%-22s path: %zu tokens, %d not the plain argmax (first at %d), largest gap %.4f logits  %s\n",
                name.c_str(), out.size(), other, first, worst, s.top1 ? "ok" : "FAIL");
  }
}

// Score alternative tokens at selected offsets on a recorded plain greedy path. Each witness carries
// the prompt, the expected plain output up to the last offset, and alternatives with zero-based offsets.
bool score_greedy_witness(const Args& args, TpOptions tp) {
  const auto cases = load_json(args.greedy_witness);
  bool ok = true;
  tp.full_logits = true;
  for (bool kv_fp8 : {false, true}) {
    if ((args.kv_fp8 && !kv_fp8) || (args.kv_12 && kv_fp8)) continue;
    RuntimeOptions opt;
    opt.model_dir = args.model_dir;
    opt.dense_fp8 = args.dense_fp8;
    opt.dense_pico12 = args.dense_pico12;
    opt.head_nvfp4 = args.head_nvfp4;
    opt.kv_fp8 = kv_fp8 && !args.kv_q4;
    opt.kv_q4 = args.kv_q4;
    opt.kv_ring_fp8 = args.kv_ring_fp8;
    opt.kv_12 = args.kv_12;
    opt.tp = tp;
    opt.max_ctx = 0;
    opt.prefill_chunk = 2048;  // same chunk boundaries as the TP benchmark and chat golden
    for (const auto& c : cases)
      if (c.at("kv_fp8").get<bool>() == kv_fp8)
        opt.max_ctx = std::max(opt.max_ctx, int(c.at("prompt").size() + c.at("output").size() + 8));
    if (!opt.max_ctx) continue;
    Runtime rt(opt);
    Prefiller prefill(rt.weights(), rt.ablation(), opt.prefill_chunk, rt.stream(), rt.tp());
    const bool root = tp.rank == 0;
    DeviceBuffer input(std::size_t(opt.prefill_chunk) * sizeof(int32_t));
    DeviceBuffer logits(root ? UNPADDED_VOCAB * sizeof(float) : 0);
    std::vector<float> host(root ? UNPADDED_VOCAB : 0);
    for (const auto& c : cases) {
      if (c.at("kv_fp8").get<bool>() != kv_fp8) continue;
      const auto prompt = c.at("prompt").get<std::vector<int32_t>>();
      const auto output = c.at("output").get<std::vector<int32_t>>();
      if (prompt.empty() || output.empty()) throw std::invalid_argument("empty greedy witness");
      std::multimap<int, int> alternatives;
      for (const auto& a : c.at("alternatives")) {
        const int offset = a.at("offset"), candidate = a.at("token");
        if (offset < 0 || std::size_t(offset) >= output.size() || candidate < 0 || candidate >= UNPADDED_VOCAB)
          throw std::invalid_argument("greedy witness alternative out of range");
        alternatives.emplace(offset, candidate);
      }
      reset_state(rt.state(), rt.stream());
      for (int start = 0; start < int(prompt.size()); start += opt.prefill_chunk) {
        const int rows = std::min(opt.prefill_chunk, int(prompt.size()) - start);
        CUDA_CHECK(cudaMemcpyAsync(input.p, prompt.data() + start, rows * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   rt.stream()));
        prefill.run(rt.state(), static_cast<const int32_t*>(input.p), rows, start,
                    static_cast<float*>(logits.p), nullptr, {}, nullptr, start + rows == int(prompt.size()));
      }
      for (int k = 0; k < int(output.size()); ++k) {
        const float* device = k ? rt.decode_logits(output[k - 1], int(prompt.size()) + k - 1)
                                : static_cast<const float*>(logits.p);
        const auto [begin, end] = alternatives.equal_range(k);
        if (root && begin != end)
          CUDA_CHECK(cudaMemcpyAsync(host.data(), device, host.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                     rt.stream()));
        if (rt.tp()) rt.tp()->wait(rt.stream());
        else CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
        if (!root || begin == end) continue;
        const int best = int(std::max_element(host.begin(), host.end()) - host.begin());
        ok &= best == output[k];
        for (auto it = begin; it != end; ++it) {
          const int candidate = it->second;
          std::printf("%s token %d: plain=%d expected=%d alternative=%d logits %.9g %.9g gap %.17g\n",
                      c.at("name").get<std::string>().c_str(), k + 1, best, output[k], candidate,
                      host[best], host[candidate], double(host[best]) - double(host[candidate]));
        }
      }
    }
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) {
        usage();
        std::exit(2);
      }
      return argv[++i];
    };
    if (k == "--model-dir") a.model_dir = val();
    else if (k == "--ablation") a.ablation = val();
    else if (k == "--golden") a.golden = val();
    else if (k == "--cases") a.filter = val();
    else if (k == "--generate") a.generate = true;
    else if (k == "--spec") a.spec = true;
    else if (k == "--spec-widths") a.spec_widths = val();
    else if (k == "--spec-threshold") a.spec_threshold = std::stof(val());
    else if (k == "--greedy-witness") a.greedy_witness = val();
    else if (k == "--draft-type") a.draft_type = val();
    else if (k == "--dflash2-max-ctx") a.dflash2_max_ctx = std::stoi(val());
    else if (k == "--dflash2-dir") a.dflash2_dir = val();
    else if (k == "--draft-nvfp4") a.draft_nvfp4 = true;
    else if (k == "--generate-tokens") a.generate_tokens = std::stoi(val());
    else if (k == "--logits-dump") a.logits_dump = val();
    else if (k == "--generate-trace") a.generate_trace = val();
    else if (k == "--tp-size") a.tp_size = std::stoi(val());
    else if (k == "--tp-rank") a.tp_rank = std::stoi(val());
    else if (k == "--tp-wire") a.tp_wire = val();
    else if (k == "--dense-fp8") a.dense_fp8 = true;
    else if (k == "--dense-pico12") a.dense_pico12 = true;
    else if (k == "--kv-ring-fp8") a.kv_ring_fp8 = true;
    else if (k == "--kv-fp8") a.kv_fp8 = true;
    else if (k == "--kv-q4") a.kv_q4 = true;
    else if (k == "--kv-12") a.kv_12 = true;
    else if (k == "--kv-q4-kld") a.kv_q4_kld = true;
    else if (k == "--kld-tokens") {
      a.kld_tokens = std::stoi(val());
      a.kv_q4_kld = true;
    } else if (k == "--head-nvfp4") a.head_nvfp4 = true;
    else if (k == "--path") a.path_tokens = std::stoi(val());
    else if (k == "--max-batch") a.max_batch = std::stoi(val());
    else if (k == "--tie-margin") a.tie_margin = std::stod(val());
    else if (k == "--max-gap-rate") a.max_gap_rate = std::stod(val());
    else if (k == "--max-kl") a.max_kl = std::stod(val());
    else if (k == "--max-mean-kl") a.max_mean_kl = std::stod(val());
    else if (k == "--min-top1") a.min_top1 = std::stod(val());
    else {
      usage();
      return k == "--help" || k == "-h" ? 0 : 2;
    }
  }
  if (a.ablation.empty()) a.ablation = a.golden / "ablation.safetensors";
  try {
    validate_dense_formats(a.dense_fp8, a.dense_pico12);
    validate_kv_formats(a.kv_fp8, a.kv_q4, a.kv_12);
    if (a.kv_12 && a.kv_q4_kld) throw std::invalid_argument("--kv-12 is mutually exclusive with --kv-q4-kld");
    if (a.kv_q4_kld && (a.kld_tokens < 1 || a.kv_fp8 || a.generate || a.path_tokens > 0 ||
                        !a.greedy_witness.empty() || !a.logits_dump.empty()))
      throw std::invalid_argument("Q4 KLD needs a positive stage count and runs as a standalone comparison");
    if (a.max_batch < 1 || a.max_batch > 8 || (a.max_batch > 1 && !a.generate))
      throw std::invalid_argument("--max-batch must be in [1, 8] and requires --generate above 1");
    auto tp = tp_options(a.tp_size, a.tp_rank, a.tp_wire);
    if (tp.size > 1 && a.path_tokens > 0)
      throw std::invalid_argument("Tensor-parallel validation supports logits and greedy --generate");
    const auto widths = parse_spec_widths(a.spec_widths);
    if (a.generate_tokens < 0) throw std::invalid_argument("--generate-tokens must be positive");
    tp.full_logits = !a.generate;
    std::ofstream logits_dump;
    if (!a.logits_dump.empty() && tp.rank == 0) {
      logits_dump.open(a.logits_dump, std::ios::binary);
      if (!logits_dump) throw std::runtime_error("cannot open logit dump");
    }
    if (!a.greedy_witness.empty()) return score_greedy_witness(a, tp) ? 0 : 1;
    const nlohmann::json manifest = load_json(a.golden / "manifest.json");
    // one runtime per (ablated, kv_fp8) configuration, loaded one at a time
    std::map<std::pair<bool, bool>, std::vector<nlohmann::json>> groups;
    int case_count = 0;
    for (const auto& c : manifest.at("cases")) {
      const std::string name = c.at("name");
      if (!a.filter.empty()) {
        bool hit = false;
        for (std::size_t b = 0; b <= a.filter.size();) {
          const std::size_t e = std::min(a.filter.find(',', b), a.filter.size());
          hit |= e > b && name.find(a.filter.substr(b, e - b)) != std::string::npos;
          b = e + 1;
        }
        if (!hit) continue;
      }
      const bool fp8 = c.at("kv_fp8").get<bool>();
      if ((a.kv_fp8 && !fp8) || (a.kv_12 && fp8)) continue;
      auto& group = groups[{c.at("ablated").get<bool>(), fp8 && !a.kv_q4_kld}];
      auto golden = load_json(a.golden / c.at("file").get<std::string>());
      if (a.kv_q4_kld && std::any_of(group.begin(), group.end(), [&](const auto& prior) {
            return prior.at("prompt_ids") == golden.at("prompt_ids");
          })) continue;
      group.push_back(std::move(golden));
      ++case_count;
    }
    if (groups.empty()) {
      std::printf("no golden cases selected\n");
      return 1;
    }
    Totals tot;
    Gaps gaps;
    std::vector<double> divergences;
    int kld_top1 = 0, case_index = 0;
    for (const auto& [key, cases] : groups) {
      RuntimeOptions opt;
      opt.model_dir = a.model_dir;
      opt.ablation = key.first ? a.ablation : fs::path();
      opt.kv_fp8 = key.second && !a.kv_q4;
      opt.kv_q4 = a.kv_q4;
      opt.kv_ring_fp8 = a.kv_ring_fp8;
      opt.kv_12 = a.kv_12;
      opt.dense_fp8 = !a.dense_pico12 && (a.dense_fp8 || manifest.value("dense_fp8", true));
      opt.dense_pico12 = a.dense_pico12;
      opt.head_nvfp4 = a.head_nvfp4;
      opt.tp = tp;
      opt.max_ctx = manifest.value("max_ctx", 8192);
      opt.prefill_chunk = manifest.value("prefill_chunk", 2048);
      opt.spec = a.generate && a.spec;
      opt.spec_threshold = a.spec_threshold;
      opt.spec_widths = widths;
      opt.draft_nvfp4 = a.draft_nvfp4;
      opt.draft_type = a.draft_type;
      opt.dflash2_max_ctx = a.dflash2_max_ctx;
      opt.dflash2_dir = a.dflash2_dir;
      if (a.kv_q4_kld) {
        std::vector<int> budgets(cases.size());
        for (int& n : budgets) n = a.kld_tokens / case_count + (case_index++ < a.kld_tokens % case_count);
        if (std::any_of(budgets.begin(), budgets.end(), [](int n) { return n > 0; }))
          run_kld(opt, cases, budgets, divergences, kld_top1);
        continue;
      }
      std::printf("== %s model, %s full-attention KV\n", key.first ? "abliterated" : "original",
                  opt.kv_12 ? "KV12 / BF16 golden" :
                  opt.kv_q4 ? (key.second ? "Q4 / FP8 golden" : "Q4 / BF16 golden") : key.second ? "FP8" : "BF16");
      if (a.path_tokens > 0) run_path(opt, cases, a, tot, gaps);
      else if (a.generate) run_generate(opt, cases, a, tot);
      else run_pieces(opt, cases, tot, logits_dump.is_open() ? &logits_dump : nullptr);
    }
    if (tp.rank != 0) return 0;
    if (a.kv_q4_kld) {
      std::sort(divergences.begin(), divergences.end());
      const std::size_t n = divergences.size();
      if (n != std::size_t(a.kld_tokens)) throw std::runtime_error("incomplete Q4 KLD comparison");
      const double mean = std::accumulate(divergences.begin(), divergences.end(), 0.0) / n;
      const double p95 = divergences[n - n / 20 - 1], max = divergences.back(), top1 = double(kld_top1) / n;
      const bool ok = mean <= a.max_mean_kl && max <= a.max_kl && top1 >= a.min_top1;
      std::printf("%s: %zu stages, mean_kl_fp64 %.17g p95_kl_fp64 %.17g max_kl_fp64 %.17g top1_match %.17g (%d/%zu)\n",
                  ok ? "PASS" : "FAIL", n, mean, p95, max, top1, kld_top1, n);
      return ok ? 0 : 1;
    }
    const double top1 = tot.stages ? double(tot.top1) / tot.stages : 0.0;
    const double mean_kl = tot.stages ? tot.sum_kl / tot.stages : 0.0;
    const bool no_kl = a.generate || a.path_tokens > 0;
    bool ok = (no_kl || (tot.max_kl <= a.max_kl && mean_kl <= a.max_mean_kl)) &&
              top1 >= (a.path_tokens > 0 ? 1.0 : a.min_top1);
    if (a.path_tokens > 0) {
      const double rate = gaps.tokens ? 1e4 * double(gaps.over_margin) / double(gaps.tokens) : 0.0;
      std::printf("gaps: %zu tokens, %zu not the plain argmax; above 0.1 / 0.25 / 0.5 / 1 / 2 logits: %zu / %zu / %zu / "
                  "%zu / %zu; max %.4f; above the %.2f margin: %.2f per 10,000",
                  gaps.tokens, gaps.other, gaps.over[0], gaps.over[1], gaps.over[2], gaps.over[3], gaps.over[4],
                  gaps.max, a.tie_margin, rate);
      if (a.max_gap_rate >= 0) {
        ok &= rate <= a.max_gap_rate;
        std::printf(" (limit %.2f)", a.max_gap_rate);
      }
      std::printf("\n");
    }
    std::printf("%s: %d stages, top1 %.9f, KL mean %.12g max %.12g (limits: KL mean %.3e max %.3e, top1 %.3f)\n",
                ok ? "PASS" : "FAIL", tot.stages, top1, mean_kl, tot.max_kl, a.max_mean_kl, a.max_kl, a.min_top1);
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ingine-validate: %s\n", e.what());
    return 1;
  }
}
