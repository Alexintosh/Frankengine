// Teacher-forced replay: the engine runs its real decode loop along a fixed output (Sampling::forced), so
// builds and settings are compared on identical text. Speculative rounds are traced (verify width, accepted
// drafts, the run all drafts would have reached, GPU ms of the verify and of the draft) and summarised per
// output kind; the oracle estimate re-prices every round at the width that verifies exactly its run + 1.
// With a free seed the items' prompts are continued freely instead (run_free): sampled speed and tokens/verify.
#include "forced.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::bench {
namespace {

enum Kind { REASONING, TEXT, TOOL, OTHER, NKINDS };
constexpr const char* KIND_NAMES[NKINDS] = {"reasoning", "text", "tool", "other"};

// The content kind of every output token: the last content marker at or before it.
std::vector<int> kinds_of(const std::vector<std::int32_t>& out) {
  std::vector<int> kinds(out.size());
  int kind = OTHER;
  for (std::size_t i = 0; i < out.size(); ++i) {
    switch (out[i]) {
      case 200008: kind = REASONING; break;           // <|content_thinking|>
      case 200004: kind = TEXT; break;                // <|content_text|>
      case 200049: case 200057: case 200024: kind = TOOL; break;  // tool json / tool text / xml
      default: break;
    }
    kinds[i] = kind;
  }
  return kinds;
}

constexpr int WIDTHS = 17;  // widths 0..16

struct Totals {
  long items = 0, tokens = 0, rounds = 0, round_tokens = 0, first_rejected = 0, oracle_tokens = 0;
  long width_rounds[WIDTHS] = {}, width_tokens[WIDTHS] = {};
  double seconds = 0, draft_ms = 0, verify_ms = 0, width_verify_ms[WIDTHS] = {};

  void add_round(const model::SpecRoundRecord& r) {
    ++rounds;
    round_tokens += r.accepted + 1;
    oracle_tokens += r.accepted_all + 1;
    first_rejected += r.accepted_all == 0;
    if (r.width >= 0 && r.width < WIDTHS) {
      ++width_rounds[r.width];
      width_tokens[r.width] += r.accepted + 1;
      width_verify_ms[r.width] += r.verify_ms;
    }
    draft_ms += r.draft_ms;
    verify_ms += r.verify_ms;
  }
};

// Oracle and verify-all estimates for rounds `tr` priced with the measured verify ms per width of `all`
// (overall means) and this set's own draft ms and per-round host/other overhead.
void estimates(const Totals& t, const Totals& all, const std::vector<model::SpecRoundRecord>& tr, double& oracle_tps,
               double& verify_all_tps, model::SpecWidths widths) {
  oracle_tps = verify_all_tps = 0;
  if (t.rounds == 0) return;
  const double overhead_ms = std::max(0.0, (t.seconds * 1e3 - t.draft_ms - t.verify_ms) / double(t.rounds));
  auto vms = [&](int w) { return all.width_rounds[w] ? all.width_verify_ms[w] / double(all.width_rounds[w]) : 0.0; };
  double o_ms = 0, a_ms = 0, o_tok = 0, a_tok = 0;
  bool has_oracle_timings = true;
  const auto grid = model::verify_width_grid(widths);
  const int max_width = grid.back();
  for (const auto& r : tr) {
    const double base = overhead_ms + r.draft_ms;
    const int width = *std::lower_bound(grid.begin(), grid.end(), r.accepted_all + 1);
    has_oracle_timings &= all.width_rounds[width] > 0;
    o_ms += base + vms(width);
    o_tok += r.accepted_all + 1;
    a_ms += base + vms(max_width);
    a_tok += r.accepted_all + 1;
  }
  if (has_oracle_timings) oracle_tps = o_tok / (o_ms / 1e3);
  if (all.width_rounds[max_width]) verify_all_tps = a_tok / (a_ms / 1e3);
}

void print_totals(const char* name, const Totals& t, const Totals& all, const std::vector<model::SpecRoundRecord>& tr, model::SpecWidths widths) {
  const double tps = t.seconds > 0 ? double(t.tokens) / t.seconds : 0;
  std::printf("%-28s %6ld tok  %7.1f tok/s", name, t.tokens, tps);
  if (t.rounds) {
    double oracle = 0, verify_all = 0;
    estimates(t, all, tr, oracle, verify_all, widths);
    std::printf("  %5.2f tok/verify  first-rejected %4.1f%%  draft %.3f ms  verify %.3f ms  widths", double(t.round_tokens) / t.rounds,
                100.0 * t.first_rejected / t.rounds, t.draft_ms / t.rounds, t.verify_ms / t.rounds);
    for (int w : model::verify_width_grid(widths))
      std::printf(" %d:%4.1f%%/%.2ft", w, 100.0 * t.width_rounds[w] / t.rounds,
                  t.width_rounds[w] ? double(t.width_tokens[w]) / t.width_rounds[w] : 0.0);
    std::printf("  oracle-width %.1f tok/s (%.2f tok/verify), verify-all %.1f tok/s", oracle,
                double(t.oracle_tokens) / t.rounds, verify_all);
  }
  std::printf("\n");
}

nlohmann::ordered_json to_json(const Totals& t, const Totals& all, const std::vector<model::SpecRoundRecord>& tr, model::SpecWidths widths) {
  nlohmann::ordered_json j;
  j["tokens"] = t.tokens;
  j["tok_s"] = t.seconds > 0 ? double(t.tokens) / t.seconds : 0;
  if (t.rounds) {
    double oracle = 0, verify_all = 0;
    estimates(t, all, tr, oracle, verify_all, widths);
    j["rounds"] = t.rounds;
    j["tokens_per_verify"] = double(t.round_tokens) / t.rounds;
    j["first_rejected"] = double(t.first_rejected) / t.rounds;
    j["draft_ms"] = t.draft_ms / t.rounds;
    j["verify_ms"] = t.verify_ms / t.rounds;
    for (int w : model::verify_width_grid(widths)) {
      j["width_share"][std::to_string(w)] = double(t.width_rounds[w]) / t.rounds;
      j["width_tokens_per_verify"][std::to_string(w)] =
          t.width_rounds[w] ? double(t.width_tokens[w]) / t.width_rounds[w] : 0.0;
      j["width_verify_ms"][std::to_string(w)] = t.width_rounds[w] ? t.width_verify_ms[w] / t.width_rounds[w] : 0.0;
    }
    j["oracle_tokens_per_verify"] = double(t.oracle_tokens) / t.rounds;
    j["oracle_tok_s"] = oracle;
    j["verify_all_tok_s"] = verify_all;
  }
  return j;
}

struct Item {
  std::string name;
  std::vector<std::int32_t> prompt, output;
  int limit;
  bool thinking_enabled = true;
  bool stop_at_eot = false;
};

// Free generation from every item's prompt for len(output) tokens (no stop tokens for legacy
// {prompt, output} suites; stop_ids enforced for prompt-only items to avoid post-EOT contamination)
// at the temperature, with the sampler seeded by `seed`.
std::string run_free(model::Generator& gen, const std::string& path, const std::vector<Item>& list,
                     model::Sampling sampling, int seed, const std::string& trace_path, std::ostream* audit,
                     std::span<const std::int32_t> stop_ids, model::SpecWidths widths) {
  long items = 0, tokens = 0, rounds = 0, accepted = 0;
  double seconds = 0;
  sampling.seed = std::uint64_t(seed);
  for (const Item& it : list) {
    if (it.limit < 2) continue;
    sampling.thinking_enabled = it.thinking_enabled;
    std::vector<int32_t> output;
    const auto stops = it.stop_at_eot ? stop_ids : std::span<const std::int32_t>{};
    const model::GenerateStats st = gen.generate(it.prompt, it.limit, sampling, stops,
        [&](std::span<const int32_t> ids) {
          if (!trace_path.empty()) output.insert(output.end(), ids.begin(), ids.end());
          return true;
        });
    if (audit) write_spec_audit(*audit, it.name, sampling, st);
    const long tok = st.generated_tokens - 1;  // the first token comes with the prefill
    std::printf("%-28s %6ld tok  %7.1f tok/s", it.name.c_str(), tok, st.decode_seconds > 0 ? tok / st.decode_seconds : 0.0);
    const double prefill_rate = st.prefill_seconds > 0 ? (st.prompt_tokens - st.reused_tokens) / st.prefill_seconds : 0.0;
    std::printf("  prefill %d tokens / %d reused %.3f s %.1f tok/s", st.prompt_tokens, st.reused_tokens,
                st.prefill_seconds, prefill_rate);
    if (st.spec_rounds) std::printf("  %5.2f tok/verify", double(st.spec_accepted + st.spec_rounds) / st.spec_rounds);
    std::printf("\n");
    std::fflush(stdout);
    if (!trace_path.empty()) {
      nlohmann::ordered_json row;
      row["item"] = it.name;
      row["free_seed"] = seed;
      row["output"] = output;
      row["tokens"] = tok;
      row["prompt_tokens"] = st.prompt_tokens;
      row["reused_tokens"] = st.reused_tokens;
      row["prefill_seconds"] = st.prefill_seconds;
      row["seconds"] = st.decode_seconds;
      row["spec_rounds"] = st.spec_rounds;
      row["spec_accepted"] = st.spec_accepted;
      std::vector<int> histogram(model::verify_width_grid(widths).back());
      double draft_ms = 0, verify_ms = 0;
      int verify_rows = 0, unused_rows = 0;
      for (const auto& round : st.spec_trace) {
        ++histogram.at(round.accepted);
        draft_ms += round.draft_ms;
        verify_ms += round.verify_ms;
        verify_rows += round.width;
        unused_rows += round.width - round.accepted - 1;
      }
      if (!st.spec_trace.empty()) {
        row["draft_ms"] = draft_ms / st.spec_trace.size();
        row["verify_ms"] = verify_ms / st.spec_trace.size();
        row["accepted_histogram"] = histogram;
        row["mean_verify_width"] = double(verify_rows) / st.spec_trace.size();
        row["mean_unused_verify_rows"] = double(unused_rows) / st.spec_trace.size();
      }
      std::ofstream(trace_path, std::ios::app) << row.dump() << "\n";
    }
    ++items;
    tokens += tok;
    seconds += st.decode_seconds;
    rounds += st.spec_rounds;
    accepted += st.spec_accepted;
  }
  nlohmann::ordered_json j;
  j["file"] = path;
  j["items"] = items;
  j["free_seed"] = seed;
  j["temperature"] = sampling.temperature;
  j["total"]["tokens"] = tokens;
  j["total"]["tok_s"] = seconds > 0 ? double(tokens) / seconds : 0;
  if (rounds) {
    j["total"]["rounds"] = rounds;
    j["total"]["tokens_per_verify"] = double(accepted + rounds) / double(rounds);
  }
  std::printf("%-28s %6ld tok  %7.1f tok/s", "TOTAL", tokens, seconds > 0 ? double(tokens) / seconds : 0.0);
  if (rounds) std::printf("  %5.2f tok/verify", double(accepted + rounds) / double(rounds));
  std::printf("\n");
  std::fflush(stdout);
  return j.dump();
}

}  // namespace

void write_spec_audit(std::ostream& out, const std::string& prompt, const model::Sampling& sampling,
                      const model::GenerateStats& stats) {
  for (const auto& r : stats.spec_audit) {
    const auto active_slots = [&](const auto& values) {
      return std::vector(values.begin(), values.begin() + r.draft_slots);
    };
    const nlohmann::ordered_json row = {
        {"prompt", prompt}, {"seed", sampling.seed.value_or(0)}, {"top_p", sampling.top_p}, {"top_k", sampling.top_k},
        {"round_index", r.round_index}, {"position", r.position}, {"width", r.width}, {"eligible", r.eligible},
        {"accepted", r.accepted}, {"emitted", r.emitted}, {"trimmed", r.trimmed}, {"probed_m8", r.probed_m8},
        {"sampled", r.sampled}, {"temperature", r.temperature}, {"teacher_forced", r.teacher_forced},
        {"cumulative_confidence", r.cumulative_confidence}, {"conf", active_slots(r.conf)}, {"in_support", active_slots(r.in_support)},
        {"target_mass", active_slots(r.target_mass)}, {"overlap", active_slots(r.overlap)}, {"picked_p", active_slots(r.picked_p)}, {"picked_q", active_slots(r.picked_q)}};
    out << row.dump() << '\n';
  }
  out.flush();
  if (!out) throw std::runtime_error("failed to write spec audit");
}

std::string run_forced(model::Generator& gen, const std::string& path, model::Sampling sampling, int skip, int items,
                       const std::string& trace_path, int free_seed, model::SpecWidths widths,
                       std::ostream* audit, const PromptSuite& suite) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<Item> list;
  int index = 0;
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || index++ < skip) continue;
    const auto j = nlohmann::json::parse(line);
    Item item;
    if (free_seed >= 0) {
      const auto& prompt = j.is_string() ? j : j.at("prompt");
      item.name = j.is_object() ? j.value("name", "item-" + std::to_string(index)) : "item-" + std::to_string(index);
      if (prompt.is_string()) {
        item.prompt = suite.render(prompt.get<std::string>());
        item.thinking_enabled = suite.thinking_enabled;
      } else {
        item.prompt = prompt.get<std::vector<int32_t>>();
      }
      item.stop_at_eot = !j.contains("output");
      item.limit = j.contains("output") ? int(j.at("output").get_ref<const nlohmann::json::array_t&>().size())
                                        : suite.default_tokens;
    } else {
      item.name = j.at("name").get<std::string>();
      item.prompt = j.at("prompt").get<std::vector<int32_t>>();
      item.output = j.at("output").get<std::vector<int32_t>>();
      item.limit = int(item.output.size());
    }
    list.push_back(std::move(item));
    if (items > 0 && int(list.size()) == items) break;
  }
  if (free_seed >= 0) return run_free(gen, path, list, sampling, free_seed, trace_path, audit, suite.stop_ids, widths);

  Totals total, kinds[NKINDS];
  std::vector<model::SpecRoundRecord> trace_all, trace_kind[NKINDS];
  struct Done {
    std::string name;
    Totals t;
    std::vector<model::SpecRoundRecord> tr;
  };
  std::vector<Done> done;
  for (const Item& it : list) {
    if (it.output.size() < 2) continue;
    sampling.seed = 0;
    sampling.forced = it.output;
    const model::GenerateStats st = gen.generate(it.prompt, int(it.output.size()), sampling, {},
                                                 [](std::span<const std::int32_t>) { return true; });
    if (audit) write_spec_audit(*audit, it.name, sampling, st);
    Totals t;
    t.items = 1;
    t.tokens = st.generated_tokens - 1;  // the first token comes with the prefill
    t.seconds = st.decode_seconds;
    for (const auto& r : st.spec_trace) t.add_round(r);
    // per kind: a round belongs to the kind of its first draft's forced token
    const std::vector<int> k = kinds_of(it.output);
    long e = 1;  // tokens emitted before the round's verify (its anchor is output[e - 1])
    Totals per_kind[NKINDS];
    for (const auto& r : st.spec_trace) {
      const int kind = k[std::min<std::size_t>(std::size_t(e), k.size() - 1)];
      per_kind[kind].add_round(r);
      trace_kind[kind].push_back(r);
      e += r.accepted + 1;
    }
    // apportion decode time and tokens to the kinds by their rounds' GPU time share (rounds only)
    const double gpu = t.draft_ms + t.verify_ms;
    for (int kd = 0; kd < NKINDS; ++kd) {
      per_kind[kd].tokens = per_kind[kd].round_tokens;
      per_kind[kd].seconds = gpu > 0 ? t.seconds * (per_kind[kd].draft_ms + per_kind[kd].verify_ms) / gpu : 0;
      Totals& K = kinds[kd];
      K.items += per_kind[kd].rounds > 0;
      K.tokens += per_kind[kd].tokens;
      K.seconds += per_kind[kd].seconds;
      K.rounds += per_kind[kd].rounds;
      K.round_tokens += per_kind[kd].round_tokens;
      K.first_rejected += per_kind[kd].first_rejected;
      K.oracle_tokens += per_kind[kd].oracle_tokens;
      K.draft_ms += per_kind[kd].draft_ms;
      K.verify_ms += per_kind[kd].verify_ms;
      for (int w = 0; w < WIDTHS; ++w) {
        K.width_rounds[w] += per_kind[kd].width_rounds[w];
        K.width_tokens[w] += per_kind[kd].width_tokens[w];
        K.width_verify_ms[w] += per_kind[kd].width_verify_ms[w];
      }
    }
    total.items += 1;
    total.tokens += t.tokens;
    total.seconds += t.seconds;
    total.rounds += t.rounds;
    total.round_tokens += t.round_tokens;
    total.first_rejected += t.first_rejected;
    total.oracle_tokens += t.oracle_tokens;
    total.draft_ms += t.draft_ms;
    total.verify_ms += t.verify_ms;
    for (int w = 0; w < WIDTHS; ++w) {
      total.width_rounds[w] += t.width_rounds[w];
      total.width_tokens[w] += t.width_tokens[w];
      total.width_verify_ms[w] += t.width_verify_ms[w];
    }
    trace_all.insert(trace_all.end(), st.spec_trace.begin(), st.spec_trace.end());
    if (!trace_path.empty()) {
      nlohmann::ordered_json row;
      row["item"] = it.name;
      row["tokens"] = t.tokens;
      row["seconds"] = t.seconds;
      row["rounds"] = nlohmann::json::array();
      if (!st.spec_trace.empty() && st.spec_trace.front().control_ms > 0)
        row["control_ms"] = nlohmann::json::array();
      long e2 = 1;
      for (const auto& r : st.spec_trace) {
        row["rounds"].push_back({r.width, r.accepted, r.accepted_all, r.verify_ms, r.draft_ms,
                                 KIND_NAMES[k[std::min<std::size_t>(std::size_t(e2), k.size() - 1)]]});
        if (row.contains("control_ms")) row["control_ms"].push_back(r.control_ms);
        e2 += r.accepted + 1;
      }
      std::ofstream(trace_path, std::ios::app) << row.dump() << "\n";
    }
    done.push_back({it.name, t, st.spec_trace});
  }

  for (const Done& d : done) print_totals(d.name.c_str(), d.t, total, d.tr, widths);
  for (int kd = 0; kd < NKINDS; ++kd)
    if (kinds[kd].tokens) print_totals((std::string("kind ") + KIND_NAMES[kd]).c_str(), kinds[kd], total, trace_kind[kd], widths);
  print_totals("TOTAL", total, total, trace_all, widths);
  std::fflush(stdout);

  nlohmann::ordered_json j;
  j["file"] = path;
  j["items"] = total.items;
  j["total"] = to_json(total, total, trace_all, widths);
  for (int kd = 0; kd < NKINDS; ++kd)
    if (kinds[kd].tokens) j["kinds"][KIND_NAMES[kd]] = to_json(kinds[kd], total, trace_kind[kd], widths);
  for (const Done& d : done) j["per_item"][d.name] = to_json(d.t, total, d.tr, widths);
  return j.dump();
}

}  // namespace ingine::bench
