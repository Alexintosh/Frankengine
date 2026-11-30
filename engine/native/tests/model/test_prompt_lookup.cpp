#include "model/prompt_lookup.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>

namespace {
using ingine::model::PromptLookupIndex;

void check(bool ok, const char* label) {
  if (ok) return;
  std::fprintf(stderr, "prompt lookup: %s\n", label);
  std::exit(EXIT_FAILURE);
}

std::array<std::int32_t, 16> matched_span() {
  std::array<std::int32_t, 16> match;
  std::iota(match.begin(), match.end(), 100);
  return match;
}

void continuation_and_two_ways() {
  PromptLookupIndex index;
  const auto match = matched_span();
  std::array<std::int32_t, 20> continuation;
  std::iota(continuation.begin(), continuation.end(), 300);
  index.push_span(match);
  index.push_span(continuation);

  // The more recent key matches the last four tokens, but fails the full check.
  index.push(9001);
  index.push_span(std::span(match).last(4));
  index.push(9002);
  index.push_span(std::span(match).first(15));
  std::array<std::int32_t, 15> out;
  check(index.lookup(match.back(), 15, 16, out.data()) == 15, "second way supplies all fifteen drafts");
  check(std::equal(out.begin(), out.end(), continuation.begin()), "exact continuation order");
  check(index.lookup(match.back(), 7, 16, out.data()) == 7, "width eight caps the continuation");
  check(index.lookup(match.back(), 15, 17, out.data()) == 0, "matches shorter than the configured minimum miss");
  index.reset();
  check(index.lookup(match.back(), 15, 16, out.data()) == 0, "reset clears the index");
  index.push(9001);
  index.push_span(std::span(match).last(15));
  index.push_span(continuation);
  index.push_span(std::span(match).first(15));
  check(index.lookup(match.back(), 15, 16, out.data()) == 0, "an exact fifteen-token match misses");
}

void no_overlap() {
  PromptLookupIndex index;
  const auto match = matched_span();
  std::array<std::int32_t, 15> out{};
  index.push_span(match);
  index.push(77);
  index.push_span(std::span(match).first(15));
  check(index.lookup(match.back(), 15, 16, out.data()) == 1 && out[0] == 77,
        "continuation ends before the current matched suffix");

  index.reset();
  for (int i = 0; i < 25; ++i) index.push(1);
  check(index.lookup(1, 15, 16, out.data()) == 0, "overlapping occurrences cannot draft themselves");
}

void wraparound() {
  PromptLookupIndex index;
  const auto match = matched_span();
  std::array<std::int32_t, 15> continuation, out;
  std::iota(continuation.begin(), continuation.end(), 500);
  for (int i = 0; i < PromptLookupIndex::capacity - 8; ++i) index.push(9010);
  index.push_span(match);  // Source n-gram and backward comparison cross the physical wrap.
  index.push_span(continuation);
  index.push_span(std::span(match).first(15));
  check(index.lookup(match.back(), 15, 16, out.data()) == 15 && out == continuation,
        "source crossing the ring boundary stays live");
  for (int i = 0; i < PromptLookupIndex::capacity; ++i) index.push(9010);
  index.push_span(std::span(match).first(15));
  check(index.lookup(match.back(), 15, 16, out.data()) == 0, "expired source positions cannot alias the ring");
}

void multimodal_negative_and_oob_tokens() {
  PromptLookupIndex index;
  const auto match = matched_span();
  std::array<std::int32_t, 15> out{};
  constexpr std::int32_t kVocab = 200058;

  // Way 1 (older): valid continuation.
  index.push_span(match);
  index.push(301);
  index.push(302);
  index.push(-42);  // Negative PromptImage tile truncates continuation.
  index.push(303);

  // Way 0 (newer): immediately followed by a negative PromptImage tile -> 0 valid drafts, must fall back to way 1!
  index.push_span(match);
  index.push(-7);
  index.push(401);

  index.push_span(std::span(match).first(15));
  const int n = index.lookup(match.back(), 15, 16, out.data(), kVocab);
  check(n == 2 && out[0] == 301 && out[1] == 302, "negative image tile truncates draft and falls through to valid way");

  // Out-of-vocab continuation token stops draft cleanly.
  index.reset();
  index.push_span(match);
  index.push(555);
  index.push(kVocab);
  index.push(556);
  index.push_span(std::span(match).first(15));
  check(index.lookup(match.back(), 15, 16, out.data(), kVocab) == 1 && out[0] == 555,
        "out-of-vocab continuation token is never drafted");
  check(index.lookup(-1, 15, 16, out.data(), kVocab) == 0, "negative anchor never hits");
}
}  // namespace

int main() {
  continuation_and_two_ways();
  no_overlap();
  wraparound();
  multimodal_negative_and_oob_tokens();
  std::puts("PASS model_prompt_lookup");
}
