#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace ingine::model {

// The ring holds committed tokens. Lookup compares against a virtual suffix
// consisting of the end of that ring followed by the unprocessed anchor.
class PromptLookupIndex {
 public:
  static constexpr int capacity = 8192;
  static constexpr int ngram = 4;

  void reset() {
    size_ = 0;
    buckets_.fill({});
  }

  void push(std::int32_t token) {
    const auto end = size_++;
    history_[end & mask] = token;
    if (size_ < ngram) return;
    const auto a = at(end - 3), b = at(end - 2), c = at(end - 1);
    if (a < 0 || b < 0 || c < 0 || token < 0) return;
    auto& bucket = buckets_[bucket_for(a, b, c, token)];
    bucket[1] = bucket[0];
    bucket[0] = size_;  // One-based absolute end position. Zero denotes an empty entry.
  }

  void push_span(std::span<const std::int32_t> tokens) {
    for (const auto token : tokens) push(token);
  }

  int lookup(std::int32_t anchor, int max_draft, int min_match_len, std::int32_t* out_drafts,
             std::int32_t vocab_limit = 0) const {
    if (max_draft <= 0 || min_match_len < ngram || min_match_len > capacity / 2 ||
        size_ < std::uint64_t(2 * min_match_len) || !valid_token(anchor, vocab_limit))
      return 0;
    const auto a = at(size_ - 3), b = at(size_ - 2), c = at(size_ - 1);
    if (!valid_token(a, vocab_limit) || !valid_token(b, vocab_limit) || !valid_token(c, vocab_limit))
      return 0;
    const auto& bucket = buckets_[bucket_for(a, b, c, anchor)];
    const auto first = size_ > capacity ? size_ - capacity : 0;
    const auto tail = size_ + 1 - min_match_len;
    for (const auto entry : bucket) {
      if (entry < first + min_match_len || entry >= tail) continue;
      const auto end = entry - 1;
      if (at(end) != anchor) continue;
      int matched = 1;
      while (matched < min_match_len) {
        const auto prev = at(end - matched);
        if (!valid_token(prev, vocab_limit) || prev != at(size_ - matched)) break;
        ++matched;
      }
      if (matched != min_match_len) continue;
      const int limit = int(std::min<std::uint64_t>(max_draft, tail - entry));
      int copied = 0;
      for (; copied < limit; ++copied) {
        const auto next = at(entry + copied);
        if (!valid_token(next, vocab_limit)) break;
        out_drafts[copied] = next;
      }
      if (copied > 0) return copied;
    }
    return 0;
  }

 private:
  static constexpr std::uint64_t mask = capacity - 1;

  static constexpr bool valid_token(std::int32_t token, std::int32_t vocab_limit) {
    return token >= 0 && (vocab_limit <= 0 || token < vocab_limit);
  }

  std::int32_t at(std::uint64_t index) const { return history_[index & mask]; }

  static std::uint64_t splitmix(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  }

  static std::uint64_t bucket_for(std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) {
    return splitmix((std::uint64_t(a) << 32 | b) ^ splitmix(std::uint64_t(c) << 32 | d)) & mask;
  }

  std::array<std::int32_t, capacity> history_;
  std::array<std::array<std::uint64_t, 2>, capacity> buckets_{};
  std::uint64_t size_ = 0;
};

}  // namespace ingine::model
