// Launch policy and workspace layout for consecutive-token decode (no CUDA calls during sizing).
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace ingine::kernels::attn::split_kv {

constexpr int small_splits = 24, max_splits = 48;
constexpr std::size_t partial_offset = 256;  // legacy ring counters
constexpr int partial_stride = 128 + 4;      // O[128], max, sum, padding for vector loads

enum class Mode { automatic, cluster, split };

inline Mode parse_mode(const char* value) {
    const std::string_view mode = value ? value : "";
    if (mode.empty() || mode == "auto") return Mode::automatic;
    if (mode == "0") return Mode::cluster;
    if (mode == "1") return Mode::split;
    throw std::invalid_argument("INGINE_ATTN_SPLIT_KV must be 0, 1, auto or empty");
}

constexpr bool enabled(Mode mode, int sms, int hkv, int cs) {
    const int blocks = cs * hkv;
    return mode == Mode::split ||
           (mode == Mode::automatic && (hkv < 8 || sms > blocks || sms % blocks != 0));
}

// Preserve the TP=2 grid capacity when the same work spans fewer local KV heads.
constexpr int split_factor(int hkv) { return hkv < 4 ? 4 / hkv : 1; }

constexpr int capacity(int hkv) { return max_splits * split_factor(hkv); }

// Aim for two CTAs per SM within the allocated workspace.
constexpr int splits(int sms, int hkv) {
    const int small = small_splits * split_factor(hkv);
    return small * hkv >= 2 * sms ? small : capacity(hkv);
}

constexpr std::size_t partial_end(int m, int count, int hkv) {
    return partial_offset + std::size_t(hkv) * count * 3 * m * partial_stride * sizeof(float);
}

constexpr std::size_t bytes(int m, int count, int hkv) {
    return partial_end(m, count, hkv) + std::size_t(hkv) * 3 * 2 * 128 * sizeof(float);
}

}  // namespace ingine::kernels::attn::split_kv
