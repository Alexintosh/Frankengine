#include "kernels/attn/split_kv.h"

#include <array>
#include <cstdio>

namespace sk = ingine::kernels::attn::split_kv;

int main() {
    using sk::Mode;
    if (sk::parse_mode(nullptr) != Mode::automatic || sk::parse_mode("") != Mode::automatic ||
        sk::parse_mode("auto") != Mode::automatic || sk::parse_mode("0") != Mode::cluster ||
        sk::parse_mode("1") != Mode::split) return 1;
    try {
        (void)sk::parse_mode("01");
        return 1;
    } catch (const std::invalid_argument&) {}

    for (const auto [sms, heads, count] : std::array<std::array<int, 3>, 4>{{
             {48, 4, 24}, {48, 8, 24}, {188, 4, 48}, {188, 8, 48}}}) {
        if (sk::splits(sms, heads) != count) return 1;
        for (int cs : {8, 16}) {
            if (!sk::enabled(Mode::automatic, sms, heads, cs) ||
                sk::enabled(Mode::cluster, sms, heads, cs) || !sk::enabled(Mode::split, sms, heads, cs)) return 1;
            for (int m = 1; m <= 8; ++m) {
                const auto reserved = sk::bytes(m, sk::max_splits, heads);
                const auto expected = 256 + std::size_t(heads) * (count * 3 * m * 132 + 3 * 2 * 128) * 4;
                if (sk::bytes(m, count, heads) != expected || reserved < expected ||
                    reserved < sk::partial_end(m, cs, heads) || reserved > 5 * 1024 * 1024) return 1;
            }
        }
    }
    if (sk::enabled(Mode::automatic, 64, 8, 8) || !sk::enabled(Mode::automatic, 128, 8, 8)) return 1;
    std::puts("PASS split selection, launch modes and workspace bounds");
}
