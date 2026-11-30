// Bitwise parity against a materialized static_conv, including each possible consumer in a paired mix.
#include "common/test_util.h"
#include "kernels/dense/dense.h"
#include "kernels/prefill/prefill.h"

#include <cstring>

namespace {
using namespace ingine::test;
namespace dense = ingine::kernels::dense;
namespace pk = ingine::kernels::prefill;
constexpr int H = 2304;

std::vector<float> random_rows(Rng& rng, size_t n) {
  std::vector<float> data(n);
  for (float& x : data) x = float(rng.uniform(-1, 1));
  return data;
}

template <class T>
bool same_bits(const DeviceArray<T>& a, const DeviceArray<T>& b, const char* output) {
  const auto lhs = a.download(), rhs = b.download();
  if (std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(T)) == 0) return true;
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (std::memcmp(&lhs[i], &rhs[i], sizeof(T)) != 0) {
      std::fprintf(stderr, "%s differs at element %zu\n", output, i);
      break;
    }
  }
  return false;
}

struct Outputs {
  DeviceArray<float> partial, fp32;
  DeviceArray<__nv_bfloat16> bf16;
  Outputs(size_t n, int q) : partial(n), fp32(q * n), bf16(q * n) {}
  void bind(dense::MixParams& p) {
    p.partial_out = partial.get();
    p.out_f32 = fp32.get();
    p.out_bf16 = bf16.get();
  }
  bool equals(const Outputs& other) const {
    return same_bits(partial, other.partial, "partial") && same_bits(fp32, other.fp32, "FP32 mix") &&
           same_bits(bf16, other.bf16, "BF16 mix");
  }
};

bool test_rows(int m) {
  Rng rng(823645 + m);
  const size_t n = size_t(m) * H;
  std::vector<__nv_bfloat16> input(n);
  for (auto& value : input) value = float_to_bf16(float(rng.uniform(-2, 2)));
  DeviceArray<__nv_bfloat16> x(input);
  const auto history = random_rows(rng, 3 * H);
  DeviceArray<float> w(random_rows(rng, 4 * H)), state(history), y(n);
  DeviceArray<float> base(random_rows(rng, n)), blocks(random_rows(rng, 5 * n));
  std::vector<const float*> ptrs;
  for (int i = 0; i < 5; ++i) ptrs.push_back(blocks.get() + i * n);
  DeviceArray<const float*> table(ptrs);
  DeviceArray<float> r(random_rows(rng, H)), detector(random_rows(rng, H)), aw({0.0125f, 0.3f, -1.0f, 0.0f});
  DeviceArray<float> queries(random_rows(rng, 4 * H)), norm(random_rows(rng, 4 * H));
  pk::static_conv(x.get(), H, m, H, w.get(), state.get(), y.get(), nullptr);
  auto fuse = [&](dense::MixParams& p) {
    p.write = nullptr;
    p.write_conv_x = x.get();
    p.write_conv_w = w.get();
    p.write_conv_state = state.get();
  };
  Outputs msg_ref(n, 4), msg_got(n, 4);
  for (int q : {1, 3, 4}) {
    Outputs ref(n, q), got(n, q);
    for (int nb = 0; nb <= 5; ++nb) {
      for (int abl = 0; abl < 3; ++abl) {
        dense::MixParams p;
        p.M = m;
        p.Q = q;
        p.nblocks = nb;
        p.blocks = table.get();
        p.queries = queries.get();
        p.base = nb % 2 ? base.get() : nullptr;
        p.write = y.get();
        p.abl_r = abl ? r.get() : nullptr;
        p.abl_d = abl == 2 ? detector.get() : nullptr;
        p.abl_w = abl ? aw.get() : nullptr;
        ref.bind(p);
        for (bool normalized : {false, true}) {
          p.norm_w = normalized ? norm.get() : nullptr;
          auto f = p;
          got.bind(f);
          fuse(f);
          dense::mix(p, false, nullptr);
          dense::mix(f, false, nullptr);
          if (!ref.equals(got)) {
            std::fprintf(stderr, "mix M=%d blocks=%d Q=%d ablation=%d norm=%d\n", m, nb, q, abl, normalized);
            return false;
          }
        }
        if (m == 17 && nb == 5 && q == 4 && abl == 2) {
          // Largest one-row specialization. Both copies extend past the prefetched quads.
          DeviceArray<float> copies_ref(2 * n), copies_got(2 * n);
          auto a = p, f = p;
          got.bind(f);
          fuse(f);
          for (int i = 0; i < 2; ++i) {
            a.copies[i] = {blocks.get() + i * n, H, copies_ref.get() + i * n, H, H};
            f.copies[i] = {blocks.get() + i * n, H, copies_got.get() + i * n, H, H};
          }
          dense::mix(a, true, nullptr);
          dense::mix(f, true, nullptr);
          if (!ref.equals(got) || !same_bits(copies_ref, copies_got, "side copies")) return false;
        }
        if (nb == 0 || nb == 5 || q == 4) continue;  // first half of mix_pair supports 1..4 blocks, Q=1/3
        p.norm_w = nullptr;
        for (bool message_conv : {false, true}) {
          auto a = p, b = p;
          b.Q = 4;
          b.nblocks = 1;
          msg_ref.bind(b);
          // Exercise both forms of the other half: a materialized write and a base-only mix.
          auto& other = message_conv ? a : b;
          other.base = base.get();
          if (abl != 1) other.write = other.abl_r = other.abl_d = other.abl_w = nullptr;
          auto fa = a, fb = b;
          got.bind(fa);
          msg_got.bind(fb);
          fuse(message_conv ? fb : fa);
          dense::mix_pair(a, b, false, nullptr);
          dense::mix_pair(fa, fb, false, nullptr);
          if (!ref.equals(got) || !msg_ref.equals(msg_got)) {
            std::fprintf(stderr, "mix_pair M=%d blocks=%d Q=%d ablation=%d message_conv=%d\n", m, nb, q, abl, message_conv);
            return false;
          }
        }
      }
    }
  }
  DeviceArray<float> ref_state(history), ref_y(n);
  pk::static_conv_update(x.get(), H, m, H, w.get(), ref_state.get(), ref_y.get(), nullptr);
  if (std::memcmp(history.data(), state.download().data(), history.size() * sizeof(float)) != 0) return false;
  pk::conv_state_update(state.get(), x.get(), H, m, H, nullptr);
  if (!same_bits(ref_state, state, "post-chunk history") || !same_bits(ref_y, y, "reference write")) return false;
  std::printf("PASS fused mix and mix_pair M=%d\n", m);
  return true;
}
}  // namespace

int main() {
  if (ingine::test::skip_without_gpu()) return ingine::test::kSkip;
  for (int m : {1, 2, 3, 17, 256, 300})
    if (!test_rows(m)) return 1;
  return 0;
}
