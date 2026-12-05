// Routed-expert kernels (src/kernels/moe) against FP64 oracles of KERNELS.md area `moe` (adapted from the
// PyTorch engine's test_moe.py): dense random inputs, sharded widths and SM100 A/B at M up to 16, with experts
// shared between tokens (deduplicated passes), the post-MLP conv state update and conv history, and
// dequant_experts. Synthetic experts in checkpoint encoding; only experts 0..E-1 are allocated (routing
// stays below E), which keeps GPU memory small.
#include "kernels/oracle.h"

#include "kernels/moe/moe.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>

using namespace ingine::test;
namespace moe = ingine::kernels::moe;

namespace {

constexpr int H = 2304, I = 1152, TOPK = 8, E = 10;
cudaStream_t g_stream = nullptr;

void sync() { INGINE_TEST_CUDA(cudaStreamSynchronize(g_stream)); }

// A/B uses the public entry points on the same buffers and stream. Save the original
// decode policy, and leave the master switch in control of whether native work is legal.
struct DecodeAB {
  bool active = false, loads_active = false;
#if defined(INGINE_BUILD_SM100_DECODE_MOE)
  static constexpr const char* key = "INGINE_SM100_DECODE_MOE_TCGEN05";
  static constexpr const char* load_key = "INGINE_SM100_MOE_LD256";
  std::optional<std::string> original, original_load;
  void loads(const char* policy) const {
    if (!loads_active) return;
    const int rc = policy ? setenv(load_key, policy, 1) : unsetenv(load_key);
    if (rc) throw std::runtime_error("setting MoE load policy");
    moe::sm100::reload_load_policy();
  }

  DecodeAB() {
    if (const char* v = std::getenv(key)) original = v;
    if (const char* v = std::getenv(load_key)) original_load = v;
    int dev, major, minor;
    INGINE_TEST_CUDA(cudaGetDevice(&dev));
    INGINE_TEST_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    INGINE_TEST_CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    const char* master = std::getenv("INGINE_SM100_TCGEN05");
    const bool disabled = master && std::string(master) == "0";
    if (disabled && moe::sm100::enabled()) throw std::runtime_error("master decode kill switch ignored");
    loads_active = major == 10 && (minor == 0 || minor == 3);
    active = loads_active && !disabled;
    if (active && (!original || original->empty() || *original == "auto") && moe::sm100::enabled())
      throw std::runtime_error("native activation quantization must be opt-in");
  }
  void select(bool on) const {
    if (!active) return;
    if (setenv(key, on ? "1" : "0", 1) != 0) throw std::runtime_error("setting decode policy");
    moe::sm100::reload_policy();
    if (moe::sm100::enabled() != on) throw std::runtime_error("unexpected SM100 decode dispatch");
  }
  ~DecodeAB() {
    loads(original_load ? original_load->c_str() : nullptr);
    if (!active) return;
    if (original) setenv(key, original->c_str(), 1);
    else unsetenv(key);
    moe::sm100::reload_policy();
  }
#else
  void select(bool) const {}
  void loads(const char*) const {}
#endif
};

bool same_bits(const char* label, const std::vector<float>& got, const std::vector<float>& baseline) {
  const bool same = got.size() == baseline.size() &&
                    std::memcmp(got.data(), baseline.data(), got.size() * sizeof(float)) == 0;
  std::printf("%s %s: %zu values\n", same ? "PASS" : "FAIL", label, got.size());
  return same;
}

// One expert weight [E, rows, cols] in checkpoint encoding plus its decoded values (model.decode_experts).
struct ExpertWeight {
  int rows = 0, cols = 0;
  bool nv = true;
  std::vector<float> value;  // [E, rows, cols] decoded BF16 values
  std::vector<float> unrounded;  // NVFP4 native MMA applies the expert factor after the dot
  const auto& weights(bool native) const { return nv && native ? unrounded : value; }
  std::optional<DeviceArray<uint8_t>> codes, scales;
  std::optional<DeviceArray<float>> factor;  // [128]
};

ExpertWeight make_expert_weight(Rng& rng, int rows, int cols, bool nv, bool bounded = false) {
  ExpertWeight w;
  w.rows = rows, w.cols = cols, w.nv = nv;
  const size_t n = size_t(E) * rows * cols;
  w.value.resize(n);
  std::vector<float> factor(128, 0.f);
  if (nv) {
    w.unrounded.resize(n);
    std::vector<uint8_t> codes(n / 2), scales(n / 16);
    for (auto& c : codes) c = uint8_t(rng.next());
    for (auto& s : scales)
      s = float_to_e4m3(bounded ? float(16 << (rng.next() % 3)) : float(rng.uniform(16.0, 448.0)));
    for (int e = 0; e < E; ++e)
      factor[e] = bounded ? float(1 + e % 3) / 64 : float(rng.uniform(0.5, 1.5) * 0.002 / 448.0 * 64.0);
    for (size_t i = 0; i < n; ++i) {
      const int e = int(i / (size_t(rows) * cols));
      const uint8_t byte = codes[i / 2];
      const float code = kE2M1[(i & 1) ? byte >> 4 : byte & 0xF];
      const float cs = code * e4m3_to_float(scales[i / 16]);  // exact (as in FP16)
      w.unrounded[i] = cs * factor[e];
      w.value[i] = round_bf16(w.unrounded[i]);
    }
    w.codes.emplace(codes);
    w.scales.emplace(scales);
  } else {
    const int blocks = (cols + 31) / 32;
    std::vector<uint8_t> codes(n), scales(size_t(E) * rows * blocks);
    for (auto& c : codes) {
      c = uint8_t(rng.next());
      if (bounded) c = uint8_t((c & 0x80) | (0x30 + (c & 0x1f)));
      if ((c & 0x7f) == 0x7f) c ^= 1;  // no NaN
    }
    for (auto& s : scales) s = bounded ? uint8_t(124 + rng.next() % 4) : uint8_t(112 + rng.next() % 6);
    for (size_t r = 0; r < size_t(E) * rows; ++r)
      for (int c = 0; c < cols; ++c) {
        const size_t i = r * cols + c;
        w.value[i] = round_bf16(e4m3_to_float(codes[i]) * std::ldexp(1.0f, scales[r * blocks + c / 32] - 127));
      }
    w.codes.emplace(codes);
    w.scales.emplace(scales);
  }
  w.factor.emplace(factor);
  return w;
}

// Routing: 8 distinct experts of 0..E-1 per token (tokens share experts).
std::vector<int> routing(Rng& rng, int M, bool late_expert = false) {
  std::vector<int> idx;
  for (int m = 0; m < M; ++m) {
    std::vector<int> p(E);
    std::iota(p.begin(), p.end(), 0);
    for (int i = E - 1 - int(late_expert); i > 0; --i) std::swap(p[i], p[rng.next() % (i + 1)]);
    idx.insert(idx.end(), p.begin(), p.begin() + TOPK);
  }
  if (late_expert) idx.back() = E - 1;  // First occurrence can be slot 127.
  return idx;
}

double softcap(double x, double c) { return std::tanh(x / c) * c; }

// Independent host quantizer. Compare each kernel to the operands it actually
// represents. Near cancellation even a small input quantization error can make
// the relative difference from a BF16 dot arbitrarily large.
std::vector<float> quantized_rows(std::vector<float> x, int k, bool nv) {
  const int block = nv ? 16 : 32;
  for (size_t r = 0; r < x.size(); r += k) {
    float peak = 0.f;
    for (int i = 0; i < k; ++i) peak = std::max(peak, std::abs(x[r + i]));
    const float factor = nv && peak ? peak / (448.f * 6.f) : 1.f;
    for (int b = 0; b < k; b += block) {
      const int end = std::min(b + block, k);
      float amax = 0.f;
      for (int i = b; i < end; ++i) amax = std::max(amax, std::abs(x[r + i]));
      if (!amax) continue;
      float sc;
      if (nv) sc = e4m3_to_float(float_to_e4m3(amax / (6.f * factor))) * factor;
      else {
        int ex;
        const float mantissa = std::frexp(amax / 448.f, &ex);
        sc = std::ldexp(1.f, std::max(-127, ex - int(mantissa == 0.5f)));
      }
      const float inv = sc ? 1.f / sc : 0.f;
      for (int i = b; i < end; ++i) {
        const float v = std::isinf(inv) ? x[r + i] / sc : x[r + i] * inv;
        if (nv) {
          int best = 0;
          for (int c = 1; c < 8; ++c) {
            const float a = std::abs(std::abs(v) - kE2M1[c]);
            const float bdist = std::abs(std::abs(v) - kE2M1[best]);
            if (a < bdist || (a == bdist && !(c & 1))) best = c;
          }
          x[r + i] = std::copysign(kE2M1[best] * sc, v);
        } else x[r + i] = sc * e4m3_to_float(float_to_e4m3(v));
      }
    }
  }
  return x;
}

bool test_up(Rng& rng, const ExpertWeight& w13, int M, const DecodeAB* matrix = nullptr,
             bool dense = false) {
  const int I = w13.rows / 2;
  const bool sparse = matrix && !dense;
  // Adjacent BF16 values exercise a shared scale. The last token reaches the K tail.
  auto col = [M](int m) { return H - 2 - 128 * (M - 1 - m); };
  std::vector<float> x(size_t(M) * H);
  if (sparse) {
    for (int m = 0; m < M; ++m) {
      x[m * H + col(m)] = 1.f;
      x[m * H + col(m) + 1] = -1.0078125f;
    }
  } else x = randn_bf16(rng, x.size(), 1.0);
  const std::vector<int> idx = routing(rng, M, matrix != nullptr);
  DeviceArray<__nv_bfloat16> dx(to_bf16(x)), out(size_t(M) * TOPK * I);
  DeviceArray<int> didx(idx);
  auto run = [&] {
    INGINE_TEST_CUDA(cudaMemsetAsync(out.get(), 0xff, out.count * sizeof(__nv_bfloat16), g_stream));
    moe::moe_up(dx.get(), M, didx.get(), w13.codes->get(), w13.scales->get(), w13.nv ? w13.factor->get() : nullptr,
                w13.nv ? moe::Format::NVFP4 : moe::Format::MXFP8, out.get(), true, g_stream, I);
    sync();
    return bf16_download(out);
  };
  auto check = [&](bool native) {
    if (matrix) matrix->select(native);
    bool same = true;
    if (matrix && matrix->loads_active && !native) matrix->loads("1");
    const auto got = run();
    if (matrix && matrix->loads_active && !native) {
      matrix->loads("0");
      same = same_bits("moe_up LD256", got, run());
    }
    const auto input = native ? quantized_rows(x, H, w13.nv) : x;
    size_t bad = 0, off = 0, worst_index = 0;
    double worst = 0.;
    const auto activate = [](double gate, double up) {
      return softcap(gate, 4.) / (1. + std::exp(-gate)) * softcap(up, 25.);
    };
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < TOPK; ++k) {
        const int e = idx[size_t(m) * TOPK + k];
        for (int i = 0; i < I; ++i) {
          double gu[2]{}, magnitude[2]{};
          for (int j = 0; j < 2; ++j) {
            const float* row = &w13.weights(native)[(size_t(e) * 2 * I + 2 * i + j) * H];
            const int first = sparse ? col(m) : 0, end = sparse ? first + 2 : H;
            for (int h = first; h < end; ++h) {
              const double term = double(row[h]) * input[size_t(m) * H + h];
              gu[j] += term;
              magnitude[j] += std::abs(term);
            }
          }
          const double g = rbf(gu[0]), u = rbf(gu[1]);
          const size_t o = (size_t(m) * TOPK + k) * I + i;
          const double ref = activate(g, u);
          off += got[o] != rbf(ref);
          // The longest fallback chain is eight MMA steps plus 18 warp
          // partials. The native chain has 36 k64 or 72 k32 instructions.
          // Bound the BF16 projection jumps separately from output rounding.
          const double err = (native ? (w13.nv ? 40 : 80) : 32) * std::numeric_limits<float>::epsilon();
          double low = ref, high = ref;
          for (int sg : {-1, 1}) for (int su : {-1, 1}) {
            const double gg = rbf(gu[0] + sg * err * magnitude[0]);
            const double uu = rbf(gu[1] + su * err * magnitude[1]);
            const double candidate = activate(gg, uu);
            low = std::min(low, candidate);
            high = std::max(high, candidate);
          }
          const double allowance = std::abs(ref) / 64 + 2e-3;
          const double ratio = std::max({0., low - got[o], got[o] - high}) / allowance;
          bad += !std::isfinite(got[o]) || ratio > 1.;
          if (ratio > worst) worst = ratio, worst_index = o;
        }
      }
    const bool pass = !bad && off <= .02 * got.size();
    std::printf("%s moe_up %s %s M=%d I=%d: out-of-tol=%zu worst err/tol=%.3f at %zu off-rounding=%.4f\n",
                pass ? "PASS" : "FAIL", native ? "native" : "warp", w13.nv ? "nvfp4" : "mxfp8",
                M, I, bad, worst, worst_index, double(off) / got.size());
    return same && pass;
  };
  bool ok = check(false);
  if (matrix && matrix->active) {
    ok &= check(true);
    matrix->select(false);
  }
  return ok;
}

// Every column contributes. Bounded dyadic values also exercise cancellation in the native dot.
void fill_dense(Rng& rng, std::vector<float>& act) {
  for (auto& a : act) {
    const auto bits = rng.next();
    a = float(1 + (bits & 3)) * ((bits & 4) ? -0.25f : 0.25f);
  }
}

bool test_down(Rng& rng, const ExpertWeight& w2, int M, const DecodeAB* matrix = nullptr,
               bool dense = false) {
  std::vector<float> act(size_t(M) * TOPK * I);
  auto col = [](int slot) { return I - 1 - 16 * (slot % 32); };
  if (dense) fill_dense(rng, act);
  else if (matrix) {
    for (int slot = 0; slot < M * TOPK; ++slot) act[slot * I + col(slot)] = 1.0078125f;
  } else act = randn_bf16(rng, act.size(), 0.5);
  const std::vector<int> idx = routing(rng, M, matrix != nullptr);
  std::vector<float> wts(size_t(M) * TOPK);
  for (auto& v : wts) v = float(rng.uniform(0.2, 2.0));
  const std::vector<float> cw = randn(rng, size_t(H) * 4, 0.5);
  const std::vector<float> st0 = randn_bf16(rng, size_t(3) * H, 0.3);
  DeviceArray<__nv_bfloat16> dact(to_bf16(act));
  DeviceArray<int> didx(idx);
  DeviceArray<float> dw(wts), dcw(cw), dst(st0), out(size_t(M) * H), hist(size_t(M) * H);
  std::optional<DeviceArray<float>> workspace;
  if (matrix && matrix->loads_active) workspace.emplace(size_t(M) * TOPK * H);
  auto run = [&](bool use_workspace, bool check_fused) -> void* {
    if (workspace) INGINE_TEST_CUDA(cudaMemsetAsync(workspace->get(), 0xff, workspace->count * sizeof(float), g_stream));
    dst.upload(st0);
    INGINE_TEST_CUDA(cudaMemsetAsync(out.get(), 0xff, out.count * sizeof(float), g_stream));
    INGINE_TEST_CUDA(cudaMemsetAsync(hist.get(), 0xff, hist.count * sizeof(float), g_stream));
    if (check_fused) INGINE_TEST_CUDA(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal));
    moe::moe_down(dact.get(), M, didx.get(), dw.get(), w2.codes->get(), w2.scales->get(), w2.nv ? w2.factor->get() : nullptr,
                  w2.nv ? moe::Format::NVFP4 : moe::Format::MXFP8, dcw.get(), dst.get(), out.get(), hist.get(), true,
                  g_stream, use_workspace && workspace ? workspace->get() : nullptr);
    if (check_fused) {
      // A supplied workspace must still capture one 16-row fused CTA per output tile.
      cudaGraph_t graph;
      INGINE_TEST_CUDA(cudaStreamEndCapture(g_stream, &graph));
      size_t count = 0;
      INGINE_TEST_CUDA(cudaGraphGetNodes(graph, nullptr, &count));
      INGINE_CHECK(count == 1);
      cudaGraphNode_t node;
      INGINE_TEST_CUDA(cudaGraphGetNodes(graph, &node, &count));
      cudaKernelNodeParams params{};
      INGINE_TEST_CUDA(cudaGraphKernelNodeGetParams(node, &params));
      INGINE_CHECK(params.gridDim.x == H / 16 && params.gridDim.y == 1 && params.gridDim.z == 1);
      cudaGraphExec_t executable;
      INGINE_TEST_CUDA(cudaGraphInstantiate(&executable, graph, 0));
      INGINE_TEST_CUDA(cudaGraphLaunch(executable, g_stream));
      sync();
      INGINE_TEST_CUDA(cudaGraphExecDestroy(executable));
      INGINE_TEST_CUDA(cudaGraphDestroy(graph));
      return params.func;
    }
    sync();
    return nullptr;
  };
  auto check = [&](bool native) {
    if (matrix) matrix->select(native);
    if (matrix && matrix->loads_active && !native) matrix->loads("1");
    const bool check_fused = workspace && !native && (M == 1 || M == 9);
    void* wide_kernel = run(true, check_fused);
    const auto s = hist.download(), o = out.download(), st = dst.download();
    const auto input = native ? quantized_rows(act, I, w2.nv) : act;
    const auto dots = native ? workspace->download() : std::vector<float>();
    bool ok = true;
    if (matrix && matrix->loads_active && !native) {
      run(false, false);
      ok &= same_bits("moe_down fused/workspace history", s, hist.download());
      ok &= same_bits("moe_down fused/workspace convolution", o, out.download());
      ok &= same_bits("moe_down fused/workspace state", st, dst.download());
      matrix->loads("0");
      void* narrow_kernel = run(true, check_fused);
      ok &= same_bits("moe_down history LD256", s, hist.download());
      ok &= same_bits("moe_down conv LD256", o, out.download());
      ok &= same_bits("moe_down state LD256", st, dst.download());
      if (check_fused) {
        INGINE_CHECK((wide_kernel == narrow_kernel) == w2.nv);
        for (const char* policy : {static_cast<const char*>(nullptr), "auto"}) {
          matrix->loads(policy);
          INGINE_CHECK(run(true, true) == narrow_kernel);
        }
      }
    }
    std::vector<double> rs(s.size()), rsr(s.size()), ref_dots(dots.size());
    for (int m = 0; m < M; ++m)
      for (int c = 0; c < H; ++c) {
        double sum = 0;
        for (int k = 0; k < TOPK; ++k) {
          const int e = idx[size_t(m) * TOPK + k];
          const float* row = &w2.weights(native)[(size_t(e) * H + c) * I];
          double y = 0;
          const int sl = m * TOPK + k;
          const int first = matrix && !dense ? col(sl) : 0, end = matrix && !dense ? first + 1 : I;
          for (int i = first; i < end; ++i) y += double(row[i]) * input[size_t(sl) * I + i];
          if (!dots.empty()) ref_dots[size_t(sl) * H + c] = y;
          sum += double(wts[sl]) * rbf(native ? dots[size_t(sl) * H + c] : y);
        }
        rs[size_t(m) * H + c] = sum;
        rsr[size_t(m) * H + c] = rbf(sum);
      }
    if (!dots.empty()) ok &= Check{"moe_down workspace dots", 2e-5, 2e-4, 0}(dots, ref_dots);
    char what[64];
    std::snprintf(what, sizeof what, "moe_down %s M=%d expert sum", w2.nv ? "nvfp4" : "mxfp8", M);
    ok &= Check{what, 1.0 / 64, 1e-4, 0.02}(s, rs, &rsr);
    std::vector<double> ro(o.size()), rst(st.size());
    for (int c = 0; c < H; ++c) {
      std::vector<double> ext(M + 3);
      for (int j = 0; j < 3; ++j) ext[j] = st0[size_t(j) * H + c];
      for (int m = 0; m < M; ++m) ext[3 + m] = s[size_t(m) * H + c];
      for (int m = 0; m < M; ++m) {
        double a = 0;
        for (int j = 0; j < 4; ++j) a += double(cw[size_t(c) * 4 + j]) * ext[m + j];
        ro[size_t(m) * H + c] = (a + ext[m + 3]) / std::sqrt(5.0);
      }
      for (int j = 0; j < 3; ++j) rst[size_t(j) * H + c] = ext[M + j];
    }
    // FP32 sums of up to five terms: the absolute error follows the largest input, not the (cancelling) result
    double big = 0;
    for (float v : s) big = std::max(big, double(std::fabs(v)));
    for (float v : st0) big = std::max(big, double(std::fabs(v)));
    ok &= Check{"moe_down conv out", 1e-5, 4e-7 * big + 1e-6, 1.0}(o, ro);
    ok &= Check{"moe_down conv state", 0, 0, 0}(st, rst);
    return ok;
  };
  bool ok = check(false);
  if (matrix && matrix->active) {
    ok &= check(true);
    matrix->select(false);
  }
  return ok;
}

// Sparse activations isolate the last channel of every scale block, including short MMA tiles.
bool test_shard_down(const ExpertWeight& w, int M, bool separate_dots, const DecodeAB& matrix,
                     Rng* dense_rng = nullptr) {
  const int width = w.cols;
  const size_t slots = size_t(M) * TOPK;
  std::vector<float> act(slots * width, 0.f), weights(slots);
  std::vector<int> experts(slots);
  for (size_t s = 0; s < slots; ++s) {
    experts[s] = s + 1 == slots ? E - 1 : int((s + s / TOPK) % (E - 1));
    weights[s] = float(s % TOPK + 1) / 8;
    if (!dense_rng)
      for (int i = 15; i < width; i += 16) act[s * width + i] = float(1 + (s + i / 16) % 4) / 4;
  }
  if (dense_rng) fill_dense(*dense_rng, act);
  DeviceArray<__nv_bfloat16> input(to_bf16(act));
  DeviceArray<int> idx(experts);
  DeviceArray<float> prob(weights), out(size_t(M) * H), dots(slots * H);
  DeviceArray<__nv_bfloat16> wire(size_t(M) * H);
  auto run = [&](bool capture = false, bool workspace_only = false) {
    INGINE_TEST_CUDA(cudaMemsetAsync(dots.get(), 0xff, dots.count * sizeof(float), g_stream));
    INGINE_TEST_CUDA(cudaMemsetAsync(out.get(), 0xff, out.count * sizeof(float), g_stream));
    INGINE_TEST_CUDA(cudaMemsetAsync(wire.get(), 0xff, wire.count * sizeof(__nv_bfloat16), g_stream));
    if (capture) INGINE_TEST_CUDA(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal));
    moe::moe_down_partial(input.get(), M, idx.get(), prob.get(), w.codes->get(), w.scales->get(),
                          w.nv ? w.factor->get() : nullptr, w.nv ? moe::Format::NVFP4 : moe::Format::MXFP8,
                          width, wire.get(), out.get(), workspace_only ? nullptr : dots.get(), capture, g_stream,
                          separate_dots ? dots.get() : nullptr);
    if (capture) {
      cudaGraph_t graph;
      cudaGraphExec_t executable;
      INGINE_TEST_CUDA(cudaStreamEndCapture(g_stream, &graph));
      INGINE_TEST_CUDA(cudaGraphInstantiate(&executable, graph, 0));
      INGINE_TEST_CUDA(cudaGraphLaunch(executable, g_stream));
      sync();
      INGINE_TEST_CUDA(cudaGraphExecDestroy(executable));
      INGINE_TEST_CUDA(cudaGraphDestroy(graph));
    } else sync();
  };
  auto check = [&](bool native) {
    matrix.select(native);
    if (matrix.loads_active && !native) matrix.loads("1");
    run(native && M == 6 && width == 144, native && dense_rng);
    const auto input_values = native ? quantized_rows(act, width, w.nv) : act;
    bool ok = true;
    if (matrix.loads_active && !native) {
      const auto wide = dots.download(), sums = out.download();
      matrix.loads("0");
      run();
      ok &= same_bits("sharded dots LD256", wide, dots.download());
      ok &= same_bits("sharded sums LD256", sums, out.download());
    }
    auto rounded = out.download();
    for (auto& v : rounded) v = round_bf16(v);
    ok &= same_bits("sharded BF16 wire", bf16_download(wire), rounded);
    std::vector<double> oracle(slots * H), summed(size_t(M) * H);
    const int first_col = dense_rng ? 0 : 15, col_step = dense_rng ? 1 : 16;
    for (size_t s = 0; s < slots; ++s)
      for (int c = 0; c < H; ++c) {
        const auto* row = w.weights(native).data() + (size_t(experts[s]) * H + c) * width;
        double& dot = oracle[s * H + c];
        for (int i = first_col; i < width; i += col_step) dot += double(row[i]) * input_values[s * width + i];
        summed[(s / TOPK) * H + c] += dot * weights[s];
      }
    return Check{"sharded expert dots", 1e-5, native ? 2e-4 : 1e-5, 0}(dots.download(), oracle) &&
           Check{"sharded weighted sum", 1e-5, native ? 2e-4 : 1e-5, 0}(out.download(), summed) && ok;
  };
  bool ok = check(false);
  if (matrix.active) {
    ok &= check(true);
    matrix.select(false);
  }
  return ok;
}

bool test_dequant(const ExpertWeight& w) {
  const std::vector<int> experts = {E - 1, 0, 3};
  DeviceArray<int> de(experts);
  DeviceArray<__nv_bfloat16> out(experts.size() * w.rows * w.cols);
  moe::dequant_experts(w.codes->get(), w.scales->get(), w.nv ? w.factor->get() : nullptr, de.get(), int(experts.size()),
                       w.rows, w.cols, w.nv ? moe::Format::NVFP4 : moe::Format::MXFP8, out.get(), g_stream);
  sync();
  const auto got = bf16_download(out);
  size_t bad = 0;
  for (size_t s = 0; s < experts.size(); ++s)
    for (size_t i = 0; i < size_t(w.rows) * w.cols; ++i)
      bad += got[s * w.rows * w.cols + i] != w.value[size_t(experts[s]) * w.rows * w.cols + i];
  std::printf("%s dequant_experts %s [%d, %d]: %zu mismatches\n", bad ? "FAIL" : "PASS", w.nv ? "nvfp4" : "mxfp8",
              w.rows, w.cols, bad);
  return bad == 0;
}

}  // namespace

int main() {
  if (skip_without_gpu()) return kSkip;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));
  DecodeAB initial_policy;
  initial_policy.select(false);
  Rng rng(1152), matrix_rng(2304);
  bool ok = true;
  constexpr int token_counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  for (bool nv : {true, false}) {
    const auto up = make_expert_weight(rng, 2 * I, H, nv);
    for (int m : {1, 3, 8}) ok &= test_up(rng, up, m);
    ok &= test_dequant(up);
    DecodeAB matrix;
    for (int m : token_counts) ok &= test_up(matrix_rng, up, m, &matrix);
    // Exercise dense activation quantization across the full K dimension.
    if (matrix.active) ok &= test_up(matrix_rng, up, 16, &matrix, true);
  }
  for (bool nv : {true, false}) {
    const auto down = make_expert_weight(rng, H, I, nv);
    for (int m : {1, 3, 8}) ok &= test_down(rng, down, m);
    ok &= test_dequant(down);
    DecodeAB matrix;
    for (int m : token_counts) {
      ok &= test_down(matrix_rng, down, m, &matrix);
      ok &= test_shard_down(down, m, false, matrix);
    }
  }
  for (bool nv : {true, false})
    for (int width : {576, 288, 160, 144, 128}) {
      DecodeAB matrix;
      {
        const auto up = make_expert_weight(rng, 2 * width, H, nv);
        ok &= test_up(rng, up, 3);
        for (int m : token_counts) ok &= test_up(matrix_rng, up, m, &matrix);
      }
      const auto down = make_expert_weight(rng, H, width, nv);
      for (int m : token_counts) {
        ok &= test_shard_down(down, m, false, matrix);
        if (m >= 2) ok &= test_shard_down(down, m, true, matrix);
      }
    }
  {
    DecodeAB matrix;
    if (matrix.active) {
      for (bool nv : {true, false})
        for (int width : {144, I}) {
          const auto down = make_expert_weight(matrix_rng, H, width, nv, true);
          for (int m : {1, 16}) {
            if (width == I) ok &= test_down(matrix_rng, down, m, &matrix, true);
            ok &= test_shard_down(down, m, true, matrix, &matrix_rng);
          }
        }
    }
  }
  INGINE_TEST_CUDA(cudaStreamDestroy(g_stream));
  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
