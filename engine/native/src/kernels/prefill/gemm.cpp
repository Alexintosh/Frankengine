// Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for ingine.
// cuBLASLt BF16 GEMM for the prefill projections (from fngine src/kernels/linear/linear_bf16.cu): FP32
// compute, split-K partial sums reduced in FP32 only (torch's allow_bf16_reduced_precision_reduction = False),
// one heuristic algorithm cached per shape.
#include "kernels/prefill/prefill.h"

#include <cublasLt.h>

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ingine::kernels::prefill {

namespace {

void cublas_check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("cuBLASLt ") + what + " failed: status " +
                             std::to_string(static_cast<int>(status)));
}

constexpr std::size_t kWorkspaceBytes = 32u << 20;

std::uint32_t matrix_alignment(const void* ptr, int ld, std::size_t elem_bytes) {
  const std::uintptr_t bits = reinterpret_cast<std::uintptr_t>(ptr) | (std::size_t(ld) * elem_bytes);
  for (std::uint32_t a = 16; a >= elem_bytes; a >>= 1) {
    if ((bits & (a - 1)) == 0) return a;
  }
  return static_cast<std::uint32_t>(elem_bytes);
}

}  // namespace

struct Gemm::Impl {
  cublasLtHandle_t handle = nullptr;
  void* workspace = nullptr;
  void* stage = nullptr;
  std::size_t stage_bytes = 0;
  struct Cached {
    cublasLtMatmulAlgo_t algo{};
    bool staged = false;
  };
  // (M, N, K, lda, ldb, ldc, fp32 output, c alignment) -> algorithm
  std::map<std::tuple<int, int, int, int, int, int, bool, std::uint32_t>, Cached> algos;
};

Gemm::Gemm() : impl_(new Impl) {
  try {
    cublas_check(cublasLtCreate(&impl_->handle), "create");
    if (cudaMalloc(&impl_->workspace, kWorkspaceBytes) != cudaSuccess)
      throw std::runtime_error("prefill Gemm: workspace allocation failed");
  } catch (...) {
    if (impl_->handle) cublasLtDestroy(impl_->handle);
    delete impl_;
    throw;
  }
}

Gemm::~Gemm() {
  if (impl_->stage) cudaFree(impl_->stage);
  if (impl_->workspace) cudaFree(impl_->workspace);
  if (impl_->handle) cublasLtDestroy(impl_->handle);
  delete impl_;
}

// Row-major C[M, N] = A[M, K] . B[N, K]^T is column-major C^T[N, M] = B^T(op T on the K x N matrix B) . A
// (the K x M matrix A).
void Gemm::run(const __nv_bfloat16* A, int lda, const __nv_bfloat16* B, int ldb, void* C, int ldc, bool c_fp32,
               int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) throw std::invalid_argument("prefill Gemm: empty shape");
  const std::size_t elem_bytes = c_fp32 ? sizeof(float) : sizeof(__nv_bfloat16);
  const std::uint32_t align_a = matrix_alignment(B, ldb, sizeof(__nv_bfloat16));
  const std::uint32_t align_b = matrix_alignment(A, lda, sizeof(__nv_bfloat16));
  const std::uint32_t align_c = matrix_alignment(C, ldc, elem_bytes);
  const int staged_ldc = ((N + 7) / 8) * 8;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  auto cleanup = [&] {
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (op) cublasLtMatmulDescDestroy(op);
  };
  auto query_heuristic = [&](cublasLtMatrixLayout_t layout_c, std::uint32_t c_align,
                             cublasLtMatmulAlgo_t& out_algo) -> bool {
    cublasLtMatmulPreference_t pref = nullptr;
    cublas_check(cublasLtMatmulPreferenceCreate(&pref), "preference create");
    const std::size_t ws = kWorkspaceBytes;
    const std::uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    cublasLtMatmulHeuristicResult_t result{};
    int found = 0;
    cublasStatus_t st =
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    if (st == CUBLAS_STATUS_SUCCESS)
      st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction,
                                                sizeof(reduction));
    if (st == CUBLAS_STATUS_SUCCESS)
      st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &align_a,
                                                sizeof(align_a));
    if (st == CUBLAS_STATUS_SUCCESS)
      st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &align_b,
                                                sizeof(align_b));
    if (st == CUBLAS_STATUS_SUCCESS)
      st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &c_align,
                                                sizeof(c_align));
    if (st == CUBLAS_STATUS_SUCCESS)
      st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &c_align,
                                                sizeof(c_align));
    if (st == CUBLAS_STATUS_SUCCESS)
      st = cublasLtMatmulAlgoGetHeuristic(impl_->handle, op, la, lb, layout_c, layout_c, pref, 1, &result, &found);
    cublasLtMatmulPreferenceDestroy(pref);
    cublas_check(st, "heuristic");
    if (found > 0) {
      out_algo = result.algo;
      return true;
    }
    return false;
  };
  try {
    cublas_check(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc create");
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
    cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
    cublas_check(cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, ldb), "layout a");
    cublas_check(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, lda), "layout b");
    cublas_check(cublasLtMatrixLayoutCreate(&lc, c_fp32 ? CUDA_R_32F : CUDA_R_16BF, N, M, ldc), "layout c");

    const auto key = std::make_tuple(M, N, K, lda, ldb, ldc, c_fp32, align_c);
    auto it = impl_->algos.find(key);
    if (it == impl_->algos.end()) {
      Gemm::Impl::Cached cached{};
      if (!query_heuristic(lc, align_c, cached.algo)) {
        if (align_c == 16 && ldc == staged_ldc)
          throw std::runtime_error("prefill Gemm: no cuBLASLt algorithm");
        cublasLtMatrixLayoutDestroy(lc);
        lc = nullptr;
        cublas_check(cublasLtMatrixLayoutCreate(&lc, c_fp32 ? CUDA_R_32F : CUDA_R_16BF, N, M, staged_ldc),
                     "staged layout c");
        if (!query_heuristic(lc, 16u, cached.algo))
          throw std::runtime_error("prefill Gemm: no cuBLASLt algorithm");
        cached.staged = true;
      }
      it = impl_->algos.emplace(key, cached).first;
    } else if (it->second.staged) {
      cublasLtMatrixLayoutDestroy(lc);
      lc = nullptr;
      cublas_check(cublasLtMatrixLayoutCreate(&lc, c_fp32 ? CUDA_R_32F : CUDA_R_16BF, N, M, staged_ldc),
                   "staged layout c");
    }

    void* dst = C;
    if (it->second.staged) {
      const std::size_t need = std::size_t(M) * staged_ldc * elem_bytes;
      if (need > impl_->stage_bytes) {
        if (impl_->stage) {
          cudaStreamSynchronize(stream);
          cudaFree(impl_->stage);
        }
        impl_->stage = nullptr;
        impl_->stage_bytes = 0;
        if (cudaMalloc(&impl_->stage, need) != cudaSuccess)
          throw std::runtime_error("prefill Gemm: staging allocation failed");
        impl_->stage_bytes = need;
      }
      dst = impl_->stage;
    }
    const float alpha = 1.f, beta = 0.f;
    cublas_check(cublasLtMatmul(impl_->handle, op, &alpha, B, la, A, lb, &beta, dst, lc, dst, lc, &it->second.algo,
                                impl_->workspace, kWorkspaceBytes, stream),
                 "matmul");
    if (it->second.staged) {
      if (cudaMemcpy2DAsync(C, std::size_t(ldc) * elem_bytes, dst, std::size_t(staged_ldc) * elem_bytes,
                            std::size_t(N) * elem_bytes, M, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
        throw std::runtime_error("prefill Gemm: staged copy failed");
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

}  // namespace ingine::kernels::prefill
