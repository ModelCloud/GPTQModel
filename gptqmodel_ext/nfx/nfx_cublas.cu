// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <limits>
#include <optional>

// A call-local compute type leaves the caller's BLAS handle settings intact.
static std::optional<torch::Tensor> fixedpoint_mm(torch::Tensor x, torch::Tensor w,
                                                  std::optional<torch::Tensor> destination) {
  TORCH_CHECK(x.is_cuda() && x.device() == w.device() && x.scalar_type() == at::kDouble &&
              w.scalar_type() == at::kDouble && x.dim() == 2 && w.dim() == 2 &&
              x.size(1) == w.size(1) && x.is_contiguous() && w.is_contiguous() &&
              !x.is_neg() && !w.is_neg(),
              "fixedpoint_mm requires resolved contiguous CUDA double matrices with matching K");
#if CUDART_VERSION >= 13040
  const auto m = x.size(0), n = w.size(0), k = x.size(1);
  if (std::min({m,n,k}) <= 0 || std::max({m,n,k}) > std::numeric_limits<int>::max()) return {};
  const c10::cuda::CUDAGuard guard(x.device());
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  cudaEmulationMantissaControl mantissa;
  cudaEmulationSpecialValuesSupport special;
  cublasPointerMode_t pointer_mode;
  int offset;
  if (cublasGetFixedPointEmulationMantissaControl(handle, &mantissa) != CUBLAS_STATUS_SUCCESS ||
      cublasGetEmulationSpecialValuesSupport(handle, &special) != CUBLAS_STATUS_SUCCESS ||
      cublasGetFixedPointEmulationMantissaBitOffset(handle, &offset) != CUBLAS_STATUS_SUCCESS ||
      cublasGetPointerMode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS ||
      mantissa != CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC || offset < 0 ||
      (special & 3) != 3 || pointer_mode != CUBLAS_POINTER_MODE_HOST) return {};
  auto out = destination ? *destination : torch::empty({m, n}, x.options());
  TORCH_CHECK(out.device() == x.device() && out.scalar_type() == at::kDouble &&
              out.dim() == 2 && out.size(0) == m && out.size(1) == n && out.stride(1) == 1 &&
              out.stride(0) >= n && out.stride(0) <= std::numeric_limits<int>::max() &&
              !out.is_neg() && !out.is_alias_of(x) && !out.is_alias_of(w),
              "fixedpoint_mm output must be a disjoint CUDA double matrix with contiguous rows");
  const double one = 1.0, zero = 0.0;
  auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one,
                             w.data_ptr<double>(), CUDA_R_64F, k,
                             x.data_ptr<double>(), CUDA_R_64F, k, &zero,
                             out.data_ptr<double>(), CUDA_R_64F, out.stride(0),
                             CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUBLAS_GEMM_DEFAULT);
  if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH) return {};
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "NF57 cuBLAS GEMM failed: ", cublasGetStatusString(status));
  return out;
#else
  return {};
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fixedpoint_mm", &fixedpoint_mm, "Dynamic fixed-point FP64 GEMM",
        py::arg("x"), py::arg("weight"), py::arg("out") = py::none());
}
