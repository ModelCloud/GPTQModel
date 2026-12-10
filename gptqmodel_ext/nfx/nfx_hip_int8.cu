// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>

#include <ATen/hip/HIPContextLight.h>
#include <hipblaslt/hipblaslt.h>
#include <memory>
#include <type_traits>

namespace {

void check_lt(hipblasStatus_t status) {
  TORCH_CHECK(status == HIPBLAS_STATUS_SUCCESS, "NF57 hipBLASLt error ", static_cast<int>(status));
}

auto int8_layout(hipDataType type, int64_t rows, int64_t cols) {
  hipblasLtMatrixLayout_t raw{};
  check_lt(hipblasLtMatrixLayoutCreate(&raw, type, rows, cols, rows));
  return std::unique_ptr<std::remove_pointer_t<decltype(raw)>, decltype(&hipblasLtMatrixLayoutDestroy)>(
      raw, hipblasLtMatrixLayoutDestroy);
}

// Row-major lhs @ rhs.T viewed as column-major rhs.T @ lhs. The two inputs
// are signed base-128 digit planes. Every integer dot fits in int32.
torch::Tensor nf57_int8_panel(torch::Tensor lhs, torch::Tensor rhs) {
  TORCH_CHECK(lhs.is_cuda() && lhs.device() == rhs.device() && lhs.dim() == 2 && rhs.dim() == 2 &&
              lhs.scalar_type() == torch::kInt8 && rhs.scalar_type() == torch::kInt8 &&
              lhs.is_contiguous() && rhs.is_contiguous(), "invalid NF57 INT8 panels");
  const int64_t m = lhs.size(0), k = lhs.size(1), n = rhs.size(0);
  const bool small = m == 12 * 64 && n == 12 * 256;
  const bool medium = m == 12 * 128 && n == 12 * 128;
  const bool blocked = m == 12 * 256 && n == 12 * 128;
  TORCH_CHECK((small || medium || blocked) && (k == 4096 || k == 8192) && rhs.size(1) == k,
              "unexpected NF57 INT8 panel dimensions");
  const c10::cuda::CUDAGuard guard(lhs.device());
  auto output = torch::empty({m, n}, lhs.options().dtype(torch::kInt32));
  hipblasLtMatmulDesc_t raw{};
  check_lt(hipblasLtMatmulDescCreate(&raw, HIPBLAS_COMPUTE_32I, HIP_R_32I));
  std::unique_ptr<std::remove_pointer_t<decltype(raw)>, decltype(&hipblasLtMatmulDescDestroy)>
      desc(raw, hipblasLtMatmulDescDestroy);
  const auto transpose = HIPBLAS_OP_T;
  check_lt(hipblasLtMatmulDescSetAttribute(raw, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
  auto a = int8_layout(HIP_R_8I, k, m);
  auto b = int8_layout(HIP_R_8I, k, n);
  auto c = int8_layout(HIP_R_32I, n, m);
  const int32_t one = 1, zero = 0;
  auto status = hipblasLtMatmul(
      at::cuda::getCurrentCUDABlasLtHandle(), raw, &one, rhs.data_ptr(), b.get(), lhs.data_ptr(), a.get(),
      &zero, output.data_ptr(), c.get(), output.data_ptr(), c.get(), nullptr, nullptr, 0,
      c10::cuda::getCurrentCUDAStream().stream());
  // A different ROCm library build may have no zero-workspace solution.
  if (status == HIPBLAS_STATUS_NOT_SUPPORTED || status == HIPBLAS_STATUS_ARCH_MISMATCH ||
      status == HIPBLAS_STATUS_INVALID_VALUE) return {};
  check_lt(status);
  return output;
}

} // namespace


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("nf57_int8_panel", &nf57_int8_panel, "Zero-workspace NF57 digit product");
}
