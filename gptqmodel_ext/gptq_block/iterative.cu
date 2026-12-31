// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace {
__global__ void cutlass_iterative_residuals(
    const float* x, const float* scales, const float* zeros, const float* norm,
    const float* weights, const float* lo, const float* hi, float* out,
    int64_t rows, int64_t stride, int64_t count, float maxq) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t grid = i / 128;
    const int64_t row = grid % rows;
    const int col = i % 128;
    const float value = x[row * stride + col];
    const float s = scales[grid], z = zeros[grid];
    const float code = __fadd_rn(nearbyintf(__fdiv_rn(value, s)), z);
    const float lower = lo ? lo[grid] : 0.f;
    const float upper = hi ? hi[grid] : maxq;
    const float clipped = isnan(code) || isnan(lower) || isnan(upper)
        ? NAN : fminf(fmaxf(code, lower), upper);
    const float decoded = __fmul_rn(__fsub_rn(clipped, z), s);
    const float residual = __fdiv_rn(fabsf(__fsub_rn(decoded, value)), norm[row]);
    const float square = __fmul_rn(residual, residual);
    out[i] = weights ? __fmul_rn(square, weights[col]) : square;
}

at::Tensor residuals(const at::Tensor& x, const at::Tensor& scales, const at::Tensor& zeros,
                     const at::Tensor& norm, const std::optional<at::Tensor>& weights,
                     const std::optional<at::Tensor>& lo, const std::optional<at::Tensor>& hi,
                     int64_t maxq) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.layout() == at::kStrided &&
                x.dim() == 2 && x.size(1) == 128 && x.stride(1) == 1 && x.stride(0) >= 128);
    const c10::cuda::CUDAGuard guard(x.device());
    const auto rows = x.size(0);
    TORCH_CHECK(maxq == 7 || maxq == 15);
    TORCH_CHECK(scales.dim() == 2 && scales.size(1) == rows && lo.has_value() == hi.has_value());
    const auto check = [&](const at::Tensor& t, int64_t count) {
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == at::kFloat &&
                    t.layout() == at::kStrided && t.is_contiguous() && t.numel() == count);
    };
    check(scales, scales.numel());
    check(zeros, scales.numel());
    check(norm, rows);
    if (weights) check(*weights, 128);
    if (lo) {
        check(*lo, scales.numel());
        check(*hi, scales.numel());
    }
    auto out = at::empty({scales.size(0), rows, 128}, x.options());
    if (!out.numel()) return out;
    const auto blocks = (out.numel() - 1) / 256 + 1;
    TORCH_CHECK(blocks <= INT32_MAX);
    cutlass_iterative_residuals<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), scales.data_ptr<float>(), zeros.data_ptr<float>(), norm.data_ptr<float>(),
        weights ? weights->data_ptr<float>() : nullptr, lo ? lo->data_ptr<float>() : nullptr,
        hi ? hi->data_ptr<float>() : nullptr, out.data_ptr<float>(), rows, x.stride(0), out.numel(), maxq);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
}  // namespace

namespace {
__global__ void cutlass_iterative_dot(
    const double* projection, const int8_t* codes, double* output,
    int64_t groups, int64_t row_stride, int64_t count) {
    const int64_t index = int64_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (index >= count) return;
    const int lane = threadIdx.x % 32;
    const int64_t row = index / groups;
    const auto* a = projection + index * 128 + lane * 4;
    const auto* b = codes + row * row_stride + (index % groups) * 128 + lane * 4;
    const double2 first = *reinterpret_cast<const double2*>(a);
    const double2 last = *reinterpret_cast<const double2*>(a + 2);
    const char4 q = *reinterpret_cast<const char4*>(b);
    double sum = first.x * q.x;
    sum += first.y * q.y;
    sum += last.x * q.z;
    sum += last.y * q.w;
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (!lane) output[index] = sum;
}

at::Tensor group_dot(const at::Tensor& projection, const at::Tensor& codes) {
    TORCH_CHECK(projection.is_cuda() && projection.scalar_type() == at::kDouble &&
                projection.layout() == at::kStrided && projection.is_contiguous() &&
                projection.dim() == 3 && projection.size(2) == 128);
    TORCH_CHECK(codes.device() == projection.device() && codes.scalar_type() == at::kChar &&
                codes.layout() == at::kStrided && codes.sizes() == projection.sizes() &&
                codes.stride(2) == 1 && codes.stride(1) == 128 && codes.stride(0) % 4 == 0);
    const c10::cuda::CUDAGuard guard(projection.device());
    auto out = at::empty({projection.size(0), projection.size(1)}, projection.options());
    if (!out.numel()) return out;
    TORCH_CHECK(reinterpret_cast<uintptr_t>(projection.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(codes.data_ptr()) % 4 == 0);
    const auto blocks = (out.numel() - 1) / 8 + 1;
    TORCH_CHECK(blocks <= INT32_MAX);
    cutlass_iterative_dot<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        projection.data_ptr<double>(), codes.data_ptr<int8_t>(), out.data_ptr<double>(),
        out.size(1), codes.stride(0), out.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
}  // namespace

TORCH_LIBRARY(gptqmodel_iterative, m) {
    m.def("group_dot(Tensor projection, Tensor codes) -> Tensor");
    m.def("residuals(Tensor x, Tensor scales, Tensor zeros, Tensor norm, Tensor? weights, Tensor? lo, Tensor? hi, int maxq) -> Tensor");
}
TORCH_LIBRARY_IMPL(gptqmodel_iterative, CUDA, m) {
    m.impl("group_dot", &group_dot);
    m.impl("residuals", &residuals);
}
