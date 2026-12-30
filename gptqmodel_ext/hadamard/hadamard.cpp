/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Adapted for GPT-QModel as a torch.ops JIT extension.
 ******************************************************************************/

#include <torch/extension.h>
#if TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 6)
#include <c10/core/DeviceGuard.h>
#else
#include <c10/cuda/CUDAGuard.h>
#endif
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "fast_hadamard_transform.h"

#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")

#define DISPATCH_ITYPE_FLOAT_AND_HALF_AND_BF16(ITYPE, NAME, ...)                    \
    if (ITYPE == at::ScalarType::Half) {                                            \
        using input_t = at::Half;                                                   \
        __VA_ARGS__();                                                              \
    } else if (ITYPE == at::ScalarType::BFloat16) {                                 \
        using input_t = at::BFloat16;                                               \
        __VA_ARGS__();                                                              \
    } else if (ITYPE == at::ScalarType::Float) {                                    \
        using input_t = float;                                                      \
        __VA_ARGS__();                                                              \
    } else {                                                                        \
        AT_ERROR(#NAME, " not implemented for input type '", toString(ITYPE), "'"); \
    }

template<typename input_t>
void fast_hadamard_transform_cuda(HadamardParamsBase &params, cudaStream_t stream);

template<typename input_t>
void fast_hadamard_transform_12N_cuda(HadamardParamsBase &params, cudaStream_t stream);

template<typename input_t>
void fast_hadamard_transform_20N_cuda(HadamardParamsBase &params, cudaStream_t stream);

template<typename input_t>
void fast_hadamard_transform_28N_cuda(HadamardParamsBase &params, cudaStream_t stream);

template<typename input_t>
void fast_hadamard_transform_40N_cuda(HadamardParamsBase &params, cudaStream_t stream);

namespace gptqmodel_hadamard {

struct HadamardPlan {
    torch::Tensor result;
    torch::Tensor input;
    torch::Tensor output;
};

// The vector width used by the kernel's row loads/stores.  The plain kernel
// uses eight elements per vector for 16-bit inputs and four for FP32; the
// 12N/20N/28N/40N kernels always use four.
inline int hadamard_align(at::ScalarType dtype, int multiple) {
    if (multiple > 1) { return 4; }
    return dtype == at::ScalarType::Float ? 4 : 8;
}

// Allocate the output and, when the width is not vector-aligned, reuse it as
// the padded input staging buffer instead of allocating a second padded plane.
inline HadamardPlan prepare_hadamard(
    const at::Tensor &x,
    const torch::IntArrayRef shapes_og,
    const int dim_og,
    const int align,
    const int batch_size) {
    if (batch_size == 0) {
        auto empty = at::empty(shapes_og, x.options());
        return {empty, x, x};
    }
    if (dim_og % align == 0) {
        auto result = at::empty(shapes_og, x.options());
        auto output = result.view({batch_size, dim_og});
        return {result, x, output};
    }
    const int padded_dim = dim_og + (align - dim_og % align);
    auto buffer = at::empty({batch_size, padded_dim}, x.options());
    const int64_t row_bytes = static_cast<int64_t>(align) * x.element_size();
    const bool input_aligned = (x.stride(0) % align == 0)
        && (reinterpret_cast<uintptr_t>(x.data_ptr()) % row_bytes == 0);
    auto input = x;
    if (!input_aligned) {
        // Only the valid columns are copied; the kernel masks the padding tail
        // as zeros instead of reading it.
        buffer.narrow(1, 0, dim_og).copy_(x);
        input = buffer;
    }
    auto result = buffer.narrow(1, 0, dim_og).reshape(shapes_og);
    return {result, input, buffer};
}

void set_hadamard_params(HadamardParamsBase &params,
                         const size_t batch,
                         const size_t dim,
                         const size_t multiple,
                         const at::Tensor x,
                         const at::Tensor out,
                         double scale) {
    memset(&params, 0, sizeof(params));

    params.batch = batch;
    params.dim = dim;
    // The kernel may be handed the unpadded width: zero-pad internally to the
    // next supported width and keep the smallest vector width available.
    const int min_log_n = multiple == 1 ? 3 : 2;
    params.log_N = std::max(min_log_n, int(ceil(std::log2(double(dim) / double(multiple)))));

    params.x_ptr = x.data_ptr();
    params.out_ptr = out.data_ptr();
    params.x_batch_stride = x.stride(0);
    params.out_batch_stride = out.stride(0);

    params.scale = static_cast<float>(scale);
}


#if TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 6)
using HadamardDeviceGuard = c10::DeviceGuard;
#else
using HadamardDeviceGuard = at::cuda::CUDAGuard;
#endif

#define DEFINE_HADAMARD_OP(NAME, MAX_DIM, MULTIPLE, LAUNCH)                          \
torch::Tensor NAME(torch::Tensor x, double scale) {                                 \
    auto input_type = x.scalar_type();                                              \
    TORCH_CHECK(input_type == at::ScalarType::Float                                 \
        || input_type == at::ScalarType::Half                                       \
        || input_type == at::ScalarType::BFloat16);                                 \
    TORCH_CHECK(x.is_cuda(), #NAME " expects a CUDA tensor");                       \
    const std::vector<int64_t> shapes_og = x.sizes().vec();                         \
    const int dim_og = x.size(-1);                                                  \
    TORCH_CHECK(dim_og > 0, #NAME " requires a positive hidden dimension");         \
    TORCH_CHECK(dim_og <= MAX_DIM,                                                  \
        #NAME " only supports hidden dimension at most " #MAX_DIM " for now");     \
    HadamardDeviceGuard device_guard(x.device());                                   \
    x = x.reshape({-1, dim_og});                                                    \
    if (x.stride(-1) != 1) { x = x.contiguous(); }                                  \
    const auto sizes = x.sizes();                                                   \
    const int batch_size = sizes[0];                                                \
    CHECK_SHAPE(x, batch_size, dim_og);                                             \
    TORCH_CHECK(x.stride(1) == 1);                                                  \
    if (batch_size == 0) {                                                          \
        return at::empty(torch::IntArrayRef(shapes_og), x.options());               \
    }                                                                               \
    auto plan = prepare_hadamard(                                                   \
        x, torch::IntArrayRef(shapes_og), dim_og,                                   \
        hadamard_align(input_type, MULTIPLE), batch_size);                          \
    HadamardParamsBase params;                                                      \
    set_hadamard_params(params, batch_size, dim_og, MULTIPLE,                       \
        plan.input, plan.output, scale);                                            \
    auto stream = at::cuda::getCurrentCUDAStream().stream();                        \
    DISPATCH_ITYPE_FLOAT_AND_HALF_AND_BF16(input_type, NAME, [&] {                  \
        LAUNCH<input_t>(params, stream);                                            \
    });                                                                             \
    return plan.result;                                                             \
}

DEFINE_HADAMARD_OP(fast_hadamard_transform, 32768, 1, fast_hadamard_transform_cuda)
DEFINE_HADAMARD_OP(fast_hadamard_transform_12N, 12288, 12, fast_hadamard_transform_12N_cuda)
DEFINE_HADAMARD_OP(fast_hadamard_transform_20N, 20480, 20, fast_hadamard_transform_20N_cuda)
DEFINE_HADAMARD_OP(fast_hadamard_transform_28N, 28672, 28, fast_hadamard_transform_28N_cuda)
DEFINE_HADAMARD_OP(fast_hadamard_transform_40N, 40960, 40, fast_hadamard_transform_40N_cuda)

#undef DEFINE_HADAMARD_OP

} // namespace gptqmodel_hadamard

TORCH_LIBRARY(gptqmodel_hadamard, m) {
    m.def("fast_hadamard_transform(Tensor x, float scale) -> Tensor");
    m.def("fast_hadamard_transform_12N(Tensor x, float scale) -> Tensor");
    m.def("fast_hadamard_transform_20N(Tensor x, float scale) -> Tensor");
    m.def("fast_hadamard_transform_28N(Tensor x, float scale) -> Tensor");
    m.def("fast_hadamard_transform_40N(Tensor x, float scale) -> Tensor");
}

TORCH_LIBRARY_IMPL(gptqmodel_hadamard, CUDA, m) {
    m.impl("fast_hadamard_transform", &gptqmodel_hadamard::fast_hadamard_transform);
    m.impl("fast_hadamard_transform_12N", &gptqmodel_hadamard::fast_hadamard_transform_12N);
    m.impl("fast_hadamard_transform_20N", &gptqmodel_hadamard::fast_hadamard_transform_20N);
    m.impl("fast_hadamard_transform_28N", &gptqmodel_hadamard::fast_hadamard_transform_28N);
    m.impl("fast_hadamard_transform_40N", &gptqmodel_hadamard::fast_hadamard_transform_40N);
}
