// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>

#include <ATen/AccumulateType.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 128;
constexpr int kVector = 4;
constexpr int kTile = 4096;
#ifdef USE_ROCM
constexpr int kMaxBlocks = 256;
#else
constexpr int kMaxBlocks = 1024;
#endif

// The aligned offset and width checks in the entry point make every read a
// complete vector. Each lane retains four independent accumulators.
template <typename T>
struct alignas(sizeof(T) * kVector) Vector {
  T value[kVector];
};

template <bool Max, typename T>
__device__ T combine(T a, T b) {
  if constexpr (Max) {
    return (a > b || isnan(a)) ? a : b;
  }
  return a + b;
}

template <bool Max, typename T>
__device__ T map(T x) {
  if constexpr (Max) {
    return fabs(x);
  }
  return x * x;
}

template <bool Max, typename T>
__device__ T finish(T x) {
  if constexpr (Max) {
    return x;
  }
  return sqrt(x);
}

template <bool Max, typename T>
__device__ T reduce_warp(T value) {
#pragma unroll
  for (int offset = kWarp / 2; offset > 0; offset /= 2) {
#ifdef USE_ROCM
    value = combine<Max>(value, __shfl_down(value, offset, kWarp));
#else
    value = combine<Max>(value, __shfl_down_sync(0xffffffff, value, offset, kWarp));
#endif
  }
  return value;
}

template <bool Max, typename T>
__device__ T reduce_block(T value) {
  __shared__ T partial[kThreads / kWarp];
  const int lane = threadIdx.x % kWarp;
  const int warp = threadIdx.x / kWarp;
  value = reduce_warp<Max>(value);
  if (lane == 0) {
    partial[warp] = value;
  }
  __syncthreads();
  if (warp == 0) {
    value = lane < kThreads / kWarp ? partial[lane] : T(0);
    value = reduce_warp<Max>(value);
  }
  return value;
}

template <bool Max, typename T, typename Acc>
__device__ Acc accumulate(const Vector<T>* input, int begin, int count, int step) {
  Acc accum[kVector]{};
  for (int i = begin; i < count; i += step) {
    const Vector<T> vector = input[i];
#pragma unroll
    for (int j = 0; j < kVector; ++j) {
      accum[j] = combine<Max>(accum[j], map<Max>(static_cast<Acc>(vector.value[j])));
    }
  }
  return combine<Max>(combine<Max>(accum[0], accum[1]), combine<Max>(accum[2], accum[3]));
}

template <bool Max, typename T, typename Out, typename Acc>
__global__ void row_norm(const T* input, Out* output, int vectors) {
  const int64_t row = blockIdx.x;
  const auto* data = reinterpret_cast<const Vector<T>*>(input) + row * vectors;
  const Acc sum = reduce_block<Max>(accumulate<Max, T, Acc>(data, threadIdx.x, vectors, kThreads));
  if (threadIdx.x == 0) {
    output[row] = static_cast<Out>(finish<Max>(sum));
  }
}

template <bool Max, typename T, typename Acc>
__global__ void partial_norm(const T* input, Acc* partial, int vectors) {
  const auto* data = reinterpret_cast<const Vector<T>*>(input);
#ifdef USE_ROCM
  // The 256-block cap lets each RDNA4 block accumulate one contiguous
  // segment, with fewer partials to merge in the second launch.
  const int blocks = gridDim.x;
  const int block_vectors = (vectors - 1) / blocks + 1;
  const int begin = blockIdx.x * block_vectors;
  Acc sum = 0;
  if (begin < vectors) {
    const int count = min(block_vectors, vectors - begin);
    sum = accumulate<Max, T, Acc>(data + begin, threadIdx.x, count, kThreads);
  }
#else
  const int begin = blockIdx.x * (kTile / kVector);
  Acc sum = 0;
  for (int base = begin; base < vectors; base += gridDim.x * (kTile / kVector)) {
    const int count = min(kTile / kVector, vectors - base);
    sum = combine<Max>(sum, accumulate<Max, T, Acc>(data + base, threadIdx.x, count, kThreads));
  }
#endif
  sum = reduce_block<Max>(sum);
  if (threadIdx.x == 0) {
    partial[blockIdx.x] = sum;
  }
}

template <bool Max, typename Out, typename Acc>
__global__ void finish_norm(const Acc* partial, Out* output, int count) {
  Acc sum = 0;
  for (int i = threadIdx.x; i < count; i += kThreads) {
    sum = combine<Max>(sum, partial[i]);
  }
  sum = reduce_block<Max>(sum);
  if (threadIdx.x == 0) {
    output[0] = static_cast<Out>(finish<Max>(sum));
  }
}

template <bool Max, typename T, typename Out>
void launch(const at::Tensor& x, at::Tensor& out, bool global, int rows, int width,
            cudaStream_t stream) {
  using Acc = at::acc_type<Out, true>;
  const auto* input = x.const_data_ptr<T>();
  auto* output = out.mutable_data_ptr<Out>();
  const int vectors = width / kVector;
  if (global) {
    const int blocks = std::min(kMaxBlocks, (width - 1) / kTile + 1);
    at::Tensor partial = at::empty({blocks}, out.options().dtype(c10::CppTypeToScalarType<Acc>::value));
    auto* data = partial.mutable_data_ptr<Acc>();
    partial_norm<Max><<<blocks, kThreads, 0, stream>>>(input, data, vectors);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finish_norm<Max><<<1, kThreads, 0, stream>>>(data, output, blocks);
  } else {
    row_norm<Max, T, Out, Acc><<<rows, kThreads, 0, stream>>>(input, output, vectors);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, typename Out>
void dispatch(const at::Tensor& x, at::Tensor& out, bool global, bool max, int rows, int width,
              cudaStream_t stream) {
  if (max) {
    launch<true, T, Out>(x, out, global, rows, width, stream);
  } else {
    launch<false, T, Out>(x, out, global, rows, width, stream);
  }
}

at::Tensor vector_norm(const at::Tensor& x, bool global, bool max, bool keepdim, at::ScalarType dtype) {
  const auto input_dtype = x.scalar_type();
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() > 0 && !x.is_neg(),
              "vector_norm expects a contiguous CUDA/ROCm tensor");
  TORCH_CHECK(input_dtype == at::kFloat || input_dtype == at::kHalf ||
                  input_dtype == at::kBFloat16,
              "vector_norm expects real floating input");
  TORCH_CHECK(input_dtype == dtype ||
                  ((input_dtype == at::kHalf || input_dtype == at::kBFloat16) && dtype == at::kFloat),
              "vector_norm expects matching input/output dtype or low precision to float");
  TORCH_CHECK(x.numel() > 0 && x.numel() <= INT32_MAX && x.storage_offset() % kVector == 0,
              "vector_norm expects a nonempty vector-aligned tensor in the supported size range");
  const int width = global ? x.numel() : x.size(-1);
  TORCH_CHECK(width % kVector == 0, "vector_norm expects a vector-aligned reduction width");
  const int rows = x.numel() / width;
  const c10::cuda::CUDAGuard guard(x.device());
  // DLPack can supply a contiguous tensor whose base pointer is not aligned.
  // The Python predicate handles ordinary misaligned slices by storage offset.
  if (reinterpret_cast<uintptr_t>(x.const_data_ptr()) % (x.element_size() * kVector)) {
    std::array<int64_t, 1> last_dim{-1};
    auto dim = global ? at::OptionalIntArrayRef{} : at::OptionalIntArrayRef{last_dim};
    const double order = max ? std::numeric_limits<double>::infinity() : 2.0;
    return at::linalg_vector_norm(x, order, dim, keepdim, dtype);
  }
  std::vector<int64_t> shape;
  if (global && keepdim) {
    shape.assign(x.dim(), 1);
  } else if (!global) {
    shape = x.sizes().vec();
    shape.pop_back();
    if (keepdim) {
      shape.push_back(1);
    }
  }
  auto output = at::empty(shape, x.options().dtype(dtype));
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_SWITCH(input_dtype, "vector_norm",
      AT_DISPATCH_CASE(at::kHalf, [&] {
        if (dtype == at::kFloat) {
          dispatch<at::Half, float>(x, output, global, max, rows, width, stream);
        } else {
          dispatch<at::Half, at::Half>(x, output, global, max, rows, width, stream);
        }
      })
      AT_DISPATCH_CASE(at::kBFloat16, [&] {
        if (dtype == at::kFloat) {
          dispatch<at::BFloat16, float>(x, output, global, max, rows, width, stream);
        } else {
          dispatch<at::BFloat16, at::BFloat16>(x, output, global, max, rows, width, stream);
        }
      })
      AT_DISPATCH_CASE(at::kFloat, [&] {
        dispatch<float, float>(x, output, global, max, rows, width, stream);
      }));
  return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module, pybind11::mod_gil_not_used()) {
  module.def("vector_norm", &vector_norm);
}
