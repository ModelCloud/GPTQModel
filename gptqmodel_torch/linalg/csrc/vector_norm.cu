// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>

#include <ATen/AccumulateType.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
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
__global__ void cutlass_row_norm(const T* input, Out* output, int vectors) {
  const int64_t row = blockIdx.x;
  const auto* data = reinterpret_cast<const Vector<T>*>(input) + row * vectors;
  const Acc sum = reduce_block<Max>(accumulate<Max, T, Acc>(data, threadIdx.x, vectors, kThreads));
  if (threadIdx.x == 0) {
    output[row] = static_cast<Out>(finish<Max>(sum));
  }
}

template <typename T, typename Acc, bool Vectorized>
__device__ Acc accumulate_row(const T* data, int width, int64_t stride) {
  if constexpr (Vectorized) {
    const auto* vectors = reinterpret_cast<const Vector<T>*>(data);
    return accumulate<false, T, Acc>(vectors, threadIdx.x, width / kVector, kThreads);
  }
  Acc sum = 0;
  for (int col = threadIdx.x; col < width; col += kThreads) {
    const auto value = static_cast<Acc>(data[col * stride]);
    sum += value * value;
  }
  return sum;
}

// The absolute error of FP32 subnormal squares grows with row width.
__device__ bool needs_wide_sum(float sum, int width) {
  return isinf(sum) || sum < static_cast<float>(width) * 0x1p-126f;
}

template <typename T, bool Vectorized>
__global__ void cutlass_range_safe_row_norm(
    const T* input, double* output, int width, int64_t row_stride, int64_t column_stride) {
  __shared__ float row_sum;
  const auto* row = input + static_cast<int64_t>(blockIdx.x) * row_stride;
  const float sum = reduce_block<false>(accumulate_row<T, float, Vectorized>(row, width, column_stride));
  if (threadIdx.x == 0) {
    row_sum = sum;
  }
  __syncthreads();
  if (needs_wide_sum(row_sum, width)) {
    const double wide = reduce_block<false>(accumulate_row<T, double, Vectorized>(row, width, column_stride));
    if (threadIdx.x == 0) {
      output[blockIdx.x] = sqrt(wide);
    }
  } else if (threadIdx.x == 0) {
    output[blockIdx.x] = static_cast<double>(sqrtf(row_sum));
  }
}

// Adjacent lanes load adjacent rows of a transposed or column-padded
// matrix. Each team reduces one row across distributed column partitions.
template <typename T, typename Acc, int Partitions>
__device__ Acc accumulate_column_major(
    const T* row, int width, int64_t stride, int first, bool active) {
  Acc sum = 0;
  if (active) {
    Acc second = 0;
    int64_t col = first;
    for (; col + Partitions < width; col += Partitions * 2) {
      const Acc a = static_cast<Acc>(row[col * stride]);
      const Acc b = static_cast<Acc>(row[(col + Partitions) * stride]);
      sum += a * a;
      second += b * b;
    }
    if (col < width) {
      const Acc a = static_cast<Acc>(row[col * stride]);
      sum += a * a;
    }
    sum += second;
  }
  return sum;
}

template <typename T, int RowsPerBlock, int Threads = kThreads, bool Split = false>
__global__ void cutlass_range_safe_column_major_norm(
    const T* input, double* output, int rows, int width, int64_t column_stride,
    const float* partial_sums, int tiles) {
  constexpr int Partitions = Threads / RowsPerBlock;
  __shared__ float partial[Partitions][RowsPerBlock];
  __shared__ double wide_partial[Partitions][RowsPerBlock];
  __shared__ bool exceptional[RowsPerBlock];
  const int local_row = threadIdx.x % RowsPerBlock;
  const int partition = threadIdx.x / RowsPerBlock;
  const int row = blockIdx.x * RowsPerBlock + local_row;
  const bool active = row < rows;
  const T* data = input + (active ? row : 0);

  float narrow = 0;
  if constexpr (Split) {
    if (active) {
      for (int tile = partition; tile < tiles; tile += Partitions) {
        narrow += partial_sums[static_cast<int64_t>(tile) * rows + row];
      }
    }
  } else {
    narrow = accumulate_column_major<T, float, Partitions>(
        data, width, column_stride, partition, active);
  }
  partial[partition][local_row] = narrow;
  __syncthreads();
  bool retry = false;
  if (partition == 0) {
    float sum = 0;
#pragma unroll
    for (int p = 0; p < Partitions; ++p) {
      sum += partial[p][local_row];
    }
    retry = active && needs_wide_sum(sum, width);
    exceptional[local_row] = retry;
    if (active && !retry) {
      output[row] = static_cast<double>(sqrtf(sum));
    }
  }

  if (__syncthreads_or(retry)) {
    wide_partial[partition][local_row] = accumulate_column_major<T, double, Partitions>(
        data, width, column_stride, partition, exceptional[local_row]);
    __syncthreads();
    if (partition == 0 && retry) {
      double sum = 0;
#pragma unroll
      for (int p = 0; p < Partitions; ++p) {
        sum += wide_partial[p][local_row];
      }
      output[row] = sqrt(sum);
    }
  }
}

// A column tile owns disjoint FP32 partials. The second launch combines
// those partials before deciding whether the full row needs FP64 arithmetic.
template <typename T, int RowsPerBlock, int Tile>
__global__ void cutlass_split_column_major_norm(
    const T* input, float* partial, int rows, int width, int64_t column_stride) {
  constexpr int Partitions = kThreads / RowsPerBlock;
  __shared__ float shared[Partitions][RowsPerBlock];
  const int local_row = threadIdx.x % RowsPerBlock;
  const int partition = threadIdx.x / RowsPerBlock;
  const int row = blockIdx.x * RowsPerBlock + local_row;
  const int offset = blockIdx.y * Tile;
  const bool active = row < rows;
  const auto* data = input + offset * column_stride + (active ? row : 0);
  shared[partition][local_row] = accumulate_column_major<T, float, Partitions>(
      data, min(Tile, width - offset), column_stride, partition, active);
  __syncthreads();
  if (partition == 0 && active) {
    float sum = 0;
    #pragma unroll
    for (int p = 0; p < Partitions; ++p) {
      sum += shared[p][local_row];
    }
    partial[static_cast<int64_t>(blockIdx.y) * rows + row] = sum;
  }
}

template <typename T, int RowsPerBlock, int Tile>
void launch_split_norm(const at::Tensor& x, at::Tensor& out, int rows, int width,
                       int64_t column_stride, cudaStream_t stream) {
  const int tiles = 1 + (width - 1) / Tile;
  auto partial = at::empty({tiles, rows}, x.options().dtype(at::kFloat));
  const dim3 grid(1 + (rows - 1) / RowsPerBlock, tiles);
  cutlass_split_column_major_norm<T, RowsPerBlock, Tile><<<grid, kThreads, 0, stream>>>(
      x.const_data_ptr<T>(), partial.mutable_data_ptr<float>(), rows, width, column_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  constexpr int FinishRows = 8;
  cutlass_range_safe_column_major_norm<T, FinishRows, kThreads, true><<<1 + (rows - 1) / FinishRows, kThreads, 0, stream>>>(
      x.const_data_ptr<T>(), out.mutable_data_ptr<double>(), rows, width, column_stride,
      partial.const_data_ptr<float>(), tiles);
}

// Feature-major calibration tensors expose one contiguous output value per
// column. Adjacent lanes load adjacent columns, so one team reduces each
// column while the CTA covers RowsPerBlock columns at once. The mode covers
// the same orders Torch's vector_norm accepts without widening the operand:
// L2, L1, max, min, nonzero count, and a generic finite p-norm.
enum class FeatureNormMode { L2, L1, Max, Min, Count, P };

template <typename Acc>
__device__ Acc feature_norm_pow(Acc base, double exponent) {
  if constexpr (std::is_same_v<Acc, double>) {
    return pow(base, exponent);
  } else {
    return powf(base, static_cast<float>(exponent));
  }
}

template <FeatureNormMode Mode, typename Acc>
__device__ Acc feature_norm_init() {
  if constexpr (Mode == FeatureNormMode::Max) {
    return Acc(0);
  } else if constexpr (Mode == FeatureNormMode::Min) {
    return static_cast<Acc>(INFINITY);
  } else {
    return Acc(0);
  }
}

template <FeatureNormMode Mode, typename Acc>
__device__ Acc feature_norm_combine(Acc a, Acc b) {
  if constexpr (Mode == FeatureNormMode::Max) {
    return (b > a || isnan(b)) ? b : a;
  } else if constexpr (Mode == FeatureNormMode::Min) {
    return (b < a || isnan(b)) ? b : a;
  } else {
    return a + b;
  }
}

template <FeatureNormMode Mode, typename Acc>
__device__ Acc feature_norm_accumulate(Acc acc, Acc value, double p) {
  const Acc magnitude = fabs(value);
  if constexpr (Mode == FeatureNormMode::L2) {
    return acc + value * value;
  } else if constexpr (Mode == FeatureNormMode::L1) {
    return acc + magnitude;
  } else if constexpr (Mode == FeatureNormMode::Max) {
    return (isnan(magnitude) || magnitude > acc) ? magnitude : acc;
  } else if constexpr (Mode == FeatureNormMode::Min) {
    return (isnan(magnitude) || magnitude < acc) ? magnitude : acc;
  } else if constexpr (Mode == FeatureNormMode::Count) {
    return acc + (value != Acc(0) ? Acc(1) : Acc(0));
  } else {
    return acc + feature_norm_pow(magnitude, p);
  }
}

template <FeatureNormMode Mode, typename Acc>
__device__ Acc feature_norm_finish(Acc acc, double p) {
  if constexpr (Mode == FeatureNormMode::L2) {
    return sqrt(acc);
  } else if constexpr (Mode == FeatureNormMode::P) {
    return feature_norm_pow(acc, 1.0 / p);
  } else {
    return acc;
  }
}

template <FeatureNormMode Mode, typename T, typename Acc, int Partitions>
__device__ Acc accumulate_feature_column(
    const T* row, int width, int64_t stride, int first, bool active, double p) {
  Acc first_acc = feature_norm_init<Mode, Acc>();
  Acc second_acc = feature_norm_init<Mode, Acc>();
  if (active) {
    int64_t col = first;
    for (; col + Partitions < width; col += Partitions * 2) {
      first_acc = feature_norm_accumulate<Mode, Acc>(
          first_acc, static_cast<Acc>(row[col * stride]), p);
      second_acc = feature_norm_accumulate<Mode, Acc>(
          second_acc, static_cast<Acc>(row[(col + Partitions) * stride]), p);
    }
    if (col < width) {
      first_acc = feature_norm_accumulate<Mode, Acc>(
          first_acc, static_cast<Acc>(row[col * stride]), p);
    }
  }
  return feature_norm_combine<Mode, Acc>(first_acc, second_acc);
}

template <FeatureNormMode Mode, typename T, int RowsPerBlock, int Threads, typename Out, typename Acc>
__global__ void cutlass_column_major_norm(
    const T* input, Out* output, int rows, int width, int64_t column_stride, double p) {
  constexpr int Partitions = Threads / RowsPerBlock;
  __shared__ Acc partial[Partitions][RowsPerBlock];
  const int local_row = threadIdx.x % RowsPerBlock;
  const int partition = threadIdx.x / RowsPerBlock;
  const int row = blockIdx.x * RowsPerBlock + local_row;
  const bool active = row < rows;
  const T* data = input + (active ? row : 0);
  partial[partition][local_row] = accumulate_feature_column<Mode, T, Acc, Partitions>(
      data, width, column_stride, partition, active, p);
  __syncthreads();
  if (partition == 0 && active) {
    Acc sum = feature_norm_init<Mode, Acc>();
#pragma unroll
    for (int part = 0; part < Partitions; ++part) {
      sum = feature_norm_combine<Mode, Acc>(sum, partial[part][local_row]);
    }
    output[row] = static_cast<Out>(feature_norm_finish<Mode, Acc>(sum, p));
  }
}

template <FeatureNormMode Mode, typename T, int RowsPerBlock, int Tile, typename Acc>
__global__ void cutlass_split_feature_norm(
    const T* input, Acc* partial, int rows, int width, int64_t column_stride, double p) {
  constexpr int Partitions = kThreads / RowsPerBlock;
  __shared__ Acc shared[Partitions][RowsPerBlock];
  const int local_row = threadIdx.x % RowsPerBlock;
  const int partition = threadIdx.x / RowsPerBlock;
  const int row = blockIdx.x * RowsPerBlock + local_row;
  const int offset = blockIdx.y * Tile;
  const bool active = row < rows;
  const auto* data = input + offset * column_stride + (active ? row : 0);
  shared[partition][local_row] = accumulate_feature_column<Mode, T, Acc, Partitions>(
      data, min(Tile, width - offset), column_stride, partition, active, p);
  __syncthreads();
  if (partition == 0 && active) {
    Acc sum = feature_norm_init<Mode, Acc>();
#pragma unroll
    for (int part = 0; part < Partitions; ++part) {
      sum = feature_norm_combine<Mode, Acc>(sum, shared[part][local_row]);
    }
    partial[static_cast<int64_t>(blockIdx.y) * rows + row] = sum;
  }
}

template <FeatureNormMode Mode, int RowsPerBlock, int Threads, typename Out, typename Acc>
__global__ void cutlass_finish_feature_norm(
    const Acc* partial, Out* output, int rows, int tiles, double p) {
  constexpr int Partitions = Threads / RowsPerBlock;
  __shared__ Acc shared[Partitions][RowsPerBlock];
  const int local_row = threadIdx.x % RowsPerBlock;
  const int partition = threadIdx.x / RowsPerBlock;
  const int row = blockIdx.x * RowsPerBlock + local_row;
  const bool active = row < rows;
  Acc sum = feature_norm_init<Mode, Acc>();
  if (active) {
    for (int tile = partition; tile < tiles; tile += Partitions) {
      sum = feature_norm_combine<Mode, Acc>(
          sum, partial[static_cast<int64_t>(tile) * rows + row]);
    }
  }
  shared[partition][local_row] = sum;
  __syncthreads();
  if (partition == 0 && active) {
    sum = feature_norm_init<Mode, Acc>();
#pragma unroll
    for (int part = 0; part < Partitions; ++part) {
      sum = feature_norm_combine<Mode, Acc>(sum, shared[part][local_row]);
    }
    output[row] = static_cast<Out>(feature_norm_finish<Mode, Acc>(sum, p));
  }
}

constexpr int kFeatureRowsPerBlock = 8;
constexpr int kFeatureThreads = 256;
constexpr int kFeatureTile = 256;

template <FeatureNormMode Mode, typename T, typename Out, typename Acc>
void launch_feature_norm_mode(
    const at::Tensor& x, at::Tensor& out, double p, cudaStream_t stream) {
  const int rows = x.size(1);
  const int width = x.size(0);
  if (width > 8192) {
    const int tiles = 1 + (width - 1) / kFeatureTile;
    auto partial = at::empty({tiles, rows}, x.options().dtype(c10::CppTypeToScalarType<Acc>::value));
    // grid.y has a 65535-block limit. Preserve global tile order for
    // the final reduction by advancing both pointers by whole tiles.
    constexpr int max_tiles = 65535;
    for (int first = 0; first < tiles; first += max_tiles) {
      const int count = std::min(max_tiles, tiles - first);
      const int offset = first * kFeatureTile;
      cutlass_split_feature_norm<Mode, T, kFeatureRowsPerBlock, kFeatureTile, Acc>
          <<<dim3(1 + (rows - 1) / kFeatureRowsPerBlock, count), kThreads, 0, stream>>>(
              x.template const_data_ptr<T>() + offset * x.stride(0),
              partial.template mutable_data_ptr<Acc>() + static_cast<int64_t>(first) * rows,
              rows, width - offset, x.stride(0), p);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    cutlass_finish_feature_norm<Mode, kFeatureRowsPerBlock, kFeatureThreads, Out, Acc>
        <<<1 + (rows - 1) / kFeatureRowsPerBlock, kFeatureThreads, 0, stream>>>(
            partial.template const_data_ptr<Acc>(), out.template mutable_data_ptr<Out>(), rows, tiles, p);
  } else {
    cutlass_column_major_norm<Mode, T, kFeatureRowsPerBlock, kFeatureThreads, Out, Acc>
        <<<1 + (rows - 1) / kFeatureRowsPerBlock, kFeatureThreads, 0, stream>>>(
            x.template const_data_ptr<T>(), out.template mutable_data_ptr<Out>(), rows, width,
            x.stride(0), p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, typename Out, typename Acc>
void dispatch_feature_norm(
    const at::Tensor& x, at::Tensor& out, int mode, double p, cudaStream_t stream) {
  switch (mode) {
    case 0:
      launch_feature_norm_mode<FeatureNormMode::L2, T, Out, Acc>(x, out, p, stream);
      break;
    case 1:
      launch_feature_norm_mode<FeatureNormMode::L1, T, Out, Acc>(x, out, p, stream);
      break;
    case 2:
      launch_feature_norm_mode<FeatureNormMode::Max, T, Out, Acc>(x, out, p, stream);
      break;
    case 3:
      launch_feature_norm_mode<FeatureNormMode::Min, T, Out, Acc>(x, out, p, stream);
      break;
    case 4:
      launch_feature_norm_mode<FeatureNormMode::Count, T, Out, Acc>(x, out, p, stream);
      break;
    default:
      launch_feature_norm_mode<FeatureNormMode::P, T, Out, Acc>(x, out, p, stream);
      break;
  }
}

template <bool Max, typename T, typename Acc>
__global__ void cutlass_partial_norm(const T* input, Acc* partial, int vectors) {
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
__global__ void cutlass_finish_norm(const Acc* partial, Out* output, int count) {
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
    cutlass_partial_norm<Max><<<blocks, kThreads, 0, stream>>>(input, data, vectors);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    cutlass_finish_norm<Max><<<1, kThreads, 0, stream>>>(data, output, blocks);
  } else {
    cutlass_row_norm<Max, T, Out, Acc><<<rows, kThreads, 0, stream>>>(input, output, vectors);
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
                  ((input_dtype == at::kHalf || input_dtype == at::kBFloat16 ||
                    input_dtype == at::kFloat) && (dtype == at::kFloat || dtype == at::kDouble)),
              "vector_norm expects matching input/output dtype or wider float output");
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
        } else if (dtype == at::kDouble) {
          dispatch<at::Half, double>(x, output, global, max, rows, width, stream);
        } else {
          dispatch<at::Half, at::Half>(x, output, global, max, rows, width, stream);
        }
      })
      AT_DISPATCH_CASE(at::kBFloat16, [&] {
        if (dtype == at::kFloat) {
          dispatch<at::BFloat16, float>(x, output, global, max, rows, width, stream);
        } else if (dtype == at::kDouble) {
          dispatch<at::BFloat16, double>(x, output, global, max, rows, width, stream);
        } else {
          dispatch<at::BFloat16, at::BFloat16>(x, output, global, max, rows, width, stream);
        }
      })
      AT_DISPATCH_CASE(at::kFloat, [&] {
        if (dtype == at::kDouble) {
          dispatch<float, double>(x, output, global, max, rows, width, stream);
        } else {
          dispatch<float, float>(x, output, global, max, rows, width, stream);
        }
      }));
  return output;
}

at::Tensor feature_norm(const at::Tensor& x, bool keepdim, double order, at::ScalarType dtype) {
  const auto input_dtype = x.scalar_type();
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) > 0 && x.size(1) > 0 && !x.is_neg(),
              "feature_norm expects a nonempty real CUDA/ROCm matrix");
  TORCH_CHECK(x.stride(1) == 1 && x.stride(0) >= x.size(1),
              "feature_norm expects contiguous feature-major columns");
  TORCH_CHECK(input_dtype == at::kHalf || input_dtype == at::kBFloat16 ||
                  input_dtype == at::kFloat,
              "feature_norm expects FP16, BF16 or FP32 input");
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kDouble,
              "feature_norm expects a float32 or float64 output dtype");
  TORCH_CHECK(x.size(0) <= INT32_MAX && x.size(1) <= INT32_MAX,
              "feature_norm expects dimensions in the supported size range");
  int mode = 5;
  double p = 0.0;
  if (order == 0.0) {
    mode = 4;
  } else if (order == 1.0) {
    mode = 1;
  } else if (order == 2.0) {
    mode = 0;
  } else if (std::isinf(order)) {
    mode = order > 0 ? 2 : 3;
  } else {
    p = order;
  }
  const c10::cuda::CUDAGuard guard(x.device());
  std::vector<int64_t> shape{x.size(1)};
  if (keepdim) {
    shape = {1, x.size(1)};
  }
  auto output = at::empty(shape, x.options().dtype(dtype));
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_SWITCH(input_dtype, "feature_norm",
      AT_DISPATCH_CASE(at::kHalf, [&] {
        if (dtype == at::kFloat) {
          dispatch_feature_norm<at::Half, float, float>(x, output, mode, p, stream);
        } else {
          dispatch_feature_norm<at::Half, double, double>(x, output, mode, p, stream);
        }
      })
      AT_DISPATCH_CASE(at::kBFloat16, [&] {
        if (dtype == at::kFloat) {
          dispatch_feature_norm<at::BFloat16, float, float>(x, output, mode, p, stream);
        } else {
          dispatch_feature_norm<at::BFloat16, double, double>(x, output, mode, p, stream);
        }
      })
      AT_DISPATCH_CASE(at::kFloat, [&] {
        if (dtype == at::kFloat) {
          dispatch_feature_norm<float, float, float>(x, output, mode, p, stream);
        } else {
          dispatch_feature_norm<float, double, double>(x, output, mode, p, stream);
        }
      }));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

template <typename T, int RowsPerBlock, int Threads>
void launch_column_norm(const T* input, double* output, int rows, int width,
                        int64_t column_stride, cudaStream_t stream) {
  cutlass_range_safe_column_major_norm<T, RowsPerBlock, Threads>
      <<<1 + (rows - 1) / RowsPerBlock, Threads, 0, stream>>>(
          input, output, rows, width, column_stride, nullptr, 0);
}

template <typename T>
void launch_range_safe_rows(const at::Tensor& x, at::Tensor& out, cudaStream_t stream) {
  const int width = x.size(1);
  const int rows = x.size(0);
  const int64_t row_stride = x.stride(0);
  const int64_t column_stride = x.stride(1);
  const T* input = x.const_data_ptr<T>();
  double* output = out.data_ptr<double>();
  const bool aligned = column_stride == 1 && row_stride % kVector == 0 && width % kVector == 0 &&
      reinterpret_cast<uintptr_t>(input) % alignof(Vector<T>) == 0;

  if (row_stride == 1 && column_stride >= rows) {
    // Short transposed rows need coalesced loads even when their width is
    // below the projection-size thresholds.
    if (rows >= 512 && width >= 256 && width < 512) {
      launch_column_norm<T, 8, kThreads>(input, output, rows, width, column_stride, stream);
      return;
    }
#ifdef USE_ROCM
    const int split_width = rows < 512 ? 5120 : 6144;
    const bool split_rows = rows >= 16 && rows <= 1024;
    const bool wide_direct = rows >= 2048 && width >= 4096 && width <= 8192;
    const bool direct = (rows >= 128 && width >= 2048 && rows < 512) ||
                        (rows >= 512 && rows < 2048 && width >= 2048 && width <= 8192);
#else
    const bool blackwell = at::cuda::getDeviceProperties(x.get_device())->major == 12;
    const int split_width = rows < 64 ? 12288 : rows < 256 ? (blackwell ? 8192 : 10240) :
                            rows < 512 ? 8192 : 6144;
    const bool split_rows = blackwell ? rows >= 16 && rows <= 4096 : rows >= 64 && rows < 1536;
    const bool wide_direct = rows >= 1024 && width >= 512;
    const bool direct = (rows >= 64 && width >= 4096) || (rows >= 128 && width >= 2048) ||
                        (rows >= 256 && width >= 1024) || (rows >= 768 && width >= 512);
#endif
    if (split_rows && width >= split_width && width <= 16384) {
      if (rows < 512) {
        launch_split_norm<T, 8, 512>(x, out, rows, width, column_stride, stream);
      } else {
        launch_split_norm<T, 16, 1024>(x, out, rows, width, column_stride, stream);
      }
      return;
    }
    if (rows <= 4096 && width <= 16384 && wide_direct) {
      launch_column_norm<T, 16, 256>(input, output, rows, width, column_stride, stream);
      return;
    }
    if (rows <= 4096 && width <= 16384 && direct) {
#ifdef USE_ROCM
      const bool four_rows = rows < 512;
#else
      const bool four_rows = rows < (blackwell ? 512 : 256);
#endif
      if (four_rows) {
        launch_column_norm<T, 4, 256>(input, output, rows, width, column_stride, stream);
      } else {
        launch_column_norm<T, 8, 256>(input, output, rows, width, column_stride, stream);
      }
      return;
    }
#ifdef USE_ROCM
    const bool coalesced = rows >= 384 && width >= 384;
#else
    const bool coalesced = (rows >= 64 && width >= 4096) || (rows >= 128 && width >= 2048) ||
                           (rows >= 256 && width >= 1024) || (rows >= 1024 && width >= 384);
#endif
    if (coalesced) {
      if (rows >= 1024) {
        launch_column_norm<T, 8, kThreads>(input, output, rows, width, column_stride, stream);
      } else {
        launch_column_norm<T, 4, kThreads>(input, output, rows, width, column_stride, stream);
      }
      return;
    }
  }
  if (aligned) {
    cutlass_range_safe_row_norm<T, true><<<rows, kThreads, 0, stream>>>(input, output, width, row_stride, column_stride);
  } else {
    cutlass_range_safe_row_norm<T, false><<<rows, kThreads, 0, stream>>>(input, output, width, row_stride, column_stride);
  }
}

at::Tensor range_safe_vector_norm_rows(const at::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) > 0 && x.size(0) <= INT32_MAX &&
                  x.size(1) > 0 && x.size(1) <= INT32_MAX && !x.is_neg(),
              "range_safe_vector_norm_rows expects a nonempty real CUDA/ROCm matrix");
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto out = at::empty({x.size(0)}, x.options().dtype(at::kDouble));
  AT_DISPATCH_SWITCH(x.scalar_type(), "range_safe_vector_norm_rows",
      AT_DISPATCH_CASE(at::kFloat, [&] { launch_range_safe_rows<scalar_t>(x, out, stream); })
      AT_DISPATCH_CASE(at::kBFloat16, [&] { launch_range_safe_rows<scalar_t>(x, out, stream); }));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module, pybind11::mod_gil_not_used()) {
  module.def("vector_norm", &vector_norm);
  module.def("feature_norm", &feature_norm);
  module.def("range_safe_vector_norm_rows", &range_safe_vector_norm_rows);
}
