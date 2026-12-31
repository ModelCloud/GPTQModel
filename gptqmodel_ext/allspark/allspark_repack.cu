#include "allspark_utils.cuh"
#include <torch/all.h>

namespace allspark {

// Rearrange B to facilitate Ampere Tensor Core load data
// reorder B from (K, N) to (N_32align / 4, K * 4)
// K % 16 == 0, N % 16 == 0, N_32align % 32 == 0
//
// ``PACKED_GPTQ`` reads the checkpoint's (K/4, N) int32 words directly: code
// (k, n) is byte (k & 3) of word (k >> 2, n).  The unpacked path reads a
// contiguous (K, N) uint8 code plane.  Both paths share the N32K16 reorder and
// store so their outputs are bit-identical.
template <typename FType, bool PACKED_GPTQ>
__global__ void __launch_bounds__(128)
    cutlass_rearrange_kn_weight_as_n32k16_order_ldg16_kernel(
        const uint8_t* B, const uint32_t* B_packed, const FType* B_scale,
        const FType* B_zero, uint8_t* B_result, FType* B_scale_result,
        FType* B_zero_result, const int K, const int N, const int N_32align,
        const int groups) {
  const int lane_id = threadIdx.x % 32;
  const int warp_id = threadIdx.x / 32;

  if (blockIdx.x != gridDim.x - 1) {
    // Load B
    // per block process 64(k) * 128(n) B elements
    // per warp process 16(k) * 128 B elements
    const int src_row_base_idx =
        blockIdx.x * 64 + warp_id * 16 + ((lane_id % 8) / 2) * 2;
    const int src_col_idx =
        blockIdx.y * 128 + (lane_id / 8) * 32 + (lane_id % 2) * 16;
    uint8_t B_frag[4][16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int src_row_idx = src_row_base_idx + (i / 2) * 8 + (i % 2);
      bool guard = src_row_idx < K && src_col_idx < N;
      if constexpr (PACKED_GPTQ) {
        const int word_row = src_row_idx >> 2;
        const int byte_lane = src_row_idx & 3;
        const uint32_t* src =
            B_packed + static_cast<int64_t>(word_row) * N + src_col_idx;
        // Four 16-byte loads cover the 16 output columns; each uint32 in a
        // load holds the four K codes of one output column.
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
          ldg128_cg_0(w0, w1, w2, w3, src + t * 4, guard);
          const uint32_t words[4] = {w0, w1, w2, w3};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            B_frag[i][t * 4 + j] =
                static_cast<uint8_t>((words[j] >> (8 * byte_lane)) & 0xFFu);
          }
        }
      } else {
        int src_offset = src_row_idx * N + src_col_idx;
        ldg128_cg_0(*reinterpret_cast<uint32_t*>(B_frag[i]),
                    *(reinterpret_cast<uint32_t*>(B_frag[i]) + 1),
                    *(reinterpret_cast<uint32_t*>(B_frag[i]) + 2),
                    *(reinterpret_cast<uint32_t*>(B_frag[i]) + 3), B + src_offset,
                    guard);
      }
    }

    // reorder B
    uint8_t B_reorder_frag[8][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int dst_i = j % 8;
        int dst_j = i + (j / 8) * 4;
        B_reorder_frag[dst_i][dst_j] = B_frag[i][j];
      }
    }

    // Store B
    const int dst_row_base_idx = blockIdx.y * (128 / 4) + (lane_id / 8) * 8;
    const int dst_col_idx =
        blockIdx.x * (64 * 4) + warp_id * 64 + (lane_id % 8) * 8;
    for (int i = 0; i < 8; ++i) {
      int dst_row_idx = dst_row_base_idx + i;
      int dst_offset = dst_row_idx * K * 4 + dst_col_idx;
      bool guard = (dst_row_base_idx < N_32align / 4) && (dst_col_idx < K * 4);
      if (guard) {
        *reinterpret_cast<int2*>(B_result + dst_offset) =
            *reinterpret_cast<int2*>(B_reorder_frag[i]);
      }
    }
  } else {
    // The last K-block also reorders the per-group scale/zero vectors.  A
    // grouped layout is group-major, so group g occupies [g * N_32align,
    // (g + 1) * N_32align).  Per-channel checkpoints use groups == 1.
    int dst_offset =
        blockIdx.y * 128 + warp_id * 32 + (lane_id % 8) * 4 + lane_id / 8;
    if (dst_offset < N_32align) {
      for (int group = 0; group < groups; ++group) {
        FType b_scale_reg, b_zero_reg;
        int src_offset = group * N + blockIdx.y * 128 + threadIdx.x;
        ldg16_cg_0(b_scale_reg, B_scale + src_offset, src_offset < group * N + N);
        if (B_zero != nullptr) {
          ldg16_cg_0(b_zero_reg, B_zero + src_offset,
                     src_offset < group * N + N);
        }
        B_scale_result[group * N_32align + dst_offset] = b_scale_reg;
        if (B_zero != nullptr) {
          B_zero_result[group * N_32align + dst_offset] = b_zero_reg;
        }
      }
    }
  }
}

template <typename FType>
void rearrange_kn_weight_as_n32k16_order_ldg16(
    const uint8_t* B, const uint32_t* B_packed, const FType* B_scale,
    const FType* B_zero, uint8_t* B_result, FType* B_scale_result,
    FType* B_zero_result, const int64_t K, const int64_t N,
    const int64_t N_32align, const int groups, cudaStream_t stream) {
  if (N % 16 != 0 || K % 16 != 0) {
    std::cerr << "Now only support N and K is multiples of 16" << std::endl;
  }
  const int BLOCK = 128;
  int grid_x = (K + 64 - 1) / 64 + 1;
  int grid_y = (N + 128 - 1) / 128;
  dim3 grid(grid_x, grid_y);

  if (B_packed != nullptr) {
    cutlass_rearrange_kn_weight_as_n32k16_order_ldg16_kernel<FType, true>
        <<<grid, BLOCK, 0, stream>>>(B, B_packed, B_scale, B_zero, B_result,
                                     B_scale_result, B_zero_result, K, N,
                                     N_32align, groups);
  } else {
    cutlass_rearrange_kn_weight_as_n32k16_order_ldg16_kernel<FType, false>
        <<<grid, BLOCK, 0, stream>>>(B, B_packed, B_scale, B_zero, B_result,
                                     B_scale_result, B_zero_result, K, N,
                                     N_32align, groups);
  }
}
}  // namespace allspark

namespace {

void check_rearrange_common(
    const torch::Tensor& b_scales, const c10::optional<torch::Tensor>& b_zeros,
    bool has_zp, torch::Tensor& b_qweight_reorder,
    torch::Tensor& b_scales_reorder,
    const c10::optional<torch::Tensor>& b_zeros_reorder, const int64_t K,
    const int64_t N, const int64_t N_32align, const int64_t group_size) {
  TORCH_CHECK(b_scales.device().is_cuda(), "b_scales is not on GPU");
  TORCH_CHECK(b_scales.is_contiguous(), "b_scales is not contiguous");

  TORCH_CHECK(b_qweight_reorder.device().is_cuda(),
              "b_qweight_reorder is not on GPU");
  TORCH_CHECK(b_qweight_reorder.is_contiguous(),
              "b_qweight_reorder is not contiguous");

  TORCH_CHECK(b_scales_reorder.device().is_cuda(),
              "b_scales_reorder is not on GPU");
  TORCH_CHECK(b_scales_reorder.is_contiguous(),
              "b_scales_reorder is not contiguous");

  if (has_zp) {
    TORCH_CHECK(b_zeros.value().device().is_cuda(), "b_zeros is not on GPU");
    TORCH_CHECK(b_zeros.value().is_contiguous(), "b_zeros is not contiguous");

    TORCH_CHECK(b_zeros_reorder.value().device().is_cuda(),
                "b_zeros_reorder is not on GPU");
    TORCH_CHECK(b_zeros_reorder.value().is_contiguous(),
                "b_zeros_reorder is not contiguous");
  }

  TORCH_CHECK(group_size > 0 && K % group_size == 0 &&
                  (group_size == K || group_size % 32 == 0),
              "AllSpark requires group_size to be K or a multiple of 32 "
              "dividing K");
  TORCH_CHECK(K % 16 == 0 && N % 16 == 0 && N_32align % 32 == 0,
              "AllSpark requires K and N to be multiples of 16 and N_32align "
              "a multiple of 32");
}

void launch_rearrange(
    const uint8_t* matB, const uint32_t* matB_packed,
    const torch::Tensor& b_scales, const c10::optional<torch::Tensor>& b_zeros,
    bool has_zp, torch::Tensor& b_qweight_reorder,
    torch::Tensor& b_scales_reorder,
    const c10::optional<torch::Tensor>& b_zeros_reorder, const int64_t K,
    const int64_t N, const int64_t N_32align, const int64_t group_size) {
  const int groups = static_cast<int>(K / group_size);
  const void* b_scale = b_scales.data_ptr();
  const void* b_zero = has_zp ? b_zeros.value().data_ptr() : nullptr;

  uint8_t* matB_reorder =
      reinterpret_cast<uint8_t*>(b_qweight_reorder.data_ptr());
  void* b_scale_reorder = b_scales_reorder.data_ptr();
  void* b_zero_reorder = has_zp ? b_zeros_reorder.value().data_ptr() : nullptr;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (b_scales.dtype() == at::ScalarType::Half) {
    allspark::rearrange_kn_weight_as_n32k16_order_ldg16<__half>(
        matB, matB_packed, reinterpret_cast<const __half*>(b_scale),
        reinterpret_cast<const __half*>(b_zero), matB_reorder,
        reinterpret_cast<__half*>(b_scale_reorder),
        reinterpret_cast<__half*>(b_zero_reorder), K, N, N_32align, groups,
        stream);
  } else if (b_scales.dtype() == at::ScalarType::BFloat16) {
    allspark::rearrange_kn_weight_as_n32k16_order_ldg16<__nv_bfloat16>(
        matB, matB_packed, reinterpret_cast<const __nv_bfloat16*>(b_scale),
        reinterpret_cast<const __nv_bfloat16*>(b_zero), matB_reorder,
        reinterpret_cast<__nv_bfloat16*>(b_scale_reorder),
        reinterpret_cast<__nv_bfloat16*>(b_zero_reorder), K, N, N_32align,
        groups, stream);
  } else {
    TORCH_CHECK(false, "AllSpark scales must be float16 or bfloat16");
  }
}

}  // namespace

void rearrange_kn_weight_as_n32k16_order(
    torch::Tensor const& b_qweight, torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& b_zeros, bool has_zp,
    torch::Tensor& b_qweight_reorder, torch::Tensor& b_scales_reorder,
    c10::optional<torch::Tensor> const& b_zeros_reorder, const int64_t K,
    const int64_t N, const int64_t N_32align, const int64_t group_size) {
  TORCH_CHECK(b_qweight.device().is_cuda(), "b_qweight is not on GPU");
  TORCH_CHECK(b_qweight.is_contiguous(), "b_qweight is not contiguous");
  check_rearrange_common(b_scales, b_zeros, has_zp, b_qweight_reorder,
                         b_scales_reorder, b_zeros_reorder, K, N, N_32align,
                         group_size);
  launch_rearrange(
      reinterpret_cast<const uint8_t*>(b_qweight.data_ptr()), nullptr, b_scales,
      b_zeros, has_zp, b_qweight_reorder, b_scales_reorder, b_zeros_reorder, K,
      N, N_32align, group_size);
}

void rearrange_gptq_packed_weight_as_n32k16_order(
    torch::Tensor const& b_qweight_packed, torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& b_zeros, bool has_zp,
    torch::Tensor& b_qweight_reorder, torch::Tensor& b_scales_reorder,
    c10::optional<torch::Tensor> const& b_zeros_reorder, const int64_t K,
    const int64_t N, const int64_t N_32align, const int64_t group_size) {
  TORCH_CHECK(b_qweight_packed.device().is_cuda(),
              "b_qweight_packed is not on GPU");
  TORCH_CHECK(b_qweight_packed.is_contiguous(),
              "b_qweight_packed is not contiguous");
  TORCH_CHECK(b_qweight_packed.scalar_type() == at::ScalarType::Int,
              "b_qweight_packed must be int32");
  TORCH_CHECK(K % 4 == 0 && b_qweight_packed.numel() == (K / 4) * N,
              "b_qweight_packed must hold (K/4, N) int32 words");
  check_rearrange_common(b_scales, b_zeros, has_zp, b_qweight_reorder,
                         b_scales_reorder, b_zeros_reorder, K, N, N_32align,
                         group_size);
  launch_rearrange(
      nullptr, reinterpret_cast<const uint32_t*>(b_qweight_packed.data_ptr()),
      b_scales, b_zeros, has_zp, b_qweight_reorder, b_scales_reorder,
      b_zeros_reorder, K, N, N_32align, group_size);
}
