#include "allspark_utils.cuh"
#include <algorithm>
#include <cstdint>
#include <torch/all.h>
#include <cublas_v2.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800

torch::Tensor allspark_w8a16_gemm(
    torch::Tensor const& a, torch::Tensor const& b_qweight,
    torch::Tensor const& b_scales, c10::optional<torch::Tensor> const& b_qzeros,
    int64_t n, int64_t group_size, int64_t sm_count, int64_t sm_version,
    int64_t CUBLAS_M_THRESHOLD, bool has_zp, bool n32k16_reorder,
    c10::optional<torch::Tensor> const& bias,
    c10::optional<int64_t> const& max_scratch_bytes) {
  TORCH_CHECK_NOT_IMPLEMENTED(
      false, "allspark_w8a16_gemm(..) requires CUDA_ARCH >= 8.0");
  return torch::empty({1, 1});
}

#else
namespace allspark {
/*
 * GemmTile manage data movement from Global Memory to Shared Memory
 * requiring N % 8 == 0， K % 16 == 0 by loading uint
 * BN is obtained by padding the original N to a multiple of 32
 * weight B is rearranged as N32K16 order,
 * i.e. a initial data block of size 32(n)x16(k) is reordered as n8k4n4k4，
 * in order to put data loaded by the same thread of 32x16 data block together
 * continuously (see
 * https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k16-with-floating-point-type)
 */
template <typename FType, typename QType, int Mtile, int Ntile, int NStage,
          int BLOCK>
struct GmemTile_W8A16_PerC_MtilexNtilex32_multistage_SM8x_SplitK {
  // element num loaded by a LDG inst.
  static constexpr int LDG_ELEMENT_CNT_A = 8;
  static constexpr int LDG_ELEMENT_CNT_B = 16;
  static constexpr int WARP_SIZE = 32;
  static constexpr int M_SIZE_ONE_LOAD = (BLOCK * LDG_ELEMENT_CNT_A) / 32;
  static constexpr int N_SIZE_ONE_LOAD = (BLOCK * LDG_ELEMENT_CNT_B) / 32;

  __device__ GmemTile_W8A16_PerC_MtilexNtilex32_multistage_SM8x_SplitK(
      const SM8x_GEMM_W8A16_Splitk_Params<FType, QType>& k_params,
      const uint32_t& A_smem_addr, const uint32_t& BQ_smem_addr,
      const uint32_t& A_stage_stride, const uint32_t& BQ_stage_stride)
      : params(k_params),
        A_smem_base_addr(A_smem_addr),
        BQ_smem_base_addr(BQ_smem_addr),
        A_smem_stage_stride(A_stage_stride),
        BQ_smem_stage_stride(BQ_stage_stride) {
    this_block_A_base_ptr =
        params.A_ptr + int64_t(blockIdx.x) * Mtile * params.K +
        int64_t(blockIdx.z) * params.SplitK;
    // here B is rearranged as N32K16 order, i.e. 4 continuous N-direction
    // 8(N)x16(K) size data blocks are packed together
    this_block_B_base_ptr =
        params.B_ptr + int64_t(blockIdx.y) * Ntile * params.K +
        int64_t(blockIdx.z) * params.SplitK * 4;

    const int lane_id = threadIdx.x % WARP_SIZE;

    // For matrix A, a block load/store Mtile(row) x 32(col) elements in
    // multiple iters, 8x4 warp load/store 8(row) x 32(col) elements per iter
    const int Aldg_row_base_idx = threadIdx.x / 4;
    Aldg_col_idx = (threadIdx.x % 4) * LDG_ELEMENT_CNT_A;
    const int64_t Aldg_base_offset =
        int64_t(Aldg_row_base_idx) * params.K + Aldg_col_idx;

    // For matrix B, a block load/store elements of (Ntile / 4) row x 128 col
    // elements of N32K16 packing in multiple iters, 4x8 warp load/store 4(row)
    // * 128(col) per iter
    Bldg_col_idx = (threadIdx.x % 8) * LDG_ELEMENT_CNT_B;
    const int Bldg_row_base_idx = threadIdx.x / 8;
    const int64_t Bldg_base_offset =
        int64_t(Bldg_row_base_idx) * params.K * 4 + Bldg_col_idx;

    this_block_A_base_ptr += Aldg_base_offset;
    this_block_B_base_ptr += Bldg_base_offset;

    const int sts_a_base_offset =
        (threadIdx.x / 4) * 32 +
        ((lane_id % 4) ^ ((lane_id / 4) % 4) ^ ((lane_id / 4) / 4)) *
            LDG_ELEMENT_CNT_A;
    const int sts_bq_base_offset =
        Bldg_row_base_idx * 32 * 4 +
        ((threadIdx.x % 8) ^ (((threadIdx.x / 8) % 2) * 4)) * LDG_ELEMENT_CNT_B;

    A_smem_base_addr += sts_a_base_offset * sizeof(FType);
    BQ_smem_base_addr += sts_bq_base_offset * sizeof(uint8_t);

    A_ldg_guard = 0;
    B_ldg_guard = 0;
  #pragma unroll
    for (int i = 0; i < (Mtile + M_SIZE_ONE_LOAD - 1) / M_SIZE_ONE_LOAD; ++i) {
      int m_idx = blockIdx.x * Mtile + Aldg_row_base_idx + i * M_SIZE_ONE_LOAD;
      if (m_idx < params.M) {
        A_ldg_guard |= (1u << i);
      }
    }

    const int N_padded = (params.N + 31) / 32 * 32;
  #pragma unroll
    for (int i = 0; i < (Ntile + N_SIZE_ONE_LOAD - 1) / N_SIZE_ONE_LOAD; ++i) {
      int n_idx = blockIdx.y * Ntile + (Bldg_row_base_idx / 8) * 32 +
                  i * N_SIZE_ONE_LOAD;
      if (n_idx < N_padded) {
        B_ldg_guard |= (1u << i);
      }
    }
  }

  __device__ void ldgsts_first_ktiles(const int& first_k_tile,
                                      const int& k_tiles) {
    // load first k_tile
    // load A
    const int A_src_size = Aldg_col_idx < first_k_tile ? 16 : 0;
  #pragma unroll
    for (int i = 0; i < (Mtile + M_SIZE_ONE_LOAD - 1) / M_SIZE_ONE_LOAD; ++i) {
      cp_async<16>(
          A_smem_base_addr + (i * M_SIZE_ONE_LOAD * 32) * sizeof(FType),
          this_block_A_base_ptr + i * M_SIZE_ONE_LOAD * params.K, A_src_size,
          (A_ldg_guard & (1u << i)) != 0);
    }

    // load B
    const int B_src_size = (Bldg_col_idx / 4) < first_k_tile ? 16 : 0;
  #pragma unroll
    for (int i = 0; i < (Ntile + N_SIZE_ONE_LOAD - 1) / N_SIZE_ONE_LOAD; ++i) {
      cp_async<16>(
          BQ_smem_base_addr + (i * N_SIZE_ONE_LOAD * 32) * sizeof(uint8_t),
          this_block_B_base_ptr + i * N_SIZE_ONE_LOAD * params.K, B_src_size,
          (B_ldg_guard & (1u << i)) != 0);
    }

    cp_async_commit_group();
    this_block_A_base_ptr += first_k_tile;
    this_block_B_base_ptr += (first_k_tile * 4);

    // load second to (N-stage - 1) k_tiles
    for (int stage_idx = 1; stage_idx < NStage - 1; ++stage_idx) {
      if (stage_idx < k_tiles) {
  #pragma unroll
        for (int i = 0; i < (Mtile + M_SIZE_ONE_LOAD - 1) / M_SIZE_ONE_LOAD;
             ++i) {
          cp_async<16>(A_smem_base_addr + stage_idx * A_smem_stage_stride +
                           (i * M_SIZE_ONE_LOAD * 32) * sizeof(FType),
                       this_block_A_base_ptr + i * M_SIZE_ONE_LOAD * params.K,
                       16, (A_ldg_guard & (1u << i)) != 0);
        }

  #pragma unroll
        for (int i = 0; i < (Ntile + N_SIZE_ONE_LOAD - 1) / N_SIZE_ONE_LOAD;
             ++i) {
          cp_async<16>(BQ_smem_base_addr + stage_idx * BQ_smem_stage_stride +
                           (i * N_SIZE_ONE_LOAD * 32) * sizeof(uint8_t),
                       this_block_B_base_ptr + i * N_SIZE_ONE_LOAD * params.K,
                       16, (B_ldg_guard & (1u << i)) != 0);
        }

        this_block_A_base_ptr += 32;
        this_block_B_base_ptr += (32 * 4);
      }
      cp_async_commit_group();
    }
  }

  __device__ void ldgsts(const int& sts_stage_idx) {
    const int a_stage_offset = sts_stage_idx * A_smem_stage_stride;
    const int bq_stage_offset = sts_stage_idx * BQ_smem_stage_stride;
  #pragma unroll
    for (int i = 0; i < (Mtile + M_SIZE_ONE_LOAD - 1) / M_SIZE_ONE_LOAD; ++i) {
      cp_async<16>(A_smem_base_addr + a_stage_offset +
                       (i * M_SIZE_ONE_LOAD * 32) * sizeof(FType),
                   this_block_A_base_ptr + i * M_SIZE_ONE_LOAD * params.K, 16,
                   (A_ldg_guard & (1u << i)) != 0);
    }

  #pragma unroll
    for (int i = 0; i < (Ntile + N_SIZE_ONE_LOAD - 1) / N_SIZE_ONE_LOAD; ++i) {
      cp_async<16>(BQ_smem_base_addr + bq_stage_offset +
                       (i * N_SIZE_ONE_LOAD * 32) * sizeof(uint8_t),
                   this_block_B_base_ptr + i * N_SIZE_ONE_LOAD * params.K, 16,
                   (B_ldg_guard & (1u << i)) != 0);
    }

    cp_async_commit_group();
    this_block_A_base_ptr += 32;
    this_block_B_base_ptr += (32 * 4);
  }

  const FType* this_block_A_base_ptr = nullptr;
  const QType* this_block_B_base_ptr = nullptr;

  int Aldg_col_idx;
  int Bldg_col_idx;

  uint32_t A_ldg_guard;
  uint32_t B_ldg_guard;

  uint32_t A_smem_base_addr, BQ_smem_base_addr;
  const uint32_t A_smem_stage_stride, BQ_smem_stage_stride;

  const SM8x_GEMM_W8A16_Splitk_Params<FType, QType>& params;
};

/*
 * requiring N % 8 == 0
 */
template <typename FType, typename QType, int Mtile, int Ntile, int BLOCK,
          bool EnableFuse, bool has_zp>
struct ComputeTile_W8A16_PerC_MtilexNtilex32_multistage_SM8x_SplitK {
  static constexpr int WARP_SIZE = 32;
  static constexpr int WARP_CNT = BLOCK / WARP_SIZE;
  static constexpr int WARP_NTILE = Ntile / WARP_CNT;
  static constexpr int WARP_NITER = WARP_NTILE / 8;  // hmma16816
  static_assert(WARP_NTILE == 32 or WARP_NTILE == 64,
                "now only support WARP_NTILE = 32 or 64!");

  __device__ ComputeTile_W8A16_PerC_MtilexNtilex32_multistage_SM8x_SplitK(
      const SM8x_GEMM_W8A16_Splitk_Params<FType, QType>& k_params,
      const uint32_t& A_smem_addr, const uint32_t& BQ_smem_addr,
      const uint32_t& A_stage_stride, const uint32_t& BQ_stage_stride)
      : params(k_params),
        A_smem_base_addr(A_smem_addr),
        BQ_smem_base_addr(BQ_smem_addr),
        A_smem_stage_stride(A_stage_stride),
        BQ_smem_stage_stride(BQ_stage_stride) {
    warp_id = threadIdx.x / WARP_SIZE;
    lane_id = threadIdx.x % WARP_SIZE;

    load_a_base_offset[0] =
        (lane_id % 16) * 32 +
        ((lane_id / 16) ^ (lane_id % 4) ^ ((lane_id / 4) % 2)) * 8;
    load_a_base_offset[1] =
        (lane_id % 16) * 32 +
        ((lane_id / 16 + 2) ^ (lane_id % 4) ^ ((lane_id / 4) % 2)) * 8;

    load_b_base_offset[0] =
        (lane_id / 4 + warp_id * (WARP_NTILE / 4)) * 32 * 4 +
        (lane_id % 4) * 16 + ((lane_id / 4) % 2) * 16 * 4;
    load_b_base_offset[1] =
        (lane_id / 4 + warp_id * (WARP_NTILE / 4)) * 32 * 4 +
        (lane_id % 4) * 16 + (((lane_id / 4) % 2) ^ 1) * 16 * 4;

    sts_c_base_offset = warp_id * Mtile * WARP_NTILE +
                        (lane_id / 4) * WARP_NTILE + (lane_id % 4) * 2;

    if (EnableFuse) {
      this_block_C_base_ptr =
          params.C_ptr + int64_t(blockIdx.x) * Mtile * params.N +
          int64_t(blockIdx.y) * Ntile;
    }
    int store_thds_in_row = WARP_NTILE / 8;
    store_c_row_base_idx = lane_id / store_thds_in_row;
    store_c_col_idx = warp_id * WARP_NTILE + (lane_id % store_thds_in_row) * 8;
    store_c_base_offset = store_c_row_base_idx * params.N + store_c_col_idx;

  #pragma unroll
    for (int i = 0; i < Mtile / 16; ++i) {
  #pragma unroll
      for (int j = 0; j < WARP_NITER; ++j) {
  #pragma unroll
        for (int k = 0; k < 4; ++k) {
          C_frag[i][j][k] = 0.f;
        }
      }
    }
    params_n_idx =
        blockIdx.y * Ntile + warp_id * WARP_NTILE + (lane_id / 4) * 4;
  }

  __device__ void lds(const int& smem_stage_idx, const int& reg_buf_idx,
                      const int& k_phase_idx, const int& group_idx) {
    // A K group spans one or more 32-K tiles; reload its metadata only when
    // the pipeline crosses a group boundary rather than on every half tile.
    if (group_idx != loaded_group) {
      ldg_params(group_idx);
      loaded_group = group_idx;
    }
    uint32_t A_smem_addr =
        A_smem_base_addr + A_smem_stage_stride * smem_stage_idx;
    uint32_t B_smem_addr =
        BQ_smem_base_addr + BQ_smem_stage_stride * smem_stage_idx;

  #pragma unroll
    for (int i = 0; i < Mtile / 16; ++i) {
      ldsm_4(A_frag[reg_buf_idx][i][0], A_frag[reg_buf_idx][i][1],
             A_frag[reg_buf_idx][i][2], A_frag[reg_buf_idx][i][3],
             A_smem_addr + (load_a_base_offset[k_phase_idx] + i * 16 * 32) *
                               sizeof(FType));
    }
  #pragma unroll
    for (int i = 0; i < WARP_NTILE / 32; ++i) {
      lds128(BQ_frag[reg_buf_idx][4 * i + 0], BQ_frag[reg_buf_idx][4 * i + 1],
             BQ_frag[reg_buf_idx][4 * i + 2], BQ_frag[reg_buf_idx][4 * i + 3],
             B_smem_addr + (load_b_base_offset[k_phase_idx] + i * 32 * 32) *
                               sizeof(uint8_t));
    }

  // dequant B
  #pragma unroll
    for (int i = 0; i < WARP_NITER / 2; ++i) {
      cvt_8bx4_to_16bx4_bias128(BQ_frag[reg_buf_idx][2 * i],
                                BF_frag[reg_buf_idx][2 * i]);
      if (has_zp) {
        BF_frag[reg_buf_idx][2 * i][0] =
            __hsub2(BF_frag[reg_buf_idx][2 * i][0], num2num2(B_zero[i].x));
        BF_frag[reg_buf_idx][2 * i][1] =
            __hsub2(BF_frag[reg_buf_idx][2 * i][1], num2num2(B_zero[i].x));
      }

      BF_frag[reg_buf_idx][2 * i][0] =
          __hmul2(BF_frag[reg_buf_idx][2 * i][0], num2num2(B_scale[i].x));
      BF_frag[reg_buf_idx][2 * i][1] =
          __hmul2(BF_frag[reg_buf_idx][2 * i][1], num2num2(B_scale[i].x));

      cvt_8bx4_to_16bx4_bias128(BQ_frag[reg_buf_idx][2 * i + 1],
                                BF_frag[reg_buf_idx][2 * i + 1]);
      if (has_zp) {
        BF_frag[reg_buf_idx][2 * i + 1][0] =
            __hsub2(BF_frag[reg_buf_idx][2 * i + 1][0], num2num2(B_zero[i].y));
        BF_frag[reg_buf_idx][2 * i + 1][1] =
            __hsub2(BF_frag[reg_buf_idx][2 * i + 1][1], num2num2(B_zero[i].y));
      }

      BF_frag[reg_buf_idx][2 * i + 1][0] =
          __hmul2(BF_frag[reg_buf_idx][2 * i + 1][0], num2num2(B_scale[i].y));
      BF_frag[reg_buf_idx][2 * i + 1][1] =
          __hmul2(BF_frag[reg_buf_idx][2 * i + 1][1], num2num2(B_scale[i].y));
    }
  }

  __device__ void ldg_params(int group_idx) {
    const int N_padded = (params.N + 31) / 32 * 32;
    const int group_offset = group_idx * N_padded;
    // load B scale and zero_point for the current K group
  #pragma unroll
    for (int i = 0; i < WARP_NTILE / 32; ++i) {
      ldg64_ca(B_scale[2 * i + 0], B_scale[2 * i + 1],
               params.B_scale_ptr + group_offset + params_n_idx + i * 32,
               (params_n_idx + i * 32) < N_padded);
      if (has_zp) {
        ldg64_ca(B_zero[2 * i + 0], B_zero[2 * i + 1],
                 params.B_zero_ptr + group_offset + params_n_idx + i * 32,
                 (params_n_idx + i * 32) < N_padded);
      }
    }
  }

  __device__ void mma(const int& reg_buf_idx) {
  #pragma unroll
    for (int m_idx = 0; m_idx < Mtile / 16; ++m_idx) {
  #pragma unroll
      for (int n_idx = 0; n_idx < WARP_NITER; ++n_idx) {
        hmma16816_f32<FType>(
            C_frag[m_idx][n_idx], A_frag[reg_buf_idx][m_idx],
            reinterpret_cast<uint32_t(&)[2]>(BF_frag[reg_buf_idx][n_idx]));
      }
    }
  }

  __device__ void fused_splitk_reduce() {
    // need splitk-reduce if enable splitk
    if (gridDim.z > 1) {
      // The padded M*N product can exceed 2^31 elements; every C_tmp/red_count
      // index has to stay 64-bit or the last tiles wrap.
      int64_t blk_red_idx =
          int64_t(blockIdx.x) * int64_t(gridDim.y) + int64_t(blockIdx.y);
      // Wait for all previous blocks in the splitk direction to accumulate the
      // results into C_tmp
      if (threadIdx.x == 0) {
        uint32_t* red_count_ptr = params.red_count_ptr + blk_red_idx;
        uint32_t count;
        do {
          // make sure the ld.cg inside the do-wile loop
          __threadfence_block();
          asm volatile("ld.global.cg.b32 %0, [%1];"
                       : "=r"(count)
                       : "l"(red_count_ptr));
        } while (count != blockIdx.z);
      }
      __syncthreads();

      int64_t C_tmp_base_offset =
          blk_red_idx * Mtile * Ntile + int64_t(threadIdx.x) * 4;
      if (blockIdx.z != 0) {
        // expecting that temporary register here reuses the previous A&B frag
        // register
        float temp_frag[Mtile / 16][WARP_NITER][4];
  #pragma unroll
        for (int m_idx = 0; m_idx < Mtile / 16; ++m_idx) {
  #pragma unroll
          for (int n_idx = 0; n_idx < WARP_NITER; ++n_idx) {
            int64_t offset =
                C_tmp_base_offset + (m_idx * WARP_NITER + n_idx) * BLOCK * 4;
            *reinterpret_cast<int4*>(temp_frag[m_idx][n_idx]) =
                *reinterpret_cast<int4*>(params.C_tmp_ptr + offset);
          }
        }
  #pragma unroll
        for (int m_idx = 0; m_idx < Mtile / 16; ++m_idx) {
  #pragma unroll
          for (int n_idx = 0; n_idx < WARP_NITER; ++n_idx) {
  #pragma unroll
            for (int idx = 0; idx < 4; ++idx) {
              C_frag[m_idx][n_idx][idx] += temp_frag[m_idx][n_idx][idx];
            }
          }
        }
      }

      // first splitk - 1 blocks need to write partial results into C_tmp
      if (blockIdx.z != gridDim.z - 1) {
  #pragma unroll
        for (int m_idx = 0; m_idx < Mtile / 16; ++m_idx) {
  #pragma unroll
          for (int n_idx = 0; n_idx < WARP_NITER; ++n_idx) {
            int64_t offset =
                C_tmp_base_offset + (m_idx * WARP_NITER + n_idx) * BLOCK * 4;
            asm volatile(
                "{st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};}\n"
                :
                : "l"(params.C_tmp_ptr + offset), "f"(C_frag[m_idx][n_idx][0]),
                  "f"(C_frag[m_idx][n_idx][1]), "f"(C_frag[m_idx][n_idx][2]),
                  "f"(C_frag[m_idx][n_idx][3]));
          }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
          uint32_t* red_count_ptr = params.red_count_ptr + blk_red_idx;
          atomicInc(red_count_ptr, gridDim.z);
        }
      }
    }
  }

  __device__ void stg(char* smem) {
    if constexpr (!EnableFuse) {
      // Preserve FP32 MMA accumulators until all K slices are reduced. Rounding
      // each slice to BF16 loses information before cancellation in the sum.
      #pragma unroll
      for (int mi = 0; mi < Mtile / 16; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WARP_NITER; ++ni) {
          #pragma unroll
          for (int ri = 0; ri < 4; ++ri) {
            const int row = blockIdx.x * Mtile + mi * 16 + lane_id / 4 + (ri / 2) * 8;
            const int col = blockIdx.y * Ntile + warp_id * WARP_NTILE +
                ni * 8 +
                (lane_id % 4) * 2 + ri % 2;
            if (row < params.M && col < params.N) {
              const int64_t c_split_idx =
                  (int64_t(blockIdx.z) * params.M + row) * params.N + col;
              params.C_split_ptr[c_split_idx] = C_frag[mi][ni][ri];
            }
          }
        }
      }
      return;
    }
    if (EnableFuse) {
      if (blockIdx.z != gridDim.z - 1) return;
    }
    uint32_t* C_sts_ptr =
        reinterpret_cast<uint32_t*>(smem + sts_c_base_offset * sizeof(FType));
    // C_tile sts
  #pragma unroll
    for (int m_idx = 0; m_idx < Mtile / 16; ++m_idx) {
  #pragma unroll
      for (int n_idx = 0; n_idx < WARP_NITER; ++n_idx) {
  #pragma unroll
        for (int k_idx = 0; k_idx < 2; ++k_idx) {
          // Bias joins the FP32 accumulator before its only narrowing cast.
          // Adding it to the stored FType output would round (and overflow)
          // the partial sum first.
          float v_low = C_frag[m_idx][n_idx][k_idx * 2];
          float v_high = C_frag[m_idx][n_idx][k_idx * 2 + 1];
          const int col_base = blockIdx.y * Ntile + warp_id * WARP_NTILE +
              n_idx * 8 + (lane_id % 4) * 2;
          if (params.C_bias_ptr != nullptr) {
            if (col_base < params.N) {
              v_low += params.C_bias_f32
                  ? static_cast<const float*>(params.C_bias_ptr)[col_base]
                  : static_cast<float>(
                        static_cast<const FType*>(params.C_bias_ptr)[col_base]);
            }
            if (col_base + 1 < params.N) {
              v_high += params.C_bias_f32
                  ? static_cast<const float*>(params.C_bias_ptr)[col_base + 1]
                  : static_cast<float>(
                        static_cast<const FType*>(params.C_bias_ptr)[col_base + 1]);
            }
          }
          FType low16 = static_cast<FType>(v_low);
          FType high16 = static_cast<FType>(v_high);
          if constexpr (std::is_same_v<FType, half>) {
            if (!isfinite(v_low) || !isfinite(v_high)) {
              const int row = blockIdx.x * Mtile + m_idx * 16 + lane_id / 4 + k_idx * 8;
              if (row < params.M && col_base < params.N && !isfinite(v_low)) {
                low16 = recover_fp16_decoded_coefficient(
                    v_low, params.A_ptr, params.B_ptr, params.B_scale_ptr, params.B_zero_ptr,
                    params.C_bias_ptr, params.C_bias_f32, row, col_base, params.K,
                    params.GroupSize, params.GroupCnt, ((params.N + 31) / 32) * 32);
              }
              if (row < params.M && col_base + 1 < params.N && !isfinite(v_high)) {
                high16 = recover_fp16_decoded_coefficient(
                    v_high, params.A_ptr, params.B_ptr, params.B_scale_ptr, params.B_zero_ptr,
                    params.C_bias_ptr, params.C_bias_f32, row, col_base + 1, params.K,
                    params.GroupSize, params.GroupCnt, ((params.N + 31) / 32) * 32);
              }
            }
          }
          uint32_t tmp = (reinterpret_cast<uint32_t&>(low16) & 0xffff) |
                         (reinterpret_cast<uint32_t&>(high16) << 16);
          int sts_offset =
              m_idx * 16 * (WARP_NTILE / 2) +
              (((lane_id / (32 / WARP_NITER)) + n_idx) % WARP_NITER) * (8 / 2) +
              k_idx * 8 * (WARP_NTILE / 2);
          C_sts_ptr[sts_offset] = tmp;
        }
      }
    }

    __syncthreads();

    FType* C_base_ptr = this_block_C_base_ptr + store_c_base_offset;
    // C_tile lds and stg
    int m_base_idx = store_c_row_base_idx + blockIdx.x * Mtile;
    bool n_guard = (store_c_col_idx + blockIdx.y * Ntile) < params.N;
    if (WARP_NTILE == 32) {
      int lds_c_base_offset = warp_id * Mtile * WARP_NTILE +
                              (lane_id / 4) * WARP_NTILE +
                              ((lane_id % 4 + lane_id / 8) % 4) * 8;
      uint4* C_lds_ptr =
          reinterpret_cast<uint4*>(smem + lds_c_base_offset * sizeof(FType));
  #pragma unroll
      for (int i = 0; i < (Mtile / 16) * (WARP_NITER / 2); ++i) {
        uint4 stg_reg = C_lds_ptr[i * 8 * 4];
        stg128(stg_reg.x, stg_reg.y, stg_reg.z, stg_reg.w,
               C_base_ptr + i * 8 * params.N,
               (m_base_idx + i * 8) < params.M && n_guard);
      }
    } else if (WARP_NTILE == 64) {
      int lds_c_base_offset =
          warp_id * Mtile * WARP_NTILE + (lane_id / 8) * WARP_NTILE;
  #pragma unroll
      for (int i = 0; i < (Mtile / 16) * (WARP_NITER / 2); ++i) {
        int lds_c_offset = lds_c_base_offset + i * 4 * WARP_NTILE +
                           ((lane_id % 8 + lane_id / 8 + (i % 2) * 4) % 8) * 8;
        uint4 stg_reg =
            *reinterpret_cast<uint4*>(smem + lds_c_offset * sizeof(FType));
        stg128(stg_reg.x, stg_reg.y, stg_reg.z, stg_reg.w,
               C_base_ptr + i * 4 * params.N,
               (m_base_idx + i * 4) < params.M && n_guard);
      }
    }
  }

  const SM8x_GEMM_W8A16_Splitk_Params<FType, QType>& params;

  int load_a_base_offset[2];
  int load_b_base_offset[2];
  int sts_c_base_offset;

  int store_c_base_offset;

  int store_c_row_base_idx, store_c_col_idx;
  FType* this_block_C_base_ptr = nullptr;

  int params_n_idx;
  int loaded_group = -1;
  const uint32_t A_smem_base_addr, BQ_smem_base_addr;
  const uint32_t A_smem_stage_stride, BQ_smem_stage_stride;

  int lane_id;
  int warp_id;
  // first 2 denotes double buffer, second dim denotes M direction
  uint32_t A_frag[2][Mtile / 16][4];

  typename HalfType<FType>::T2 B_scale[WARP_NITER / 2];
  typename HalfType<FType>::T2 B_zero[WARP_NITER / 2];
  uint32_t BQ_frag[2][WARP_NITER];
  // first 2 denotes double buffer, second dim denotes N direction, last 2
  // denotes K direction
  typename HalfType<FType>::T2 BF_frag[2][WARP_NITER][2];
  // first dim denotes M direction, second dim denotes N direction
  float C_frag[Mtile / 16][WARP_NITER][4];
};

/*
 *  @brief W8A16 Perchannel Quantization GEMM,
 *         requires N % 8 == 0, K % 16 == 0
 *         accumulator precision: FP32
 *  @tparam FType: DataType for A, B_scale, B_zero, and C, supports half or
 * nv_bfloat16
 *  @tparam QType: DataType for B, support uint8(bias128)
 *  @tparam Mtile: M-dimensional size of the gemm block tile, supports 16, 32,
 * 48 or 64
 *  @tparam Ntile: N-dimensional size of the gemm block tile, supports 128 or
 * 256
 *  @tparam NStage: Num of stages for async copy
 *  @tparam BLOCK: BLOCK size
 *  @tparam EnableFuse: If true, use fused splitk-reduce, otherwise use
 * non-fused splitk-reduce
 *  @tparam has_zp: whether to use zero_point
 *
 *  @fparam params struct consists of following parameters:
 *      @param A_ptr: Matrix A value ptr, A = (M, K)
 *      @param B_ptr: Matrix B value ptr, B = (N32_align, K) (N32K16 special
 * format), N32_align = (N + 32 - 1) / 32 * 32
 *      @param B_scale_ptr: B_scale value ptr, B_scale = (N32_align,) (N32K16
 * special format)
 *      @param B_zero_ptr: B_zero value ptr, B_zero = (N32_align,) (N32K16
 * special format)
 *      @param C_ptr: Matrix C value ptr, C = (M, N)
 *      @param M: dimnesion m
 *      @param N: dimnesion n
 *      @param K: dimnesion k
 *      @param SplitK: split size along K-dimension
 *      @param C_split_ptr: Matrix C_split value ptr, used only in non-fused
 * splitk-reduce
 *      @param C_tmp_ptr: Matrix C_tmp value ptr, used only in fused
 * splitk-reduce
 *      @param red_count_ptr: 1-D red_count value ptr, used only in fused
 * splitk-reduce
 */
template <typename FType, typename QType, int Mtile, int Ntile, int NStage,
          int BLOCK, bool EnableFuse, bool has_zp>
__global__ void __launch_bounds__(BLOCK)
    cutlass_ampere_hgemm_W8A16_perc_f16_f16_MtilexNtilex32_hmma16816_multistage_AN_BTN32K16_CN_splitk_kernel(
        const SM8x_GEMM_W8A16_Splitk_Params<FType, QType> params) {
  // A smem size = 64 * 32 * 2B/elem * 4(stage) = 16KB
  // B smem size = 128 * 32 * 1B/elem * 4(stage) = 16KB
  constexpr int smem_size_one_stage = Mtile * 32 * 2 + Ntile * 32;
  __shared__ char smem[NStage * smem_size_one_stage];
  char* A_smem = smem;
  char* BQ_smem = smem + Mtile * 32 * 2 * NStage;

  uint32_t A_smem_addr = smem_u32addr(A_smem);
  uint32_t BQ_smem_addr = smem_u32addr(BQ_smem);
  uint32_t A_smem_stage_stride = Mtile * 32 * 2;
  uint32_t BQ_smem_stage_stride = Ntile * 32;

  // initialize the data move process from GM to SMEM for this block
  GmemTile_W8A16_PerC_MtilexNtilex32_multistage_SM8x_SplitK<
      FType, QType, Mtile, Ntile, NStage, BLOCK>
      gmem_tile(params, A_smem_addr, BQ_smem_addr, A_smem_stage_stride,
                BQ_smem_stage_stride);

  int sts_stage_idx = 0;
  int lds_stage_idx = 0;

  int tb_k_slice = blockIdx.z * params.SplitK + params.SplitK <= params.K
                       ? params.SplitK
                       : params.K - blockIdx.z * params.SplitK;
  int k_tiles = (tb_k_slice + 31) / 32;
  int first_k_tile = tb_k_slice - (k_tiles - 1) * 32;

  // load first three tiles to shared memory
  gmem_tile.ldgsts_first_ktiles(first_k_tile, k_tiles);
  sts_stage_idx += (NStage - 2);
  ComputeTile_W8A16_PerC_MtilexNtilex32_multistage_SM8x_SplitK<
      FType, QType, Mtile, Ntile, BLOCK, EnableFuse, has_zp>
      compute_tile(params, A_smem_addr, BQ_smem_addr, A_smem_stage_stride,
                   BQ_smem_stage_stride);
  int group_base_k = blockIdx.z * params.SplitK;
  int group_idx = group_base_k / params.GroupSize;
  cp_asyc_wait_group<NStage - 2>();
  __syncthreads();

  compute_tile.lds(lds_stage_idx, 0, 0, group_idx);
  int reg_buf_idx = 1;

  // main loop
  for (; k_tiles > NStage - 1; --k_tiles) {
    // load next A&B tile
    sts_stage_idx = sts_stage_idx < NStage - 1 ? sts_stage_idx + 1 : 0;
    gmem_tile.ldgsts(sts_stage_idx);

  #pragma unroll
    for (int k_phase_idx = 0; k_phase_idx < 2; k_phase_idx++) {
      // dequantize next B tile
      if (k_phase_idx == 1) {
        cp_asyc_wait_group<NStage - 2>();
        __syncthreads();
        lds_stage_idx = lds_stage_idx < NStage - 1 ? lds_stage_idx + 1 : 0;
      }

      compute_tile.lds(lds_stage_idx, reg_buf_idx, (k_phase_idx + 1) % 2, group_idx);

      compute_tile.mma(reg_buf_idx ^ 1);
      reg_buf_idx ^= 1;
      if (k_phase_idx == 0) {
        group_base_k += 32;
        group_idx = min(group_base_k / params.GroupSize, params.GroupCnt - 1);
      }
    }
  }

  // last NStage-1 tiles
  for (; k_tiles > 0; --k_tiles) {
    cp_async_commit_group();
  #pragma unroll
    for (int k_phase_idx = 0; k_phase_idx < 2; k_phase_idx++) {
      // dequantize next B tile
      if (k_phase_idx == 1) {
        cp_asyc_wait_group<NStage - 2>();
        __syncthreads();
        lds_stage_idx = lds_stage_idx < NStage - 1 ? lds_stage_idx + 1 : 0;
      }

      compute_tile.lds(lds_stage_idx, reg_buf_idx, (k_phase_idx + 1) % 2, group_idx);

      compute_tile.mma(reg_buf_idx ^ 1);
      reg_buf_idx ^= 1;
      if (k_phase_idx == 0) {
        group_base_k += 32;
        group_idx = min(group_base_k / params.GroupSize, params.GroupCnt - 1);
      }
    }
  }

  if (EnableFuse) {
    compute_tile.fused_splitk_reduce();
  }
  compute_tile.stg(smem);
}

  #define __CALL_IF(MTILE, NTILE, NUM_THREADS, ENABLE_FUSE, HAS_ZP)                                     \
    else if (Mtile == MTILE && Ntile == NTILE && BLOCK == NUM_THREADS &&                                \
             enable_fuse == ENABLE_FUSE && has_zp == HAS_ZP) {                                          \
      cutlass_ampere_hgemm_W8A16_perc_f16_f16_MtilexNtilex32_hmma16816_multistage_AN_BTN32K16_CN_splitk_kernel< \
          FType, QType, MTILE, NTILE, 4, NUM_THREADS, ENABLE_FUSE, HAS_ZP>                              \
          <<<grid, block, 0, stream>>>(params);                                                         \
    }

template <typename FType, typename QType>
void ampere_hgemm_W8A16_perc_f16_f16_MtilexNtilex32_mma16816_multistage_AN_BTN32K16_CN_splitk(
    const FType* A, const QType* B, const FType* B_scale, const FType* B_zero,
    FType* C, const int M, const int N, const int K, void* workspace,
    const int sm_version, const BlockTileSplitkParams& fused_gemm_params,
    const int group_size, cudaStream_t stream, const void* bias = nullptr,
    int bias32 = 0) {
  int Mtile = fused_gemm_params.Mtile;
  int grid_x = (M + Mtile - 1) / Mtile;
  int Ntile = fused_gemm_params.Ntile;
  int grid_y = (N + Ntile - 1) / Ntile;
  int SplitK = fused_gemm_params.SplitK;
  int grid_z = (K + SplitK - 1) / SplitK;

  int BLOCK = (Ntile == 256) ? 256 : 128;

  dim3 grid(grid_x, grid_y, grid_z);
  dim3 block(BLOCK);

  bool enable_fuse = fused_gemm_params.EnableFuse;
  bool has_zp = B_zero != nullptr;
  if (enable_fuse) {
    // The fused reduce only runs for gridDim.z > 1. With a single k-slice the
    // C_tmp/red_count buffers are never touched, so the workspace sizing
    // function returns 0 for that case and these pointers stay null.
    float* C_tmp = nullptr;
    uint32_t* red_count = nullptr;
    if (grid_z > 1) {
      C_tmp = reinterpret_cast<float*>(workspace);
      red_count = reinterpret_cast<uint32_t*>(
          reinterpret_cast<char*>(workspace) +
          size_t(grid_x) * size_t(Mtile) * size_t(grid_y) * size_t(Ntile) *
              sizeof(float));
      CHECK_CUDA(cudaMemsetAsync(
          red_count, 0,
          size_t(grid_x) * size_t(grid_y) * sizeof(uint32_t), stream));
    }
    SM8x_GEMM_W8A16_Splitk_Params<FType, QType> params{
        A, B,      B_scale, B_zero, C,       M,     N,
        K, SplitK, K / group_size, group_size, nullptr, C_tmp, red_count, bias,
        bias32};

    if (false) {
    }
    // Select the template parameters for kernel launch
    // according to the above settings. Tuning is not supported.
    __CALL_IF(16, 128, 128, true, false)
    __CALL_IF(16, 256, 256, true, false)
    __CALL_IF(32, 128, 128, true, false)
    __CALL_IF(48, 128, 128, true, false)
    __CALL_IF(32, 256, 256, true, false)
    __CALL_IF(48, 256, 256, true, false)
    __CALL_IF(64, 128, 128, true, false)
    __CALL_IF(64, 256, 256, true, false)
    __CALL_IF(16, 128, 128, true, true)
    __CALL_IF(16, 256, 256, true, true)
    __CALL_IF(32, 128, 128, true, true)
    __CALL_IF(48, 128, 128, true, true)
    __CALL_IF(32, 256, 256, true, true)
    __CALL_IF(48, 256, 256, true, true)
    __CALL_IF(64, 128, 128, true, true)
    __CALL_IF(64, 256, 256, true, true)
  } else {
    float* C_split = reinterpret_cast<float*>(workspace);
    SM8x_GEMM_W8A16_Splitk_Params<FType, QType> params{
        A, B,      B_scale, B_zero, C,       M,       N,
        K, SplitK, K / group_size, group_size, C_split, nullptr, nullptr, bias,
        bias32};

    if (false) {
    }
    // Select the template parameters for kernel launch
    // according to the above settings. Tuning is not supported.
    __CALL_IF(16, 128, 128, false, false)
    __CALL_IF(16, 256, 256, false, false)
    __CALL_IF(32, 128, 128, false, false)
    __CALL_IF(48, 128, 128, false, false)
    __CALL_IF(32, 256, 256, false, false)
    __CALL_IF(48, 256, 256, false, false)
    __CALL_IF(64, 128, 128, false, false)
    __CALL_IF(64, 256, 256, false, false)
    __CALL_IF(16, 128, 128, false, true)
    __CALL_IF(16, 256, 256, false, true)
    __CALL_IF(32, 128, 128, false, true)
    __CALL_IF(48, 128, 128, false, true)
    __CALL_IF(32, 256, 256, false, true)
    __CALL_IF(48, 256, 256, false, true)
    __CALL_IF(64, 128, 128, false, true)
    __CALL_IF(64, 256, 256, false, true)

    // SplitK reduce
    f16_gemm_splitk_reduce(C_split, C, M, N, grid_z, stream, bias, bias32,
                          A, B, B_scale, B_zero, K, group_size,
                          K / group_size);
  }
}

static int64_t allspark_next_power_of_two(int64_t value) {
  int64_t result = 1;
  while (result < value) {
    result <<= 1;
  }
  return result;
}

static int allspark_default_split(int64_t tiles, int k, int sm_count) {
  if (tiles >= 5LL * sm_count) return 1;
  const int max_slices = std::max(1, k / 256);
  for (int n_slice = 1; n_slice < max_slices; ++n_slice) {
    int64_t n_block = tiles * n_slice;
    if (n_block >= sm_count * 0.8 &&
        (n_block % sm_count == 0 || n_block % sm_count >= sm_count * 0.5)) {
      return n_slice;
    }
  }
  return max_slices;
}

size_t allspark_qgemm_w8a16_perc_n32k16_ampere_workspace_size(
    int m, int n, int k, int group_size, int sm_count, int sm_version,
    BlockTileSplitkParams& fused_gemm_params) {
  int Mtile;
  int Ntile;
  int grid_x;
  int grid_y;
  int grid_z;
  int k_slice;
  bool enable_fuse;

  if (sm_version == 89) {
    // Ada (sm_89) tile profile: keep small-M blocks narrow enough to fill the
    // SM count, prefer 256-column tiles once M is large, and align split-K
    // work with the number of concurrently resident blocks.
    int m16_times = (m + 16 - 1) / 16;
    Mtile = m16_times <= 4 ? m16_times * 16 : 64;
    if (m >= 512) {
      Ntile = 256;
      if ((k >= 8192 && n > 4096) || (k <= 2048 && n < 4096)) {
        Ntile = 128;
      }
    } else if (m >= 256 && k >= 4096 && n >= 4096) {
      Ntile = 256;
    } else {
      Ntile = 128;
    }
    if (m == 64 && (n + 127) / 128 < sm_count / 2) {
      Mtile = 32;
    }
    grid_x = (m + Mtile - 1) / Mtile;
    grid_y = (n + Ntile - 1) / Ntile;
    const int64_t tiles = int64_t(grid_x) * grid_y;
    const int max_slices = std::max(1, k / 256);
    int n_slice;
    if (tiles >= 5LL * sm_count) {
      n_slice = 1;
      enable_fuse = (m >= 16 && tiles >= sm_count / 2);
    } else if (m <= 16) {
      const int64_t target = (2LL * sm_count + tiles - 1) / tiles;
      n_slice = int(allspark_next_power_of_two(std::max<int64_t>(1, target)));
      enable_fuse = (m >= 16 && tiles >= sm_count / 2);
    } else if (m <= 32) {
      n_slice = int((sm_count + tiles - 1) / tiles);
      enable_fuse = tiles >= sm_count / 2;
    } else if (m <= 64) {
      n_slice = (Mtile == 32)
                    ? int((sm_count + tiles - 1) / tiles)
                    : allspark_default_split(tiles, k, sm_count);
      enable_fuse = tiles >= sm_count / 2;
    } else if (m <= 128) {
      n_slice = k <= 2048
                    ? allspark_default_split(tiles, k, sm_count)
                    : std::min<int64_t>(
                          4, (2LL * sm_count + tiles - 1) / tiles);
      enable_fuse = tiles >= sm_count / 2;
    } else {
      n_slice = allspark_default_split(tiles, k, sm_count);
      enable_fuse = tiles >= sm_count / 2;
    }
    n_slice = std::max(1, std::min(n_slice, max_slices));
    k_slice =
        (k / n_slice) % 32 == 0 ? k / n_slice : k / n_slice / 32 * 32 + 32;
    grid_z = (k + k_slice - 1) / k_slice;
  } else if (sm_version >= 120) {
    // Blackwell consumer (sm_120) has more SMs and higher per-SM occupancy
    // headroom than Ada/Ampere while legacy HMMA throughput per SM is lower.
    // Smaller M tiles and N=128 blocks expose more independent blocks, and
    // split-K targets balanced waves rather than a single SM-count multiple.
    Mtile = m <= 16 ? 16 : (m <= 256 ? 32 : 64);
    Ntile = 128;
    grid_x = (m + Mtile - 1) / Mtile;
    grid_y = (n + Ntile - 1) / Ntile;
    const int64_t tiles = int64_t(grid_x) * int64_t(grid_y);

    if (tiles >= 5LL * sm_count) {
      k_slice = k;
    } else if (m <= 8) {
      // Decode band: keep each split near 400 K so every SM has work while
      // avoiding a large wave tail.
      int splits = (k + 447) / 448;
      splits = splits < 1 ? 1 : (splits > 16 ? 16 : splits);
      k_slice = (((k + splits - 1) / splits + 31) / 32) * 32;
      if (k_slice > k) k_slice = k;
    } else {
      const int max_splits = std::max(1, std::min(16, k / 256));
      const int penalty = std::min(96, 3 * m);
      int64_t best_score = INT64_MAX;
      k_slice = k;
      for (int splits = 1; splits <= max_splits; ++splits) {
        int ks = (((k + splits - 1) / splits + 31) / 32) * 32;
        if (ks > k) ks = k;
        const int actual_splits = (k + ks - 1) / ks;
        const int64_t waves =
            (tiles * int64_t(actual_splits) + sm_count - 1) / sm_count;
        const int64_t score =
            waves * int64_t(ks) + int64_t(penalty) * int64_t(actual_splits);
        if (score < best_score) {
          best_score = score;
          k_slice = ks;
        }
      }
    }
    const bool grouped = group_size < k;
    if (grouped && m <= 32 && tiles <= 64) {
      // Grouped scales are reloaded every group_size K; smaller slices give
      // enough resident blocks to hide that metadata load on small N.
      k_slice = std::min(k_slice, 512);
    }
    grid_z = (k + k_slice - 1) / k_slice;
    enable_fuse = tiles >= sm_count || m >= 256;
  } else {
    int m16_times = (m + 16 - 1) / 16;
    Mtile = m16_times <= 4 ? m16_times * 16 : 64;
    grid_x = (m + Mtile - 1) / Mtile;
    Ntile =
        (float(grid_x) * float((n + 127) / 128) / sm_count > 10) ||
                (Mtile < 64)
            ? 256
            : 128;
    grid_y = (n + Ntile - 1) / Ntile;

    // split-k
    const float SPLIT_THRESHOLD = 0.8;
    int n_slice;
    for (n_slice = 1; n_slice < k / 256; ++n_slice) {
      int64_t n_block = int64_t(grid_x) * grid_y * n_slice;
      if (n_block >= sm_count * SPLIT_THRESHOLD &&
          (n_block % sm_count == 0 || n_block % sm_count >= sm_count * 0.5)) {
        break;
      }
    }
    k_slice =
        (k / n_slice) % 32 == 0 ? k / n_slice : k / n_slice / 32 * 32 + 32;
    grid_z = (k + k_slice - 1) / k_slice;
    enable_fuse =
        float(grid_x) * float(grid_y) / sm_count >= 0.5 ? 1 : 0;
  }

  size_t ws_size;
  if (enable_fuse) {
    // The fused C_tmp/red_count buffers are only read or written when the
    // kernel actually splits K. A single k-slice means the fused reduction is
    // a no-op, so do not materialize padded M*N FP32 scratch for it: that
    // product is what overflows 32-bit int once rows x out_features > 2^31.
    ws_size =
        grid_z > 1
            ? size_t(grid_x) * size_t(Mtile) * size_t(grid_y) *
                      size_t(Ntile) * sizeof(float)     // For C_tmp
                  + size_t(grid_x) * size_t(grid_y) *
                        sizeof(uint32_t)                // For red_count
            : 0;
  } else {
    ws_size = size_t(grid_z) * size_t(m) * size_t(n) * sizeof(float);
  }

  fused_gemm_params.Mtile = Mtile;
  fused_gemm_params.Ntile = Ntile;
  fused_gemm_params.SplitK = k_slice;
  fused_gemm_params.EnableFuse = enable_fuse;
  return ws_size;
}

// restore from N32K16 order to original N-major order
// K % 16 == 0, N % 8 == 0
// each block process 64(k) * 32(n) result elements
//
// ``n_block_base`` selects the first 32-column block of the destination tile
// and ``tile_cols`` is that tile's row stride, so the same kernel fills one
// bounded column slice of the dequantized RHS instead of the whole matrix.
template <typename FT, typename QT, bool APPLY_AFFINE>
__global__ void cutlass_restore_N32_K16_dequantize_rhs_w8a16_perc_kernel(
    const QT* qdata, const FT* scales, const FT* zeros, FT* fdata,
    const int N_32align, const int N, const int K, const int GroupSize,
    const int n_block_base, const int tile_cols) {
  __shared__ FT smem[64 * 32];
  // A 64-K block spans at most two groups for the smallest supported grouped
  // tile (group_size=32). Load their naturally-indexed 32-N metadata once;
  // appending these values after the smem transpose avoids a second dense RHS
  // pass and keeps the grouped path at one weight-streaming traversal.
  __shared__ FT group_scales[2][32];
  __shared__ FT group_zeros[2][32];
  const int col_block = n_block_base + blockIdx.x;
  if constexpr (!APPLY_AFFINE) {
    const int k_block_base = blockIdx.y * 64;
    const int group_base = k_block_base / GroupSize;
    const int group_count = K / GroupSize;
    if (threadIdx.x < 64) {
      const int group_local = threadIdx.x / 32;
      const int n_local = threadIdx.x % 32;
      const int n_global = col_block * 32 + n_local;
      const int group = group_base + group_local;
      if (n_global < N && group < group_count) {
        const int lane = n_global & 31;
        const int n_permuted = (n_global - lane) + (lane & 7) * 4 + (lane >> 3);
        const int slot = group * N_32align + n_permuted;
        group_scales[group_local][n_local] = scales[slot];
        group_zeros[group_local][n_local] =
            zeros != nullptr ? zeros[slot] : static_cast<FT>(0);
      } else {
        group_scales[group_local][n_local] = static_cast<FT>(0);
        group_zeros[group_local][n_local] = static_cast<FT>(0);
      }
    }
  }
  int warp_id = threadIdx.x / 32;
  int lane_id = threadIdx.x % 32;
  const int src_row_idx = col_block * 8 + lane_id / 4;
  const int src_col_idx =
      blockIdx.y * 64 * 4 + warp_id * 16 * 4 + (lane_id % 4) * 16;
  const int src_offset = src_row_idx * K * 4 + src_col_idx;
  int params_nidx = col_block * 32 + (lane_id / 4) * 4;

  QT qval_reg[16];
  const QT* pdata = qdata + src_offset;
  if (src_col_idx < (K * 4)) {
    *(reinterpret_cast<uint4*>(qval_reg)) =
        *(reinterpret_cast<const uint4*>(qdata + src_offset));
  }
  FT scale_reg[4] = {0};
  FT zero_reg[4] = {0};
  if constexpr (APPLY_AFFINE) {
    *(reinterpret_cast<uint2*>(scale_reg)) =
        *(reinterpret_cast<const uint2*>(scales + params_nidx));
    if (zeros != nullptr) {
      *(reinterpret_cast<uint2*>(zero_reg)) =
          *(reinterpret_cast<const uint2*>(zeros + params_nidx));
    }
  }
  FT fval_reg[16];

  const int sts_base_offset =
      (warp_id * 16 + (lane_id % 4) * 2) * 32 + lane_id / 4;
  #pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    cvt_8bx4_to_16bx4_bias128(
        *reinterpret_cast<uint32_t*>(&qval_reg[ni * 4]),
        reinterpret_cast<typename HalfType<FT>::T2*>(&(fval_reg[ni * 4])));
  #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
      if constexpr (APPLY_AFFINE) {
        fval_reg[ni * 4 + ki] =
            (fval_reg[ni * 4 + ki] - zero_reg[ni]) * scale_reg[ni];
      }
      int sts_offset = sts_base_offset + ((ki / 2) * 8 + (ki % 2)) * 32 +
                       ((ni + lane_id % 4) % 4) * 8;
      smem[sts_offset] = fval_reg[ni * 4 + ki];
    }
  }
  __syncthreads();

  const int lds_base_offset =
      (threadIdx.x / 4) * 32 + ((threadIdx.x % 4 + threadIdx.x / 8) % 4) * 8;
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    *reinterpret_cast<uint4*>(fval_reg + i * 8) =
        *reinterpret_cast<uint4*>(smem + lds_base_offset + i * 32 * 32);
  }

  const int dst_row_base_kidx = blockIdx.y * 64 + threadIdx.x / 4;
  const int dst_col_local = blockIdx.x * 32 + (threadIdx.x % 4) * 8;
  const int dst_col_global = col_block * 32 + (threadIdx.x % 4) * 8;
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int dst_row_kidx = dst_row_base_kidx + i * 32;
    int dst_offset = dst_row_kidx * tile_cols + dst_col_local;
    if (dst_row_kidx < K && dst_col_global < N) {
      if constexpr (!APPLY_AFFINE) {
        const int group_base = (blockIdx.y * 64) / GroupSize;
        const int group_local = dst_row_kidx / GroupSize - group_base;
        const int n_local = (threadIdx.x % 4) * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          fval_reg[i * 8 + j] =
              (fval_reg[i * 8 + j] - group_zeros[group_local][n_local + j]) *
              group_scales[group_local][n_local + j];
        }
      }
      *reinterpret_cast<uint4*>(fdata + dst_offset) =
          *reinterpret_cast<uint4*>(fval_reg + i * 8);
    }
  }
}

template <typename FT, typename QT>
void restore_N32_K16_dequantize_rhs_w8a16(const QT* qdata, const FT* scales,
                                          const FT* zeros, FT* fdata,
                                          const int N_32align, const int N,
                                          const int K, const int GroupSize,
                                          const int n_block_base,
                                          const int col_blocks,
                                          const int tile_cols,
                                          cudaStream_t stream) {
  TORCH_CHECK(N % 8 == 0 && K % 16 == 0 && N_32align % 32 == 0,
              "Unsupported shape");
  TORCH_CHECK(tile_cols % 32 == 0 && tile_cols > 0,
              "AllSpark cuBLAS tile width must be a positive multiple of 32");
  TORCH_CHECK(col_blocks > 0 && col_blocks * 32 <= tile_cols,
              "AllSpark cuBLAS tile blocks must fit inside the tile stride");
  TORCH_CHECK(n_block_base >= 0 && (n_block_base + col_blocks) * 32 <= N_32align,
              "AllSpark cuBLAS tile exceeds the aligned output width");
  const int BLOCK = 128;
  dim3 grid(col_blocks, ((K / 16) + 3) / 4);
  if (GroupSize == -1 || GroupSize == K) {
    cutlass_restore_N32_K16_dequantize_rhs_w8a16_perc_kernel<FT, QT, true>
        <<<grid, BLOCK, 0, stream>>>(qdata, scales, zeros, fdata, N_32align, N,
                                     K, K, n_block_base, tile_cols);
  } else {
    TORCH_CHECK(GroupSize > 0 && K % GroupSize == 0 && GroupSize % 32 == 0,
                "AllSpark grouped cuBLAS expects a 32-aligned group dividing K");
    cutlass_restore_N32_K16_dequantize_rhs_w8a16_perc_kernel<FT, QT, false>
        <<<grid, BLOCK, 0, stream>>>(qdata, scales, zeros, fdata, N_32align, N,
                                     K, GroupSize, n_block_base, tile_cols);
  }
}

// Cap the cuBLAS fallback's dequantized-RHS scratch. The full RHS is
// ``K * N * sizeof(FType)`` bytes (86 MiB for a 4096 x 11008 FP16 layer); the
// GEMM is instead run over bounded output-column tiles whose width is a
// multiple of the 32-column dequant block. A caller can pass an explicit
// budget through the op's optional argument; the default bounds one call to
// 32 MiB without changing the per-column math.
constexpr int64_t kAllsparkCublasScratchBudgetBytes = 32LL * 1024 * 1024;
constexpr int64_t kAllsparkCublasMinTileCols = 32;

inline int64_t allspark_cublas_tile_cols(int64_t k, int64_t n,
                                         int64_t elem_size,
                                         int64_t max_scratch_bytes) {
  TORCH_CHECK(k > 0 && n > 0 && elem_size > 0 && max_scratch_bytes > 0,
              "AllSpark cuBLAS tiling requires positive dimensions and budget");
  const int64_t n_aligned = (n + 31) / 32 * 32;
  const int64_t row_bytes = k * elem_size;
  int64_t budget_cols = max_scratch_bytes / row_bytes;
  budget_cols = (budget_cols / 32) * 32;
  if (budget_cols < kAllsparkCublasMinTileCols) {
    budget_cols = kAllsparkCublasMinTileCols;
  }
  if (budget_cols >= n_aligned) {
    return n_aligned;
  }
  // Split the output columns into balanced tiles instead of one full tile plus
  // a narrow tail: the GEMM cost per tile is closer to equal and the rounded
  // width still fits inside the caller's budget.
  const int64_t tiles = (n_aligned + budget_cols - 1) / budget_cols;
  const int64_t balanced = (n_aligned + tiles - 1) / tiles;
  const int64_t tile_cols = (balanced + 31) / 32 * 32;
  return std::min(n_aligned, tile_cols);
}

inline size_t allspark_cublas_workspace_bytes(int64_t k, int64_t n,
                                              int64_t elem_size,
                                              int64_t max_scratch_bytes) {
  const int64_t tile_cols =
      allspark_cublas_tile_cols(k, n, elem_size, max_scratch_bytes);
  return static_cast<size_t>(k) * static_cast<size_t>(tile_cols) *
         static_cast<size_t>(elem_size);
}

// Unbiased dequant + cuBLAS. A biased call never reaches here: cuBLAS has no
// bias epilogue, so it would need an FP32 product in a scratch buffer plus a
// second pass, while the fused MMA kernel adds the bias inside the same FP32
// accumulation.
template <typename FT, typename QT>
void w8a16_gemm_dq_cublas(const FT* in, const QT* rhs_qdata_ptr,
                          const FT* rhs_scales_ptr, const FT* rhs_zeros_ptr,
                          FT* out, void* workspace, const int M,
                          const int N_32align, const int N, const int K,
                          const int group_size, const int64_t max_scratch_bytes,
                          cudaStream_t stream, cublasHandle_t handle) {
  static_assert(
      std::is_same<FT, half>::value || std::is_same<FT, nv_bfloat16>::value,
      "only float16 and bfloat16 is supported");
  const int tile_cols = static_cast<int>(allspark_cublas_tile_cols(
      K, N, static_cast<int64_t>(sizeof(FT)), max_scratch_bytes));
  // Dequant and GEMM one bounded output-column tile at a time. Each tile
  // reuses the same workspace; only the scratch footprint shrinks.
  FT* rhs_fdata_ptr = static_cast<FT*>(workspace);
  const int lda = K;
  const int ldb = tile_cols;
  const int ldc = N;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  cudaDataType_t cuda_type;
  if (std::is_same<FT, __half>::value) {
    cuda_type = CUDA_R_16F;
  } else {
    cuda_type = CUDA_R_16BF;
  }
  cublasMath_t previous_math_mode = CUBLAS_DEFAULT_MATH;
  bool restore_math_mode = false;
  if constexpr (std::is_same<FT, nv_bfloat16>::value) {
    CHECK_CUBLAS(cublasGetMathMode(handle, &previous_math_mode));
    const cublasMath_t bounded_math_mode = static_cast<cublasMath_t>(
        previous_math_mode | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
    if (bounded_math_mode != previous_math_mode) {
      CHECK_CUBLAS(cublasSetMathMode(handle, bounded_math_mode));
      restore_math_mode = true;
    }
  }
  for (int col0 = 0; col0 < N; col0 += tile_cols) {
    const int cols = std::min(tile_cols, N - col0);
    const int col_blocks = (cols + 31) / 32;
    // Pass the tile's actual aligned block count so the dequant kernel never
    // launches a padded block past N_32align.
    TORCH_CHECK((col0 / 32) + col_blocks <= N_32align / 32,
                "AllSpark cuBLAS tile exceeds the aligned output width");
    restore_N32_K16_dequantize_rhs_w8a16(
        rhs_qdata_ptr, rhs_scales_ptr, rhs_zeros_ptr, rhs_fdata_ptr, N_32align,
        N, K, group_size, col0 / 32, col_blocks, tile_cols, stream);
    CHECK_CUBLAS(cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, cols, M, K, &alpha, rhs_fdata_ptr,
        cuda_type, ldb, in, cuda_type, lda, &beta, out + col0, cuda_type, ldc,
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  if (restore_math_mode) {
    CHECK_CUBLAS(cublasSetMathMode(handle, previous_math_mode));
  }
}

// Single source of truth for the prefill dispatch. The workspace sizing in
// ``allspark_w8a16_gemm`` has to make the same choice, and a mismatch is an
// out-of-bounds workspace rather than a slow path.
//
// cuBLAS is only used unbiased: it has no bias epilogue, so a biased call would
// have to materialise the FP32 product in a scratch buffer and run a second
// pass before the single narrowing cast. The MMA kernel fuses that same FP32
// epilogue, and measured faster for every biased large-M shape (M up to 16384,
// N 1024..11008) with an identical result. Grouped weights use the same restore
// kernel with a per-block group metadata cache and no second dense pass.
inline bool allspark_use_cublas(const int M, const int CUBLAS_M_THRESHOLD,
                                const void* bias, const int K,
                                const int group_size) {
  // Grouped weights need the restore plus a group-aware affine pass. Measured
  // on sm_120, that two-pass fallback loses to MMA below M=2048, so keep the
  // existing policy per-channel and use a higher floor for grouped.
  constexpr int kGroupedCublasMinM = 2048;
  const bool grouped = group_size != -1 && group_size != K;
  return M > CUBLAS_M_THRESHOLD && bias == nullptr &&
         (!grouped || M >= kGroupedCublasMinM);
}

template <typename FType, typename QType>
void allspark_qgemm_w8a16_perc_ampere(
    const FType* A, const QType* B, const FType* B_scale, const FType* B_zero,
    FType* C, const int M, const int N_32align, const int N, const int K,
    void* workspace, const BlockTileSplitkParams& fused_gemm_params,
    const int group_size, int CUBLAS_M_THRESHOLD, const int sm_version,
    const int64_t max_scratch_bytes, cudaStream_t stream,
    cublasHandle_t handle, const void* bias = nullptr, int bias32 = 0) {
  if (allspark_use_cublas(M, CUBLAS_M_THRESHOLD, bias, K, group_size)) {
    w8a16_gemm_dq_cublas<FType, QType>(A, B, B_scale, B_zero, C, workspace, M,
                                       N_32align, N, K, group_size,
                                       max_scratch_bytes, stream, handle);
  } else {
    ampere_hgemm_W8A16_perc_f16_f16_MtilexNtilex32_mma16816_multistage_AN_BTN32K16_CN_splitk<
        FType, QType>(A, B, B_scale, B_zero, C, M, N, K, workspace, sm_version,
                      fused_gemm_params, group_size, stream, bias, bias32);
  }
}

// cuBLAS owns its output store, so check its results in the same stream
// after it returns. The native MMA epilogues can recover before their store.
__global__ void cutlass_repair_fp16_cublas_output(
    const half* activations, const uint8_t* packed, const half* scales,
    const half* zeros, half* output, int64_t elements, int n, int k,
    int group_size, int groups) {
  for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       index < elements; index += int64_t(gridDim.x) * blockDim.x) {
    const float current = __half2float(output[index]);
    if (!isfinite(current)) {
      output[index] = recover_fp16_decoded_coefficient(
          current, activations, packed, scales, zeros, nullptr, false,
          index / n, index % n, k, group_size, groups,
          (static_cast<int>(n) + 31) / 32 * 32);
    }
  }
}

}  // namespace allspark

torch::Tensor allspark_w8a16_gemm(
    torch::Tensor const& a, torch::Tensor const& b_qweight,
    torch::Tensor const& b_scales, c10::optional<torch::Tensor> const& b_qzeros,
    int64_t n, int64_t group_size, int64_t sm_count, int64_t sm_version,
    int64_t CUBLAS_M_THRESHOLD, bool has_zp, bool n32k16_reorder,
    c10::optional<torch::Tensor> const& bias,
    c10::optional<int64_t> const& max_scratch_bytes) {
  // Verify device and strides
  TORCH_CHECK(a.device().is_cuda(), "A is not on GPU");
  TORCH_CHECK(a.is_contiguous(), "A is not contiguous");

  TORCH_CHECK(b_qweight.device().is_cuda(), "b_qweight is not on GPU");
  TORCH_CHECK(b_qweight.is_contiguous(), "b_qweight is not contiguous");

  TORCH_CHECK(b_scales.device().is_cuda(), "b_scales is not on GPU");
  TORCH_CHECK(b_scales.is_contiguous(), "b_scales is not contiguous");

  if (has_zp) {
    TORCH_CHECK(b_qzeros.value().device().is_cuda(), "b_qzeros is not on GPU");
    TORCH_CHECK(b_qzeros.value().is_contiguous(), "b_qzeros is not contiguous");
  }

  int m = a.size(0);
  int n_32align = (n + 32 - 1) / 32 * 32;
  int k = a.size(1);

  // Verify shape
  TORCH_CHECK(b_qweight.size(0) == n_32align,
              "Shape mismatch: b_qweight.size(0) = ", b_qweight.size(0),
              ", n_32align = ", n_32align);
  TORCH_CHECK(b_qweight.size(1) == k,
              "Shape mismatch: b_qweight.size(1) = ", b_qweight.size(1),
              ", k = ", k);

  if (group_size == -1) group_size = k;
  TORCH_CHECK(group_size > 0 && k % group_size == 0 &&
                  (group_size == k || group_size % 32 == 0),
              "AllSpark requires group_size=-1, K, or a multiple of 32 "
              "dividing K");
  const int groups = static_cast<int>(k / group_size);
  TORCH_CHECK(b_scales.numel() == n_32align * groups,
              "Shape mismatch: b_scales.numel() must be n_32align * groups");
  if (b_qzeros.has_value()) {
    TORCH_CHECK(b_qzeros.value().numel() == n_32align * groups,
                "Shape mismatch: b_qzeros.numel() must be n_32align * groups");
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
  const void* a_ptr = reinterpret_cast<const void*>(a.data_ptr());
  const uint8_t* b_ptr = reinterpret_cast<const uint8_t*>(b_qweight.data_ptr());
  const void* b_scale_ptr = reinterpret_cast<const void*>(b_scales.data_ptr());
  const void* b_zero_ptr = nullptr;
  if (b_qzeros.has_value()) {
    b_zero_ptr = reinterpret_cast<const void*>(b_qzeros.value().data_ptr());
  }

  // The bias joins the FP32 accumulator before the output is narrowed. Adding
  // it to the returned FP16/BF16 tensor would round (or overflow) the partial
  // sum first, turning 65536 + (-32768) into inf instead of 32768.
  const void* bias_ptr = nullptr;
  int bias32 = 0;
  if (bias.has_value()) {
    const auto& b = bias.value();
    TORCH_CHECK(b.device().is_cuda() && b.device() == a.device(),
                "bias must be on the same device as A");
    TORCH_CHECK(b.is_contiguous(), "bias is not contiguous");
    TORCH_CHECK(b.dim() == 1 && b.size(0) == n,
                "bias must hold one element per output channel");
    TORCH_CHECK(b.scalar_type() == a.scalar_type() ||
                    b.scalar_type() == at::ScalarType::Float,
                "bias must be float16, bfloat16 or float32");
    bias_ptr = reinterpret_cast<const void*>(b.data_ptr());
    bias32 = b.scalar_type() == at::ScalarType::Float;
  }

  auto c_options = torch::TensorOptions().dtype(a.dtype()).device(a.device());
  torch::Tensor c = torch::empty({m, n}, c_options);
  void* c_ptr = reinterpret_cast<void*>(c.data_ptr());

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

  allspark::BlockTileSplitkParams fused_gemm_params;

  // Ada's MMA path outperforms the dequantize+cuBLAS fallback once M is large
  // enough to keep the tensor-core pipeline busy. Keep the cuBLAS fallback for
  // very large batches and leave other architectures on the default threshold.
  int effective_cublas_threshold = static_cast<int>(CUBLAS_M_THRESHOLD);
  if (sm_version == 89 && effective_cublas_threshold == 1024) {
    effective_cublas_threshold = 16384;
  }

  // Must mirror the dispatch inside ``allspark_qgemm_w8a16_perc_ampere``; a
  // biased call always runs the split-K MMA kernel and needs its workspace even
  // when m is above the cuBLAS threshold.
  size_t ws_size = 0;
  const bool use_cublas = allspark::allspark_use_cublas(
      m, effective_cublas_threshold, bias_ptr, k, group_size);
  const int64_t scratch_limit_bytes =
      max_scratch_bytes.has_value()
          ? *max_scratch_bytes
          : allspark::kAllsparkCublasScratchBudgetBytes;
  TORCH_CHECK(scratch_limit_bytes > 0,
              "AllSpark cuBLAS scratch budget must be positive");
  if (use_cublas) {
    ws_size = allspark::allspark_cublas_workspace_bytes(
        k, n, static_cast<int64_t>(a.element_size()), scratch_limit_bytes);
  } else {
    ws_size = allspark::allspark_qgemm_w8a16_perc_n32k16_ampere_workspace_size(
        m, n, k, static_cast<int>(group_size), sm_count,
        static_cast<int>(sm_version), fused_gemm_params);
  }

  auto ws_options = torch::TensorOptions().dtype(at::kChar).device(a.device());
  // Per-call storage is device/stream safe and releases dequantized fallback
  // weights after use. The caching allocator tracks the allocating stream.
  auto workspace = torch::empty({int64_t(ws_size)}, ws_options);
  void* ws = workspace.data_ptr();

  if (a.dtype() == at::ScalarType::Half) {
    allspark::allspark_qgemm_w8a16_perc_ampere<__half, uint8_t>(
        reinterpret_cast<const __half*>(a_ptr), b_ptr,
        reinterpret_cast<const __half*>(b_scale_ptr),
        reinterpret_cast<const __half*>(b_zero_ptr),
        reinterpret_cast<__half*>(c_ptr), m, n_32align, n, k, ws,
        fused_gemm_params, group_size, effective_cublas_threshold, sm_version,
        scratch_limit_bytes, stream, handle, bias_ptr, bias32);
    const int64_t output_elements = c.numel();
    if (use_cublas && output_elements != 0) {
      constexpr int threads = 128;
      const int blocks = std::min<int64_t>((output_elements + threads - 1) / threads, 4096);
      allspark::cutlass_repair_fp16_cublas_output<<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const __half*>(a_ptr), b_ptr,
          reinterpret_cast<const __half*>(b_scale_ptr),
          reinterpret_cast<const __half*>(b_zero_ptr),
          reinterpret_cast<__half*>(c_ptr), output_elements, n, k,
          group_size, groups);
    }
  } else if (a.dtype() == at::ScalarType::BFloat16) {
    allspark::allspark_qgemm_w8a16_perc_ampere<__nv_bfloat16, uint8_t>(
        reinterpret_cast<const __nv_bfloat16*>(a_ptr), b_ptr,
        reinterpret_cast<const __nv_bfloat16*>(b_scale_ptr),
        reinterpret_cast<const __nv_bfloat16*>(b_zero_ptr),
        reinterpret_cast<__nv_bfloat16*>(c_ptr), m, n_32align, n, k, ws,
        fused_gemm_params, group_size, effective_cublas_threshold, sm_version,
        scratch_limit_bytes, stream, handle, bias_ptr, bias32);
  }

  return c;
}

#endif

