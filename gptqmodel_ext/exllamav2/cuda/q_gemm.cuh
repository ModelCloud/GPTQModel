#ifndef _q_gemm_cuh
#define _q_gemm_cuh

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <ATen/cuda/CUDAContext.h>

#include "q_matrix.cuh"

void gemm_half_q_half_cuda
(
    cublasHandle_t cublas_handle,
    const half* a,
    QMatrix* b,
    half* c,
    float* c_float,
    int size_m,
    int size_n,
    int size_k,
    bool clear = false
);

void gemm_half_half_cuda
(
    cublasHandle_t cublas_handle,
    const half* a,
    const half* b,
    half* c,
    int size_m,
    int size_n,
    int size_k,
    bool clear,
    int weight_ld = 0,
    int out_ld = 0
);

// Same FP16 operands as gemm_half_half_cuda, but the FP32 accumulator is
// written straight to a CUDA_R_32F output instead of being rounded to FP16.
// Callers use it when an exact wide bias epilogue must run before the single
// visible cast, so the operands stay in FP16 and no FP32 copies are made.
void gemm_half_half_float_cuda
(
    cublasHandle_t cublas_handle,
    const half* a,
    const half* b,
    float* c,
    int size_m,
    int size_n,
    int size_k,
    bool clear,
    int weight_ld = 0,
    int out_ld = 0
);

void clear_tensor_cuda
(
    half* c,
    int size_m,
    int size_n
);

#endif