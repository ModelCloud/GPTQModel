// Adapted from ExLlamaV3 v1.6.7 (8c593e4), copyright TurboDerp and contributors, MIT.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
#include "exl3_gemv_int8_instances.cuh"
#include "../exl3_gemv_int8_kernel.cuh"

// 1.5 bpw
void* exl3_gemv_int8_sq_sel_h1(int M, bool c_fp32, bool residual)
{
    #define SELM_(M_) \
        if (c_fp32)  return residual ? (void*) cutlass_exl3_gemv_int8_sq_kernel<1, M_, true, true, true> \
                                     : (void*) cutlass_exl3_gemv_int8_sq_kernel<1, M_, true, false, true>; \
        else         return residual ? (void*) cutlass_exl3_gemv_int8_sq_kernel<1, M_, false, true, true> \
                                     : (void*) cutlass_exl3_gemv_int8_sq_kernel<1, M_, false, false, true>;
    switch (M)
    {
        case 1: { SELM_(1) }
        case 2: { SELM_(2) }
    }
    #undef SELM_
    return nullptr;
}
#endif
