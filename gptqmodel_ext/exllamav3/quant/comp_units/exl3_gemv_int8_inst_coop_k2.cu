// Adapted from ExLlamaV3 v1.6.7 (8c593e4), copyright TurboDerp and contributors, MIT.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
#include "exl3_gemv_int8_instances.cuh"
#include "../exl3_gemv_int8_kernel.cuh"

void* exl3_gemv_int8_coop_sel_k2(bool c_fp32, bool residual)
{
    if (c_fp32)  return residual ? (void*) cutlass_exl3_gemv_int8_coop_kernel<2, true, true>
                                 : (void*) cutlass_exl3_gemv_int8_coop_kernel<2, true, false>;
    else         return residual ? (void*) cutlass_exl3_gemv_int8_coop_kernel<2, false, true>
                                 : (void*) cutlass_exl3_gemv_int8_coop_kernel<2, false, false>;
}
#endif
