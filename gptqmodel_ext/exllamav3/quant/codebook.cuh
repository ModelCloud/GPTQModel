#pragma once

// Force integer MAD on sm<=86. For some reason this performs better than letting the compiler emit IMUL
// TODO: Keep an eye on new behavior in future versions of nvcc. While this is faster on RTX 3090, it really shouldn't be.
template <uint32_t w>
__device__ __forceinline__
uint32_t mul_const_u32(uint32_t x)
{
    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
        uint32_t r;
        asm volatile (
            "{ .reg .u32 z,t;"
            "  mov.u32 t, %laneid;"   // runtime SR
            "  sub.u32 z, t, t;"      // z = 0 but data-dependent
            "  mad.lo.u32 %0, %1, %2, z;"
            "}"
            : "=r"(r)
            : "r"(x), "n"(w));
        return r;
    #else
        return x * w;
    #endif
}

// CUDA-only PTX helpers, expressed with portable bitwise ops so the same code
// compiles under HIP (the NVIDIA compiler lowers these back to LOP3/LOP3.ABS).
//
// `lop3.b32 d, a, b, c, 0x6a` is the 3-input LUT with index (a << 2) | (b << 1) | c
// and table 0x6a, which evaluates to `d = c ^ (a & b)`.
__device__ __forceinline__
uint32_t exl3_lop3_6a(uint32_t a, uint32_t b, uint32_t c)
{
    return c ^ (a & b);
}

// `vabsdiff4.u32.u32.u32.add d, a, b, c` is `d = c + sum_i |byte_i(a) - byte_i(b)|`.
// Every call site here passes b == 0, so it reduces to c plus the byte sum of a.
__device__ __forceinline__
uint32_t exl3_vabsdiff4_sum(uint32_t a, uint32_t c)
{
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
    // One IDP4A: the byte sum as a dot product with 0x01010101 (bit-identical).
    return __dp4a(a, 0x01010101u, c);
#else
    return c
        + (a & 0xffu)
        + ((a >> 8) & 0xffu)
        + ((a >> 16) & 0xffu)
        + ((a >> 24) & 0xffu);
#endif
}

#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
#define EXL3_CODEBOOK_FAST_PAIR 1
#endif

// mul1 pair: fp16 bit patterns (0x6400 + bytesum(x0)) | (0x6400 + bytesum(x1)) << 16 of the exact
// integers 1024 + bytesum (<= 2044, no carry into the high half). Two IDP4A plus one IMAD pack
// instead of two byte sums and a PRMT.
__device__ __forceinline__
uint32_t exl3_mul1_pack_2(uint32_t x0, uint32_t x1)
{
#if defined(EXL3_CODEBOOK_FAST_PAIR) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
    const uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
    return __dp4a(x0, 0x01010101u, s1 * 65536u + 0x6400u);
#else
    return (exl3_vabsdiff4_sum(x0, 0x6400u) & 0xffffu) | (exl3_vabsdiff4_sum(x1, 0x6400u) << 16);
#endif
}

// 3inst/mcg pair: lo + hi of two states after the LOP3 mask. CUDA uses one swizzled HADD2 per
// state (lo + hi into both halves) and one PRMT to pack, moving work from the ALU to the FMA
// pipe. Both forms perform the same single fp16 round-to-nearest addition per weight.
__device__ __forceinline__
half2 exl3_pair_sum_2(uint32_t x0, uint32_t x1)
{
    half2_uint32 xu0(x0);
    half2_uint32 xu1(x1);
#if defined(EXL3_CODEBOOK_FAST_PAIR) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
    half2_uint32 r0(__hadd2(__low2half2(xu0.as_half2), __high2half2(xu0.as_half2)));
    half2_uint32 r1(__hadd2(__low2half2(xu1.as_half2), __high2half2(xu1.as_half2)));
    half2_uint32 r(__byte_perm(r0.as_uint32, r1.as_uint32, 0x7610));
    return r.as_half2;
#else
    half2 d0 = __lows2half2(xu0.as_half2, xu1.as_half2);
    half2 d1 = __highs2half2(xu0.as_half2, xu1.as_half2);
    return __hadd2(d0, d1);
#endif
}

// Adapted from ExLlamaV3 v1.6.7 (8c593e4), copyright TurboDerp and contributors, MIT.
__device__ inline half2 decode_mul1_product_2(uint32_t x0, uint32_t x1)
{
    // 0x6400 -> 1024.0 ..  0x67FF -> 2047.0
    // uint32_t sum0;
    // uint32_t sum1;
    // asm ("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(sum0) : "r"(x0), "r"(0), "r"(acc) : );
    // asm ("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(sum1) : "r"(x1), "r"(0), "r"(acc) : );
    half2 k_inv_h2 = __half2half2(__ushort_as_half(0x1eee));  //  0.00677 = 1/147.7
    half2 k_bias_h2 = __half2half2(__ushort_as_half(0xc931));  // -10.39 = (-1024.0 - 510.0) * k_inv_h
    half2_uint32 h(exl3_mul1_pack_2(x0, x1));
    return __hfma2(h.as_half2, k_inv_h2, k_bias_h2);
}

// Ditto mcg (cb 1)
__device__ inline half2 decode_mcg_product_2(uint32_t x0, uint32_t x1)
{
    x0 = exl3_lop3_6a(x0, 0x8fff8fffu, 0x3b603b60u);
    x1 = exl3_lop3_6a(x1, 0x8fff8fffu, 0x3b603b60u);
    return exl3_pair_sum_2(x0, x1);
}

template <int cb>
__device__ inline half decode_3inst(uint32_t x)
{
    if constexpr (cb == 0)
    {
        x *= 89226354u;
        x += 64248484u;
        x = exl3_lop3_6a(x, 0x8fff8fffu, 0x3b603b60u);
        half2_uint32 xu(x);
        return __hadd(__low2half(xu.as_half2), __high2half(xu.as_half2));
    }
    if constexpr (cb == 1)
    {
//        x *= 0xCBAC1FEDu;
        x = mul_const_u32<0xCBAC1FEDu>(x);

        x = exl3_lop3_6a(x, 0x8fff8fffu, 0x3b603b60u);
        half2_uint32 xu(x);
        return __hadd(__low2half(xu.as_half2), __high2half(xu.as_half2));
    }
    if constexpr (cb == 2)
    {
        x *= 0x83DCD12Du;
        const uint32_t acc = 0x6400u;  // 0x6400 -> 1024.0 ..  0x67FF -> 2047.0
        const uint32_t sum = exl3_vabsdiff4_sum(x, acc);
        const __half k_inv_h = __ushort_as_half(0x1eee);  //  0.00677 = 1/147.7
        const __half k_bias_h = __ushort_as_half(0xc931);  // -10.39 = (-1024.0 - 510.0) * k_inv_h
        half_uint16 h((uint16_t) sum);
        return __hfma(h.as_half, k_inv_h, k_bias_h);
    }
}

template <int cb>
__device__ inline half2 decode_3inst_2(uint32_t x0, uint32_t x1)
{
    if constexpr (cb == 0)
    {
        x0 *= 89226354u;
        x1 *= 89226354u;
        x0 += 64248484u;
        x1 += 64248484u;
        x0 = exl3_lop3_6a(x0, 0x8fff8fffu, 0x3b603b60u);
        x1 = exl3_lop3_6a(x1, 0x8fff8fffu, 0x3b603b60u);
        return exl3_pair_sum_2(x0, x1);
    }
    if constexpr (cb == 1)
    {
//        x0 *= 0xCBAC1FEDu;
//        x1 *= 0xCBAC1FEDu;
        x0 = mul_const_u32<0xCBAC1FEDu>(x0);
        x1 = mul_const_u32<0xCBAC1FEDu>(x1);
        x0 = exl3_lop3_6a(x0, 0x8fff8fffu, 0x3b603b60u);
        x1 = exl3_lop3_6a(x1, 0x8fff8fffu, 0x3b603b60u);
        return exl3_pair_sum_2(x0, x1);
    }
    if constexpr (cb == 2)
    {
        x0 *= 0x83DCD12Du;
        x1 *= 0x83DCD12Du;
        // 0x6400 -> 1024.0 ..  0x67FF -> 2047.0
        half2 k_inv_h2 = __half2half2(__ushort_as_half(0x1eee));  //  0.00677 = 1/147.7
        half2 k_bias_h2 = __half2half2(__ushort_as_half(0xc931));  // -10.39 = (-1024.0 - 510.0) * k_inv_h
        half2_uint32 h(exl3_mul1_pack_2(x0, x1));
        return __hfma2(h.as_half2, k_inv_h2, k_bias_h2);
    }
}

template <int cb>
__device__ inline float decode_3inst_f(uint64_t x)
{
    return __half2float(decode_3inst<cb>(x));
}

template <int cb>
__device__ inline float decode_3inst_f_diff(uint64_t x, float d)
{
    return __half2float(decode_3inst<cb>(x)) - d;
}

// "2MAD" procedural codebook, much more overhead than 3INST, slightly better distribution at 2bpw
// Not used currently

//__device__ inline half decode_2mad(uint64_t x)
//{
//    x = x * 264435761u + 1013904223u;
//    x = ((x * 1664525u) >> 32) + x;
//    int32_t c = (int32_t) __dp4a((uint32_t) x, 0x01010101u, 0xFFFFFE02u);
//    half y = __hmul(__int2half_rn(c), __float2half_rn(0.008415));
//    return y;
//}
//
//__device__ inline float decode_2mad_f(uint64_t x)
//{
//    x = x * 264435761u + 1013904223u;
//    x = ((x * 1664525u) >> 32) + x;
//    int32_t c = (int32_t) __dp4a((uint32_t) x, 0x01010101u, 0xFFFFFE02u);
//    float y = __int2float_rn(c) * 0.008415f;
//    return y;
//}
//
//__device__ inline float decode_2mad_f_diff(uint64_t x, float d)
//{
//    x = x * 264435761u + 1013904223u;
//    x = ((x * 1664525u) >> 32) + x;
//    int32_t c = (int32_t) __dp4a((uint32_t) x, 0x01010101u, 0xFFFFFE02u);
//    float y = fma(__int2float_rn(c), 0.008415f, -d);
//    return y;
//}
