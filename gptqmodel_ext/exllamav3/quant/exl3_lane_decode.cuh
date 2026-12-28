// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// EXL3 trellis lane decoders for the grouped MoE kernels (NVIDIA CUDA only, sm80+).
//
// The trellis layout, the three procedural codebooks (3inst / mcg / mul1) and the
// Hadamard convention are adapted from ExLlamaV3 (turboderp, MIT, see
// gptqmodel_ext/exllamav3/LICENSE.exllamav3) as carried in quant/codebook.cuh and
// quant/exl3_dq.cuh. Everything here is a pure register computation (no shared memory,
// no global state), so it is safe in CUDA-graph captured kernels.
//
// Storage contract (the `trellis` tensor of every EXL3 projection, no repacking):
//   A [in, out] weight (y = x @ W) is cut into 16x16 tiles; trellis is int16
//   [in/16, out/16, 16*K], tile (tk, tn) = rows 16tk.. (inputs) x cols 16tn.. (outputs), 8*K
//   uint32 words, row-major over (tk, tn). The tile is one circular stream of 256*K bits
//   (MSB first in each uint32); position t (0..255) has the 16-bit state ending at bit (t+1)*K.
//   Position t = 8*lane + j is the mma.m16n8k16 fragment order: lane holds rows
//   2(lane%4) + {0, 1, 8, 9} x cols lane/4 + {0, 8}.
//
// Decoders (all bit-identical to quant/codebook.cuh unless noted):
//   exl3_states8_ab   8 states of a lane from its two tile words. K=2: byte-aligned
//                     extraction (IMAD.SHL on the FMA pipe + one PRMT per state on the ALU
//                     pipe); K=3: two funnel shifts then IMAD.SHL + SHR per field.
//   exl3_decode_2     exact fp16 pair decode. 3inst/mcg: one swizzled HADD2 per state then one
//                     PRMT pack; mul1: IDP4A byte sums packed by one IMAD, then HFMA2.
//   exl3_raw_1        3inst/mcg "pair-sum" decode (NOT rounded): the two fp16 halves (lo, hi)
//                     of a state, unsummed. An MMA against duplicated activations forms
//                     lo*x + hi*x exactly in fp32, i.e. the weight without the fp16 rounding
//                     of lo + hi (<= 0.5 ulp per weight).
//   exl3_mul1_pack    mul1 "integer-h" decode (NOT rounded): the exact fp16 integers
//                     h = 1024 + bytesum. An MMA on h followed by
//                     y = K_INV * acc + K_BIAS * sum(x) in the fp32 epilogue gives the weight
//                     h * k_inv + k_bias without its fp16 rounding (<= 0.5 ulp per weight).
#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define EXL3L_CB_3INST 0
#define EXL3L_CB_MCG 1
#define EXL3L_CB_MUL1 2

// mul1 affine constants (fp16 bit patterns, exact in fp32)
#define EXL3L_MUL1_K_INV_BITS 0x1eee
#define EXL3L_MUL1_K_BIAS_BITS 0xc931

namespace exl3l {

__device__ __forceinline__ uint32_t u32_of(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ half2 h2_of(uint32_t u) { return *reinterpret_cast<half2*>(&u); }

__device__ __forceinline__ uint32_t lop3_6a(uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0x6a;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel)
{
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t fshift64(uint32_t lo, uint32_t hi, int shift)
{
    return (uint32_t)((((uint64_t)hi << 32) | (uint64_t)lo) >> shift);
}

__device__ __forceinline__ float k_inv() { return __half2float(__ushort_as_half(EXL3L_MUL1_K_INV_BITS)); }
__device__ __forceinline__ float k_bias() { return __half2float(__ushort_as_half(EXL3L_MUL1_K_BIAS_BITS)); }

// mul1: (0x6400 + bytesum(x0)) | (0x6400 + bytesum(x1)) << 16 for already-multiplied x0, x1: the
// fp16 bit patterns of the exact integers h = 1024 + bytesum (<= 2044, no carry between halves).
// Byte sums on IDP4A, the pack is one IMAD.
__device__ __forceinline__ uint32_t mul1_pack(uint32_t x0, uint32_t x1)
{
    const uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
    uint32_t c;
    asm("mad.lo.u32 %0, %1, 65536, 25600;" : "=r"(c) : "r"(s1));
    return __dp4a(x0, 0x01010101u, c);
}

// Exact codebook pair decode (bit-identical to decode_3inst_2<cb> of quant/codebook.cuh).
template <int CB>
__device__ __forceinline__ uint32_t decode_2(uint32_t x0, uint32_t x1)
{
    if constexpr (CB == EXL3L_CB_MUL1)
    {
        const uint32_t packed = mul1_pack(x0 * 0x83DCD12Du, x1 * 0x83DCD12Du);
        const half2 ki = __half2half2(__ushort_as_half(EXL3L_MUL1_K_INV_BITS));
        const half2 kb = __half2half2(__ushort_as_half(EXL3L_MUL1_K_BIAS_BITS));
        return u32_of(__hfma2(h2_of(packed), ki, kb));
    }
    else
    {
        if constexpr (CB == EXL3L_CB_3INST) { x0 = x0 * 89226354u + 64248484u; x1 = x1 * 89226354u + 64248484u; }
        else { x0 *= 0xCBAC1FEDu; x1 *= 0xCBAC1FEDu; }
        x0 = lop3_6a(x0, 0x8fff8fffu, 0x3b603b60u);
        x1 = lop3_6a(x1, 0x8fff8fffu, 0x3b603b60u);
        // lo + hi into both halves with one swizzled HADD2 per state, then one PRMT packs the
        // pair: the same single fp16 round-to-nearest addition per weight as the reference.
        const half2 a = h2_of(x0), b = h2_of(x1);
        const half2 ra = __hadd2(__low2half2(a), __high2half2(a));
        const half2 rb = __hadd2(__low2half2(b), __high2half2(b));
        return __byte_perm(u32_of(ra), u32_of(rb), 0x7610);
    }
}

// 3inst/mcg unsummed (lo, hi) halves of one state.
template <int CB>
__device__ __forceinline__ uint32_t raw_1(uint32_t x)
{
    static_assert(CB == EXL3L_CB_3INST || CB == EXL3L_CB_MCG, "pair-sum decode needs 3inst or mcg");
    if constexpr (CB == EXL3L_CB_3INST) x = x * 89226354u + 64248484u;
    else x *= 0xCBAC1FEDu;
    return lop3_6a(x, 0x8fff8fffu, 0x3b603b60u);
}

// 16-bit field (w >> SH) & 0xffff with the left shift on the FMA pipe (IMAD.SHL) and one SHR.
template <int SH>
__device__ __forceinline__ uint32_t field16(uint32_t w)
{
    static_assert(SH >= 0 && SH <= 16, "field out of range");
    if constexpr (SH == 16) return w >> 16;
    else if constexpr (SH == 0) return w & 0xffffu;
    else if constexpr (SH == 8) return __byte_perm(w, 0u, 0x4421);
    else
    {
        uint32_t v;
        asm("mul.lo.u32 %0, %1, %2;" : "=r"(v) : "r"(w), "n"(1u << (16 - SH)));
        return v >> 16;
    }
}

// Lane-constant tile word indices (ia = earlier bits, ib) and funnel shift of a lane's 8 states.
template <int K>
struct LaneWin
{
    int ia, ib, sh;
    __device__ __forceinline__ explicit LaneWin(int lane)
    {
        static_assert(K == 2 || K == 3, "grouped EXL3 kernels support K in {2, 3}");
        if constexpr (K == 2)
        {
            ib = lane >> 1;
            ia = (ib + 15) & 15;
            sh = (lane & 1) ? 0 : 16;
        }
        else
        {
            const int b1 = (8 * lane + 257) * 3;
            const int b2 = b1 + 21;
            ia = ((b1 - 16) / 32) % 24;
            ib = ((b2 - 1) / 32) % 24;
            sh = ((b2 - 1) / 32 + 1) * 32 - b2;
        }
    }
};

// s[j] = state(8*lane + j) from the lane's two words a = words[ia], b = words[ib].
template <int K>
__device__ __forceinline__ void states8(uint32_t a, uint32_t b, const LaneWin<K>& w, uint32_t (&s)[8])
{
    if constexpr (K == 2)
    {
        const uint32_t v = __funnelshift_r(b, a, w.sh);
        uint32_t u1, u2, u3;
        asm("mul.lo.u32 %0, %1, 4;" : "=r"(u1) : "r"(v));
        asm("mul.lo.u32 %0, %1, 16;" : "=r"(u2) : "r"(v));
        asm("mul.lo.u32 %0, %1, 64;" : "=r"(u3) : "r"(v));
        s[7] = v & 0xffffu;
        s[6] = __byte_perm(u3, 0u, 0x4421); s[5] = __byte_perm(u2, 0u, 0x4421);
        s[4] = __byte_perm(u1, 0u, 0x4421); s[3] = __byte_perm(v, 0u, 0x4421);
        s[2] = __byte_perm(u3, 0u, 0x4432); s[1] = __byte_perm(u2, 0u, 0x4432);
        s[0] = __byte_perm(u1, 0u, 0x4432);
    }
    else
    {
        const uint32_t w7 = fshift64(b, a, w.sh);
        const uint32_t w3 = fshift64(b, a, w.sh + 12);
        s[7] = field16<0>(w7); s[6] = field16<3>(w7); s[5] = field16<6>(w7); s[4] = field16<9>(w7);
        s[3] = field16<0>(w3); s[2] = field16<3>(w3); s[1] = field16<6>(w3); s[0] = field16<9>(w3);
    }
}

// mul1 states with every shift on the ALU pipe (the mul1 core is FMA-pipe heavy: IMAD + IDP4A).
template <int K>
__device__ __forceinline__ void states8_alu(uint32_t a, uint32_t b, const LaneWin<K>& w, uint32_t (&s)[8])
{
    if constexpr (K == 2)
    {
        const uint32_t v = __funnelshift_r(b, a, w.sh);
        const uint32_t u2 = v >> 2, u4 = v >> 4, u6 = v >> 6;
        s[7] = prmt(v, 0u, 0x4410u);  s[3] = prmt(v, 0u, 0x4421u);
        s[6] = prmt(u2, 0u, 0x4410u); s[2] = prmt(u2, 0u, 0x4421u);
        s[5] = prmt(u4, 0u, 0x4410u); s[1] = prmt(u4, 0u, 0x4421u);
        s[4] = prmt(u6, 0u, 0x4410u); s[0] = prmt(u6, 0u, 0x4421u);
    }
    else
    {
        const uint32_t c7 = fshift64(b, a, w.sh);
        const uint32_t c3 = fshift64(b, a, w.sh + 12);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            s[7 - i] = (c7 >> (3 * i)) & 0xffffu;
            s[3 - i] = (c3 >> (3 * i)) & 0xffffu;
        }
    }
}

// Exact fp16 tile decode of one lane as the m16n8k16 A fragment of W^T (M = output cols n,
// K = input rows k). With q = lane % 4, g = lane / 4: af[0] = W[2q, 2q+1][g],
// af[1] = W[2q, 2q+1][g+8], af[2] = W[2q+8, 2q+9][g], af[3] = W[2q+8, 2q+9][g+8].
template <int K, int CB>
__device__ __forceinline__ void decode_tile_a(uint32_t a, uint32_t b, const LaneWin<K>& w, uint32_t (&af)[4])
{
    uint32_t s[8];
    states8<K>(a, b, w, s);
    af[0] = decode_2<CB>(s[0], s[1]);
    af[2] = decode_2<CB>(s[2], s[3]);
    af[1] = decode_2<CB>(s[4], s[5]);
    af[3] = decode_2<CB>(s[6], s[7]);
}

// Same values as the B fragments of W (k = rows): {b0b1, b2b3} of n8 block 0, then block 1.
template <int K, int CB>
__device__ __forceinline__ void decode_tile_b(uint32_t a, uint32_t b, const LaneWin<K>& w, uint32_t (&bf)[4])
{
    uint32_t s[8];
    states8<K>(a, b, w, s);
    bf[0] = decode_2<CB>(s[0], s[1]);
    bf[1] = decode_2<CB>(s[2], s[3]);
    bf[2] = decode_2<CB>(s[4], s[5]);
    bf[3] = decode_2<CB>(s[6], s[7]);
}

__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem)
{
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}

__device__ __forceinline__ void cp_async16_zfill(void* smem, const void* gmem, int src_bytes)
{
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const void* smem)
{
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

#define EXL3L_RSQRT128 0.08838834764831845f

// Unnormalized 128-point Sylvester Hadamard across one warp; lane l holds x[4l .. 4l+3].
// Fixed butterfly order (in-lane strides 1, 2, then lane xor 1 .. 16), fp32 throughout.
__device__ __forceinline__ void had128(float (&v)[4], int lane)
{
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = s0 + s1; v[1] = d0 + d1; v[2] = s0 - s1; v[3] = d0 - d1;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
    {
        const bool upper = lane & i;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], i);
            v[j] = upper ? o - v[j] : v[j] + o;
        }
    }
}

__device__ __forceinline__ void load4(const half* p, float (&v)[4])
{
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}
__device__ __forceinline__ void load4(const __nv_bfloat16* p, float (&v)[4])
{
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}
__device__ __forceinline__ void load4(const float* p, float (&v)[4])
{
    const float4 a = *reinterpret_cast<const float4*>(p);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
}
__device__ __forceinline__ void store4(half* p, const float (&v)[4])
{
    uint2 u;
    *reinterpret_cast<half2*>(&u.x) = __floats2half2_rn(v[0], v[1]);
    *reinterpret_cast<half2*>(&u.y) = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(p) = u;
}
__device__ __forceinline__ void store4(float* p, const float (&v)[4])
{
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}

// BF16 storage keeps an already-rounded intermediate bit-for-bit while using
// half the VRAM of an FP32 staging tensor. The conversion back to FP32 is exact.
__device__ __forceinline__ void unpack4_bf16(uint2 u, float (&v)[4])
{
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
    const float2 fa = __bfloat1622float2(a);
    const float2 fb = __bfloat1622float2(b);
    v[0] = fa.x; v[1] = fa.y; v[2] = fb.x; v[3] = fb.y;
}

__device__ __forceinline__ void load4_bf16(const __nv_bfloat16* p, float (&v)[4])
{
    unpack4_bf16(*reinterpret_cast<const uint2*>(p), v);
}

__device__ __forceinline__ void load4_bf16_cg(const __nv_bfloat16* p, float (&v)[4])
{
    unpack4_bf16(__ldcg(reinterpret_cast<const uint2*>(p)), v);
}

__device__ __forceinline__ void store4_bf16(__nv_bfloat16* p, const float (&v)[4])
{
    uint2 u;
    *reinterpret_cast<__nv_bfloat162*>(&u.x) = __floats2bfloat162_rn(v[0], v[1]);
    *reinterpret_cast<__nv_bfloat162*>(&u.y) = __floats2bfloat162_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// V4.1 routed-expert activation in the reference's rounding order: the gate/up projections
// return BF16 (round), the gate is clamped from above and up symmetrically by `limit`
// (limit <= 0: no clamp), SiLU(gate) * up * route weight in fp32, one BF16 round.
__device__ __forceinline__ float swiglu_bf16(float g, float u, float w, float limit)
{
    g = round_bf16(g);
    u = round_bf16(u);
    if (limit > 0.f)
    {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float silu = g / (1.0f + expf(-g));
    return round_bf16(silu * u * w);
}

}  // namespace exl3l
