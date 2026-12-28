// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Grouped EXL3 routed-expert decode (1..16 tokens, at most EXL3G_MAX_PAIRS (token, expert)
// pairs): stream-K grouped GEMV over every active expert in one launch per projection stage.
//
//   stage 0 (gate + up, SwiGLU epilogue):
//       h[p] = bf16( silu(min(bf16(g), L)) * clamp(bf16(u), +-L) * wt[p] ),
//       g = x[t] @ W_gate[e], u = x[t] @ W_up[e]   (t = p / topk, e = eid[p])
//   stage 2 (down, routed combine epilogue):
//       ypair[p] = bf16( h[p] @ W_down[e] ) stored as BF16, y[t] = sum_{j < topk} ypair[t * topk + j]
//       (fp32, j order)
//
// Every projection is GPTQModel's per-expert EXL3 tensor set (trellis [in/16, out/16, 16K] int16,
// suh [in], svh [out] fp16), addressed through int64 pointer tables built once at load time.
// W = diag(suh) H Q H diag(svh) with H the block-diagonal Sylvester Hadamard-128 / sqrt(128), so
//   x @ W = had(had(x * suh) @ Q) * svh.
//
// Schedule (stream-K): a work unit is (leader pair, 128 output columns) x NIT main-loop iterations
// (one iteration = ROWS k-tile rows of 16 inputs). Pairs that share an expert are grouped on device:
// pair p leads when its rank among same-expert pairs is a multiple of 4 and then runs up to 4 tokens
// (the mma N columns) through one decode of each weight tile. CTA c runs iterations [c*L, (c+1)*L)
// of the unit-major linear space, L = ceil(T / gridDim.x). A unit split over several CTAs stores fp32
// partials; the last CTA to take the unit's ticket sums them in CTA order (deterministic) and runs the
// epilogue. Block = 128 threads (4 warps = 2 n-groups x 2 k-groups), trellis bytes stream through a
// 3-stage cp.async ring, the rotated activations of the segment live in dynamic shared memory.
//
// Decode (EXACT = false, default): 3inst/mcg feed the unsummed (lo, hi) fp16 halves to the tensor
// core against duplicated activations (two MMAs per tile); mul1 MMAs the exact integers
// h = 1024 + bytesum and applies K_INV * acc + K_BIAS * sum(x) after the reduction. Both use the
// unrounded codebook value instead of its fp16 rounding (<= 0.5 ulp per weight). EXACT = true decodes
// every weight to the bit-exact fp16 value (one MMA per tile).
//
// Accumulation order: prologue x * suh in fp32, fp32 Hadamard, * prescale / sqrt(128), one fp16
// round (the MMA operand). Products in the tensor core with fp32 accumulation; each warp accumulates
// its k-tiles in increasing order, k-group partials are summed in fixed order, segment partials in
// CTA order. Epilogue: fp32 Hadamard per 128 columns, * svh, * token scale / prescale.
// Deterministic for a given grid; graph capturable (fixed workspace, self-resetting tickets).
#pragma once

#include "exl3_lane_decode.cuh"

#define EXL3G_KG 2                         // k-groups per CTA
#define EXL3G_NG 2                         // n-groups per CTA (8 tiles each)
#define EXL3G_WARPS (EXL3G_KG * EXL3G_NG)
#define EXL3G_THREADS (32 * EXL3G_WARPS)
#define EXL3G_MAX_M 4                      // tokens per leader (mma N columns used)
#define EXL3G_MAX_PAIRS 64
#define EXL3G_STAGES 3

namespace exl3g {

struct DecodeArgs
{
    const half* x;              // [tokens, H] fp16 input divided by xscale (row stride H)
    const float* xscale;        // [tokens] per-token power-of-two scale (multiplies the outputs)
    const int* eid;             // [n_pairs] expert per pair, pair p = token * topk + slot
    const float* wt;            // [n_pairs] route weight
    int n_pairs;
    int topk;
    int H;                      // hidden width (gate/up in, down out)
    int I;                      // intermediate width (gate/up out, down in)
    const int64_t* g_tr; const int64_t* g_su; const int64_t* g_sv;
    const int64_t* u_tr; const int64_t* u_su; const int64_t* u_sv;
    const int64_t* d_tr; const int64_t* d_su; const int64_t* d_sv;
    float limit;
    float ps13;                 // power-of-two prescale of the rotated gate/up input
    float ps2;                  // power-of-two prescale of the rotated down input
    __nv_bfloat16* h;           // [n_pairs, I]
    float* ypair;               // [n_pairs, H], probe only (unrounded fp32)
    __nv_bfloat16* ypair16;     // [n_pairs, H], rounded down rows (half the VRAM of fp32)
    float* y;                   // [tokens, H]
    float* part;                // stream-K partials
    int* tickets;               // [units], zero, self-resetting
    int* comb;                  // [H / 128], zero, self-resetting
    int xs_rows;                // k-tile rows of rotated input the dynamic smem holds per half
    float* probe_gu;            // non-null: operator probe, stage 0 stores fp32 [n_pairs, 2I] (gate | up)
                                // and stage 2 stores unrounded fp32 ypair rows without the combine
};

struct Shared
{
    int pair[EXL3G_MAX_M];
    int m;
    int last;
    int nlead;
    int lead[EXL3G_MAX_PAIRS];
    float xseg[2][EXL3G_MAX_M];
};

// Stage geometry. STG 0: gate+up (two halves of 8 tiles per k-tile row), 2: down (one half).
template <int STG>
struct Geo
{
    static constexpr bool DOWN = STG == 2;
    static constexpr int ROWS = DOWN ? 2 * EXL3G_KG : EXL3G_KG;     // k-tile rows per iteration
    static constexpr int OUTW = DOWN ? 128 : 256;                   // fp32 outputs per token per unit
    static constexpr int NPART = DOWN ? EXL3G_WARPS : EXL3G_KG;     // intra-CTA partials
    static constexpr int HALVES = DOWN ? 1 : 2;
};

__host__ __device__ inline int xs_bytes(int rows, int halves)
{
    // rotated input [half][row][m][q] uint2, plus mul1 row sums [half][m][row] fp32
    return halves * rows * (EXL3G_MAX_M * 4 * 8 + EXL3G_MAX_M * 4);
}

__host__ __device__ inline int red_bytes(int stg)
{
    const int outw = stg == 2 ? 128 : 256;
    const int npart = stg == 2 ? EXL3G_WARPS : EXL3G_KG;
    return (npart + 1) * EXL3G_MAX_M * outw * 4;
}

__host__ __device__ inline int ring_bytes(int K)
{
    return EXL3G_STAGES * 2 * EXL3G_KG * 8 * (8 * K) * 4;
}

__host__ __device__ inline int decode_smem(int stg, int K, int rows)
{
    const int halves = stg == 2 ? 1 : 2;
    const int a = xs_bytes(rows, halves), r = red_bytes(stg);
    return (a > r ? a : r) + ring_bytes(K);
}

// k-tile rows of rotated input a segment of at most L iterations needs (Hadamard-block aligned)
__host__ __device__ inline int rows_for(int stg, int L)
{
    const int rows = stg == 2 ? 2 * EXL3G_KG : EXL3G_KG;
    return ((L * rows + 7) / 8 + 1) * 8;
}

// One tile x the warp's tokens. bx = {x[2q], x[2q+1]}, {x[2q+8], x[2q+9]} of token lane / 4.
template <int K, int CB, bool EXACT>
__device__ __forceinline__ void tile_mma(uint32_t a, uint32_t b, const exl3l::LaneWin<K>& w, uint2 bx,
                                         uint32_t be0, uint32_t be1, uint32_t bo0, uint32_t bo1, float (&acc)[4])
{
    using namespace exl3l;
    uint32_t st[8];
    if constexpr (CB == EXL3L_CB_MUL1 && !EXACT) states8_alu<K>(a, b, w, st);
    else states8<K>(a, b, w, st);
    if constexpr (EXACT)
    {
        const uint32_t d01 = decode_2<CB>(st[0], st[1]);
        const uint32_t d23 = decode_2<CB>(st[2], st[3]);
        const uint32_t d45 = decode_2<CB>(st[4], st[5]);
        const uint32_t d67 = decode_2<CB>(st[6], st[7]);
        mma16816(acc, d01, d45, d23, d67, bx.x, bx.y);
    }
    else if constexpr (CB == EXL3L_CB_MUL1)
    {
        uint32_t h[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) h[i] = mul1_pack(st[2 * i] * 0x83DCD12Du, st[2 * i + 1] * 0x83DCD12Du);
        mma16816(acc, h[0], h[2], h[1], h[3], bx.x, bx.y);
    }
    else
    {
        uint32_t p[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) p[j] = raw_1<CB>(st[j]);
        mma16816(acc, p[0], p[4], p[2], p[6], be0, be1);  // real k = 2q, 2q+8
        mma16816(acc, p[1], p[5], p[3], p[7], bo0, bo1);  // real k = 2q+1, 2q+9
    }
}

// One stream-K segment: iterations [it0, it1) of unit u (leader pair p, output block jb = u % njb)
// run by CTA c with L iterations per CTA.
template <int K, int CB, bool EXACT, int STG>
__device__ __forceinline__ void segment(const DecodeArgs& a, Shared& S, int L, int p, int u, int it0, int it1, int c)
{
    using G = Geo<STG>;
    using namespace exl3l;
    constexpr bool RAW_MUL1 = CB == EXL3L_CB_MUL1 && !EXACT;
    extern __shared__ __align__(16) unsigned char smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int TK = (G::DOWN ? a.I : a.H) >> 4;            // k-tile rows of the projection
    const int TN = (G::DOWN ? a.H : a.I) >> 4;            // n-tiles per k-tile row of one trellis
    const int NJB = TN >> 3;                              // 128-column units per pair
    const int NIT = TK / G::ROWS;
    const int jb = u % NJB;
    __syncthreads();  // the previous segment of this CTA is done with shared memory
    if (p >= a.n_pairs) return;
    const int* eid = a.eid;
    const int e = eid[p];

    // device-side grouping of pairs sharing this expert (uniform across the CTA)
    if (warp == 0)
    {
        int rank = 0;
        for (int q0 = 0; q0 < p; q0 += 32)
        {
            const int q = q0 + lane;
            rank += __popc(__ballot_sync(0xffffffffu, q < p && eid[q] == e));
        }
        int m = 0;
        if ((rank & (EXL3G_MAX_M - 1)) == 0)
        {
            for (int q0 = p; q0 < a.n_pairs && m < EXL3G_MAX_M; q0 += 32)
            {
                const int q = q0 + lane;
                const bool hit = q < a.n_pairs && eid[q] == e;
                const unsigned bal = __ballot_sync(0xffffffffu, hit);
                const int idx = m + __popc(bal & ((1u << lane) - 1u));
                if (hit && idx < EXL3G_MAX_M) S.pair[idx] = q;
                m = min(EXL3G_MAX_M, m + __popc(bal));
            }
        }
        if (lane == 0) S.m = m;
    }
    __syncthreads();
    const int M = S.m;
    if (M == 0) return;

    const half* svh0 = reinterpret_cast<const half*>(G::DOWN ? a.d_sv[e] : a.g_sv[e]) + jb * 128;
    const half* svh1 = G::DOWN ? svh0 : reinterpret_cast<const half*>(a.u_sv[e]) + jb * 128;

    // cp.async ring of trellis stages, issued before the prologue so its latency overlaps it.
    // Ring row rr: stage 0 = k-tile row rr / 2 of half rr % 2 (gate | up); stage 2 = k-tile row rr.
    const int ng = warp % EXL3G_NG, kg = warp / EXL3G_NG;
    constexpr int TW = 8 * K;
    constexpr int ROW_WORDS = 8 * TW;
    constexpr int STAGE_WORDS = 2 * EXL3G_KG * ROW_WORDS;
    const int rows_cap = a.xs_rows;
    const int xs_region = max(xs_bytes(rows_cap, G::HALVES), red_bytes(STG));
    uint32_t* ring = reinterpret_cast<uint32_t*>(smem + xs_region);
    const uint32_t* tb0 = reinterpret_cast<const uint32_t*>(G::DOWN ? a.d_tr[e] : a.g_tr[e]);
    const uint32_t* tb1 = G::DOWN ? tb0 : reinterpret_cast<const uint32_t*>(a.u_tr[e]);
    const long long it_step = (long long)G::ROWS * TN * TW;
    constexpr int CHUNKS = STAGE_WORDS / 4;
    constexpr int CPT = (CHUNKS + EXL3G_THREADS - 1) / EXL3G_THREADS;
    const uint32_t* csrc[CPT];
    unsigned cdst[CPT];
    bool cok[CPT];
    #pragma unroll
    for (int j = 0; j < CPT; ++j)
    {
        const int ch = tid + j * EXL3G_THREADS;
        cok[j] = ch < CHUNKS;
        const int w = (cok[j] ? ch : 0) * 4;
        const int rr = w / ROW_WORDS, off = w % ROW_WORDS;
        if constexpr (G::DOWN) csrc[j] = tb0 + ((long long)rr * TN + 8 * jb) * TW + off;
        else csrc[j] = ((rr & 1) ? tb1 : tb0) + ((long long)(rr >> 1) * TN + 8 * jb) * TW + off;
        cdst[j] = (unsigned)__cvta_generic_to_shared(ring + w);
    }
    auto issue = [&](int it) {
        if (it < it1)
        {
            #pragma unroll
            for (int j = 0; j < CPT; ++j)
            {
                if (cok[j])
                {
                    const uint32_t* src = csrc[j] + (long long)it * it_step;
                    const unsigned d = cdst[j] + (unsigned)(((it - it0) % EXL3G_STAGES) * STAGE_WORDS * 4);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
                }
            }
        }
        cp_async_commit();
    };
    #pragma unroll 1
    for (int i = 0; i < EXL3G_STAGES - 1; ++i) issue(it0 + i);

    // Rotated input of the Hadamard blocks overlapping this segment's k-tile rows, as B fragments:
    // xs[half][tkr][m][q] = {x[2q], x[2q+1]}, {x[2q+8], x[2q+9]} of k-tile row tk0 + tkr.
    const int blk0 = it0 * G::ROWS / 8, nblk = (it1 * G::ROWS + 7) / 8 - blk0;
    const int tk0 = blk0 * 8;
    const int half_words = rows_cap * EXL3G_MAX_M * 4;   // uint2 per half
    uint2* xs = reinterpret_cast<uint2*>(smem);
    __half* xh = reinterpret_cast<__half*>(smem);
    float* xsum = reinterpret_cast<float*>(smem + G::HALVES * rows_cap * EXL3G_MAX_M * 4 * 8);  // [half][m][row]

    const float rs = EXL3L_RSQRT128 * (G::DOWN ? a.ps2 : a.ps13);
    for (int job = warp; job < G::HALVES * M * nblk; job += EXL3G_WARPS)
    {
        const int hf = job / (M * nblk), r = job % (M * nblk);
        const int m = r / nblk, blk = blk0 + r % nblk;
        const int k0 = blk * 128 + 4 * lane;
        float v[4], s[4];
        if constexpr (G::DOWN) load4(a.h + (long long)S.pair[m] * a.I + k0, v);
        else load4(a.x + (long long)(S.pair[m] / a.topk) * a.H + k0, v);
        const half* su = reinterpret_cast<const half*>(G::DOWN ? a.d_su[e] : (hf ? a.u_su[e] : a.g_su[e]));
        load4(su + k0, s);
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        had128(v, lane);
        float xs_sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int k = k0 + j, tkr = (k >> 4) - tk0, rr = k & 15;
            const int q = (rr & 7) >> 1, slot = ((rr >> 3) << 1) | (rr & 1);
            const __half hv = __float2half_rn(v[j] * rs);
            xh[hf * half_words * 4 + ((((tkr * EXL3G_MAX_M + m) * 4 + q) << 2) + slot)] = hv;
            xs_sum += __half2float(hv);
        }
        if constexpr (RAW_MUL1)
        {
            xs_sum += __shfl_xor_sync(0xffffffffu, xs_sum, 1);
            xs_sum += __shfl_xor_sync(0xffffffffu, xs_sum, 2);
            if ((lane & 3) == 0) xsum[(hf * EXL3G_MAX_M + m) * rows_cap + (blk * 8 - tk0) + (lane >> 2)] = xs_sum;
        }
    }
    __syncthreads();

    const LaneWin<K> win(lane);
    const int bm = lane >> 2, bq = lane & 3;
    const bool bvalid = bm < M;
    float acc[8][4];
    #pragma unroll
    for (int t = 0; t < 8; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
    const int woff = (kg * 2 + ng) * ROW_WORDS;
    const uint2* xsw = xs + (G::DOWN ? 0 : ng * half_words);

    #pragma unroll 1
    for (int it = it0; it < it1; ++it)
    {
        cp_async_wait<EXL3G_STAGES - 2>();
        __syncthreads();  // stage `it` visible to all warps; stage it-1 fully consumed
        issue(it + EXL3G_STAGES - 1);
        const uint32_t* tw = ring + ((it - it0) % EXL3G_STAGES) * STAGE_WORDS + woff;
        const int tk = G::DOWN ? it * G::ROWS + 2 * kg + ng : it * G::ROWS + kg;
        uint2 bx = make_uint2(0u, 0u);
        if (bvalid) bx = xsw[((tk - tk0) * EXL3G_MAX_M + bm) * 4 + bq];
        const uint32_t be0 = prmt(bx.x, bx.x, 0x1010u), be1 = prmt(bx.y, bx.y, 0x1010u);
        const uint32_t bo0 = prmt(bx.x, bx.x, 0x3232u), bo1 = prmt(bx.y, bx.y, 0x3232u);
        #pragma unroll
        for (int t = 0; t < 8; ++t)
            tile_mma<K, CB, EXACT>(tw[t * TW + win.ia], tw[t * TW + win.ib], win, bx, be0, be1, bo0, bo1, acc[t]);
    }
    cp_async_wait<0>();
    __syncthreads();  // the rotated input is no longer needed

    if constexpr (RAW_MUL1)
    {
        // fixed-order segment sums of the fp16 rotated input (per half, per token)
        for (int job = warp; job < G::HALVES * M; job += EXL3G_WARPS)
        {
            const int hf = job / M, m = job % M;
            float t = 0.f;
            for (int r = it0 * G::ROWS + lane; r < it1 * G::ROWS; r += 32)
                t += xsum[(hf * EXL3G_MAX_M + m) * rows_cap + (r - tk0)];
            #pragma unroll
            for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
            if (lane == 0) S.xseg[hf][m] = t;
        }
    }
    __syncthreads();

    // intra-CTA reduction: red[NPART][m][OUTW] fp32 (stage 0: per k-group; stage 2: per warp)
    constexpr int OW = G::OUTW;
    float* red = reinterpret_cast<float*>(smem);
    float* z = red + G::NPART * EXL3G_MAX_M * OW;
    {
        const int g = lane >> 2, q = lane & 3;
        const int pi = G::DOWN ? warp : kg;
        #pragma unroll
        for (int t = 0; t < 8; ++t)
        {
            const int col = (G::DOWN ? t : 8 * ng + t) * 16 + g;
            const int m0 = 2 * q, m1 = 2 * q + 1;
            if (m0 < M)
            {
                red[(pi * EXL3G_MAX_M + m0) * OW + col] = acc[t][0];
                red[(pi * EXL3G_MAX_M + m0) * OW + col + 8] = acc[t][2];
            }
            if (m1 < M)
            {
                red[(pi * EXL3G_MAX_M + m1) * OW + col] = acc[t][1];
                red[(pi * EXL3G_MAX_M + m1) * OW + col + 8] = acc[t][3];
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < M * OW; i += EXL3G_THREADS)
    {
        const int m = i / OW, col = i % OW;
        float s = red[m * OW + col];
        #pragma unroll
        for (int g = 1; g < G::NPART; ++g) s += red[(g * EXL3G_MAX_M + m) * OW + col];
        if constexpr (RAW_MUL1) s = fmaf(s, k_inv(), k_bias() * S.xseg[col >> 7][m]);
        z[m * OW + col] = s;
    }
    __syncthreads();

    // stream-K: a unit split over CTAs c_first..c_last -> partials + ticket, the last arrival finishes
    const int c_first = (int)(((long long)u * NIT) / L), c_last = (int)(((long long)u * NIT + NIT - 1) / L);
    if (c_last > c_first)
    {
        float* mine = a.part + (long long)(u + c) * (EXL3G_MAX_M * OW);
        for (int i = tid; i < M * OW; i += EXL3G_THREADS) __stcg(mine + i, z[i]);
        __threadfence();
        __syncthreads();
        if (tid == 0)
        {
            const int done = atomicAdd(a.tickets + u, 1);
            S.last = done == c_last - c_first;
            if (S.last) a.tickets[u] = 0;  // self-reset for the next launch / graph replay
        }
        __syncthreads();
        if (!S.last) return;
        __threadfence();
        for (int i = tid; i < M * OW; i += EXL3G_THREADS)
        {
            float s = 0.f;
            for (int cc = c_first; cc <= c_last; ++cc) s += __ldcg(a.part + (long long)(u + cc) * (EXL3G_MAX_M * OW) + i);
            z[i] = s;
        }
        __syncthreads();
    }

    // output Hadamard * svh: warp per (token, 128-column block)
    const float ors = EXL3L_RSQRT128 / (G::DOWN ? a.ps2 : a.ps13);
    for (int job = warp; job < M * (OW / 128); job += EXL3G_WARPS)
    {
        const int m = job / (OW / 128), hf = job % (OW / 128);
        float v[4], sv[4];
        load4(z + m * OW + hf * 128 + 4 * lane, v);
        had128(v, lane);
        load4((hf ? svh1 : svh0) + 4 * lane, sv);
        const float sc = G::DOWN ? ors : ors * a.xscale[S.pair[m] / a.topk];
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * sc * sv[j];
        store4(z + m * OW + hf * 128 + 4 * lane, v);
    }
    __syncthreads();

    if (a.probe_gu != nullptr)
    {
        for (int i = tid; i < M * OW; i += EXL3G_THREADS)
        {
            const int m = i / OW, col = i % OW;
            const long long row = S.pair[m];
            if constexpr (G::DOWN) a.ypair[row * a.H + jb * 128 + col] = z[i];
            else a.probe_gu[row * 2 * a.I + (col >> 7) * a.I + jb * 128 + (col & 127)] = z[i];
        }
        return;
    }
    if constexpr (!G::DOWN)
    {
        for (int i = tid; i < M * 128; i += EXL3G_THREADS)
        {
            const int m = i >> 7, col = i & 127;
            const int pm = S.pair[m];
            const float hv = swiglu_bf16(z[m * 256 + col], z[m * 256 + 128 + col], a.wt[pm], a.limit);
            a.h[(long long)pm * a.I + jb * 128 + col] = __float2bfloat16_rn(hv);
        }
    }
    else
    {
        for (int i = tid; i < M * 32; i += EXL3G_THREADS)
        {
            const int m = i >> 5, l = i & 31;
            float v[4];
            load4(z + m * 128 + 4 * l, v);
            store4_bf16(a.ypair16 + (long long)S.pair[m] * a.H + jb * 128 + 4 * l, v);
        }
        // the last unit of this 128-column block sums each token's pair rows in slot order
        __threadfence();
        __syncthreads();
        if (tid == 0)
        {
            const int done = atomicAdd(a.comb + jb, 1);
            S.last = done == S.nlead - 1;
            if (S.last) a.comb[jb] = 0;
        }
        __syncthreads();
        if (!S.last) return;
        __threadfence();
        const int n_tok = a.n_pairs / a.topk;
        for (int i = tid; i < n_tok * 32; i += EXL3G_THREADS)
        {
            const int t = i >> 5, l = i & 31;
            float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < a.topk; ++k)
            {
                float v[4];
                load4_bf16_cg(a.ypair16 + (long long)(t * a.topk + k) * a.H + jb * 128 + 4 * l, v);
                s.x += v[0]; s.y += v[1]; s.z += v[2]; s.w += v[3];
            }
            reinterpret_cast<float4*>(a.y + (long long)t * a.H + jb * 128)[l] = s;
        }
    }
}

// Warp 0 lists the leader pairs (rank % 4 == 0 among same-expert pairs), ascending.
__device__ __forceinline__ void list_leaders(const DecodeArgs& a, Shared& S)
{
    const int lane = threadIdx.x & 31;
    if (threadIdx.x < 32)
    {
        int n = 0;
        for (int q0 = 0; q0 < a.n_pairs; q0 += 32)
        {
            const int q = q0 + lane;
            bool lead = false;
            if (q < a.n_pairs)
            {
                const int e = a.eid[q];
                int rank = 0;
                for (int r = 0; r < q; ++r) rank += (a.eid[r] == e);
                lead = (rank & (EXL3G_MAX_M - 1)) == 0;
            }
            const unsigned bal = __ballot_sync(0xffffffffu, lead);
            if (lead) S.lead[n + __popc(bal & ((1u << lane) - 1u))] = q;
            n += __popc(bal);
        }
        if (lane == 0) S.nlead = n;
    }
    __syncthreads();
}

template <int K, int CB, bool EXACT, int STG>
__global__ void __launch_bounds__(EXL3G_THREADS, 4) cutlass_decode_kernel(const DecodeArgs a)
{
    using G = Geo<STG>;
    __shared__ Shared S;
    list_leaders(a, S);
    const int TK = (G::DOWN ? a.I : a.H) >> 4;
    const int NJB = (G::DOWN ? a.H : a.I) >> 7;
    const int NIT = TK / G::ROWS;
    const long long T = (long long)S.nlead * NJB * NIT;
    int L = (int)((T + gridDim.x - 1) / gridDim.x);
    if (L < 1) L = 1;
    const int c = blockIdx.x;
    long long pos = (long long)c * L;
    const long long end = pos + L < T ? pos + L : T;
    while (pos < end)
    {
        const int u = (int)(pos / NIT), it0 = (int)(pos % NIT);
        const int it1 = (int)(end - pos < NIT - it0 ? it0 + (end - pos) : NIT);
        segment<K, CB, EXACT, STG>(a, S, L, S.lead[u / NJB], u, it0, it1, c);
        pos += it1 - it0;
    }
}

}  // namespace exl3g
