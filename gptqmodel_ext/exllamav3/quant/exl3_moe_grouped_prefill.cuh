// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Grouped EXL3 routed-expert prefill: tensor-core grouped GEMMs over an expert plan.
//
// Plan (built by the host front end, graph capturable): the (token, expert) pairs are sorted by
// expert (stable); slot s holds pair order[s]. Group g covers slots [grp_start[g], grp_start[g+1])
// of expert grp_expert[g], at most 64 rows; *ntiles groups are live.
//
//   rotate     xg[s] = fp16(ps13 * had(x[tok(s)] * suh_gate[e]) / sqrt(128)), xu[s] likewise with
//              suh_up: gate and up are separate EXL3 matrices with their own suh.
//   gate/up    per CTA one group x 128 intermediate columns of gate and the same 128 of up. Trellis
//              tiles decode straight into mma A fragments of Q^T (output columns are the M operand,
//              tokens the N operand in steps of 8, so a group of r rows costs ceil(r/8) MMAs per
//              tile). Epilogue: fp32 Hadamard, * svh * token scale, the V4.1 SwiGLU with route weight
//              (BF16 boundaries as the reference), and, because the CTA's 128 columns are exactly one
//              down-projection Hadamard block, the down projection's input rotation:
//              xr[s] = fp16(ps2 * had(h * suh_down[e]) / sqrt(128)).
//   down       per CTA one group (two when the next group has the same expert, so the decoded tile
//              serves up to 128 rows) x 256 output columns; trellis tiles decode into B fragments,
//              the rotated activation is the A operand. Epilogue: fp32 Hadamard, * svh / ps2, BF16
//              round (the reference down projection returns BF16), BF16 rows in slot order.
//   combine    y[t] = sum_{j < topk} yslot[inv[t * topk + j]] in j order (fp32).
//
// Weights decode to the exact fp16 codebook values (bit-identical to quant/codebook.cuh).
// Accumulation: fp32 MMA accumulation over ascending k; fixed-order Hadamard butterflies. Each
// output element has exactly one writer; no atomics; results do not depend on scheduling.
// sm80-correct: mma.sync m16n8k16, ldmatrix and cp.async only.
#pragma once

#include "exl3_lane_decode.cuh"

namespace exl3p {

using namespace exl3l;

struct PrefillArgs
{
    const half* x;              // [tokens, H] fp16 input divided by xscale
    const float* xscale;        // [tokens]
    const int* pair_tok;        // [slots] token of slot s
    const float* wt_sorted;     // [slots] route weight of slot s
    const int* grp_expert;      // [cap] expert of group g
    const int* grp_start;       // [cap + 1]
    const int* ntiles;          // [1] live groups
    int grp_begin;              // first group in this launch's chunk
    int grp_end;                // exclusive end of this chunk (also clamped to *ntiles)
    int H, I;
    const int64_t* g_tr; const int64_t* g_su; const int64_t* g_sv;
    const int64_t* u_tr; const int64_t* u_su; const int64_t* u_sv;
    const int64_t* d_tr; const int64_t* d_su; const int64_t* d_sv;
    float limit, ps13, ps2;
    half* xg;                   // [chunk slots, H] rotated gate input, indexed by slot - slot_base
    half* xu;                   // [chunk slots, H] rotated up input, indexed by slot - slot_base
    half* xr;                   // [chunk slots, I] rotated down input, indexed by slot - slot_base
    float* yslot;               // [slots, H] probe rows only (unrounded fp32)
    __nv_bfloat16* yslot16;     // [slots, H] down output rows (BF16-rounded, half VRAM)
    // operator probe (null in normal runs): gate/up write unrounded fp32 [pairs, 2I] rows in pair
    // order instead of the SwiGLU, rotate also builds xr from h_probe (bf16 [pairs, I]), and the down
    // projection stores unrounded rows
    float* probe_gu;
    const __nv_bfloat16* h_probe;
    const int* order;           // [slots] pair of slot s
};

// Exclusive upper bound of the groups this launch owns.  The down-projection
// pairs two adjacent groups of the same expert, so when the next group is the
// odd partner of the chunk's last group, include it in this chunk's rotate and
// gate/up range.  The partner's own chunk skips its down pair through the
// global parity, so the pairing matches the unchunked launch bit for bit.
__device__ __forceinline__ int prefill_chunk_end(const PrefillArgs& a)
{
    const int total = *a.ntiles;
    int g1 = a.grp_end < total ? a.grp_end : total;
    if (g1 > a.grp_begin && g1 < total && a.grp_expert[g1] == a.grp_expert[g1 - 1])
    {
        int j = 0;
        for (int k = g1 - 1; k > 0 && a.grp_expert[k - 1] == a.grp_expert[g1 - 1]; --k) ++j;
        if ((j & 1) == 0) ++g1;  // the next group is this group's odd partner
    }
    return g1;
}

// ---------------------------------------------------------------------------------------------
// rotate: grid (group capacity, ceil(H / 1024)), block 256; warp w owns 128-chunk blockIdx.y * 8 + w
static __global__ void __launch_bounds__(256) cutlass_rotate_kernel(const PrefillArgs a)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int chunk = blockIdx.y * 8 + warp;
    if (chunk * 128 >= a.H) return;
    const int k0 = chunk * 128 + lane * 4;
    const int g1 = prefill_chunk_end(a);
    const int slot_base = a.grp_start[a.grp_begin];
    const float rs = EXL3L_RSQRT128 * a.ps13;
    for (int grp = a.grp_begin + blockIdx.x; grp < g1; grp += gridDim.x)
    {
        const int e = a.grp_expert[grp];
        const int p0 = a.grp_start[grp], p1 = a.grp_start[grp + 1];
        float sg[4], su[4];
        load4(reinterpret_cast<const half*>(a.g_su[e]) + k0, sg);
        load4(reinterpret_cast<const half*>(a.u_su[e]) + k0, su);
        for (int p = p0, lp = p0 - slot_base; p < p1; ++p, ++lp)
        {
            float v[4], g[4], u[4];
            load4(a.x + (long long)a.pair_tok[p] * a.H + k0, v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { g[j] = v[j] * sg[j]; u[j] = v[j] * su[j]; }
            had128(g, lane);
            had128(u, lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { g[j] *= rs; u[j] *= rs; }
            store4(a.xg + (long long)lp * a.H + k0, g);
            store4(a.xu + (long long)lp * a.H + k0, u);
        }
        if (a.h_probe != nullptr && chunk * 128 < a.I)
        {
            float sd[4];
            load4(reinterpret_cast<const half*>(a.d_su[e]) + k0, sd);
            for (int p = p0, lp = p0 - slot_base; p < p1; ++p, ++lp)
            {
                float v[4];
                load4(a.h_probe + (long long)a.order[p] * a.I + k0, v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sd[j];
                had128(v, lane);
                #pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= EXL3L_RSQRT128 * a.ps2;
                store4(a.xr + (long long)lp * a.I + k0, v);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// gate/up grouped GEMM
constexpr int BM = 64;        // rows per group
constexpr int BNH = 128;      // output columns per half (one Hadamard block)
constexpr int BK = 64;        // K per pipeline stage (4 x k16)
constexpr int NTHR = 256;     // 8 warps: warps 0-3 gate, 4-7 up
constexpr int STAGES = 3;
constexpr int EPI_PITCH = 2 * BNH + 4;

// 64 fp16 per row (128 B): XOR-swizzled 16-byte chunks so an ldmatrix phase hits 8 bank groups
__device__ __forceinline__ int xs_off(int r, int c) { return r * (BK * 2) + ((c ^ (r & 7)) << 4); }

template <int K>
__host__ __device__ constexpr int w13_stage_bytes() { return (BK / 16) * 2 * 8 * (32 * K) + 2 * BM * BK * 2; }

template <int K>
__host__ __device__ constexpr int w13_smem_bytes()
{
    return STAGES * w13_stage_bytes<K>() > BM * EPI_PITCH * 4 ? STAGES * w13_stage_bytes<K>() : BM * EPI_PITCH * 4;
}

template <int K, int CB, int NJP>
__device__ __forceinline__ void w13_group_mma(uint8_t* smem, const PrefillArgs& a, const uint16_t* tg,
                                              const uint16_t* tu, int p0, int M)
{
    constexpr int TILE_B = 32 * K;
    constexpr int W_STAGE = (BK / 16) * 2 * 8 * TILE_B;
    constexpr int X_BYTES = BM * BK * 2;
    constexpr int STAGE = W_STAGE + 2 * X_BYTES;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int half_id = warp >> 2, wq = warp & 3;
    const int ksteps = a.H / BK;
    const long long trow = (long long)(a.I / 16) * 16 * K;  // int16 per k16 tile row of one trellis

    auto load_stage = [&](int ks, int slot) {
        uint8_t* st = smem + slot * STAGE;
        constexpr int W_CHUNKS = W_STAGE / 16;
        constexpr int ROW_CHUNKS = 8 * TILE_B / 16;
        #pragma unroll
        for (int c0 = 0; c0 < W_CHUNKS; c0 += NTHR)
        {
            const int c = c0 + tid;
            if (W_CHUNKS % NTHR == 0 || c < W_CHUNKS)
            {
                const int row = c / ROW_CHUNKS, off = c % ROW_CHUNKS;
                const uint16_t* src = ((row & 1) ? tu : tg) + (ks * (BK / 16) + (row >> 1)) * trow;
                cp_async16(st + c * 16, reinterpret_cast<const uint8_t*>(src) + off * 16);
            }
        }
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf)
        {
            uint8_t* xs = st + W_STAGE + hf * X_BYTES;
            const half* xsrc = hf ? a.xu : a.xg;
            #pragma unroll
            for (int j = 0; j < (16 * NJP * 8 + NTHR - 1) / NTHR; ++j)
            {
                const int i = tid + j * NTHR;
                const int r = i >> 3, c = i & 7;
                if (r < 16 * NJP)
                {
                    const bool ok = r < M;
                    const half* src = ok ? xsrc + (long long)(p0 + r) * a.H + ks * BK + c * 8 : xsrc;
                    cp_async16_zfill(xs + xs_off(r, c), src, ok ? 16 : 0);
                }
            }
        }
    };

    float acc[2][2 * NJP][4];
    #pragma unroll
    for (int x = 0; x < 2; ++x)
        #pragma unroll
        for (int y = 0; y < 2 * NJP; ++y)
            acc[x][y][0] = acc[x][y][1] = acc[x][y][2] = acc[x][y][3] = 0.f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s)
    {
        if (s < ksteps) load_stage(s, s);
        cp_async_commit();
    }

    const LaneWin<K> lw(lane);
    const int wtile0 = (half_id * 8 + wq * 2) * TILE_B;
    const int bl_row = (lane & 7) + ((lane >> 4) << 3);
    const int bl_chunk = (lane >> 3) & 1;
    int xoff[BK / 16];
    #pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) xoff[kk] = bl_row * (BK * 2) + (((2 * kk + bl_chunk) ^ (lane & 7)) << 4);

    for (int ks = 0; ks < ksteps; ++ks)
    {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        {
            const int nxt = ks + STAGES - 1;
            if (nxt < ksteps) load_stage(nxt, nxt % STAGES);
            cp_async_commit();
        }
        const uint8_t* st = smem + (ks % STAGES) * STAGE;
        const uint8_t* wl = st + wtile0;
        const uint8_t* xs = st + W_STAGE + half_id * X_BYTES;
        #pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk)
        {
            uint32_t af[2][4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
            {
                const uint32_t* tw = reinterpret_cast<const uint32_t*>(wl + (kk * 16 + nt) * TILE_B);
                decode_tile_a<K, CB>(tw[lw.ia], tw[lw.ib], lw, af[nt]);
            }
            #pragma unroll
            for (int jp = 0; jp < NJP; ++jp)
            {
                uint32_t b[4];
                ldmatrix_x4(b, xs + xoff[kk] + jp * 16 * (BK * 2));
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt)
                {
                    mma16816(acc[nt][2 * jp], af[nt], b);
                    mma16816(acc[nt][2 * jp + 1], af[nt], b + 2);
                }
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    // acc[nt][j] = out^T[16 cols, 8 rows]: c0/c1 -> (col g, rows 2t/2t+1), c2/c3 -> (col g+8, ...)
    const int g = lane >> 2, t = lane & 3;
    float* epi = reinterpret_cast<float*>(smem);
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
    {
        const int col = half_id * BNH + wq * 32 + nt * 16 + g;
        #pragma unroll
        for (int j = 0; j < 2 * NJP; ++j)
        {
            const int r = j * 8 + 2 * t;
            epi[r * EPI_PITCH + col] = acc[nt][j][0];
            epi[(r + 1) * EPI_PITCH + col] = acc[nt][j][1];
            epi[r * EPI_PITCH + col + 8] = acc[nt][j][2];
            epi[(r + 1) * EPI_PITCH + col + 8] = acc[nt][j][3];
        }
    }
}

// grid (I / 128, group capacity), block 256, dynamic smem w13_smem_bytes<K>()
template <int K, int CB>
__global__ void __launch_bounds__(NTHR, 2) cutlass_w13_kernel(const PrefillArgs a)
{
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nb = blockIdx.x;
    const int g1 = prefill_chunk_end(a);
    const int slot_base = a.grp_start[a.grp_begin];
    for (int grp = a.grp_begin + blockIdx.y; grp < g1; grp += gridDim.y)
    {
        const int e = a.grp_expert[grp];
        const int p0 = a.grp_start[grp];
        const int p0_local = p0 - slot_base;
        const int M = min(a.grp_start[grp + 1] - p0, BM);
        if (M <= 0) continue;
        __syncthreads();  // the previous group's epilogue reads are done
        const uint16_t* tg = reinterpret_cast<const uint16_t*>(a.g_tr[e]) + (long long)nb * 8 * 16 * K;
        const uint16_t* tu = reinterpret_cast<const uint16_t*>(a.u_tr[e]) + (long long)nb * 8 * 16 * K;
        switch ((M + 15) >> 4)
        {
            case 1: w13_group_mma<K, CB, 1>(smem, a, tg, tu, p0_local, M); break;
            case 2: w13_group_mma<K, CB, 2>(smem, a, tg, tu, p0_local, M); break;
            case 3: w13_group_mma<K, CB, 3>(smem, a, tg, tu, p0_local, M); break;
            default: w13_group_mma<K, CB, 4>(smem, a, tg, tu, p0_local, M); break;
        }
        float* epi = reinterpret_cast<float*>(smem);
        __syncthreads();
        const int c0 = nb * BNH + lane * 4;
        float svg[4], svu[4], sud[4];
        load4(reinterpret_cast<const half*>(a.g_sv[e]) + c0, svg);
        load4(reinterpret_cast<const half*>(a.u_sv[e]) + c0, svu);
        load4(reinterpret_cast<const half*>(a.d_su[e]) + c0, sud);
        const float ors = EXL3L_RSQRT128 / a.ps13;
        const float xrs = EXL3L_RSQRT128 * a.ps2;
        for (int r = warp; r < M; r += NTHR / 32)
        {
            const int slot = p0 + r;
            const float sc = ors * a.xscale[a.pair_tok[slot]];
            const float w = a.wt_sorted[slot];
            float* row = epi + r * EPI_PITCH;
            float gg[4], uu[4];
            load4(row + lane * 4, gg);
            load4(row + BNH + lane * 4, uu);
            had128(gg, lane);
            had128(uu, lane);
            if (a.probe_gu != nullptr)
            {
                float* o = a.probe_gu + (long long)a.order[slot] * 2 * a.I + c0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) { gg[j] *= sc * svg[j]; uu[j] *= sc * svu[j]; }
                store4(o, gg);
                store4(o + a.I, uu);
                continue;
            }
            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                v[j] = swiglu_bf16(gg[j] * sc * svg[j], uu[j] * sc * svu[j], w, a.limit) * sud[j];
            had128(v, lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= xrs;
            store4(a.xr + (long long)(slot - slot_base) * a.I + c0, v);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// down grouped GEMM
#define EXL3P_W2_BN 256     // output columns per CTA (two Hadamard blocks)
#define EXL3P_W2_BK 128     // reduction step = one input Hadamard block
#define EXL3P_W2_NTHR 256
// fp32 epilogue staging row pitch (words). 136 == 8 (mod 32): a lane's row offset
// (g8 * pitch) and column offset (2 * t4) then cover all 32 banks without overlap.
#define EXL3P_W2_SLD 136

__device__ __forceinline__ int a_off(int r, int c) { return r * (EXL3P_W2_BK * 2) + ((c ^ (r & 7)) << 4); }

template <int KB, int CB, int WN, int MTMAX, int MT>
__device__ __forceinline__ void w2_kstep(const uint8_t* as, const uint32_t* ts, const LaneWin<KB>& lw,
                                         int al_row, int al_chunk, float (&acc)[MTMAX][2 * WN][4])
{
    constexpr int T_ROW_W = 8 * WN * 8 * KB;  // uint32 words of one k16 row of tiles (8 warps x WN)
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk)
    {
        uint32_t af[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldmatrix_x4(af[mt], as + a_off(mt * 16 + al_row, 2 * kk + al_chunk));
        uint32_t bf[WN][4];
        #pragma unroll
        for (int j = 0; j < WN; ++j)
        {
            const uint32_t* tw = ts + kk * T_ROW_W + j * (8 * KB);
            decode_tile_b<KB, CB>(tw[lw.ia], tw[lw.ib], lw, bf[j]);
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int j = 0; j < WN; ++j)
            {
                mma16816(acc[mt][2 * j], af[mt], bf[j]);
                mma16816(acc[mt][2 * j + 1], af[mt], bf[j] + 2);
            }
    }
}

__host__ __device__ constexpr int w2_pass_smem(int KB, int WN, int MTMAX)
{
    return 2 * (16 * MTMAX * EXL3P_W2_BK * 2 + 8 * (8 * WN) * 32 * KB) > 16 * MTMAX * EXL3P_W2_SLD * 4
               ? 2 * (16 * MTMAX * EXL3P_W2_BK * 2 + 8 * (8 * WN) * 32 * KB)
               : 16 * MTMAX * EXL3P_W2_SLD * 4;
}
__host__ __device__ constexpr int w2_smem(int KB)
{
    return w2_pass_smem(KB, 2, 4) > w2_pass_smem(KB, 1, 8) ? w2_pass_smem(KB, 2, 4) : w2_pass_smem(KB, 1, 8);
}

// One pass: rows [p0, p0 + M) (M <= 16 * MTMAX) x output cols [nc0, nc0 + 128 * WN) of one expert.
template <int KB, int CB, int WN, int MTMAX>
__device__ __forceinline__ void w2_pass(uint8_t* smem, const PrefillArgs& a, const int16_t* te, const half* sve,
                                        int p0, int M, int nc0)
{
    constexpr int RM = 16 * MTMAX;
    constexpr int NC = 8 * 16 * WN;
    constexpr int A_BYTES = RM * EXL3P_W2_BK * 2;
    constexpr int T_ROW = NC / 16 * 32 * KB;
    constexpr int T_BYTES = 8 * T_ROW;
    const int K = a.I, ldx = a.I, tiles_n = a.H >> 4;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g8 = lane >> 2, t4 = lane & 3;
    const int al_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int al_chunk = lane >> 4;
    const int mt_live = (M + 15) >> 4;
    const int rows16 = mt_live * 16;
    const int slot_base = a.grp_start[a.grp_begin];
    const half* xr_base = a.xr - (long long)slot_base * ldx;
    const LaneWin<KB> lw(lane);

    auto load_stage = [&](int buf, int k0) {
        #pragma unroll
        for (int j = 0; j < RM / 16; ++j)
        {
            const int i = tid + j * EXL3P_W2_NTHR;
            const int r = i >> 4, c = i & 15;
            if (r >= rows16) break;
            const bool ok = r < M;
            const half* src = ok ? xr_base + (long long)(p0 + r) * ldx + k0 + 8 * c : a.xr;
            cp_async16_zfill(smem + buf * A_BYTES + a_off(r, c), src, ok ? 16 : 0);
        }
        constexpr int CPR = T_ROW / 16;
        #pragma unroll
        for (int i = tid; i < 8 * CPR; i += EXL3P_W2_NTHR)
        {
            const int kt = i / CPR, c = i - kt * CPR;
            const int16_t* src = te + ((long long)((k0 >> 4) + kt) * tiles_n + (nc0 >> 4)) * (16 * KB) + 8 * c;
            cp_async16(smem + 2 * A_BYTES + buf * T_BYTES + kt * T_ROW + 16 * c, src);
        }
        cp_async_commit();
    };

    float acc[MTMAX][2 * WN][4];
    #pragma unroll
    for (int mt = 0; mt < MTMAX; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 2 * WN; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

    const int nk = K / EXL3P_W2_BK;
    __syncthreads();  // the previous pass's epilogue staging is done
    load_stage(0, 0);
    for (int ks = 0; ks < nk; ++ks)
    {
        const int buf = ks & 1;
        cp_async_wait<0>();
        __syncthreads();
        if (ks + 1 < nk) load_stage(buf ^ 1, (ks + 1) * EXL3P_W2_BK);
        const uint8_t* as = smem + buf * A_BYTES;
        const uint32_t* ts = reinterpret_cast<const uint32_t*>(smem + 2 * A_BYTES + buf * T_BYTES) + warp * WN * (8 * KB);
#define EXL3P_KSTEP_CASE(MTC) \
        case MTC: if constexpr (MTC <= MTMAX) w2_kstep<KB, CB, WN, MTMAX, MTC>(as, ts, lw, al_row, al_chunk, acc); break;
        switch (mt_live)
        {
            EXL3P_KSTEP_CASE(1) EXL3P_KSTEP_CASE(2) EXL3P_KSTEP_CASE(3) EXL3P_KSTEP_CASE(4)
            EXL3P_KSTEP_CASE(5) EXL3P_KSTEP_CASE(6) EXL3P_KSTEP_CASE(7) EXL3P_KSTEP_CASE(8)
        }
#undef EXL3P_KSTEP_CASE
    }
    __syncthreads();  // the fp32 staging below overlays the operand buffers

    float* stg = reinterpret_cast<float*>(smem);
    constexpr int WPB = 128 / (16 * WN);  // warps per Hadamard block
    const float ors = EXL3L_RSQRT128 / a.ps2;
    #pragma unroll
    for (int hb = 0; hb < NC / 128; ++hb)
    {
        if (warp / WPB == hb)
        {
            #pragma unroll
            for (int mt = 0; mt < MTMAX; ++mt)
            {
                if (mt < mt_live)
                {
                    #pragma unroll
                    for (int nt = 0; nt < 2 * WN; ++nt)
                    {
                        const int r = mt * 16 + g8;
                        const int c = (warp % WPB) * (16 * WN) + nt * 8 + 2 * t4;
                        *reinterpret_cast<float2*>(stg + r * EXL3P_W2_SLD + c) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                        *reinterpret_cast<float2*>(stg + (r + 8) * EXL3P_W2_SLD + c) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                    }
                }
            }
        }
        __syncthreads();
        const int n0 = nc0 + hb * 128 + 4 * lane;
        float sv[4];
        load4(sve + n0, sv);
        for (int rr = 0; rr < RM / 8; ++rr)
        {
            const int r = warp * (RM / 8) + rr;
            if (r >= M) break;
            float v[4];
            load4(stg + r * EXL3P_W2_SLD + 4 * lane, v);
            had128(v, lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = v[j] * ors * sv[j];
            if (a.probe_gu == nullptr)
            {
                store4_bf16(a.yslot16 + (long long)(p0 + r) * a.H + n0, v);
            }
            else
            {
                store4(a.yslot + (long long)a.order[p0 + r] * a.H + n0, v);
            }
        }
        __syncthreads();
    }
}

// grid (H / 256, group capacity), block 256, dynamic smem w2_smem(KB)
template <int KB, int CB>
__global__ void __launch_bounds__(EXL3P_W2_NTHR, 2) cutlass_w2_kernel(const PrefillArgs a)
{
    extern __shared__ __align__(128) uint8_t smem[];
    const int n_blk = blockIdx.x * EXL3P_W2_BN;
    const int g1 = prefill_chunk_end(a);
    for (int grp = a.grp_begin + blockIdx.y; grp < g1; grp += gridDim.y)
    {
        const int e = a.grp_expert[grp];
        int j = 0;  // index of this group within its expert's contiguous run
        for (int k = grp; k > 0 && a.grp_expert[k - 1] == e; --k) ++j;
        if (j & 1) continue;  // the even partner owns it
        const int p0 = a.grp_start[grp];
        const int pend = (grp + 1 < g1 && a.grp_expert[grp + 1] == e) ? a.grp_start[grp + 2] : a.grp_start[grp + 1];
        const int M = pend - p0;
        if (M <= 0) continue;
        const int16_t* te = reinterpret_cast<const int16_t*>(a.d_tr[e]);
        const half* sve = reinterpret_cast<const half*>(a.d_sv[e]);
        if (M <= 64)
        {
            w2_pass<KB, CB, 2, 4>(smem, a, te, sve, p0, M, n_blk);
        }
        else
        {
            w2_pass<KB, CB, 1, 8>(smem, a, te, sve, p0, M, n_blk);
            w2_pass<KB, CB, 1, 8>(smem, a, te, sve, p0, M, n_blk + 128);
        }
    }
}

// y[t] = sum_j yslot[inv[t * topk + j]], j ascending. grid (tokens), block 128, 4-wide per thread
static __global__ void __launch_bounds__(128) cutlass_combine_kernel(const __nv_bfloat16* __restrict__ yslot, const int* __restrict__ inv,
                                                      float* __restrict__ y, int H, int topk)
{
    const int t = blockIdx.x;
    for (int c = threadIdx.x * 4; c < H; c += 128 * 4)
    {
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < topk; ++j)
        {
            float v[4];
            load4_bf16(yslot + (long long)inv[t * topk + j] * H + c, v);
            s.x += v[0]; s.y += v[1]; s.z += v[2]; s.w += v[3];
        }
        *reinterpret_cast<float4*>(y + (long long)t * H + c) = s;
    }
}

}  // namespace exl3p
