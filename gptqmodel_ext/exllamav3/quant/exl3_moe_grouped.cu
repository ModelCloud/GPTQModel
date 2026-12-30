// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Grouped EXL3 routed-expert stage: validation, expert plan, grid sizing and launches.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <numeric>
#include <tuple>

#include "exl3_moe_grouped.cuh"
#include "exl3_moe_grouped_decode.cuh"
#include "exl3_moe_grouped_prefill.cuh"

namespace {

void* cutlass_decode_kernel(int K, int cb, bool exact, int stg)
{
    return K == 2 ? exl3_grouped_decode_kernel_k2(cb, exact, stg) : exl3_grouped_decode_kernel_k3(cb, exact, stg);
}

void* prefill_kernel(int K, int cb, int which, int& smem)
{
    return K == 2 ? exl3_grouped_prefill_kernel_k2(cb, which, smem) : exl3_grouped_prefill_kernel_k3(cb, which, smem);
}

// Opt a kernel into its dynamic shared memory once per (device, kernel), and cache occupancy.
std::mutex g_mutex;
std::map<std::tuple<int, void*>, int> g_smem_set;
std::map<std::tuple<int, void*, int>, int> g_occupancy;

void ensure_smem(int device, void* kernel, int smem)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    auto key = std::make_tuple(device, kernel);
    auto it = g_smem_set.find(key);
    if (it != g_smem_set.end() && it->second >= smem) return;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    g_smem_set[key] = smem;
}

int occupancy(int device, void* kernel, int threads, int smem)
{
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_occupancy.find(std::make_tuple(device, kernel, smem));
        if (it != g_occupancy.end()) return it->second;
    }
    ensure_smem(device, kernel, smem);
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, smem));
    std::lock_guard<std::mutex> lock(g_mutex);
    g_occupancy[std::make_tuple(device, kernel, smem)] = blocks;
    return blocks;
}

void launch(void* kernel, dim3 grid, dim3 block, void* arg, int smem, cudaStream_t stream)
{
    void* args[] = {arg};
    C10_CUDA_CHECK(cudaLaunchKernel(kernel, grid, block, args, smem, stream));
}

const int64_t* table_ptr(const at::Tensor& t) { return reinterpret_cast<const int64_t*>(t.data_ptr()); }

// One decode stage: choose the stream-K grid so every CTA slot is filled and a segment's rotated
// input fits the per-CTA shared-memory budget of 4 co-resident CTAs, then launch.
void decode_stage(exl3g::DecodeArgs a, int stg, int K, int cb, bool exact, int device, cudaStream_t stream,
                  const at::Tensor& like)
{
    const cudaDeviceProp* prop = at::cuda::getDeviceProperties(device);
    void* kernel = cutlass_decode_kernel(K, cb, exact, stg);
    const int rows_per_it = stg == 2 ? 2 * EXL3G_KG : EXL3G_KG;
    const int TK = (stg == 2 ? a.I : a.H) >> 4;
    const int njb = (stg == 2 ? a.H : a.I) >> 7;
    const int nit = TK / rows_per_it;
    const long long t_max = (long long)a.n_pairs * njb * nit;

    const int budget = (int)prop->sharedMemPerMultiprocessor / 4 - 1024 - (int)sizeof(exl3g::Shared);
    int rows_budget = 8;
    while (rows_budget + 8 <= TK + 8 && exl3g::decode_smem(stg, K, rows_budget + 8) <= budget) rows_budget += 8;
    int l_max = (rows_budget / 8 - 1) * 8 / rows_per_it;
    if (l_max < 1) l_max = 1;

    const int slots = prop->multiProcessorCount * std::max(1, occupancy(device, kernel, EXL3G_THREADS,
                                                                      exl3g::decode_smem(stg, K, rows_budget)));
    long long grid = slots;
    long long L = (t_max + grid - 1) / grid;
    if (L > l_max)
    {
        const long long waves = (t_max + (long long)slots * l_max - 1) / ((long long)slots * l_max);
        grid = (long long)slots * waves;
        L = (t_max + grid - 1) / grid;
    }
    if (grid > t_max) grid = t_max;
    if (grid < 1) grid = 1;
    a.xs_rows = std::min(exl3g::rows_for(stg, (int)L), TK);
    const int smem = exl3g::decode_smem(stg, K, a.xs_rows);
    ensure_smem(device, kernel, smem);

    const int outw = stg == 2 ? 128 : 256;
    at::Tensor part = at::empty({((long long)a.n_pairs * njb + grid) * EXL3G_MAX_M * outw},
                                like.options().dtype(at::kFloat));
    a.part = part.data_ptr<float>();
    launch(kernel, dim3((unsigned)grid), dim3(EXL3G_THREADS), &a, smem, stream);
}

}  // namespace

int64_t exl3_moe_grouped_workspace_len(int64_t H, int64_t I)
{
    return EXL3G_MAX_PAIRS * (std::max(H, I) / 128) + H / 128;
}

namespace {

void grouped_impl
(
    const at::Tensor& x,
    const at::Tensor& xscale,
    const at::Tensor& eid,
    const at::Tensor& wt,
    int64_t topk,
    int64_t intermediate,
    const at::Tensor& g_tr, const at::Tensor& g_su, const at::Tensor& g_sv,
    const at::Tensor& u_tr, const at::Tensor& u_su, const at::Tensor& u_sv,
    const at::Tensor& d_tr, const at::Tensor& d_su, const at::Tensor& d_sv,
    int64_t K, int64_t cb, bool exact,
    double limit, double ps13, double ps2,
    at::Tensor& workspace,
    at::Tensor& out,
    int64_t mode,
    const at::Tensor* h_probe,
    at::Tensor* gu_probe,
    at::Tensor* y_probe
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int device = x.get_device();

    TORCH_CHECK(K == 2 || K == 3, "exl3_moe_grouped: K must be 2 or 3");
    TORCH_CHECK(cb >= 0 && cb <= 2, "exl3_moe_grouped: codebook must be 3inst (0), mcg (1) or mul1 (2)");
    TORCH_CHECK(mode >= 0 && mode <= 2, "exl3_moe_grouped: invalid mode");
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kHalf && x.is_contiguous(),
                "exl3_moe_grouped: x must be contiguous fp16 [tokens, hidden]");
    const int64_t T = x.size(0), H = x.size(1), I = intermediate;
    TORCH_CHECK(topk >= 1 && topk <= 64, "exl3_moe_grouped: invalid top-k");
    TORCH_CHECK(H > 0 && H % 256 == 0 && H <= (1 << 16), "exl3_moe_grouped: hidden width must be a multiple of 256");
    TORCH_CHECK(I > 0 && I % 128 == 0 && I <= (1 << 16), "exl3_moe_grouped: intermediate width must be a multiple of 128");
    const int64_t P = T * topk;
    TORCH_CHECK(P <= (1LL << 24), "exl3_moe_grouped: too many routed pairs");
    TORCH_CHECK(xscale.device() == x.device() && xscale.scalar_type() == at::kFloat && xscale.is_contiguous()
                && xscale.numel() == T, "exl3_moe_grouped: xscale must be fp32 [tokens]");
    TORCH_CHECK(eid.device() == x.device() && eid.scalar_type() == at::kInt && eid.is_contiguous() && eid.numel() == P,
                "exl3_moe_grouped: expert ids must be int32 [tokens * topk]");
    TORCH_CHECK(wt.device() == x.device() && wt.scalar_type() == at::kFloat && wt.is_contiguous() && wt.numel() == P,
                "exl3_moe_grouped: route weights must be fp32 [tokens * topk]");
    TORCH_CHECK(out.device() == x.device() && out.scalar_type() == at::kFloat && out.is_contiguous()
                && out.dim() == 2 && out.size(0) == T && out.size(1) == H,
                "exl3_moe_grouped: out must be fp32 [tokens, hidden]");
    const bool probe = h_probe != nullptr;
    if (probe)
    {
        TORCH_CHECK(h_probe->device() == x.device() && h_probe->scalar_type() == at::kBFloat16 && h_probe->is_contiguous()
                    && h_probe->numel() == P * I, "exl3_moe_grouped_probe: h must be bf16 [pairs, intermediate]");
        TORCH_CHECK(gu_probe->device() == x.device() && gu_probe->scalar_type() == at::kFloat && gu_probe->is_contiguous()
                    && gu_probe->numel() == P * 2 * I, "exl3_moe_grouped_probe: gu must be fp32 [pairs, 2 * intermediate]");
        TORCH_CHECK(y_probe->device() == x.device() && y_probe->scalar_type() == at::kFloat && y_probe->is_contiguous()
                    && y_probe->numel() == P * H, "exl3_moe_grouped_probe: y must be fp32 [pairs, hidden]");
        TORCH_CHECK(I <= H, "exl3_moe_grouped_probe: intermediate width must not exceed the hidden width");
    }
    const at::Tensor* tables[9] = {&g_tr, &g_su, &g_sv, &u_tr, &u_su, &u_sv, &d_tr, &d_su, &d_sv};
    const int64_t E = g_tr.numel();
    for (const at::Tensor* t : tables)
        TORCH_CHECK(t->device() == x.device() && t->scalar_type() == at::kLong && t->is_contiguous()
                    && t->dim() == 1 && t->numel() == E && E > 0,
                    "exl3_moe_grouped: pointer tables must be int64 [experts] on the input device");
    TORCH_CHECK(workspace.device() == x.device() && workspace.scalar_type() == at::kInt && workspace.is_contiguous()
                && workspace.numel() >= exl3_moe_grouped_workspace_len(H, I),
                "exl3_moe_grouped: workspace must be int32 of exl3_moe_grouped_workspace_len elements");
    TORCH_CHECK(ps13 > 0.0 && ps2 > 0.0, "exl3_moe_grouped: prescales must be positive");
    if (T == 0) return;
    const cudaDeviceProp* prop = at::cuda::getDeviceProperties(device);
    TORCH_CHECK(prop->major >= 8, "exl3_moe_grouped: requires sm80 or newer");

    const bool decode = mode == 1 || (mode == 0 && P <= EXL3G_MAX_PAIRS);
    if (decode)
    {
        TORCH_CHECK(P <= EXL3G_MAX_PAIRS, "exl3_moe_grouped: decode takes at most 64 routed pairs");
        at::Tensor h = probe ? *h_probe : at::empty({P, I}, x.options().dtype(at::kBFloat16));
        // Normal decode stores the BF16-rounded down rows in BF16 (half the VRAM);
        // the probe keeps the unrounded FP32 rows the operator test checks.
        at::Tensor ypair = probe ? *y_probe : at::empty({P, H}, x.options().dtype(at::kBFloat16));
        exl3g::DecodeArgs a{};
        a.x = reinterpret_cast<const half*>(x.data_ptr());
        a.xscale = xscale.data_ptr<float>();
        a.eid = eid.data_ptr<int>();
        a.wt = wt.data_ptr<float>();
        a.n_pairs = (int)P;
        a.topk = (int)topk;
        a.H = (int)H;
        a.I = (int)I;
        a.g_tr = table_ptr(g_tr); a.g_su = table_ptr(g_su); a.g_sv = table_ptr(g_sv);
        a.u_tr = table_ptr(u_tr); a.u_su = table_ptr(u_su); a.u_sv = table_ptr(u_sv);
        a.d_tr = table_ptr(d_tr); a.d_su = table_ptr(d_su); a.d_sv = table_ptr(d_sv);
        a.limit = (float)limit;
        a.ps13 = (float)ps13;
        a.ps2 = (float)ps2;
        a.h = reinterpret_cast<__nv_bfloat16*>(h.data_ptr());
        a.ypair = probe ? ypair.data_ptr<float>() : nullptr;
        a.ypair16 = probe ? nullptr : reinterpret_cast<__nv_bfloat16*>(ypair.data_ptr());
        a.y = out.data_ptr<float>();
        a.tickets = workspace.data_ptr<int>();
        a.comb = a.tickets + EXL3G_MAX_PAIRS * (std::max(H, I) / 128);
        a.probe_gu = probe ? gu_probe->data_ptr<float>() : nullptr;
        decode_stage(a, 0, (int)K, (int)cb, exact, device, stream, x);
        decode_stage(a, 2, (int)K, (int)cb, exact, device, stream, x);
        return;
    }

    // Prefill plan: slots sorted by expert (stable), groups of at most 64 slots of one expert.
    const auto i64 = x.options().dtype(at::kLong);
    const auto i32 = x.options().dtype(at::kInt);
    at::Tensor eid64 = eid.to(at::kLong);
    at::Tensor order = std::get<1>(at::sort(eid64, /*stable=*/true, /*dim=*/0, /*descending=*/false));
    at::Tensor pair_tok = at::div(order, topk, "floor").to(at::kInt);
    at::Tensor wt_sorted = wt.index_select(0, order);
    at::Tensor inv = at::empty({P}, i32).scatter_(0, order, at::arange(P, i32));
    at::Tensor counts = at::zeros({E}, i64).index_add_(0, eid64, at::ones({P}, i64));
    at::Tensor ngrp = at::div(counts + 63, 64, "floor");
    at::Tensor gcum = at::cumsum(ngrp, 0);
    at::Tensor offs = at::cumsum(counts, 0) - counts;
    const int64_t cap = (P + 63) / 64 + std::min(E, P);
    at::Tensor g = at::arange(cap, i64);
    at::Tensor e_g = at::searchsorted(gcum, g, /*out_int32=*/false, /*right=*/true).clamp_max(E - 1);
    at::Tensor live = g < gcum.narrow(0, E - 1, 1);
    at::Tensor local = g - (gcum.index_select(0, e_g) - ngrp.index_select(0, e_g));
    at::Tensor start = offs.index_select(0, e_g) + local * 64;
    at::Tensor grp_start = at::cat({at::where(live, start, at::full({}, P, i64)), at::full({1}, P, i64)}).to(at::kInt);
    at::Tensor grp_expert = at::where(live, e_g, at::zeros({}, i64)).to(at::kInt);
    at::Tensor ntiles = gcum.narrow(0, E - 1, 1).to(at::kInt);

    int smem_rot = 0, smem_w13 = 0, smem_w2 = 0;
    void* rot = prefill_kernel((int)K, (int)cb, 0, smem_rot);
    void* w13 = prefill_kernel((int)K, (int)cb, 1, smem_w13);
    ensure_smem(device, w13, smem_w13);
    void* w2 = prefill_kernel((int)K, (int)cb, 2, smem_w2);
    ensure_smem(device, w2, smem_w2);

    // The rotated gate/up/down inputs are consumed one expert-group chunk at
    // a time, so they are bounded instead of sized for every routed pair.
    // Each group holds at most 64 slots.  Size a chunk so both grouped GEMM
    // grids fill whole SM waves: a chunk that ends at a full wave boundary
    // keeps the total wave count equal to the unchunked launch, so the split
    // adds only the extra launch overhead.  The down output stays full-size in
    // BF16 (or is written straight into the probe's FP32 output) because the
    // final routed sum must add every token's slots in route order.  One extra
    // group is carried across a chunk boundary when it is the odd partner of
    // the chunk's last group, so the down-projection pairing matches the
    // unchunked launch bit for bit; the kernel loop folds that extra group
    // into block 0 without an extra grid row.
    const int grid_x_w13 = (int)(I / 128);
    const int grid_x_w2 = (int)(H / 256);
    auto wave_blocks = [&](void* kernel, int threads, int smem, int grid_x) -> int64_t
    {
        int occupancy = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occupancy, kernel, threads, smem));
        if (occupancy < 1) occupancy = 1;
        const cudaDeviceProp* prop = at::cuda::getDeviceProperties(device);
        return (int64_t)prop->multiProcessorCount * occupancy;
    };
    const int64_t wave_w13 = wave_blocks(w13, exl3p::NTHR, smem_w13, grid_x_w13);
    const int64_t wave_w2 = wave_blocks(w2, EXL3P_W2_NTHR, smem_w2, grid_x_w2);
    const int64_t step_w13 = wave_w13 / std::gcd(wave_w13, (int64_t)grid_x_w13);
    const int64_t step_w2 = wave_w2 / std::gcd(wave_w2, (int64_t)grid_x_w2);
    const int64_t wave_alignment = std::lcm(step_w13, step_w2);
    const int64_t target_groups = std::max<int64_t>(1, (cap + 2) / 3);
    const int64_t groups_per_chunk = std::min<int64_t>(
        cap, ((target_groups + wave_alignment - 1) / wave_alignment) * wave_alignment);
    const int64_t slot_cap = std::min<int64_t>(P, (groups_per_chunk + 1) * 64);
    const int64_t chunk_count = (cap + groups_per_chunk - 1) / groups_per_chunk;
    at::Tensor xg = at::empty({slot_cap, H}, x.options());
    at::Tensor xu = at::empty({slot_cap, H}, x.options());
    at::Tensor xr = at::empty({slot_cap, I}, x.options());
    // Down rows are BF16-rounded; store them as BF16 so the prefill staging
    // tensor is half its former FP32 size. The probe keeps unrounded FP32 rows
    // in the caller's `y_probe` tensor instead of a second full-size copy.
    at::Tensor yslot = probe ? at::Tensor()
                             : at::empty({P, H}, x.options().dtype(at::kBFloat16));

    exl3p::PrefillArgs a{};
    a.x = reinterpret_cast<const half*>(x.data_ptr());
    a.xscale = xscale.data_ptr<float>();
    a.pair_tok = pair_tok.data_ptr<int>();
    a.wt_sorted = wt_sorted.data_ptr<float>();
    a.grp_expert = grp_expert.data_ptr<int>();
    a.grp_start = grp_start.data_ptr<int>();
    a.ntiles = ntiles.data_ptr<int>();
    a.H = (int)H;
    a.I = (int)I;
    a.g_tr = table_ptr(g_tr); a.g_su = table_ptr(g_su); a.g_sv = table_ptr(g_sv);
    a.u_tr = table_ptr(u_tr); a.u_su = table_ptr(u_su); a.u_sv = table_ptr(u_sv);
    a.d_tr = table_ptr(d_tr); a.d_su = table_ptr(d_su); a.d_sv = table_ptr(d_sv);
    a.limit = (float)limit;
    a.ps13 = (float)ps13;
    a.ps2 = (float)ps2;
    a.xg = reinterpret_cast<half*>(xg.data_ptr());
    a.xu = reinterpret_cast<half*>(xu.data_ptr());
    a.xr = reinterpret_cast<half*>(xr.data_ptr());
    a.yslot = probe ? y_probe->data_ptr<float>() : nullptr;
    a.yslot16 = probe ? nullptr : reinterpret_cast<__nv_bfloat16*>(yslot.data_ptr());
    a.probe_gu = probe ? gu_probe->data_ptr<float>() : nullptr;
    a.h_probe = probe ? reinterpret_cast<const __nv_bfloat16*>(h_probe->data_ptr()) : nullptr;
    at::Tensor order32 = order.to(at::kInt);
    a.order = order32.data_ptr<int>();

    for (int64_t chunk = 0; chunk < chunk_count; ++chunk)
    {
        const int64_t g0 = chunk * groups_per_chunk;
        const int64_t g1 = std::min(cap, g0 + groups_per_chunk);
        a.grp_begin = (int)g0;
        a.grp_end = (int)g1;
        const unsigned groups = (unsigned)(g1 - g0);
        launch(rot, dim3(groups, (unsigned)((H + 1023) / 1024)), dim3(256), &a, smem_rot, stream);
        launch(w13, dim3((unsigned)grid_x_w13, groups), dim3(exl3p::NTHR), &a, smem_w13, stream);
        launch(w2, dim3((unsigned)grid_x_w2, groups), dim3(EXL3P_W2_NTHR), &a, smem_w2, stream);
    }
    if (probe)
    {
        return;
    }

    const __nv_bfloat16* ys = reinterpret_cast<const __nv_bfloat16*>(yslot.data_ptr());
    const int* invp = inv.data_ptr<int>();
    float* yo = out.data_ptr<float>();
    int hh = (int)H, kk = (int)topk;
    void* cargs[] = {(void*)&ys, (void*)&invp, (void*)&yo, (void*)&hh, (void*)&kk};
    C10_CUDA_CHECK(cudaLaunchKernel(exl3_grouped_combine_kernel(), dim3((unsigned)T), dim3(128), cargs, 0, stream));
}

}  // namespace

void exl3_moe_grouped
(
    const at::Tensor& x, const at::Tensor& xscale, const at::Tensor& eid, const at::Tensor& wt,
    int64_t topk, int64_t intermediate,
    const at::Tensor& g_tr, const at::Tensor& g_su, const at::Tensor& g_sv,
    const at::Tensor& u_tr, const at::Tensor& u_su, const at::Tensor& u_sv,
    const at::Tensor& d_tr, const at::Tensor& d_su, const at::Tensor& d_sv,
    int64_t K, int64_t cb, bool exact, double limit, double ps13, double ps2,
    at::Tensor& workspace, at::Tensor& out, int64_t mode
)
{
    grouped_impl(x, xscale, eid, wt, topk, intermediate, g_tr, g_su, g_sv, u_tr, u_su, u_sv, d_tr, d_su, d_sv,
                 K, cb, exact, limit, ps13, ps2, workspace, out, mode, nullptr, nullptr, nullptr);
}

void exl3_moe_grouped_probe
(
    const at::Tensor& x, const at::Tensor& xscale, const at::Tensor& eid, const at::Tensor& h,
    int64_t topk, int64_t intermediate,
    const at::Tensor& g_tr, const at::Tensor& g_su, const at::Tensor& g_sv,
    const at::Tensor& u_tr, const at::Tensor& u_su, const at::Tensor& u_sv,
    const at::Tensor& d_tr, const at::Tensor& d_su, const at::Tensor& d_sv,
    int64_t K, int64_t cb, bool exact, double ps13, double ps2,
    at::Tensor& workspace, at::Tensor& gu, at::Tensor& y, int64_t mode
)
{
    at::Tensor out = at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kFloat));
    at::Tensor wt = at::ones({eid.numel()}, x.options().dtype(at::kFloat));
    grouped_impl(x, xscale, eid, wt, topk, intermediate, g_tr, g_su, g_sv, u_tr, u_su, u_sv, d_tr, d_su, d_sv,
                 K, cb, exact, 0.0, ps13, ps2, workspace, out, mode, &h, &gu, &y);
}
