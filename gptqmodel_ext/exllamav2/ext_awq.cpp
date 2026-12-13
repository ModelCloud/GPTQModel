#include "ext_common.h"
#include <limits>
#include <optional>
#include <torch/library.h>

#include "cuda/q_matrix.cuh"
#include "cuda/q_gemm.cuh"
#include "config.h"
#include "q_matrix_clone.h"

int64_t make_q_matrix(
    torch::Tensor q_weight,
    std::optional<torch::Tensor> q_perm_opt,
    std::optional<torch::Tensor> q_invperm_opt,
    std::optional<torch::Tensor> q_scale_opt,
    std::optional<torch::Tensor> q_scale_max_opt,
    std::optional<torch::Tensor> q_groups_opt,
    std::optional<torch::Tensor> gptq_qzeros_opt,
    std::optional<torch::Tensor> gptq_scales_opt,
    std::optional<torch::Tensor> gptq_g_idx_opt,
    bool already_shuffled
)
{
    // QMatrix's constructor calls cudaSetDevice(device) and never restores the
    // caller's device. Guard the whole op so a multi-GPU load leaves
    // torch.cuda.current_device() unchanged (same class as the GGUF leak in
    // #4047).
    const at::cuda::OptionalCUDAGuard device_guard(at::device_of(q_weight));

    torch::Tensor q_perm = q_perm_opt.value_or(torch::Tensor());
    torch::Tensor q_invperm = q_invperm_opt.value_or(torch::Tensor());
    torch::Tensor q_scale = q_scale_opt.value_or(torch::Tensor());
    torch::Tensor q_scale_max = q_scale_max_opt.value_or(torch::Tensor());
    torch::Tensor q_groups = q_groups_opt.value_or(torch::Tensor());
    torch::Tensor gptq_qzeros = gptq_qzeros_opt.value_or(torch::Tensor());
    torch::Tensor gptq_scales = gptq_scales_opt.value_or(torch::Tensor());
    torch::Tensor gptq_g_idx = gptq_g_idx_opt.value_or(torch::Tensor());

    TORCH_CHECK_DTYPE(q_weight, kInt);
    TORCH_CHECK(!q_perm.defined() || q_perm.device().is_meta() || q_perm.dtype() == torch::kShort,
                "q_perm is incorrect datatype, must be kShort");
    TORCH_CHECK(!q_invperm.defined() || q_invperm.device().is_meta() || q_invperm.dtype() == torch::kShort,
                "q_invperm is incorrect datatype, must be kShort");
    TORCH_CHECK(!q_scale.defined() || q_scale.device().is_meta() || q_scale.dtype() == torch::kInt,
                "q_scale is incorrect datatype, must be kInt");
    TORCH_CHECK(!q_scale_max.defined() || q_scale_max.device().is_meta() || q_scale_max.dtype() == torch::kHalf,
                "q_scale_max is incorrect datatype, must be kHalf");
    TORCH_CHECK(!q_groups.defined() || q_groups.device().is_meta() || q_groups.dtype() == torch::kShort,
                "q_groups is incorrect datatype, must be kShort");
    TORCH_CHECK(!gptq_qzeros.defined() || gptq_qzeros.device().is_meta() || gptq_qzeros.dtype() == torch::kInt,
                "gptq_qzeros is incorrect datatype, must be kInt");
    TORCH_CHECK(!gptq_scales.defined() || gptq_scales.device().is_meta() || gptq_scales.dtype() == torch::kHalf,
                "gptq_scales is incorrect datatype, must be kHalf");
    TORCH_CHECK(!gptq_g_idx.defined() || gptq_g_idx.device().is_meta() || gptq_g_idx.dtype() == torch::kInt,
                "gptq_g_idx is incorrect datatype, must be kInt");

    TORCH_CHECK(!q_perm.defined() || !q_invperm.defined() || q_perm.size(0) == q_invperm.size(0),
                "q_perm and q_invperm have incompatible shapes");

    int device = q_weight.device().index();
    int width = q_weight.size(1);
    int groups;
    int height;

    if (q_scale.defined() && !q_scale.device().is_meta())
    {
        TORCH_CHECK_SHAPES(q_weight, 1, q_scale, 1, 8);
        TORCH_CHECK_SHAPES(q_scale_max, 0, q_scale, 0, 1);
        groups = q_scale.size(0);
        height = q_invperm.size(0);
    }
    else
    {
        TORCH_CHECK_SHAPES(q_weight, 1, gptq_qzeros, 1, 8);
        TORCH_CHECK_SHAPES(q_weight, 1, gptq_scales, 1, 1);
        groups = gptq_qzeros.size(0);
        height = q_weight.size(0) * 8;
        TORCH_CHECK(gptq_scales.size(0) == groups,
                    "ExLlamaV2 AWQ scales and zeros must have the same number of groups");
    }

    TORCH_CHECK(groups > 0, "ExLlamaV2 AWQ requires at least one scale group, got ", groups);

    // No dense reconstruction buffer is attached: the quantized kernel above
    // decodes inside its launch, and the dense fallback allocates a transient
    // tensor per call in gemm_half_q_half().

    // Act-order remapping reads g_idx on the host and writes a histogram
    // indexed by its values. Validate the checkpoint tensor at the op entry so
    // direct API callers cannot reach make_sequential() with an unchecked
    // index. Already-shuffled matrices do not consume g_idx.
    if (gptq_g_idx.defined() && !gptq_g_idx.device().is_meta() && !already_shuffled)
    {
        constexpr int64_t max_rows = int64_t{std::numeric_limits<uint16_t>::max()} + 1;
        TORCH_CHECK(height <= max_rows,
                    "ExLlamaV2 AWQ act-order supports at most ", max_rows, " rows, got ", height);
        TORCH_CHECK(gptq_g_idx.is_cpu(), "gptq_g_idx must be a CPU tensor");
        TORCH_CHECK(gptq_g_idx.numel() == height,
                    "gptq_g_idx has ", gptq_g_idx.numel(), " entries but the weight has ", height, " rows");
        TORCH_CHECK(q_perm.defined() && !q_perm.device().is_meta() && q_perm.device() == q_weight.device() &&
                        q_perm.is_contiguous() && q_perm.numel() >= height,
                    "q_perm must be a contiguous CUDA tensor on the weight device with at least ", height,
                    " elements for act-order remapping");
        TORCH_CHECK(q_invperm.defined() && !q_invperm.device().is_meta() && q_invperm.device() == q_weight.device() &&
                        q_invperm.is_contiguous() && q_invperm.numel() >= height,
                    "q_invperm must be a contiguous CUDA tensor on the weight device with at least ", height,
                    " elements for act-order remapping");
        gptq_g_idx = gptq_g_idx.contiguous();
        if (height > 0)
        {
            const int64_t g_min = gptq_g_idx.min().item<int64_t>();
            const int64_t g_max = gptq_g_idx.max().item<int64_t>();
            TORCH_CHECK(g_min >= 0 && g_max < groups,
                        "gptq_g_idx must be in [0, ", groups - 1, "], got min=", g_min, " max=", g_max);
        }
    }

    QMatrix* m = new QMatrix(
        device,
        height,
        width,
        groups,
        (uint32_t*) q_weight.data_ptr(),
        (!q_perm.defined() || q_perm.device().is_meta()) ? NULL : (uint16_t*) q_perm.data_ptr(),
        (!q_invperm.defined() || q_invperm.device().is_meta()) ? NULL : (uint16_t*) q_invperm.data_ptr(),
        (!q_scale.defined() || q_scale.device().is_meta()) ? NULL : (uint32_t*) q_scale.data_ptr(),
        (!q_scale_max.defined() || q_scale_max.device().is_meta()) ? NULL : (half*) q_scale_max.data_ptr(),
        (!q_groups.defined() || q_groups.device().is_meta()) ? NULL : (uint16_t*) q_groups.data_ptr(),
        (!gptq_qzeros.defined() || gptq_qzeros.device().is_meta()) ? NULL : (uint32_t*) gptq_qzeros.data_ptr(),
        (!gptq_scales.defined() || gptq_scales.device().is_meta()) ? NULL : (half*) gptq_scales.data_ptr(),
        (!gptq_g_idx.defined() || gptq_g_idx.device().is_meta()) ? NULL : (uint32_t*) gptq_g_idx.data_ptr(),
        already_shuffled
    );

    if (m->failed)
    {
        delete m;
        TORCH_CHECK(false, "ExLlamaV2 AWQ failed to build the act-order row mapping from g_idx");
    }

    return static_cast<int64_t>(reinterpret_cast<uintptr_t>(m));
}

void gemm_half_q_half(
    torch::Tensor a,
    int64_t b,
    torch::Tensor& c,
    bool force_cuda
)
{
    QMatrix* qm = reinterpret_cast<QMatrix*>(static_cast<uintptr_t>(b));

    TORCH_CHECK(a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16 || a.scalar_type() == at::kFloat,
                "ExLlamaV2 requires FP16, BF16 or FP32 activations");
    const bool wide_output = c.scalar_type() == at::kFloat;
    TORCH_CHECK(c.scalar_type() == a.scalar_type() || wide_output,
                "output dtype must match input or be FP32");
    TORCH_CHECK_SHAPES(a, 0, c, 0, 1);
    TORCH_CHECK(qm->height == a.size(1), "a and b have incompatible shapes");
    TORCH_CHECK(qm->width == c.size(1), "b and c have incompatible shapes");
    const at::cuda::OptionalCUDAGuard device_guard(device_of(a));

    if (qm->is_gptq && a.scalar_type() != at::kHalf) {
        auto weights = torch::empty({qm->height, qm->width}, a.options().dtype(at::kFloat));
        qm->reconstruct_gptq(weights.data_ptr<float>());
        const c10::impl::ExcludeDispatchKeyGuard no_autocast(c10::DispatchKey::AutocastCUDA);
        c.copy_(at::matmul(a.to(at::kFloat), weights));
        return;
    }

    if (a.scalar_type() != at::kHalf || (a.size(0) > MAX_Q_GEMM_ROWS && !force_cuda)) {
        auto weights = torch::empty({qm->height, qm->width}, a.options().dtype(at::kHalf));
        qm->reconstruct(reinterpret_cast<half*>(weights.data_ptr()));
        if (a.scalar_type() == at::kHalf) {
            // FP16 activations keep FP16 operands and FP32 accumulation in
            // cuBLAS. A wide (FP32) output is requested when the caller adds a
            // bias before the single visible cast, so write the FP32
            // accumulator directly instead of copying both operands to FP32
            // and running an FP32 SGEMM (#5715).
            if (wide_output) {
                gemm_half_half_float_cuda(
                    at::cuda::getCurrentCUDABlasHandle(),
                    (const half*) a.data_ptr(),
                    (const half*) weights.data_ptr(),
                    c.data_ptr<float>(),
                    c.size(0),
                    c.size(1),
                    a.size(1),
                    true
                );
            } else {
                gemm_half_half_cuda(
                    at::cuda::getCurrentCUDABlasHandle(),
                    (const half*) a.data_ptr(),
                    (const half*) weights.data_ptr(),
                    (half*) c.data_ptr(),
                    c.size(0),
                    c.size(1),
                    a.size(1),
                    true
                );
            }
            if (qm->is_gptq) {
                qm->repair_gptq_prefill(
                    reinterpret_cast<const half*>(a.data_ptr()),
                    wide_output ? nullptr : reinterpret_cast<half*>(c.data_ptr()),
                    wide_output ? c.data_ptr<float>() : nullptr,
                    c.size(0));
            }
        } else {
            c.copy_(at::matmul(a.to(at::kFloat), weights.to(at::kFloat)));
        }
        return;
    }

    gemm_half_q_half_cuda(
        at::cuda::getCurrentCUDABlasHandle(),
        (const half*) a.data_ptr(),
        qm,
        wide_output ? nullptr : (half*) c.data_ptr(),
        wide_output ? c.data_ptr<float>() : nullptr,
        c.size(0),
        c.size(1),
        a.size(1),
        true
    );
}

TORCH_LIBRARY(gptqmodel_exllamav2_awq, m)
{
    m.def("make_q_matrix_awq(Tensor q_weight, Tensor? q_perm, Tensor? q_invperm, Tensor? q_scale, Tensor? q_scale_max, Tensor? q_groups, Tensor? gptq_qzeros, Tensor? gptq_scales, Tensor? gptq_g_idx, bool already_shuffled=False) -> int");
    m.def("clone_q_matrix_awq(int handle, Tensor weight, Tensor zeros, Tensor scales, Tensor? perm=None, Tensor? invperm=None) -> int");
    m.def("free_q_matrix_awq(int handle) -> ()", &free_q_matrix);
    m.def("gemm_half_q_half_awq(Tensor a, int b, Tensor(a!) c, bool force_cuda=False) -> ()");
}

TORCH_LIBRARY_IMPL(gptqmodel_exllamav2_awq, CUDA, m)
{
    m.impl("make_q_matrix_awq", &make_q_matrix);
    m.impl("clone_q_matrix_awq", &clone_q_matrix);
    m.impl("gemm_half_q_half_awq", &gemm_half_q_half);
}
