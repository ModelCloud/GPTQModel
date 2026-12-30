# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from .cpp import (
    TorchOpsJitExtension,
    cuda_include_paths_with_fallback,
    default_jit_cflags,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
    loaded_op,
)


_AWQ_OPS_NAME = "gptqmodel_awq_ops"
_AWQ_OPS_NAMESPACE = "gptqmodel_awq"


def _awq_root() -> Path:
    return Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "awq"


def _awq_sources() -> list[str]:
    root = _awq_root()
    return [
        str(root / "torch_bind.cpp"),
        str(root / "quantization" / "gemm_cuda_gen.cu"),
        str(root / "quantization" / "gemv_cuda.cu"),
        str(root / "gemm_fast_cuda_entry.cu"),
        str(root / "gemv_fast_cuda_entry.cu"),
    ]


def _awq_required_cuda_headers() -> tuple[str, ...]:
    return ("cusparse.h",)


def _awq_include_paths() -> list[str]:
    return cuda_include_paths_with_fallback(
        [str(_awq_root())],
        required_header_names=_awq_required_cuda_headers(),
    )


def _awq_extra_cflags() -> list[str]:
    return default_jit_cflags(enable_bf16=True)


def _awq_extra_cuda_cflags() -> list[str]:
    return default_jit_cuda_cflags(
        enable_bf16=True,
        include_lineinfo=True,
        include_nvcc_threads=True,
        include_ptxas_optimizations=True,
        include_ptxas_verbosity=False,
        include_fatbin_compression=True,
        include_diag_suppress=True,
    )


# Shared singleton so every AWQ/Paro caller uses the same torch.ops JIT
# cache, force-rebuild controls, and user-facing compile spinner.
_AWQ_TORCH_OPS_EXTENSION = TorchOpsJitExtension(
    name=_AWQ_OPS_NAME,
    namespace=_AWQ_OPS_NAMESPACE,
    required_ops=(
        "gemm_forward",
        "gemm_forward_fp32_reduce",
        "gemmv2_forward",
        "gemv_forward",
        "gemm_fast_forward_prefill",
        "gemv_fast_forward_decode",
        "dequantize_weights",
    ),
    sources=_awq_sources,
    build_root_env="GPTQMODEL_AWQ_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("awq"),
    display_name="AWQ",
    extra_cflags=_awq_extra_cflags,
    extra_cuda_cflags=_awq_extra_cuda_cflags,
    extra_include_paths=_awq_include_paths,
    force_rebuild_env="GPTQMODEL_AWQ_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
)


def _extension_api():
    from gptqmodel import extension as extension_api

    return extension_api


# Identity guard for the dispatch fast path: tests replace ``_extension_api``
# with a fake, and the memoised torch.ops handles must not shadow that fake.
_AWQ_EXTENSION_API = _extension_api


def _awq_op(op_name: str):
    """Return the AWQ torch.ops handle without re-resolving the loader per call."""

    if _extension_api is _AWQ_EXTENSION_API:
        op = loaded_op(_AWQ_TORCH_OPS_EXTENSION, op_name)
        if op is not None:
            return op
    return _extension_api().op("awq", op_name)


def clear_awq_extension_cache() -> None:
    _AWQ_TORCH_OPS_EXTENSION.clear_cache()


def awq_runtime_available() -> bool:
    return _extension_api().is_available("awq")


def awq_runtime_error() -> str:
    extension_api = _extension_api()
    if extension_api.is_available("awq"):
        return ""
    return extension_api.error("awq") or "CUDA AWQ runtime unavailable."


def prewarm_awq_extension() -> bool:
    return _extension_api().load(name="awq")["awq"]


def _awq_runtime_namespace():
    return _extension_api().namespace("awq")


def awq_gemm_forward(
    input,
    qweight,
    scales,
    qzeros,
    split_k_iters,
    fp32_accum: bool,
    fused_splitk_reduce: bool = True,
):
    return _awq_op("gemm_forward")(
        input, qweight, scales, qzeros, split_k_iters, fp32_accum, fused_splitk_reduce
    )


def awq_gemm_forward_fp32_reduce(
    input,
    qweight,
    scales,
    qzeros,
    split_k_iters,
    fp32_output: bool = True,
    fused_splitk_reduce: bool = True,
):
    """Split-K GEMM whose result stays float32 when ``fp32_output`` is set.

    Callers that add a stored bias in float32 before the visible cast use this
    to avoid rounding a finite sum that overflows the activation dtype.

    ``fused_splitk_reduce`` selects the fused reduce kernel over the eager
    ``sum(0)`` reduction. It is a kernel choice that comes from
    ``KernelConfig``, so the same shape never changes numerics between runs.
    """

    return _awq_op("gemm_forward_fp32_reduce")(
        input, qweight, scales, qzeros, split_k_iters, fp32_output, fused_splitk_reduce
    )


def awq_dequantize_weights(qweight, scales, qzeros, split_k_iters, thx, thy, dbg):
    return _awq_op("dequantize_weights")(qweight, scales, qzeros, split_k_iters, thx, thy, dbg)


def awq_gemmv2_forward(
    input,
    qweight,
    scales,
    qzeros,
    group_size,
    split_k_iters,
    fp32_output: bool = False,
    bias=None,
):
    """Split-K GEMV-format GEMM whose split-K partials stay in float32.

    ``fp32_output`` keeps the reduced result in float32 so a caller can add a
    stored bias to the complete reduction and round exactly once. A contiguous
    1-D FP16/FP32 ``bias`` can instead be fused into the FP32 split-K reduction
    so the final result is rounded once without an FP32 output plane.
    """

    return _awq_op("gemmv2_forward")(
        input, qweight, scales, qzeros, group_size, split_k_iters, fp32_output, bias
    )


def awq_gemv_forward(
    input, qweight, scales, qzeros, group_size, fp32_output: bool = False, bias=None
):
    """FP16 GEMV whose output stays float32 when ``fp32_output`` is set.

    A biased layer requests the wide result so the bias joins the complete
    FP32 reduction before the single cast to the activation dtype, or passes
    a contiguous 1-D FP16/FP32 ``bias`` for the kernel to fuse into that
    reduction without an FP32 output plane.
    """

    return _awq_op("gemv_forward")(
        input, qweight, scales, qzeros, group_size, fp32_output, bias
    )


def awq_fast_gemm_forward_prefill(
    input, qweight, scales, qzeros, fp32_output: bool = False, bias=None
):
    """GEMV_FAST prefill GEMM with an optional fused bias.

    ``bias`` is an optional contiguous 1-D FP16/FP32 tensor added to the
    complete FP32 reduction before the single output rounding. Passing it
    avoids materializing an FP32 output plane plus a host bias add.
    """

    return _awq_op("gemm_fast_forward_prefill")(
        input, qweight, scales, qzeros, fp32_output, bias
    )


def awq_fast_gemv_forward_decode(
    input, qweight, scales, qzeros, m, n, k, group_size, fp32_output: bool = False,
    bias=None,
):
    """GEMV_FAST decode GEMV with an optional fused bias."""

    return _awq_op("gemv_fast_forward_decode")(
        input, qweight, scales, qzeros, m, n, k, group_size, fp32_output, bias
    )


__all__ = [
    "awq_dequantize_weights",
    "awq_fast_gemm_forward_prefill",
    "awq_fast_gemv_forward_decode",
    "awq_gemm_forward",
    "awq_gemm_forward_fp32_reduce",
    "awq_gemmv2_forward",
    "awq_gemv_forward",
    "awq_runtime_available",
    "awq_runtime_error",
    "clear_awq_extension_cache",
    "prewarm_awq_extension",
]
