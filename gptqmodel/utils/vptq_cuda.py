# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path

import torch

from .cpp import (
    TorchOpsJitExtension,
    default_jit_cflags,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
)


_VPTQ_OPS_NAME = "gptqmodel_vptq_ops"
_VPTQ_OPS_NAMESPACE = "gptqmodel_vptq"


def _vptq_root() -> Path:
    return Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "vptq"


def _vptq_sources() -> list[str]:
    root = _vptq_root()
    return [
        str(root / "vptq.cpp"),
        str(root / "vptq_kernel.cu"),
    ]


def _vptq_extra_cflags() -> list[str]:
    return default_jit_cflags(enable_bf16=True)


def _vptq_extra_cuda_cflags() -> list[str]:
    flags = default_jit_cuda_cflags(
        enable_bf16=True,
        include_lineinfo=True,
        include_nvcc_threads=True,
        include_ptxas_optimizations=True,
        include_diag_suppress=True,
    )
    if os.environ.get("GPTQMODEL_VPTQ_SPECIALIZE_BIAS") == "1":
        return [*flags, "-DGPTQMODEL_VPTQ_SPECIALIZE_BIAS"]
    return flags


_VPTQ_TORCH_OPS_EXTENSION = TorchOpsJitExtension(
    name=_VPTQ_OPS_NAME,
    namespace=_VPTQ_OPS_NAMESPACE,
    required_ops=("vptq_dequantize", "vptq_linear"),
    sources=_vptq_sources,
    build_root_env="GPTQMODEL_VPTQ_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("vptq"),
    display_name="VPTQ CUDA",
    extra_cflags=_vptq_extra_cflags,
    extra_cuda_cflags=_vptq_extra_cuda_cflags,
    extra_include_paths=lambda: [str(_vptq_root())],
    force_rebuild_env="GPTQMODEL_VPTQ_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
)


def _extension_api():
    from gptqmodel import extension as extension_api

    return extension_api


def _validate_vptq_build_support() -> bool:
    """Return whether this host can build the CUDA-only VPTQ extension.

    The extension sources are CUDA and ``VPTQCudaLinear`` declares only
    ``DEVICE.CUDA``. HIP exposes AMD devices through torch's ``cuda``
    namespace, so ``torch.cuda.is_available()`` alone would start a doomed
    hipcc build on ROCm; the NVIDIA-only check must be explicit.
    """

    from .rocm import IS_ROCM

    return torch.cuda.is_available() and not IS_ROCM


def vptq_cuda_build_error() -> str:
    return (
        "VPTQ CUDA requires an NVIDIA CUDA device: its torch.ops extension is "
        "built from CUDA sources and is not supported on ROCm or CPU-only hosts."
    )


def clear_vptq_extension_cache() -> None:
    _VPTQ_TORCH_OPS_EXTENSION.clear_cache()


def vptq_cuda_runtime_available() -> bool:
    if not _validate_vptq_build_support():
        return False
    return _extension_api().is_available("vptq")


def vptq_cuda_runtime_error() -> str:
    if not _validate_vptq_build_support():
        return vptq_cuda_build_error()
    extension_api = _extension_api()
    if extension_api.is_available("vptq"):
        return ""
    return extension_api.error("vptq") or "VPTQ CUDA runtime unavailable."


def prewarm_vptq_extension() -> bool:
    if not _validate_vptq_build_support():
        return False
    return _extension_api().load(name="vptq")["vptq"]


def vptq_cuda_dequantize(
    indices,
    centroids,
    res_centroids,
    outlier_indices,
    outlier_centroids,
    inverse_perm,
    weight_scale,
    weight_bias,
    *,
    group_size: int,
    in_features: int,
    out_features: int,
    vector_len: int,
    outlier_size: int,
    outlier_vector_len: int,
    num_centroids: int,
    num_res_centroids: int,
    index_bits: int,
    res_bits: int,
    norm_dim: int,
    preserve_half_range: bool = False,
    validate_on_device: bool = False,
    out_dtype: torch.dtype | None = None,
    index_start: int = 0,
    index_end: int | None = None,
):
    return _extension_api().op("vptq", "vptq_dequantize")(
        indices,
        centroids,
        res_centroids,
        outlier_indices,
        outlier_centroids,
        inverse_perm,
        weight_scale,
        weight_bias,
        group_size,
        in_features,
        out_features,
        vector_len,
        outlier_size,
        outlier_vector_len,
        num_centroids,
        num_res_centroids,
        index_bits,
        res_bits,
        norm_dim,
        preserve_half_range,
        validate_on_device,
        out_dtype,
        index_start,
        -1 if index_end is None else index_end,
    )


def vptq_cuda_linear(
    x,
    indices,
    centroids,
    res_centroids,
    outlier_indices,
    outlier_centroids,
    inverse_perm,
    weight_scale,
    weight_bias,
    bias,
    *,
    group_size: int,
    in_features: int,
    out_features: int,
    vector_len: int,
    outlier_size: int,
    outlier_vector_len: int,
    num_centroids: int,
    num_res_centroids: int,
    index_bits: int,
    res_bits: int,
    norm_dim: int,
    validate_on_device: bool = False,
):
    return _extension_api().op("vptq", "vptq_linear")(
        x,
        indices,
        centroids,
        res_centroids,
        outlier_indices,
        outlier_centroids,
        inverse_perm,
        weight_scale,
        weight_bias,
        bias,
        group_size,
        in_features,
        out_features,
        vector_len,
        outlier_size,
        outlier_vector_len,
        num_centroids,
        num_res_centroids,
        index_bits,
        res_bits,
        norm_dim,
        validate_on_device,
    )


__all__ = [
    "clear_vptq_extension_cache",
    "prewarm_vptq_extension",
    "vptq_cuda_build_error",
    "vptq_cuda_dequantize",
    "vptq_cuda_linear",
    "vptq_cuda_runtime_available",
    "vptq_cuda_runtime_error",
]
