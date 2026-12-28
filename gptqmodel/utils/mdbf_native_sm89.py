# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Lazy JIT loader for the SM89 native MDBF v1 inference kernels.

The extension is architecture-specific: it is built and dispatched only on
NVIDIA SM89 (RTX 4090).  Packed mdbf_v1 buffers remain authoritative; all
decoded factor and projection scratch is allocated per call and released when
the call returns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from .cpp import (
    TorchOpsJitExtension,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
)
from .logger import setup_logger


log = setup_logger()

_OPS_NAME = "gptqmodel_mdbf_sm89"
_NAMESPACE = "gptqmodel_mdbf_sm89"
_REQUIRED_OPS = ("forward", "decode", "decode_pair", "split_pair")
_TARGET_CAPABILITY = (8, 9)


def _root() -> Path:
    return Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "mdbf_native"


def _sources() -> list[str]:
    root = _root()
    return [
        str(root / "sm89_ops.cpp"),
        str(root / "sm89.cu"),
    ]


def _cuda_cflags() -> list[str]:
    return default_jit_cuda_cflags(
        enable_bf16=True,
        include_lineinfo=True,
        include_nvcc_threads=True,
        include_ptxas_optimizations=True,
    )


_EXTENSION = TorchOpsJitExtension(
    name=_OPS_NAME,
    namespace=_NAMESPACE,
    required_ops=_REQUIRED_OPS,
    sources=_sources,
    build_root_env="GPTQMODEL_MDBF_SM89_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("mdbf_sm89"),
    display_name="MDBF native SM89 (CUDA)",
    extra_cuda_cflags=_cuda_cflags,
    force_rebuild_env="GPTQMODEL_MDBF_SM89_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
)


def supported(device: torch.device | str | None = None) -> bool:
    """Whether this is an NVIDIA SM89 device with a CUDA runtime."""

    if not torch.cuda.is_available():
        return False
    if torch.version.hip is not None:
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    return torch.cuda.get_device_capability(device) == _TARGET_CAPABILITY


def available(device: torch.device | str | None = None) -> bool:
    """Whether the native SM89 extension can run here without building."""

    if not supported(device):
        return False
    if _EXTENSION.loadable_without_build():
        return True
    if _EXTENSION.configured_prebuilt_library() is not None:
        return False
    return _EXTENSION.cuda_source_build_available()


def prewarm() -> bool:
    """Compile and load the native SM89 extension ahead of the first forward."""

    if not supported():
        return False
    return _EXTENSION.load()


_READY: Optional[bool] = None


def ready(device: torch.device | str | None = None) -> bool:
    """Whether the native SM89 kernels are loaded, building once if needed."""

    global _READY
    if not supported(device):
        return False
    if _READY is None:
        _READY = prewarm()
        if not _READY:
            log.warning(
                "MDBF native SM89 kernels are unavailable: %s",
                _EXTENSION.last_error_message() or "extension build failed",
            )
    return _READY


def _ops():
    if torch.version.hip is not None:
        raise RuntimeError("MDBF native SM89 kernels do not run on ROCm")
    if not _EXTENSION.load():
        raise RuntimeError(
            "MDBF native SM89 extension is unavailable: "
            + (_EXTENSION.last_error_message() or "extension build failed")
        )
    return torch.ops.gptqmodel_mdbf_sm89


def decode(
    signs: torch.Tensor,
    row_envelopes: torch.Tensor,
    rank_envelopes: torch.Tensor,
) -> torch.Tensor:
    """Decode one factor into an FP32 ``[rows, rank]`` temporary matrix."""

    return _ops().decode(signs, row_envelopes, rank_envelopes)


def decode_pair(
    signs: torch.Tensor,
    row_envelopes: torch.Tensor,
    rank_envelopes: torch.Tensor,
) -> torch.Tensor:
    """Decode one factor into ``[2, rows, rank]`` FP16 high/low components."""

    return _ops().decode_pair(signs, row_envelopes, rank_envelopes)


def split_pair(src: torch.Tensor) -> torch.Tensor:
    """Split an FP32 tensor into ``[2, ...]`` FP16 high/low components."""

    return _ops().split_pair(src)


def fp16_factors_safe(
    u_row: torch.Tensor,
    u_rank: torch.Tensor,
    v_row: torch.Tensor,
    v_rank: torch.Tensor,
) -> bool:
    """Whether every decoded factor is guaranteed to fit in finite FP16.

    The bound uses the maximum absolute row and rank envelope independently
    for each envelope term, matching the Triton reference contract.
    """

    limit = torch.finfo(torch.float16).max
    u_row_max = u_row.abs().amax(dim=1).float()
    u_rank_max = u_rank.abs().amax(dim=1).float()
    v_row_max = v_row.abs().amax(dim=1).float()
    v_rank_max = v_rank.abs().amax(dim=1).float()
    u_bound = (u_row_max * u_rank_max).sum(dim=-1)
    v_bound = (v_row_max * v_rank_max).sum(dim=-1)
    finite = torch.isfinite(u_bound) & torch.isfinite(v_bound)
    return bool(finite.all() and (u_bound <= limit).all() and (v_bound <= limit).all())


def forward(
    x: torch.Tensor,
    u_signs: torch.Tensor,
    u_row: torch.Tensor,
    u_rank: torch.Tensor,
    v_signs: torch.Tensor,
    v_row: torch.Tensor,
    v_rank: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    fp16_fast: bool = False,
) -> torch.Tensor:
    """Run the native SM89 MDBF forward.

    ``fp16_fast`` is used only for FP16 activations whose decoded factors are
    known to fit in FP16.  The native entry point chooses fused GEMV for small
    batches and cuBLAS-backed FP16/FP32 GEMMs for prefill batches.
    """

    return _ops().forward(x, u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias, bool(fp16_fast))


def forward_module(
    module,
    x: torch.Tensor,
    *,
    fp16_fast: Optional[bool] = None,
) -> torch.Tensor:
    """Convenience wrapper for an MDBFLinear-compatible module."""

    differentiable_bias = module.bias is not None and module.bias.requires_grad
    if torch.is_grad_enabled() and (x.requires_grad or differentiable_bias):
        return module(x)

    if fp16_fast is None:
        fp16_fast = x.dtype == torch.float16 and fp16_factors_safe(
            module.mdbf_u_row,
            module.mdbf_u_rank,
            module.mdbf_v_row,
            module.mdbf_v_rank,
        )
    return forward(
        x,
        module.mdbf_u_signs,
        module.mdbf_u_row,
        module.mdbf_u_rank,
        module.mdbf_v_signs,
        module.mdbf_v_row,
        module.mdbf_v_rank,
        module.bias,
        fp16_fast=fp16_fast,
    )


__all__ = [
    "available",
    "decode",
    "decode_pair",
    "forward",
    "forward_module",
    "fp16_factors_safe",
    "prewarm",
    "ready",
    "split_pair",
    "supported",
]
