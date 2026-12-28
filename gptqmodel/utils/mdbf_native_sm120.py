# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""JIT loader for the native SM120 MDBF inference kernels.

This module is the architecture-owned SM120 entry point.  The packed MDBF v1
buffers remain the only persistent weight representation; every decoded factor
is per-call scratch and is released before the call returns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch

from .cpp import (
    TorchOpsJitExtension,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
)
from .logger import setup_logger


log = setup_logger()

_OPS_NAME = "gptqmodel_mdbf_sm120"
_NAMESPACE = "gptqmodel_mdbf_sm120"
_SM120_CAPABILITY = (12, 0)
_REQUIRED_OPS = ("mdbf_linear", "mdbf_decode", "mdbf_decode_pair")


def _root() -> Path:
    return Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "mdbf_native"


def _sources() -> list[str]:
    root = _root()
    return [
        str(root / "mdbf_native_sm120_torch.cpp"),
        str(root / "mdbf_native_sm120.cu"),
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
    build_root_env="GPTQMODEL_MDBF_SM120_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("mdbf_native_sm120"),
    display_name="MDBF native SM120 (CUDA)",
    extra_cuda_cflags=_cuda_cflags,
    force_rebuild_env="GPTQMODEL_MDBF_SM120_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
)


def supported(device: torch.device | str | None = None) -> bool:
    """Whether this process can execute the SM120 native kernels on ``device``."""

    if not torch.cuda.is_available():
        return False
    if torch.version.hip is not None:
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    return torch.cuda.get_device_capability(device) == _SM120_CAPABILITY


def available(device: torch.device | str | None = None) -> bool:
    """Whether the SM120 kernels are already loaded or can be built locally."""

    if not supported(device):
        return False
    if _EXTENSION.loadable_without_build():
        return True
    if _EXTENSION.configured_prebuilt_library() is not None:
        return False
    return _EXTENSION.cuda_source_build_available()


def prewarm() -> bool:
    """Compile and load the SM120 extension ahead of the first forward."""

    if not supported():
        return False
    return _EXTENSION.load()


_READY: Optional[bool] = None


def ready(device: torch.device | str | None = None) -> bool:
    """Whether the SM120 kernels are ready on ``device``, building once if needed."""

    global _READY
    if not supported(device):
        return False
    if _READY is None:
        _READY = prewarm()
        if not _READY:
            log.warning(
                "MDBF native SM120 kernels are unavailable, falling back to the reference path: %s",
                _EXTENSION.last_error_message() or "extension build failed",
            )
    return _READY


def _ops():
    if torch.version.hip is not None:
        raise RuntimeError("the MDBF SM120 extension is CUDA-only and cannot run under ROCm")
    if not _EXTENSION.load():
        raise RuntimeError(f"the MDBF SM120 extension is unavailable: {_EXTENSION.last_error_message()}")
    return torch.ops.gptqmodel_mdbf_sm120


def _check_input_shape(
    x: torch.Tensor, u_row: torch.Tensor, v_row: torch.Tensor
) -> Tuple[torch.Tensor, int, Tuple[int, ...]]:
    if x.ndim == 0:
        raise ValueError("MDBF expected an input with at least one dimension.")
    if u_row.ndim != 3 or v_row.ndim != 3:
        raise ValueError("MDBF envelope tensors must be 3-D [paths, rows, envelopes].")
    in_features = x.shape[-1]
    if v_row.shape[1] != in_features:
        raise ValueError(f"MDBF v_row has {v_row.shape[1]} rows but input has {in_features} features.")
    rows = x.reshape(-1, in_features)
    return rows, u_row.shape[1], x.shape[:-1]


def linear_debug(
    x: torch.Tensor,
    u_signs: torch.Tensor,
    u_row: torch.Tensor,
    u_rank: torch.Tensor,
    v_signs: torch.Tensor,
    v_row: torch.Tensor,
    v_rank: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    use_fp16_factors: bool = False,
    mode: int = 0,
) -> Tuple[torch.Tensor, int]:
    """Run MDBF linear and return ``(output, selected_path)``.

    ``mode`` is 0 for automatic dispatch, 1 for the fused GEMV path, 2 for the
    FP16 high/low GEMM path, and 3 for the FP32 GEMM path. ``use_fp16_factors``
    is the caller's guarantee that every decoded factor fits in FP16; when it
    is false, the automatic path keeps the FP32 GEMM.
    """

    rows, out_features, prefix = _check_input_shape(x, u_row, v_row)
    if rows.shape[0] == 0:
        return torch.empty((*prefix, out_features), dtype=x.dtype, device=x.device), 0
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"MDBF does not support input dtype {x.dtype}.")
    out = torch.empty((rows.shape[0], out_features), dtype=x.dtype, device=x.device)
    selected = _ops().mdbf_linear(
        rows.contiguous(),
        u_signs,
        u_row,
        u_rank,
        v_signs,
        v_row,
        v_rank,
        bias,
        out,
        int(mode),
        bool(use_fp16_factors),
    )
    return out.reshape(*prefix, out_features), int(selected)


def linear(
    x: torch.Tensor,
    u_signs: torch.Tensor,
    u_row: torch.Tensor,
    u_rank: torch.Tensor,
    v_signs: torch.Tensor,
    v_row: torch.Tensor,
    v_rank: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    use_fp16_factors: bool = False,
    mode: int = 0,
) -> torch.Tensor:
    """Run an MDBF projection with native SM120 decode and GEMV/GEMM."""

    return linear_debug(
        x,
        u_signs,
        u_row,
        u_rank,
        v_signs,
        v_row,
        v_rank,
        bias,
        use_fp16_factors=use_fp16_factors,
        mode=mode,
    )[0]


def decode(signs: torch.Tensor, row_envelopes: torch.Tensor, rank_envelopes: torch.Tensor) -> torch.Tensor:
    """Decode one MDBF factor to temporary FP32 scratch."""

    if signs.ndim != 1 or row_envelopes.ndim != 2 or rank_envelopes.ndim != 2:
        raise ValueError("MDBF decode expects 1-D signs and 2-D envelope tensors.")
    rows, envelopes = row_envelopes.shape
    rank = rank_envelopes.shape[0]
    if rank_envelopes.shape[1] != envelopes:
        raise ValueError("MDBF envelope counts must match.")
    if signs.shape[0] != (rows * rank + 7) // 8:
        raise ValueError("MDBF sign buffer size does not match the factor shape.")
    out = torch.empty((rows, rank), dtype=torch.float32, device=signs.device)
    if rows and rank:
        _ops().mdbf_decode(signs.contiguous(), row_envelopes.contiguous(), rank_envelopes.contiguous(), out)
    return out


def decode_pair(signs: torch.Tensor, row_envelopes: torch.Tensor, rank_envelopes: torch.Tensor) -> torch.Tensor:
    """Decode one MDBF factor into FP16 high and residual planes."""

    if signs.ndim != 1 or row_envelopes.ndim != 2 or rank_envelopes.ndim != 2:
        raise ValueError("MDBF decode expects 1-D signs and 2-D envelope tensors.")
    rows, envelopes = row_envelopes.shape
    rank = rank_envelopes.shape[0]
    if rank_envelopes.shape[1] != envelopes:
        raise ValueError("MDBF envelope counts must match.")
    if signs.shape[0] != (rows * rank + 7) // 8:
        raise ValueError("MDBF sign buffer size does not match the factor shape.")
    out = torch.empty((2, rows, rank), dtype=torch.float16, device=signs.device)
    if rows and rank:
        _ops().mdbf_decode_pair(signs.contiguous(), row_envelopes.contiguous(), rank_envelopes.contiguous(), out)
    return out


__all__ = [
    "available",
    "decode",
    "decode_pair",
    "linear",
    "linear_debug",
    "prewarm",
    "ready",
    "supported",
]
