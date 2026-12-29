# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""JIT loader for the native gfx1201 HIP MDBF inference kernel.

This module is intentionally independent of the Triton MDBF implementation.
The packed ``mdbf_v1`` checkpoint tensors remain the only persistent weight
representation; decoded factors are allocated per call and released before
the operator returns.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional

import torch

from .cpp import (
    TorchOpsJitExtension,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
)


_OPS_NAME = "gptqmodel_mdbf_native_hip_ops"
_NAMESPACE = "mdbf_native_hip"
_SOURCE_FILES = (
    "mdbf_hip_gfx1201_torch.cpp",
    "mdbf_hip_gfx1201.hip",
    "mdbf_hip_gfx1201.h",
    "wide_product.h",
)


def _root() -> Path:
    return Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "mdbf_native"


def _staging_root() -> Path:
    override = os.environ.get("GPTQMODEL_MDBF_NATIVE_HIP_BUILD_ROOT")
    base = Path(override).expanduser() if override else default_torch_ops_build_root("mdbf_native_hip")
    return base / "_src"


def _sources() -> list[str]:
    """Stage sources into the writable JIT cache and return compiled paths."""

    stage = _staging_root()
    stage.mkdir(parents=True, exist_ok=True)
    originals = _root()
    for name in _SOURCE_FILES:
        source = originals / name
        if not source.exists():
            raise FileNotFoundError(f"MDBF native HIP source is missing: {source}")
        (stage / name).write_bytes(source.read_bytes())
    return [str(stage / name) for name in _SOURCE_FILES if name.endswith((".cpp", ".hip"))]


def _cuda_cflags() -> list[str]:
    flags = default_jit_cuda_cflags(
        enable_bf16=True,
        include_lineinfo=True,
        include_nvcc_threads=True,
    )
    flags += [
        "-U__HIP_NO_HALF_OPERATORS__",
        "-U__HIP_NO_HALF_CONVERSIONS__",
        "-U__HIP_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-ffp-contract=off",
    ]
    return flags


def _rocm_root() -> Optional[Path]:
    from torch.utils import cpp_extension

    candidates = (
        os.environ.get("ROCM_PATH"),
        os.environ.get("ROCM_HOME"),
        getattr(cpp_extension, "ROCM_HOME", None),
        "/opt/rocm",
    )
    for candidate in candidates:
        if not candidate:
            continue
        root = Path(candidate)
        if (root / "lib" / "libamdhip64.so").exists():
            return root
    return None


def _ldflags() -> list[str]:
    root = _rocm_root()
    flags = []
    if root is not None:
        flags.extend([f"-L{root / 'lib'}", f"-Wl,-rpath,{root / 'lib'}"])
    return flags


_EXTENSION = TorchOpsJitExtension(
    name=_OPS_NAME,
    namespace=_NAMESPACE,
    required_ops=("linear",),
    sources=_sources,
    build_root_env="GPTQMODEL_MDBF_NATIVE_HIP_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("mdbf_native_hip"),
    display_name="MDBF native HIP (gfx1201)",
    extra_cuda_cflags=_cuda_cflags,
    extra_include_paths=lambda: [str(_staging_root())],
    extra_ldflags=_ldflags,
    force_rebuild_env="GPTQMODEL_MDBF_NATIVE_HIP_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
    stage_hip_sources=False,
)


def mdbf_native_hip_supported(device: torch.device | str | None = None) -> bool:
    """Whether the current ROCm runtime targets the validated gfx1201 target."""

    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    try:
        props = torch.cuda.get_device_properties(device)
    except Exception:  # noqa: BLE001 - device probe
        return False
    arch = (getattr(props, "gcnArchName", "") or "").split(":", 1)[0]
    return arch == "gfx1201"


def available(device: torch.device | str | None = None) -> bool:
    """Whether the extension is loaded or can be built on this device."""

    if not mdbf_native_hip_supported(device):
        return False
    if _EXTENSION.loadable_without_build():
        return True
    if _EXTENSION.configured_prebuilt_library() is not None:
        return False
    from torch.utils.cpp_extension import ROCM_HOME

    return (
        ROCM_HOME is not None
        and (Path(ROCM_HOME) / "bin" / "hipcc").is_file()
        and shutil.which("ninja") is not None
    )


def prewarm() -> bool:
    """Compile/load the extension ahead of the first inference call."""

    if not mdbf_native_hip_supported():
        return False
    return _EXTENSION.load()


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
    use_fp16: Optional[bool] = None,
) -> torch.Tensor:
    """MDBF v1 linear via native HIP decode + ATen/rocBLAS accumulation.

    ``use_fp16`` selects the high/low FP16 tensor-core path.  It is only valid
    for FP16 activations whose decoded factors fit in the FP16 range; callers
    with unbounded envelopes should pass ``use_fp16=False`` (or ``None`` to use
    the conservative default for non-FP16 activations).
    """

    if not _EXTENSION.load():
        raise RuntimeError(_EXTENSION.last_error_message() or "MDBF native HIP extension is unavailable")
    if use_fp16 is None:
        use_fp16 = x.dtype == torch.float16
    return torch.ops.mdbf_native_hip.linear(
        x,
        u_signs,
        u_row,
        u_rank,
        v_signs,
        v_row,
        v_rank,
        bias,
        bool(use_fp16),
    )


__all__ = [
    "available",
    "linear",
    "mdbf_native_hip_supported",
    "prewarm",
]
