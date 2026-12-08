# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Native FITQ extension dispatch (CUDA SM80+ and ROCm RDNA4)."""

from pathlib import Path

import torch

from ..models._const import DEVICE, normalize_device
from .arch import cuda_capability, rocm_arch
from .cpp import (
    TorchOpsJitExtension,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
    resolved_cuda_arch_flags,
)
from .logger import setup_logger


log = setup_logger()
_RDNA4 = ("gfx1200", "gfx1201")


def _fitq_cuda_arch_flags():
    """Return explicit NVCC arch flags, adding a native sm_121 cubin for GB10.

    Torch's arch list stops at sm_120, so without this flag a GB10 runs the
    sm_120 cubin through minor-version compatibility. CUDA 13 is the first
    toolkit with sm_121; older toolchains keep the Torch-selected targets.
    Torch skips its own expansion whenever ``extra_cuda_cflags`` carries a
    gencode flag, so the visible targets must be returned alongside sm_121.
    """

    if torch.version.hip is not None:
        return []
    try:
        if not any(
            cuda_capability(torch.device("cuda", index)) == (12, 1)
            for index in range(torch.cuda.device_count())
        ):
            return []
        cuda_version = torch.version.cuda or ""
        if int(cuda_version.split(".", 1)[0]) < 13:
            return []
    except Exception:
        return []
    flags = resolved_cuda_arch_flags()
    if not flags:
        return []
    if not any("compute_121" in flag for flag in flags):
        flags = [*flags, "-gencode=arch=compute_121,code=sm_121"]
    return flags


def _sources():
    root = Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "fitq"
    return [str(root / name) for name in ("fitq_ops.cpp", "fitq_encode.cu", "fitq_kernels.cu")]


_EXTENSION = TorchOpsJitExtension(
    name="gptqmodel_fitq_ops",
    namespace="gptqmodel_fitq",
    required_ops=("encode", "rotate_in", "gemv", "mma", "dequant", "finish", "forward"),
    sources=_sources,
    build_root_env="GPTQMODEL_FITQ_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("fitq"),
    display_name="FITQ (CUDA / ROCm RDNA4)",
    extra_cuda_cflags=lambda: default_jit_cuda_cflags() + _fitq_cuda_arch_flags(),
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
)


def native_supported(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    family = normalize_device(device)
    if family == DEVICE.ROCM:
        return rocm_arch(device) in _RDNA4
    if family == DEVICE.CUDA:
        capability = cuda_capability(device)
        return capability is not None and capability >= (8, 0)
    return False


def host_supported() -> bool:
    return any(native_supported(torch.device("cuda", index)) for index in range(torch.cuda.device_count()))


def native_ops(device: torch.device):
    """Return the native op namespace for ``device`` or ``None`` (portable Torch path)."""

    if not native_supported(device):
        return None
    if not _EXTENSION.load():
        log.warn.once(f"FITQ native extension unavailable, using Torch: {_EXTENSION.last_error_message()}")
        return None
    return _EXTENSION.namespace_object()
