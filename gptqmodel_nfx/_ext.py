# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""JIT loader for the NFX device kernels (CUDA and HIP).

One translation unit serves both backends: ``torch.utils.cpp_extension.load``
compiles ``nfx_device.cu`` with nvcc on a CUDA build and with hipcc on a ROCm
build.  The build is cached by PyTorch under ``TORCH_EXTENSIONS_DIR``.

Importing this module does not compile anything; the first call to
:func:`load` does.  :func:`available` reports whether a build is possible
without attempting one.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
from pathlib import Path


_lock = threading.Lock()
_module = None
_error: str | None = None


def source_root() -> Path:
    """Directory holding ``nfx_device.cu`` and ``nfx_format.h``."""

    package = Path(__file__).resolve().parent
    for root in (package / "csrc", package.parent / "gptqmodel_ext" / "nfx"):
        if (root / "nfx_device.cu").is_file() and (root / "nfx_format.h").is_file():
            return root
    raise ImportError(
        "gptqmodel_nfx: device kernel sources are missing; reinstall GPTQModel "
        "or use a source checkout"
    )


def _toolchain_reason() -> str | None:
    """Return why a device build cannot run here, or ``None`` when it can."""

    import torch

    if not torch.cuda.is_available():
        return "no CUDA or ROCm device is visible"
    if torch.version.hip is not None:
        if shutil.which("hipcc") is None:
            return "hipcc is not on PATH"
        return None
    if shutil.which("nvcc") is None and os.environ.get("CUDA_HOME") is None:
        cuda_home = Path("/usr/local/cuda")
        if not (cuda_home / "bin" / "nvcc").is_file():
            return "nvcc is not on PATH and CUDA_HOME is unset"
    return None


def available() -> bool:
    """Whether the device extension can be built and loaded on this host."""

    return _toolchain_reason() is None


def last_error() -> str | None:
    return _error


def hip_source_root(name: str, source: Path) -> Path:
    """Stage the translation unit and its headers in the writable HIP build cache."""

    from filelock import FileLock
    from torch.utils.cpp_extension import _get_build_directory

    inputs = {path.name: path.read_bytes() for path in (source, *sorted(source.parent.glob("*.h")))}
    digest = hashlib.sha256(b"".join(hashlib.sha256(data).digest() for data in inputs.values())).hexdigest()
    build = Path(_get_build_directory(name, verbose=False))
    stage = build / "sources" / digest
    with FileLock(str(build / "stage.lock")):
        stage.mkdir(parents=True, exist_ok=True)
        for filename, data in inputs.items():
            target = stage / filename
            # Recover a copy interrupted by a previous build without touching
            # complete files that another process may already be compiling.
            if not target.exists() or target.read_bytes() != data:
                target.write_bytes(data)
    return stage


def load():
    """Build (once per process) and return the compiled extension module."""

    global _module, _error
    if _module is not None:
        return _module
    with _lock:
        if _module is not None:
            return _module
        reason = _toolchain_reason()
        if reason is not None:
            _error = reason
            raise RuntimeError(f"gptqmodel_nfx: device kernels unavailable: {reason}")
        from torch.utils.cpp_extension import load as _load

        root = source_root()
        try:
            if is_rocm():
                root = hip_source_root("gptqmodel_nfx_device", root / "nfx_device.cu")
            _module = _load(
                name="gptqmodel_nfx_device",
                sources=[str(root / "nfx_device.cu")],
                extra_include_paths=[str(root)],
                extra_cuda_cflags=["-O3"],
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001 - surface the compiler message
            _error = str(exc)
            raise
        return _module


def is_rocm() -> bool:
    import torch

    return torch.version.hip is not None


__all__ = ["available", "is_rocm", "last_error", "load", "source_root"]
