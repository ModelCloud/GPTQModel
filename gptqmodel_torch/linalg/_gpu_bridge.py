# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Device selection and lazy CUDA/HIP compilation for standalone linalg."""

from __future__ import annotations

import functools
import hashlib
import os
import sysconfig
import threading
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


class KernelBuildError(RuntimeError):
    """The native implementation could not be loaded on this installation."""


_BLACKWELL_KERNELS = frozenset({
    "cholesky", "cholesky_inverse", "eigh", "lu", "qr", "solve_triangular", "svd", "vector_norm",
})


@functools.cache
def _device_target(device: torch.device) -> str | None:
    properties = torch.cuda.get_device_properties(device)
    if torch.version.hip:
        if properties.gcnArchName.split(":", 1)[0] == "gfx1201" and "R9700" in properties.name:
            return "gfx1201"
        return None
    capability = (properties.major, properties.minor)
    if capability == (8, 9) and properties.name == "NVIDIA GeForce RTX 4090":
        return "sm_89"
    if capability == (12, 0) and properties.name == "NVIDIA GeForce RTX 5090":
        return "sm_120"
    return None


def supported_device(tensor: torch.Tensor, *, kernel: str | None = None) -> bool:
    """Whether the tensor lives on a GPU with measured kernel coverage."""

    if type(tensor) is not torch.Tensor or tensor.device.type != "cuda":
        return False
    target = _device_target(tensor.device)
    return _supported_target(target, kernel)


def _supported_target(target: str | None, kernel: str | None = None) -> bool:
    return target is not None and (target != "sm_120" or kernel in _BLACKWELL_KERNELS)


_BUILD_LOCK = threading.Lock()


def _build(name: str, target: str):
    from torch.utils.cpp_extension import get_default_build_root, load

    source = (Path(__file__).with_name("csrc") / f"{name}.cu").read_bytes()
    if target.startswith("gfx"):
        target_flag = f"--offload-arch={target}"
    else:
        target_flag = f"-gencode=arch=compute_{target.removeprefix('sm_')},code={target}"
    abi = sysconfig.get_config_var("SOABI")
    fingerprint = hashlib.sha256(source + f"{torch.__version__}:{abi}:{target}".encode()).hexdigest()[:16]
    extension_name = f"gptqmodel_torch_linalg_{name}_{fingerprint}"
    root = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root())
    directory = root / extension_name
    directory.mkdir(parents=True, exist_ok=True)
    staged_source = directory / f"{name}.cu"
    # Hipify can generate files next to its input. Keep them out of the package,
    # and publish the staged source atomically for concurrent Python processes.
    if not staged_source.exists():
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            temporary.write(source)
        os.replace(temporary.name, staged_source)
    return load(
        name=extension_name,
        sources=[str(staged_source)],
        build_directory=str(directory),
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", target_flag],
        with_cuda=True,
    )


@functools.cache
def _load(name: str, target: str):
    try:
        return _build(name, target), None
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        return None, f"Could not build or load the GPT-QModel {name} GPU kernel: {error}"


@functools.cache
def load_kernel(name: str, device: torch.device | None = None):
    """Load the JIT extension for ``csrc/<name>.cu`` on a concrete device."""

    if device is None:
        target = "gfx1201" if torch.version.hip else "sm_89"
    else:
        target = _device_target(device)
        if target is None or (target == "sm_120" and name not in _BLACKWELL_KERNELS):
            raise KernelBuildError(f"{name} has no validated kernel for {device}")
    with _BUILD_LOCK:
        extension, error = _load(name, target)
    if error is not None:
        raise KernelBuildError(error)
    return extension
