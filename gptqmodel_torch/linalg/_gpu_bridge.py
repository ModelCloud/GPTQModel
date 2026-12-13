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


@functools.cache
def _supported_device(device: torch.device) -> bool:
    properties = torch.cuda.get_device_properties(device)
    if torch.version.hip:
        return properties.gcnArchName.split(":", 1)[0] == "gfx1201" and "R9700" in properties.name
    return (properties.major, properties.minor) == (8, 9) and properties.name == "NVIDIA GeForce RTX 4090"


def supported_device(tensor: torch.Tensor) -> bool:
    """Whether the tensor lives on a GPU with measured kernel coverage."""

    return type(tensor) is torch.Tensor and tensor.device.type == "cuda" and _supported_device(tensor.device)


_BUILD_LOCK = threading.Lock()


def _build(name: str):
    from torch.utils.cpp_extension import get_default_build_root, load

    source = (Path(__file__).with_name("csrc") / f"{name}.cu").read_bytes()
    if torch.version.hip:
        target = "gfx1201"
        target_flag = f"--offload-arch={target}"
    else:
        target = "sm_89"
        target_flag = "-gencode=arch=compute_89,code=sm_89"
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
def _load(name: str):
    try:
        return _build(name), None
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        return None, f"Could not build or load the GPT-QModel {name} GPU kernel: {error}"


def load_kernel(name: str):
    """Load the JIT extension for ``csrc/<name>.cu``, caching build failures."""

    with _BUILD_LOCK:
        extension, error = _load(name)
    if error is not None:
        raise KernelBuildError(error)
    return extension
