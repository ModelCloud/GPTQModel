# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dispatch standalone linalg calls to measured CUDA/HIP implementations."""

from __future__ import annotations

from functools import cache
from importlib import import_module

import torch

from ._gpu_bridge import KernelBuildError, supported_device


_MODULES = {
    "cholesky": "cholesky",
    "cholesky_ex": "cholesky",
    "cholesky_inverse": "cholesky_inverse",
    "eigh": "eigh",
    "inv": "lu",
    "inv_ex": "lu",
    "pinv": "svd",
    "qr": "qr",
    "solve": "lu",
    "solve_ex": "lu",
    "solve_triangular": "solve_triangular",
    "svd": "svd",
    "vector_norm": "vector_norm",
}


@cache
def _implementation(name: str):
    module_name = f"{__package__}._gpu_{_MODULES[name]}"
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        return None
    op = getattr(module, name, None)
    if op is None:
        return None
    predicate = getattr(module, f"{name}_supported", None)
    if predicate is None and name == "cholesky_ex":
        predicate = module.cholesky_supported
    return getattr(module, f"_unchecked_{name}", op), predicate


def _native_implementation(name: str, *args, **kwargs):
    """Return ``(op, supported)`` after the common dispatch gates.

    ``None`` means the caller must fall back to Torch. This does not compile
    or execute the kernel, so callers can ask whether a native path is
    eligible before deciding how to reuse an operand buffer.
    """

    if torch.compiler.is_compiling() or not args or not supported_device(args[0], kernel=_MODULES.get(name)):
        return None
    if torch.autograd.forward_ad._current_level >= 0 or torch._C._are_functorch_transforms_active():
        return None
    for arg in (*args, *kwargs.values()):
        if isinstance(arg, torch.Tensor):
            if type(arg) is not torch.Tensor or arg.requires_grad or arg.is_neg() or arg.is_conj():
                return None
    return _implementation(name)


def native_supported(name: str, *args, **kwargs) -> bool:
    """Whether :func:`linalg_dispatch` would select a native implementation."""

    implementation = _native_implementation(name, *args, **kwargs)
    if implementation is None:
        return False
    _, supported = implementation
    try:
        return bool(supported(*args, **kwargs))
    except KernelBuildError:
        return False


def try_gpu(name: str, *args, **kwargs):
    """Run a validated forward kernel or return ``None`` for Torch fallback."""

    if name == "vector_norm" and args:
        # Its predicate validates the input tensor, device, gradient mode and
        # shape envelope. Avoid repeating those tensor checks in the generic
        # multi-operand validation below.
        if (
            torch.compiler.is_compiling()
            or torch.autograd.forward_ad._current_level >= 0
            or torch._C._are_functorch_transforms_active()
            or type(args[0]) is not torch.Tensor
            or args[0].is_conj()
        ):
            return None
        implementation = _implementation(name)
        if implementation is None:
            return None
        op, supported = implementation
        try:
            if supported(*args, **kwargs):
                return op(*args, **kwargs)
        except KernelBuildError:
            pass
        return None

    implementation = _native_implementation(name, *args, **kwargs)
    if implementation is None:
        return None
    op, supported = implementation
    try:
        if supported(*args, **kwargs):
            return op(*args, **kwargs)
    except KernelBuildError:
        pass
    except torch.linalg.LinAlgError:
        # Bounded Jacobi can decline an input. Torch can retry the
        # decomposition and apply its own convergence and rank policy.
        if name not in ("svd", "pinv"):
            raise
    return None


def linalg_dispatch(name: str, *args, **kwargs):
    """Dispatch a Torch-shaped linalg call by hardware and operand support.

    Select a measured native implementation when eligible and fall back to
    the matching PyTorch operation with the original arguments.
    """

    result = try_gpu(name, *args, **kwargs)
    if result is not None:
        return result
    if name == "vector_norm" and args:
        from ._gpu_vector_norm import vector_norm_fallback

        fallback = vector_norm_fallback(*args, **kwargs)
        if fallback is not None:
            return fallback
    namespace = torch if name == "cholesky_inverse" else torch.linalg
    return getattr(namespace, name)(*args, **kwargs)
