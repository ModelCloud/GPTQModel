# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Accelerator-family gates shared by kernel tests.

``torch.cuda.is_available()`` is true on ROCm because HIP reuses the CUDA
device namespace, and ``torch.cuda.get_device_capability()`` reports an
unrelated numeric pair there (gfx1201 returns ``(12, 0)``). A test that only
compares that pair therefore classifies an AMD device as an NVIDIA SM120 one.

These helpers ask the build/runtime instead: a HIP build is rejected before a
capability is read, and the NVIDIA-specific checks run only on CUDA builds.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from gptqmodel.models._const import DEVICE, normalize_device


def cuda_only_skip_reason(kernel: str) -> str | None:
    """Return a skip reason for a CUDA-only kernel on a HIP build."""
    if normalize_device("cuda") == DEVICE.ROCM:
        return f"{kernel} is CUDA-only; ROCm (HIP) is not supported"
    return None


def requires_nvidia_cuda() -> bool:
    """Return whether this process can run an NVIDIA-only CUDA kernel.

    ``torch.cuda.is_available()`` is true on ROCm because HIP reuses the CUDA
    device namespace, so tests that drive a CUDA-only kernel must also require
    a non-HIP build. Use this for a marker or a body-level skip; it is a
    runtime predicate, not a capability probe.
    """
    return torch.cuda.is_available() and torch.version.hip is None


def _capability(index: int) -> tuple[int, int] | None:
    try:
        return tuple(torch.cuda.get_device_capability(index))
    except Exception:
        return None


def _device_list(indices) -> str:
    described = []
    for index in indices:
        capability = _capability(index)
        described.append(
            f"cuda:{index}=sm{capability[0]}{capability[1]}"
            if capability is not None
            else f"cuda:{index}=unknown"
        )
    return ", ".join(described)


def swordfish_supported_devices() -> list[int]:
    """Return every visible ordinal that Swordfish accepts, in index order.

    A mixed host can expose a supported Blackwell part next to an older one, so
    the gate has to resolve support per GPU instead of from one capability.
    """
    if cuda_only_skip_reason("Swordfish") is not None:
        return []
    if not torch.cuda.is_available():
        return []

    from gptqmodel.utils.swordfish import _validate_swordfish_device_support

    supported = []
    for index in range(torch.cuda.device_count()):
        target = torch.device("cuda", index)
        try:
            ok = _validate_swordfish_device_support(target)
        except (RuntimeError, AssertionError):
            ok = False
        if ok:
            supported.append(index)
    return supported


def swordfish_test_device() -> torch.device:
    """Pick the first supported ordinal, so tests never target an older GPU."""
    supported = swordfish_supported_devices()
    if supported:
        return torch.device("cuda", supported[0])
    return torch.device("cuda", torch.cuda.current_device())


def swordfish_skip_reason(device: torch.device | None = None) -> str | None:
    """Return why Swordfish cannot run on ``device`` (or on any visible GPU).

    Sweeping ``device=None`` asks whether *some* visible GPU is supported; pass
    an explicit device to validate that one. Swordfish owns the Blackwell
    decision (its extension loader pins the exact cubin/PTX variants), so the
    test does not duplicate that SM table.
    """
    reason = cuda_only_skip_reason("Swordfish")
    if reason is not None:
        return reason
    if not torch.cuda.is_available():
        return "CUDA is unavailable"

    if device is None:
        if swordfish_supported_devices():
            return None
        return (
            "Swordfish requires Blackwell (sm100+); no visible device is "
            f"supported ({_device_list(range(torch.cuda.device_count()))})"
        )

    from gptqmodel.utils.swordfish import _validate_swordfish_device_support

    try:
        supported = _validate_swordfish_device_support(device)
    except (RuntimeError, AssertionError) as exc:
        return f"Swordfish device validation failed: {exc}"
    if supported:
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    return (
        f"Swordfish requires Blackwell (sm100+); found "
        f"{_device_list([index])}"
    )


def nf12_skip_reason() -> str | None:
    """Return why the vendored NF12 native operators cannot be used here."""
    reason = cuda_only_skip_reason("gptqmodel_nfx.nf12")
    if reason is not None:
        return reason
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    # The build derives its -gencode list from every visible GPU and rejects
    # the set if any of them is below SM80, so fail before a doomed build.
    unsupported = [
        index
        for index in range(torch.cuda.device_count())
        if (_capability(index) or (0, 0))[0] < 8
    ]
    if unsupported:
        return (
            "NF12 needs SM80 or newer on every visible device; unsupported: "
            f"{_device_list(unsupported)}"
        )

    # The loader reuses registered operators, packaged libraries and successful
    # JIT builds without compiler tools. Only a real source-build cache miss can
    # report missing tools; binary, compiler and registration errors must fail.
    import gptqmodel_nfx.nf12 as nf12
    from gptqmodel_nfx.nf12._jit import _MissingBuildTools

    try:
        nf12.load()
    except _MissingBuildTools as exc:
        return f"gptqmodel_nfx.nf12 source build is unavailable: {exc}"
    return None


def _probe_metal_backend(mx) -> str | None:
    """Run a one-thread Metal kernel and return why it failed, or None.

    ``mx.metal.is_available()`` and platform strings describe the build, not
    whether this process can actually launch a Metal kernel. A Linux MLX wheel
    can be imported on a host with no Metal device, so the gate compiles and
    evaluates a trivial ``mx.fast.metal_kernel`` and treats any failure as a
    missing backend.
    """
    try:
        kernel = mx.fast.metal_kernel(
            name="gptqmodel_metal_capability_probe",
            input_names=["x"],
            output_names=["y"],
            source="""
                uint index = thread_position_in_grid.x;
                y[index] = x[index] + 1.0f;
            """,
        )
        output = kernel(
            inputs=[mx.array([0.0], dtype=mx.float32)],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(output)
    except Exception as exc:
        return f"MLX Metal backend is unavailable: {type(exc).__name__}: {exc}"
    return None


@lru_cache(maxsize=1)
def mlx_metal_skip_reason() -> str | None:
    """Return why MLX Metal kernels cannot run here, or None when they can.

    The probe result is cached because collecting the MLX suite asks once per
    module, and compiling a Metal kernel is the expensive part.
    """
    try:
        import mlx.core as mx
    except ImportError as exc:
        return f"MLX Metal backend is unavailable: mlx.core is not installed ({exc})"

    return _probe_metal_backend(mx)
