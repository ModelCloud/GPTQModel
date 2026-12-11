# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compiled unit lower-triangular solve for the chunked gated delta rule.

``unit_lower_solve(system, rhs)`` equals
``torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)``
and is differentiable in both operands. The kernels live in
``csrc/unit_lower_solve.cu`` and are compiled on first use for the active
device: NVIDIA CUDA and AMD ROCm share one source, and the wavefront width is
read at runtime.

Only the strict lower triangle of ``system`` is read; the diagonal is taken as
one, exactly like ``unitriangular=True``. All arithmetic is FP32 FMA, so
rounding follows a substitution (trsm) rather than a tensor-core inverse, and
the kernels call no cuBLAS/cuSOLVER/rocBLAS/rocSOLVER routine: every buffer
comes from PyTorch's caching allocator.

This module is part of the standalone ``gptqmodel-torch`` distribution, so it
must not import ``gptqmodel``. Building is lazy and cached: callers that treat
the extension as optional import this module, ask
:func:`unit_lower_solve_supported`, and only then call :func:`unit_lower_solve`.
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
import threading

import torch


__all__ = ["unit_lower_solve", "unit_lower_solve_available", "unit_lower_solve_supported"]


#: Chunk sizes with a compiled kernel instantiation. Other power-of-two chunk
#: sizes stay on the Triton or Torch solver.
CHUNK_SIZES = (16, 32, 64)

_SOURCE = pathlib.Path(__file__).resolve().with_name("csrc") / "unit_lower_solve.cu"
_EXTENSION_NAME = "gptqmodel_torch_unit_lower_solve"


def _build_directory() -> pathlib.Path:
    """Return the compile directory, mirroring torch's extension cache layout.

    The source is staged here instead of being compiled in place: a ROCm build
    hipifies the ``.cu`` file next to itself, which would write into the
    installed package.
    """

    base = os.environ.get("TORCH_EXTENSIONS_DIR") or str(pathlib.Path(tempfile.gettempdir()) / "torch_extensions")
    variant = torch.version.hip or torch.version.cuda or "cpu"
    tag = f"py{sys.version_info.major}{sys.version_info.minor}_{variant}"
    return pathlib.Path(base) / tag / _EXTENSION_NAME


def _staged_source(build_directory: pathlib.Path) -> pathlib.Path:
    staged_directory = build_directory / "src"
    staged_directory.mkdir(parents=True, exist_ok=True)
    staged = staged_directory / _SOURCE.name
    source = _SOURCE.read_bytes()
    if not staged.exists() or staged.read_bytes() != source:
        staged.write_bytes(source)
        # A hipified copy of an older source would shadow this one.
        for stale in staged_directory.glob("*.hip"):
            stale.unlink()
    return staged


_BUILD_LOCK = threading.Lock()
_EXTENSION = None
_BUILD_ERROR = None
_BUILD_ATTEMPTED = False


def _extension():
    """Return the compiled extension, building it at most once."""

    global _EXTENSION, _BUILD_ERROR, _BUILD_ATTEMPTED

    if _BUILD_ATTEMPTED:
        if _EXTENSION is None:
            raise RuntimeError(_BUILD_ERROR)
        return _EXTENSION
    with _BUILD_LOCK:
        if not _BUILD_ATTEMPTED:
            try:
                from torch.utils.cpp_extension import load

                build_directory = _build_directory()
                _EXTENSION = load(
                    name=_EXTENSION_NAME,
                    sources=[str(_staged_source(build_directory))],
                    build_directory=str(build_directory),
                    extra_cflags=["-O3"],
                    extra_cuda_cflags=["-O3"],
                    verbose=False,
                )
            except Exception as error:  # pragma: no cover - depends on the toolchain
                _BUILD_ERROR = (
                    "the compiled unit lower solve extension could not be built "
                    f"({type(error).__name__}: {error}); install a CUDA/HIP toolchain "
                    "or select triangular_solver='torch'"
                )
            _BUILD_ATTEMPTED = True
    if _EXTENSION is None:
        raise RuntimeError(_BUILD_ERROR)
    return _EXTENSION


def unit_lower_solve_available() -> bool:
    """Return whether the extension is built (building it if needed)."""

    try:
        _extension()
    except RuntimeError:
        return False
    return True


def unit_lower_solve_supported(system: torch.Tensor, rhs: torch.Tensor) -> bool:
    """Return whether :func:`unit_lower_solve` accepts these operands.

    Accepted: FP32 operands on one CUDA (NVIDIA) or ROCm device, identical batch
    dimensions, a square system whose size is 16, 32 or 64, and a matching rhs
    row count. This check never builds the extension.
    """

    if system.dim() < 2 or rhs.dim() < 2:
        return False
    chunk = system.shape[-1]
    return (
        system.device.type == "cuda"
        and rhs.device == system.device
        and system.dtype == torch.float32
        and rhs.dtype == torch.float32
        and system.shape[-2] == chunk
        and rhs.shape[-2] == chunk
        and chunk in CHUNK_SIZES
        and system.shape[:-2] == rhs.shape[:-2]
    )


class _UnitLowerSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, system, rhs):
        system = system.contiguous()
        rhs = rhs.contiguous()
        solution = _extension().forward(system, rhs)
        ctx.save_for_backward(system, solution)
        return solution

    @staticmethod
    def backward(ctx, grad):
        system, solution = ctx.saved_tensors
        extension = _extension()
        grad_rhs = extension.backsolve(system, grad.contiguous())
        grad_system = extension.dl(grad_rhs, solution, system)
        return grad_system, grad_rhs


def unit_lower_solve(system: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """``solve_triangular(system, rhs, upper=False, unitriangular=True)`` on CUDA/ROCm.

    Raises ``ValueError`` for operands that :func:`unit_lower_solve_supported`
    rejects and ``RuntimeError`` when the extension cannot be built.
    """

    if not unit_lower_solve_supported(system, rhs):
        raise ValueError(
            "unit_lower_solve needs FP32 CUDA/ROCm operands with a square system of 16, 32 or 64 "
            f"rows and matching batch dimensions; got system {tuple(system.shape)} {system.dtype} "
            f"on {system.device}, rhs {tuple(rhs.shape)} {rhs.dtype} on {rhs.device}"
        )
    return _UnitLowerSolve.apply(system, rhs)
