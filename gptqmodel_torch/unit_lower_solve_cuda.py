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

import functools
import hashlib
import os
import pathlib
import sys
import tempfile
import threading

import torch


__all__ = [
    "triangular_solve",
    "triangular_solve_supported",
    "unit_lower_solve",
    "unit_lower_solve_available",
    "unit_lower_solve_supported",
]


#: Chunk sizes with a compiled kernel instantiation. Other power-of-two chunk
#: sizes use the Torch solver.
CHUNK_SIZES = (16, 32, 64)

#: Largest system the general triangular kernel instantiates. Smaller systems
#: are padded up to 16 or 32 rows; larger ones stay on the library solve because
#: the un-unrolled kernel stops winning there.
TRIANGULAR_MAX_ROWS = 32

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
    """Stage the kernel source under a content-addressed name.

    The name carries the source digest, so a stale staged copy can never shadow
    an updated kernel, and a ROCm hipify output of an older source can never be
    reused.
    """

    staged_directory = build_directory / "src"
    staged_directory.mkdir(parents=True, exist_ok=True)
    source = _SOURCE.read_bytes()
    digest = hashlib.sha256(source).hexdigest()[:16]
    staged = staged_directory / f"{_SOURCE.stem}_{digest}{_SOURCE.suffix}"
    if not staged.exists():
        staged.write_bytes(source)
        for stale in staged_directory.iterdir():
            if stale != staged and stale.suffix in (".cu", ".hip", ".h"):
                stale.unlink()
    return staged


_BUILD_LOCK = threading.Lock()


@functools.cache
def _build():
    """Build the extension once and return ``(extension, error_message)``.

    A failure is cached too, so a host without a toolchain does not retry the
    compile on every call.
    """

    with _BUILD_LOCK:
        try:
            from torch.utils.cpp_extension import load

            build_directory = _build_directory()
            extension = load(
                name=_EXTENSION_NAME,
                sources=[str(_staged_source(build_directory))],
                build_directory=str(build_directory),
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3"],
                verbose=False,
            )
            return extension, None
        except Exception as error:  # pragma: no cover - depends on the toolchain
            return None, (
                "the compiled unit lower solve extension could not be built "
                f"({type(error).__name__}: {error}); install a CUDA/HIP toolchain "
                "or select triangular_solver='torch'"
            )


def _extension():
    """Return the compiled extension, building it at most once."""

    extension, error = _build()
    if extension is None:
        raise RuntimeError(error)
    return extension


def unit_lower_solve_available() -> bool:
    """Return whether the extension is built (building it if needed)."""

    return _build()[0] is not None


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
        system = system.contiguous().resolve_neg()
        rhs = rhs.contiguous().resolve_neg()
        solution = _extension().forward(system, rhs)
        ctx.save_for_backward(system, solution)
        return solution

    @staticmethod
    def backward(ctx, grad):
        system, solution = ctx.saved_tensors
        needs_system, needs_rhs = ctx.needs_input_grad
        if not (needs_system or needs_rhs):
            return None, None
        extension = _extension()
        grad_rhs = extension.backsolve(system, grad.contiguous().resolve_neg())
        grad_system = extension.dl(grad_rhs, solution, system) if needs_system else None
        return grad_system, grad_rhs if needs_rhs else None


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


def triangular_solve_supported(system: torch.Tensor, rhs: torch.Tensor) -> bool:
    """Return whether :func:`triangular_solve` accepts these operands.

    Accepted: FP32 or FP64 operands on one CUDA (NVIDIA) or ROCm device,
    identical batch dimensions, a square system of at most 32 rows, and a
    matching rhs row count. This check never builds the extension.
    """

    if system.dim() < 2 or rhs.dim() < 2:
        return False
    rows = system.shape[-1]
    return (
        system.device.type == "cuda"
        and rhs.device == system.device
        and system.dtype == rhs.dtype
        and system.dtype in (torch.float32, torch.float64)
        and system.shape[-2] == rows
        and rhs.shape[-2] == rows
        and 0 < rows <= TRIANGULAR_MAX_ROWS
        and system.shape[:-2] == rhs.shape[:-2]
    )


def triangular_solve(
    system: torch.Tensor,
    rhs: torch.Tensor,
    *,
    upper: bool = False,
    unit_diagonal: bool = False,
) -> torch.Tensor:
    """``torch.linalg.solve_triangular`` on CUDA/ROCm for FP32 and FP64.

    Supports lower or upper triangular systems with a unit or non-unit
    diagonal, for systems of up to 32 rows. Forward only: the differentiable
    unit-lower path is :func:`unit_lower_solve`. Callers that need gradients
    must keep using ``torch.linalg.solve_triangular``.

    Raises ``ValueError`` for unsupported operands and ``RuntimeError`` when the
    extension cannot be built.
    """

    if not triangular_solve_supported(system, rhs):
        raise ValueError(
            "triangular_solve needs matching FP32 or FP64 CUDA/ROCm operands with a square system of "
            f"at most {TRIANGULAR_MAX_ROWS} rows and identical batch dimensions; got system "
            f"{tuple(system.shape)} {system.dtype} on {system.device}, rhs {tuple(rhs.shape)} "
            f"{rhs.dtype} on {rhs.device}"
        )
    if torch.is_grad_enabled() and (system.requires_grad or rhs.requires_grad):
        raise ValueError(
            "triangular_solve is forward only; use unit_lower_solve for the differentiable unit lower "
            "path or torch.linalg.solve_triangular otherwise"
        )
    extension = _extension()
    return extension.triangular(
        system.contiguous().resolve_neg(), rhs.contiguous().resolve_neg(), bool(upper), bool(unit_diagonal)
    )
