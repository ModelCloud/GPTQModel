# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Route ``torch.linalg`` calls through the measured native kernels.

``gptqmodel_torch.linalg`` implements the linear algebra GPT-QModel calls on
Apple Silicon. This module is the torch-facing edge: every helper tries the
Metal op only when its cheap ``*_supported`` predicate accepts the operands,
and otherwise calls the identical ``torch.linalg`` routine. A missing MLX
install, a non-MPS host, an unsupported dtype/shape, a failed JIT compile or a
``torch.compile`` trace all fall back instead of raising.

CUDA and ROCm tensors use the standalone GPU dispatcher. The Metal dispatcher
also covers the host FP64 triangular solve for the CPTC YAQA feedback loop.
"""

from __future__ import annotations

import inspect

import torch


def _module():
    """Return ``gptqmodel_torch.linalg`` or ``None`` when it is unavailable."""

    try:
        from gptqmodel_torch import linalg
    except ImportError:  # pragma: no cover - depends on the installation
        return None
    return linalg


def _ok(module, predicate: str, *args, **kwargs) -> bool:
    """Call a ``*_supported`` predicate, treating any mismatch as unsupported."""

    check = getattr(module, predicate, None)
    if check is None:
        return False
    try:
        parameters = inspect.signature(check).parameters
        if not any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
            kwargs = {name: value for name, value in kwargs.items() if name in parameters}
        return bool(check(*args, **kwargs))
    except (TypeError, ValueError, RuntimeError):
        return False


def _linalg_call(name: str, predicate: str, fallback, *args, **kwargs):
    """Run ``name`` when ``predicate`` accepts the operands, else ``fallback``."""

    if args[0].device.type == "cuda":
        try:
            from gptqmodel_torch.linalg._gpu_dispatch import try_gpu
        except ImportError:  # pragma: no cover - depends on the installation
            return fallback(*args, **kwargs)
        result = try_gpu(name, *args, **kwargs)
        if result is not None:
            return result
        return fallback(*args, **kwargs)

    module = _module()
    if module is not None and not torch.compiler.is_compiling() and _ok(
        module, predicate, *args, **kwargs
    ):
        try:
            return getattr(module, name)(*args, **kwargs)
        except (RuntimeError, ValueError):
            pass
    return fallback(*args, **kwargs)


def available() -> bool:
    """Whether the Metal linalg package is importable and enabled."""

    module = _module()
    return module is not None and module.metal_enabled()


def cholesky(matrix: torch.Tensor, *, upper: bool = False) -> torch.Tensor:
    """``torch.linalg.cholesky`` with a native fast path."""

    return _linalg_call(
        "cholesky",
        "cholesky_supported",
        lambda matrix, upper=False: torch.linalg.cholesky(matrix, upper=upper),
        matrix,
        upper=upper,
    )


def cholesky_ex(matrix: torch.Tensor, *, upper: bool = False, check_errors: bool = False):
    """``torch.linalg.cholesky_ex`` with a native fast path."""

    return _linalg_call(
        "cholesky_ex",
        "cholesky_supported",
        lambda matrix, upper=False, check_errors=False: torch.linalg.cholesky_ex(
            matrix, upper=upper, check_errors=check_errors
        ),
        matrix,
        upper=upper,
        check_errors=check_errors,
    )


def cholesky_inverse(lower: torch.Tensor, *, upper: bool = False) -> torch.Tensor:
    """``torch.cholesky_inverse`` with a native fast path."""

    return _linalg_call(
        "cholesky_inverse",
        "cholesky_inverse_supported",
        lambda lower, upper=False: torch.cholesky_inverse(lower, upper=upper),
        lower,
        upper=upper,
    )


def solve_triangular(
    system: torch.Tensor,
    rhs: torch.Tensor,
    *,
    upper: bool = False,
    unitriangular: bool = False,
    left: bool = True,
) -> torch.Tensor:
    """``torch.linalg.solve_triangular`` with a native fast path."""

    return _linalg_call(
        "solve_triangular",
        "solve_triangular_supported",
        lambda system, rhs, upper=False, unitriangular=False, left=True: (
            torch.linalg.solve_triangular(
                system, rhs, upper=upper, unitriangular=unitriangular, left=left
            )
        ),
        system,
        rhs,
        upper=upper,
        unitriangular=unitriangular,
        left=left,
    )


def vector_norm(
    x: torch.Tensor,
    ord: float = 2,
    dim=None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``torch.linalg.vector_norm`` with a native fast path."""

    return _linalg_call(
        "vector_norm",
        "vector_norm_supported",
        lambda x, ord=2, dim=None, keepdim=False, dtype=None: torch.linalg.vector_norm(
            x, ord=ord, dim=dim, keepdim=keepdim, dtype=dtype
        ),
        x,
        ord=ord,
        dim=dim,
        keepdim=keepdim,
        dtype=dtype,
    )


def qr(matrix: torch.Tensor, *, mode: str = "reduced"):
    """``torch.linalg.qr`` with a native fast path."""

    return _linalg_call(
        "qr",
        "qr_supported",
        lambda matrix, mode="reduced": torch.linalg.qr(matrix, mode=mode),
        matrix,
        mode=mode,
    )


def eigh(matrix: torch.Tensor, *, UPLO: str = "L"):
    """``torch.linalg.eigh`` with a native fast path."""

    return _linalg_call(
        "eigh",
        "eigh_supported",
        lambda matrix, UPLO="L": torch.linalg.eigh(matrix, UPLO=UPLO),
        matrix,
        UPLO=UPLO,
    )


def svd(matrix: torch.Tensor, *, full_matrices: bool = True):
    """``torch.linalg.svd`` with a native fast path."""

    return _linalg_call(
        "svd",
        "svd_supported",
        lambda matrix, full_matrices=True: torch.linalg.svd(
            matrix, full_matrices=full_matrices
        ),
        matrix,
        full_matrices=full_matrices,
    )


def inv(matrix: torch.Tensor) -> torch.Tensor:
    """``torch.linalg.inv`` with a native fast path."""

    return _linalg_call(
        "inv",
        "inv_supported",
        torch.linalg.inv,
        matrix,
    )


def inv_ex(matrix: torch.Tensor, *, check_errors: bool = False):
    """``torch.linalg.inv_ex`` with a native fast path."""

    return _linalg_call(
        "inv_ex",
        "inv_ex_supported",
        lambda matrix, check_errors=False: torch.linalg.inv_ex(
            matrix, check_errors=check_errors
        ),
        matrix,
        check_errors=check_errors,
    )


def solve(matrix: torch.Tensor, rhs: torch.Tensor, *, left: bool = True) -> torch.Tensor:
    """``torch.linalg.solve`` with a native fast path."""

    return _linalg_call(
        "solve",
        "solve_supported",
        lambda matrix, rhs, left=True: torch.linalg.solve(matrix, rhs, left=left),
        matrix,
        rhs,
        left=left,
    )


def solve_ex(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    *,
    left: bool = True,
    check_errors: bool = False,
):
    """``torch.linalg.solve_ex`` with a native fast path."""

    return _linalg_call(
        "solve_ex",
        "solve_ex_supported",
        lambda matrix, rhs, left=True, check_errors=False: torch.linalg.solve_ex(
            matrix, rhs, left=left, check_errors=check_errors
        ),
        matrix,
        rhs,
        left=left,
        check_errors=check_errors,
    )


def pinv(
    matrix: torch.Tensor,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    hermitian: bool = False,
) -> torch.Tensor:
    """``torch.linalg.pinv`` with a native fast path."""

    return _linalg_call(
        "pinv",
        "pinv_supported",
        lambda matrix, rtol=None, atol=None, hermitian=False: torch.linalg.pinv(
            matrix, rtol=rtol, atol=atol, hermitian=hermitian
        ),
        matrix,
        rtol=rtol,
        atol=atol,
        hermitian=hermitian,
    )


__all__ = [
    "available",
    "cholesky",
    "cholesky_ex",
    "cholesky_inverse",
    "eigh",
    "inv",
    "inv_ex",
    "pinv",
    "qr",
    "solve",
    "solve_ex",
    "solve_triangular",
    "svd",
    "vector_norm",
]
