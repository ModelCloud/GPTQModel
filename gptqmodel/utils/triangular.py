# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fast triangular solves for the quantization pipeline.

Quantizers solve small triangular systems while building block feedback.
The CUDA/HIP linalg dispatcher can read sliced factors and dense RHS views
directly. The general CUDA/HIP solver covers additional small systems.
FP64 calls retain FP64 arithmetic for accuracy-critical paths such as CPTC
YAQA and NF57. Other calls use the available Metal or Torch solver.
"""

from __future__ import annotations

import torch


try:  # The main package always ships gptqmodel_torch; keep this import optional.
    from gptqmodel_torch import unit_lower_solve_cuda as _native
except ImportError:  # pragma: no cover - depends on the installation
    _native = None


try:
    from gptqmodel_torch.linalg._gpu_dispatch import try_gpu as _try_gpu
except ImportError:  # pragma: no cover - older standalone installation
    _try_gpu = None


def try_cptc_feedback(factor: torch.Tensor, rows: int) -> torch.Tensor | None:
    """Return fused CPTC YAQA feedback when the standalone kernel is available."""

    try:
        from gptqmodel_torch.linalg._gpu_solve_triangular import try_cptc_feedback as feedback
    except ImportError:  # pragma: no cover - older standalone installation
        return None
    return feedback(factor, rows)


def solve_triangular(
    system: torch.Tensor,
    rhs: torch.Tensor,
    *,
    upper: bool = False,
    unit_diagonal: bool = False,
) -> torch.Tensor:
    """``torch.linalg.solve_triangular`` through the compiled kernel when possible.

    ``system`` is ``[..., n, n]`` and ``rhs`` is ``[..., n, m]``; both operands
    share one dtype (FP32 or FP64) on one CUDA or ROCm device, and ``n`` is at
    most 32. Larger systems, other dtypes, CPU tensors and gradient-carrying
    calls use the library solve.
    """

    needs_grad = torch.is_grad_enabled() and (system.requires_grad or rhs.requires_grad)
    use_native = not needs_grad and not torch.compiler.is_compiling()
    if use_native and system.is_cuda and _try_gpu is not None and (system.ndim == 2 or system.dtype == torch.float64):
        solution = _try_gpu("solve_triangular", system, rhs, upper=upper, unitriangular=unit_diagonal)
        if solution is not None:
            return solution
    if _native is not None and use_native:
        try:
            if _native.triangular_solve_supported(system, rhs):
                return _native.triangular_solve(system, rhs, upper=upper, unit_diagonal=unit_diagonal)
        except (AttributeError, RuntimeError):  # pragma: no cover - install/toolchain dependent
            # An older gptqmodel-torch without the general op, or a host where
            # the JIT build failed: keep the library solve.
            pass
    if use_native:
        from . import metal_linalg

        if metal_linalg.available():
            try:
                return metal_linalg.solve_triangular(
                    system, rhs, upper=upper, unitriangular=unit_diagonal
                )
            except (RuntimeError, ValueError):  # pragma: no cover - JIT dependent
                pass
    return torch.linalg.solve_triangular(system, rhs, upper=upper, unitriangular=unit_diagonal)


def solve_triangular_nfx(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    rhs: torch.Tensor,
    *,
    upper: bool = False,
    unit_diagonal: bool = False,
) -> torch.Tensor:
    """Solve a packed NF28/NF57 triangular system without a dense global ``A``.

    ``packed``/``escapes``/``exp_base`` describe the square system (NF12 for
    BF16, NF28 for FP32, NF57 for FP64); ``rhs`` is dense ``[n, m]`` in the
    codec dtype. The fused kernel decodes the system into shared memory, so no
    dense system tensor outlives the call. When the native build or the shape
    is unsupported, the system is decoded and passed to
    :func:`solve_triangular`; NF12 falls back through FP32 because the library
    solve has no BF16 kernel.
    """

    needs_grad = torch.is_grad_enabled() and (
        packed.requires_grad or escapes.requires_grad or rhs.requires_grad
    )
    if not needs_grad and not torch.compiler.is_compiling():
        try:
            from gptqmodel_nfx import triangular_solve as _nfx_solve

            return _nfx_solve(
                packed,
                escapes,
                exp_base,
                rhs,
                upper=upper,
                unit_diagonal=unit_diagonal,
            )
        except (AttributeError, ImportError, RuntimeError):  # pragma: no cover - install dependent
            pass
    from gptqmodel_nfx import decode as _nfx_decode

    n = rhs.shape[-2]
    if rhs.dtype == torch.bfloat16:
        from gptqmodel_nfx import nf12

        system = nf12.codec.decode(packed, escapes, exp_base, n=n, k=n)
        return solve_triangular(
            system.float(), rhs.float(), upper=upper, unit_diagonal=unit_diagonal
        ).to(torch.bfloat16)
    system = _nfx_decode(packed, escapes, exp_base, rhs.dtype, n=n, k=n)
    return solve_triangular(system, rhs, upper=upper, unit_diagonal=unit_diagonal)
