# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fast triangular solves for the quantization pipeline.

Quantizers solve small triangular systems while building their block-feedback
and compensator terms. Those calls are launch-bound rather than math-bound, so
the compiled kernel in ``gptqmodel_torch.unit_lower_solve_cuda`` is several
times faster than the library trsm. It also keeps FP64 systems in FP64, so the
accuracy-critical paths (CPTC YAQA, NF57) are never narrowed to FP32.

Every helper falls back to ``torch.linalg.solve_triangular`` when the operands
are unsupported (CPU, other dtypes, systems above 32 rows), when the JIT build
is unavailable, or when gradients are required.
"""

from __future__ import annotations

import torch


try:  # The main package always ships gptqmodel_torch; keep this import optional.
    from gptqmodel_torch import unit_lower_solve_cuda as _native
except ImportError:  # pragma: no cover - depends on the installation
    _native = None


def _solve_triangular_fp64(system, rhs, *, upper, unit_diagonal):
    """Try the CUDA/HIP kernel that reads the CPTC YAQA views directly."""

    try:
        from gptqmodel_torch.linalg._gpu_bridge import KernelBuildError
        from gptqmodel_torch.linalg._gpu_solve_triangular import solve_triangular, solve_triangular_supported
    except ImportError:  # pragma: no cover - older standalone installation
        return None

    if solve_triangular_supported(system, rhs, upper=upper, unitriangular=unit_diagonal):
        try:
            return solve_triangular(system, rhs, upper=upper, unitriangular=unit_diagonal)
        except KernelBuildError:  # pragma: no cover - toolchain dependent
            pass
    return None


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
    if use_native and system.is_cuda and system.dtype == torch.float64:
        solution = _solve_triangular_fp64(system, rhs, upper=upper, unit_diagonal=unit_diagonal)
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
