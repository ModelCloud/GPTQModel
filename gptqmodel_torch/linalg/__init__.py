# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""JIT-compiled Metal kernels for the torch linear algebra GPT-QModel uses.

Every entry point mirrors a ``torch.linalg`` call in the quantization pipeline
or the inference path, keeps the torch dtype and device of its inputs, and
falls back to torch when the operands are outside the kernel's validated
envelope. Nothing is compiled at install time: each kernel is an
``mx.fast.metal_kernel`` built from a Python string on first use, so the
standalone ``gptqmodel-torch`` source wheel ships only ``.py`` files.

``metal_available()`` reports whether MLX and MPS are present; the per-op
``*_supported`` predicates report whether a specific call will take the Metal
path. Both are cheap and never compile anything.
"""

from __future__ import annotations

import sys
import types

from ._bridge import (
    DISABLE_ENV,
    LEGACY_DISABLE_ENV,
    metal_available,
    metal_enabled,
)
from .cholesky import cholesky, cholesky_ex, cholesky_supported
from .cholesky_inverse import (
    cholesky_inverse,
    cholesky_inverse_supported,
    inverse_cholesky_factor,
    inverse_cholesky_factor_supported,
)
from .eigh import eigh, eigh_supported
from .fp64_cholesky import fp64_cholesky, fp64_cholesky_supported
from .gemm import fp32_gemm, inverse_diagonal_blocks
from .inv import inv, inv_supported
from .inv_ex import inv_ex, inv_ex_supported
from .pinv import pinv, pinv_supported
from .qr import qr, qr_supported
from .solve import solve, solve_supported
from .solve_ex import solve_ex, solve_ex_supported
from .solve_triangular import (
    host_fp64_supported,
    solve_triangular,
    solve_triangular_supported,
)
from .svd import svd, svd_supported
from .tri_inv import inverse_lower
from .vector_norm import vector_norm, vector_norm_supported


#: Names whose submodule shares the callable's name. A later
#: ``import gptqmodel_torch.linalg.inv_ex`` binds the submodule on the package,
#: which would otherwise shadow the callable; ``_LinalgPackage`` resolves the
#: collision back to the function. The module stays reachable via
#: ``sys.modules``.
_CALLABLES = frozenset(
    {
        "cholesky",
        "cholesky_ex",
        "cholesky_inverse",
        "eigh",
        "fp64_cholesky",
        "fp32_gemm",
        "host_fp64_supported",
        "inv",
        "inv_ex",
        "inverse_cholesky_factor",
        "inverse_diagonal_blocks",
        "inverse_lower",
        "pinv",
        "qr",
        "solve",
        "solve_ex",
        "solve_triangular",
        "svd",
        "vector_norm",
    }
)


class _LinalgPackage(types.ModuleType):
    """Keep ``package.op`` callable after ``import package.op`` binds the module."""

    def __getattribute__(self, name: str):
        if name in _CALLABLES:
            value = types.ModuleType.__getattribute__(self, "__dict__").get(name)
            if isinstance(value, types.ModuleType):
                return getattr(value, name)
        return types.ModuleType.__getattribute__(self, name)


sys.modules[__name__].__class__ = _LinalgPackage


__all__ = sorted(
    {
        "DISABLE_ENV",
        "LEGACY_DISABLE_ENV",
        "metal_available",
        "metal_enabled",
    }
    | set(_CALLABLES)
)
