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

import importlib
import sys
import types

from ._bridge import (
    DISABLE_ENV,
    LEGACY_DISABLE_ENV,
    metal_available,
    metal_enabled,
)


#: Op name -> defining module. Kept lazy so importing the package is cheap and
#: a single missing optional dependency cannot break the whole namespace.
_EXPORTS = {
    "cholesky": ".cholesky",
    "cholesky_ex": ".cholesky",
    "cholesky_inverse": ".cholesky_inverse",
    "inverse_cholesky_factor": ".cholesky_inverse",
    "eigh": ".eigh",
    "fp32_gemm": ".gemm",
    "inv": ".inv",
    "inv_ex": ".inv_ex",
    "inverse_diagonal_blocks": ".gemm",
    "inverse_lower": ".tri_inv",
    "pinv": ".pinv",
    "qr": ".qr",
    "solve": ".solve",
    "solve_ex": ".solve_ex",
    "solve_triangular": ".solve_triangular",
    "svd": ".svd",
    "vector_norm": ".vector_norm",
}


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None and name.endswith("_supported"):
        module_name = _EXPORTS.get(name[: -len("_supported")])
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    # Importing the submodule binds its name on the package, which would shadow
    # the callable of the same name. Re-publish every export the module owns so
    # ``package.op`` stays callable no matter which attribute is read first.
    for export, target in _EXPORTS.items():
        if target == module_name:
            try:
                globals()[export] = getattr(module, export)
            except AttributeError:
                pass
    return getattr(module, name)


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))


class _LinalgPackage(types.ModuleType):
    """Keep ``package.op`` callable after ``import package.op`` binds the module.

    Python sets a submodule as an attribute of its package on import. Several
    op modules share their name with the callable they export (``inv_ex``,
    ``vector_norm``, ...), so a later ``import gptqmodel_torch.linalog.inv_ex``
    would otherwise replace the callable with the module. Resolve the
    collision back to the exported callable on attribute access; the module
    itself stays reachable through ``sys.modules``.
    """

    def __getattribute__(self, name: str):
        exports = types.ModuleType.__getattribute__(self, "__dict__").get("_EXPORTS")
        if exports and name in exports:
            value = types.ModuleType.__getattribute__(self, "__dict__").get(name)
            if isinstance(value, types.ModuleType):
                return getattr(value, name)
        return types.ModuleType.__getattribute__(self, name)


sys.modules[__name__].__class__ = _LinalgPackage


__all__ = [
    "DISABLE_ENV",
    "LEGACY_DISABLE_ENV",
    "cholesky",
    "cholesky_ex",
    "cholesky_inverse",
    "eigh",
    "fp32_gemm",
    "inv",
    "inv_ex",
    "inverse_cholesky_factor",
    "inverse_diagonal_blocks",
    "inverse_lower",
    "metal_available",
    "metal_enabled",
    "pinv",
    "qr",
    "solve",
    "solve_ex",
    "solve_triangular",
    "svd",
    "vector_norm",
]
