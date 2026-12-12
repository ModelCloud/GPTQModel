# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""torch <-> MLX conversion for the fused NFX Metal kernels.

The conversion lives in :mod:`gptqmodel_torch.mlx_bridge`, the leaf of the
in-repo package graph, so ``gptqmodel_nfx`` and ``gptqmodel_torch.linalg``
share one implementation instead of keeping private copies. This module keeps
the historical import path and the NFX semantics:

:func:`to_torch` always returns an owned copy. The linalg kernels use
:func:`gptqmodel_torch.mlx_bridge.move_to_torch`, which keeps a zero-copy
DLPack view for a Metal destination to stay inside their speed envelope.
"""

from __future__ import annotations

from gptqmodel_torch.mlx_bridge import _MLX_TO_TORCH as _MLX_TO_TORCH
from gptqmodel_torch.mlx_bridge import _TORCH_TO_MLX as _TORCH_TO_MLX
from gptqmodel_torch.mlx_bridge import _mlx_dtype as _mlx_dtype
from gptqmodel_torch.mlx_bridge import copy_to_torch
from gptqmodel_torch.mlx_bridge import to_mx as to_mx


def to_torch(array, *, device=None, dtype=None):
    """Copy ``array`` into a torch tensor on ``device`` with ``dtype``.

    ``device`` defaults to the host and ``dtype`` to the array's own dtype, so
    a caller that needs a specific output type passes it explicitly (a packed
    input's dtype is ``uint8``, never the result type). The result owns its
    memory: no MLX buffer is aliased.
    """

    return copy_to_torch(array, device=device, dtype=dtype)


__all__ = ["to_mx", "to_torch"]
