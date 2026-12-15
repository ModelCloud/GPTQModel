# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Small MLX runtime probes shared by the quantization and cache code."""

from __future__ import annotations

import platform
import sys
from functools import lru_cache


@lru_cache(maxsize=1)
def mlx_quantization_available() -> bool:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def model_dtype(model):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return mx.float16
    for _, value in tree_flatten(parameters()):
        if isinstance(value, mx.array) and value.dtype in (
            mx.float16, mx.bfloat16, mx.float32,
        ):
            return value.dtype
    return mx.float16


def all_finite(array, *, stream):
    import mlx.core as mx

    return bool(mx.all(mx.isfinite(array, stream=stream), stream=stream).item())


def to_mx(tensor):
    from gptqmodel_torch.linalg._bridge import to_mx as convert

    return convert(tensor)


def to_mx_many(tensors):
    from gptqmodel_torch.mlx_bridge import to_mx_many as convert

    return convert(tensors)
