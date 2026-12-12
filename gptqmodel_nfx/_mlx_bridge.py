# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Zero-copy torch <-> MLX transfer for the fused NFX Metal kernels.

The fused kernels run on the Metal device that owns the packed buffer. Copying
that buffer to the host and back costs more than the whole kernel: at 8192
rows an NF28 matrix is 235 MB, and a host round trip moves it twice at
host-bandwidth speed. DLPack hands MLX a view of the same unified-memory
buffer instead.

``torch.mps.synchronize()`` must run *after* any producer copy and *before*
``mx.from_dlpack`` reads the raw buffer; otherwise MLX can consume a
half-written tensor.
"""

from __future__ import annotations

import torch


def to_mx(tensor: torch.Tensor):
    """Return an MLX view of ``tensor`` without a host round trip."""

    import mlx.core as mx

    tensor = tensor.detach().contiguous()
    # An empty tensor has no backing allocation, and DLPack consumers reject a
    # null data pointer; an escape table is empty whenever nothing escaped.
    if tensor.numel() == 0:
        return mx.array(tensor.cpu().numpy())
    if tensor.device.type == "mps":
        torch.mps.synchronize()
    try:
        return mx.from_dlpack(tensor)
    except Exception:  # pragma: no cover - older MLX without DLPack consumers
        return mx.array(tensor.cpu().numpy())


def to_torch(array, *, device=None, dtype=None) -> torch.Tensor:
    """Return ``array`` as a torch tensor on ``device`` with ``dtype``.

    ``device`` defaults to the MLX array's own device mapping and ``dtype`` to
    the array's dtype, so a caller that needs a specific output type passes it
    explicitly (the packed input's dtype is ``uint8``, never the result type).
    """

    import mlx.core as mx

    mx.eval(array)
    mx.synchronize()
    try:
        result = torch.from_dlpack(array)
    except Exception:  # pragma: no cover - older MLX without DLPack providers
        result = torch.from_numpy(mx.array(array))
    if dtype is not None:
        result = result.to(dtype=dtype)
    if device is not None:
        result = result.to(device=device)
    return result


__all__ = ["to_mx", "to_torch"]
