# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Owned torch <-> MLX conversion for the fused NFX Metal kernels.

The fused kernels run on the Metal device that owns the packed buffer. Copying
that buffer to the host and back costs more than the whole kernel: at 8192
rows an NF28 matrix is 235 MB, and a host round trip moves it twice at
host-bandwidth speed.

This module exists so the dtype decision is ours, not the transfer protocol's.
MLX *infers* a dtype on import, and that inference is not trustworthy: it
silently narrows ``float64`` to ``float32`` (``mx.from_dlpack`` on a float64
tensor returns ``float32``, value already truncated), and it is inconsistent
with the explicit-dtype path. So every conversion here:

1. resolves the target dtype from an explicit table,
2. transfers zero-copy through DLPack when that is safe,
3. **verifies** the resulting dtype and, on any mismatch, rebuilds the array
   through the buffer protocol with the dtype stated explicitly, and
4. never lets MLX pick a dtype on its own.

The controlled path is NumPy-free: ``bytes(tensor.untyped_storage())`` ->
``mx.array(..., dtype=uint8)`` -> ``mx.view(..., dtype=...)`` in one
direction, and ``mx.array.tolist()`` / ``torch.frombuffer`` in the other.

``float64`` is the one dtype MLX cannot represent on its GPU device: arrays
can be *created* but evaluating them raises "float64 is not supported on the
GPU", so a float64 operand is built on the CPU stream with an explicit dtype
and must stay on the CPU stream.

``torch.mps.synchronize()`` must run *after* any producer copy and *before*
``mx.from_dlpack`` reads the raw buffer; otherwise MLX can consume a
half-written tensor.
"""

from __future__ import annotations

import torch


#: Explicit torch -> MLX dtype table. MLX is never asked to infer a dtype.
_TORCH_TO_MLX = {
    torch.bool: "bool_",
    torch.uint8: "uint8",
    torch.uint16: "uint16",
    torch.uint32: "uint32",
    torch.uint64: "uint64",
    torch.int8: "int8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float64: "float64",
}


def _mlx_dtype(dtype: torch.dtype):
    """Return the MLX dtype for ``dtype`` without letting MLX infer it."""

    import mlx.core as mx

    name = _TORCH_TO_MLX.get(dtype)
    if name is None:
        raise TypeError(f"no MLX dtype for torch.{dtype}")
    return getattr(mx, name)


def _rebuild(tensor: torch.Tensor, target):
    """Rebuild ``tensor`` in MLX from its raw bytes with an explicit dtype.

    The NumPy-free controlled path: hand MLX a byte buffer and reinterpret it
    at the requested dtype ourselves. Used whenever the protocol path cannot
    prove it preserved the dtype.
    """

    import mlx.core as mx

    raw = bytes(tensor.cpu().contiguous().untyped_storage())
    packed = mx.array(raw, dtype=mx.uint8)
    return mx.view(packed, dtype=target)


def to_mx(tensor: torch.Tensor):
    """Return an MLX view of ``tensor`` with the dtype resolved explicitly."""

    import mlx.core as mx

    tensor = tensor.detach().contiguous()
    target = _mlx_dtype(tensor.dtype)

    # float64 has no GPU representation: the array can be built but not
    # evaluated off the CPU stream. Construct it there with the dtype stated.
    if tensor.dtype == torch.float64:
        with mx.stream(mx.cpu):
            return mx.array(tensor.tolist(), dtype=target)

    if tensor.device.type == "mps":
        torch.mps.synchronize()
    result = mx.from_dlpack(tensor)
    if result.dtype == target:
        return result
    # The protocol narrowed or retyped the buffer; do not trust it.
    return _rebuild(tensor, target)


def to_torch(array, *, device=None, dtype=None) -> torch.Tensor:
    """Return ``array`` as a torch tensor on ``device`` with ``dtype``.

    ``device`` defaults to the MLX array's own device mapping and ``dtype`` to
    the array's dtype, so a caller that needs a specific output type passes it
    explicitly (the packed input's dtype is ``uint8``, never the result type).
    """

    import mlx.core as mx

    mx.eval(array)
    mx.synchronize()
    if dtype is None:
        result = torch.from_dlpack(array)
    elif array.dtype == _mlx_dtype(dtype):
        result = torch.from_dlpack(array)
        if result.dtype != dtype:
            # The protocol retyped the buffer; rebuild at the dtype we chose.
            result = torch.tensor(array.tolist(), dtype=dtype)
    else:
        result = torch.tensor(array.tolist(), dtype=dtype)
    if dtype is not None:
        result = result.to(dtype=dtype)
    if device is not None:
        result = result.to(device=device)
    return result


__all__ = ["to_mx", "to_torch"]
