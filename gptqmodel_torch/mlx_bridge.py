# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for torch <-> MLX conversion.

``gptqmodel_torch`` is the leaf of the in-repo package graph: it must not
import ``gptqmodel`` or ``gptqmodel_nfx``. ``gptqmodel_nfx`` and
``gptqmodel_torch.linalg`` both convert between torch and MLX, so the
conversion lives here and both import it instead of keeping private copies.

MLX *infers* a dtype on import, and that inference is not trustworthy: it
silently narrows ``float64`` to ``float32`` (``mx.from_dlpack`` on a float64
tensor returns ``float32``, value already truncated). So every conversion:

1. resolves the target dtype from an explicit table,
2. transfers zero-copy through DLPack only when that is safe,
3. **verifies** the resulting dtype and, on any mismatch, rebuilds the array
   through the buffer protocol with the dtype stated explicitly, and
4. never lets MLX pick a dtype on its own.

The return direction never uses ``torch.from_dlpack`` on an MLX array. MLX
hands the same unified-memory block to both allocators, so whichever frees
last walks a corrupted free list; the damage surfaces later as a segfault
inside Metal's shader compiler. A single buffer copy makes the result
entirely torch's, and it is faster than ``from_dlpack(...).cpu()`` above 2K
rows.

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

#: MLX dtype name -> torch dtype. ``str(mx.float32)`` is ``"mlx.core.float32"``.
_MLX_TO_TORCH = {
    "bool": torch.bool,
    "uint8": torch.uint8,
    "uint16": torch.uint16,
    "uint32": torch.uint32,
    "uint64": torch.uint64,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}

_FLOAT64_NAME = "mlx.core.float64"


def _require_mx():
    """Return ``mlx.core`` or raise a clear error on a host without MLX."""

    try:
        import mlx.core as mx
    except ImportError as exc:  # pragma: no cover - non-Apple installs
        raise RuntimeError("mlx.core is required to convert MLX arrays") from exc
    return mx


def _mlx_dtype(dtype: torch.dtype):
    """Return the MLX dtype for ``dtype`` without letting MLX infer it."""

    import mlx.core as mx

    name = _TORCH_TO_MLX.get(dtype)
    if name is None:
        raise TypeError(f"no MLX dtype for torch.{dtype}")
    return getattr(mx, name)


def _torch_dtype_of(array) -> torch.dtype:
    """Return the torch dtype matching ``array``'s MLX dtype."""

    name = str(array.dtype).rsplit(".", 1)[-1]
    try:
        return _MLX_TO_TORCH[name]
    except KeyError as exc:
        raise TypeError(f"no torch dtype for MLX {array.dtype}") from exc


def _rebuild(tensor: torch.Tensor, target):
    """Rebuild ``tensor`` in MLX from its raw bytes with an explicit dtype.

    The NumPy-free controlled path: hand MLX a byte buffer and reinterpret it
    at the requested dtype ourselves. Used whenever the protocol path cannot
    prove it preserved the dtype.
    """

    import mlx.core as mx

    # ``clone`` gives the tensor its own storage sized exactly to ``numel``;
    # ``untyped_storage`` of a view would otherwise include the whole parent.
    raw = bytes(tensor.detach().cpu().contiguous().clone().untyped_storage())
    packed = mx.array(raw, dtype=mx.uint8)
    return mx.view(packed, dtype=target)


def to_mx(tensor: torch.Tensor):
    """Return an MLX array for ``tensor`` with the dtype resolved explicitly.

    A host tensor is copied into MLX-owned memory; a Metal tensor is a
    zero-copy DLPack view that the caller must keep alive.
    """

    import mlx.core as mx

    tensor = tensor.detach().contiguous()
    target = _mlx_dtype(tensor.dtype)

    # float64 has no GPU representation: the array can be built but not
    # evaluated off the CPU stream. Construct it there with the dtype stated.
    if tensor.dtype == torch.float64:
        with mx.stream(mx.cpu):
            return mx.array(tensor.tolist(), dtype=target)

    # A host tensor is copied into MLX-owned memory. ``mx.from_dlpack`` on a
    # CPU tensor leaves MLX aliasing torch's buffer, and the two allocators
    # then corrupt one another when either frees it.
    if tensor.device.type == "cpu":
        return mx.array(tensor)

    if tensor.device.type == "mps":
        torch.mps.synchronize()
    result = mx.from_dlpack(tensor)
    if result.dtype == target:
        return result
    # The protocol narrowed or retyped the buffer; do not trust it.
    return _rebuild(tensor, target)


def copy_to_torch(array, *, device=None, dtype=None) -> torch.Tensor:
    """Copy ``array`` into a torch tensor that owns its memory.

    ``device`` defaults to the host and ``dtype`` to the array's own dtype, so
    a caller that needs a specific output type passes it explicitly (a packed
    input's dtype is ``uint8``, never the result type). No MLX buffer is
    aliased, which is what keeps the two allocators apart.
    """

    mx = _require_mx()

    def capture() -> bytearray:
        mx.eval(array)
        mx.synchronize()
        return bytearray(memoryview(mx.contiguous(array)))

    # float64 has no GPU representation, so every op on it stays on the CPU.
    if str(array.dtype) == _FLOAT64_NAME:
        with mx.stream(mx.cpu):
            raw = capture()
    else:
        raw = capture()

    natural = _torch_dtype_of(array)
    shape = tuple(array.shape)
    if raw:
        result = torch.frombuffer(raw, dtype=natural).reshape(shape)
    else:
        result = torch.empty(shape, dtype=natural)
    if dtype is not None:
        result = result.to(dtype=dtype)
    if device is not None:
        result = result.to(device=device)
    return result


def move_to_torch(array, *, device=None, dtype=None) -> torch.Tensor:
    """Move a GPU-resident MLX kernel result to ``device``/``dtype``.

    A host destination gets an owned copy: it is faster than DLPack plus a
    device copy, and it never leaves a torch view aliasing MLX storage. A
    Metal destination keeps the zero-copy DLPack view, which the kernels need
    to hit their speed target.
    """

    if device is not None and torch.device(device).type == "cpu":
        return copy_to_torch(array, device=device, dtype=dtype)
    # ``torch.from_dlpack`` synchronizes the producing MLX stream itself; a
    # blanket ``mx.synchronize()`` can block on an unrelated stuck stream.
    result = torch.from_dlpack(array)
    if dtype is not None:
        result = result.to(dtype=dtype)
    if device is not None:
        result = result.to(device=device)
    return result


def to_torch(array, like=None, *, device=None, dtype=None) -> torch.Tensor:
    """Move an MLX array to a torch tensor on ``like``'s device and dtype.

    Pass either ``like`` (a reference tensor) or ``device``/``dtype``.
    """

    if like is not None:
        device = like.device
        dtype = like.dtype
    return move_to_torch(array, device=device, dtype=dtype)


#: Historical name used by the linalg kernels for the owned-copy variant.
array_to_torch = copy_to_torch


__all__ = [
    "array_to_torch",
    "copy_to_torch",
    "move_to_torch",
    "to_mx",
    "to_torch",
]
