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
and must stay on the CPU stream. That stream does run real FP64, but its
``mx.linalg.cholesky`` is nondeterministically corrupt from 2048 rows up
(MLX 0.32.2: hundreds to thousands of NaNs, sometimes a heap fault on exit)
and no faster than torch below that, so FP64 factorization stays on torch.
The byte-level transfer below only moves values across the boundary.

``torch.mps.synchronize()`` must run *after* any producer copy and *before*
``mx.from_dlpack`` reads the raw buffer; otherwise MLX can consume a
half-written tensor.
"""

from __future__ import annotations

import ctypes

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

    # Read exactly ``numel`` bytes from the start of the tensor; ``bytes`` of a
    # view's storage would drag in the whole parent and is element-at-a-time
    # slow. MLX copies the buffer, so it need not outlive this call.
    tensor = tensor.detach().to("cpu").contiguous()
    nbytes = tensor.numel() * tensor.element_size()
    buffer = (ctypes.c_char * nbytes).from_address(tensor.data_ptr())
    packed = mx.array(memoryview(buffer), dtype=mx.uint8)
    return mx.view(packed, dtype=target).reshape(tuple(tensor.shape))


def _to_mx_one(tensor: torch.Tensor):
    """Convert one detached, contiguous tensor to MLX without flushing MPS."""

    import mlx.core as mx

    target = _mlx_dtype(tensor.dtype)

    # float64 has no GPU representation: the array can be built but not
    # evaluated off the CPU stream. Construct it there from raw bytes.
    if tensor.dtype == torch.float64:
        return _fp64_to_mx(tensor)

    # A host tensor is copied into MLX-owned memory. ``mx.from_dlpack`` on a
    # CPU tensor leaves MLX aliasing torch's buffer, and the two allocators
    # then corrupt one another when either frees it.
    if tensor.device.type == "cpu":
        return mx.array(tensor)

    result = mx.from_dlpack(tensor)
    if result.dtype == target:
        return result
    # The protocol narrowed or retyped the buffer; do not trust it.
    return _rebuild(tensor, target)


def to_mx(tensor: torch.Tensor):
    """Return an MLX array for ``tensor`` with the dtype resolved explicitly.

    A host tensor is copied into MLX-owned memory; a Metal tensor is a
    zero-copy DLPack view. The caller must keep that view alive until every
    MLX operation reading it has been synchronized: dropping it while GPU
    work is still in flight can stall the next ``mx.synchronize()``.
    """

    tensor = tensor.detach().contiguous()
    if tensor.device.type == "mps":
        torch.mps.synchronize()
    return _to_mx_one(tensor)


def to_mx_many(tensors):
    """Convert several tensors to MLX with a single MPS flush.

    Repeated operands share one conversion. Returns ``(arrays, backing)`` in
    input order; ``backing`` holds the contiguous torch tensors the arrays
    alias and must stay in scope until the MLX work reading them is
    synchronized.
    """

    unique = []
    slots = {}
    index_of = []
    for tensor in tensors:
        key = id(tensor)
        slot = slots.get(key)
        if slot is None:
            slot = len(unique)
            slots[key] = slot
            unique.append(tensor.detach().contiguous())
        index_of.append(slot)

    if any(tensor.device.type == "mps" for tensor in unique):
        torch.mps.synchronize()
    arrays = [_to_mx_one(tensor) for tensor in unique]
    return [arrays[slot] for slot in index_of], unique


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
    if dtype is not None and result.dtype != dtype:
        result = result.to(dtype=dtype)
    if device is not None:
        target = torch.device(device)
        # ``result`` is already a CPU tensor; moving to another CPU device
        # would only add a copy without changing where the data lives.
        if target.type != "cpu":
            result = result.to(device=target)
    return result


def move_to_torch(array, *, device=None, dtype=None) -> torch.Tensor:
    """Move a GPU-resident MLX kernel result to ``device``/``dtype``.

    A host destination gets an owned copy: it is faster than DLPack plus a
    device copy, and it never leaves a torch view aliasing MLX storage. A
    Metal destination keeps the zero-copy DLPack view, which the kernels need
    to hit their speed target.
    """

    target = None if device is None else torch.device(device)
    if target is not None and target.type == "cpu":
        return copy_to_torch(array, device=target, dtype=dtype)
    # ``torch.from_dlpack`` synchronizes the producing MLX stream itself; a
    # blanket ``mx.synchronize()`` can block on an unrelated stuck stream.
    result = torch.from_dlpack(array)
    if dtype is not None and result.dtype != dtype:
        result = result.to(dtype=dtype)
    if target is not None and (
        result.device.type != target.type
        or (target.index is not None and result.device.index != target.index)
    ):
        result = result.to(device=target)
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


def _fp64_to_mx(tensor: torch.Tensor):
    """Return an MLX FP64 array for ``tensor`` on the CPU stream.

    ``mx.array(float64_tensor)`` narrows, ``tolist`` is slow, and
    ``bytes(storage)`` walks the storage one element at a time (seconds for a
    few MB). The raw host buffer is handed to MLX, which copies it and never
    aliases it, so the tensor can die as soon as ``mx.eval`` returns.
    ``mx.view`` keeps the byte buffer's 1-D shape, hence the reshape.
    """

    mx = _require_mx()
    tensor = tensor.detach().to("cpu").contiguous()
    shape = tuple(tensor.shape)
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes == 0:
        return mx.zeros(shape, dtype=mx.float64)
    buffer = (ctypes.c_char * nbytes).from_address(tensor.data_ptr())
    with mx.stream(mx.cpu):
        array = mx.view(mx.array(memoryview(buffer), dtype=mx.uint8), dtype=mx.float64).reshape(shape)
        mx.eval(array)
    return array


__all__ = [
    "array_to_torch",
    "copy_to_torch",
    "move_to_torch",
    "to_mx",
    "to_mx_many",
    "to_torch",
]
