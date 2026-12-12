# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared torch <-> MLX bridge and JIT kernel registry for Metal linalg.

The standalone ``gptqmodel-torch`` wheel must not import ``gptqmodel``, so
this module owns the small amount of glue the per-op kernels need:

* lazy ``mlx.core`` import (non-Apple hosts keep working),
* torch -> MLX zero-copy DLPack, and an owned buffer copy back to torch,
* a process-wide, lock-guarded ``mx.fast.metal_kernel`` cache, and
* operand predicates every dispatcher uses to decide whether to take the
  Metal path or fall back to ``torch.linalg``.

Metal kernels are compiled at runtime by MLX, which matches the repository's
source-wheel policy: no binary is built at install time and nothing but
Python ships.
"""

from __future__ import annotations

import hashlib
import os
import threading

import torch


try:  # CPU-only hosts must still be able to import the package.
    import mlx.core as mx
except ImportError:  # pragma: no cover - non-Apple installs
    mx = None


#: Escape hatches. The first is the new switch; the second is the historical
#: ``gptqmodel.utils.mlx_linalg`` switch, kept so one setting disables both.
DISABLE_ENV = "GPTQMODEL_DISABLE_METAL_LINALG"
LEGACY_DISABLE_ENV = "GPTQMODEL_DISABLE_MLX_LINALG"

_TRUTHY = ("1", "true", "on", "yes")

# MLX's compiler is not free-thread safe; serialize cold compiles and cache the
# resulting kernel object by logical name. A kernel's Metal source is content
# addressed in its generated symbol, so a changed source cannot alias an old
# cached kernel within one process.
_KERNEL_LOCK = threading.RLock()
_KERNELS: dict[str, object] = {}

#: MLX dtype name -> torch dtype. ``str(mx.float32)`` is ``"mlx.core.float32"``;
#: only the tail after the last dot is significant.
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


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in _TRUTHY


def metal_available() -> bool:
    """Return whether MLX and an MPS device are both present."""

    return mx is not None and torch.backends.mps.is_available()


def metal_enabled() -> bool:
    """Return whether the Metal linalg path is available and not disabled."""

    if not metal_available():
        return False
    if _env_flag(DISABLE_ENV) or _env_flag(LEGACY_DISABLE_ENV):
        return False
    return True


def require_metal() -> None:
    """Raise ``RuntimeError`` when the Metal path cannot run here."""

    if not metal_enabled():
        raise RuntimeError(
            "Metal linear algebra needs mlx.core and an MPS device, and must not be "
            f"disabled through {DISABLE_ENV} or {LEGACY_DISABLE_ENV}"
        )


def kernel(name: str, input_names, output_names, source: str):
    """Return the cached JIT ``mx.fast.metal_kernel`` for ``source``."""

    require_metal()
    with _KERNEL_LOCK:
        cached = _KERNELS.get(name)
        if cached is not None:
            return cached
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
        compiled = mx.fast.metal_kernel(
            name=f"gptqmodel_torch_linalg_{name}_{digest}",
            input_names=list(input_names),
            output_names=list(output_names),
            source=source,
        )
        _KERNELS[name] = compiled
        return compiled


def to_mx(tensor: torch.Tensor):
    """Move a torch tensor to MLX without changing its dtype.

    ``mx.array(mps_tensor)`` silently reads the wrong memory, so the MPS path
    must go through DLPack. The returned view keeps ``tensor`` alive; callers
    must keep the source in scope until the kernel result has been evaluated.

    A host tensor is copied instead: ``mx.from_dlpack`` on a CPU tensor leaves
    MLX aliasing torch's buffer, and the two allocators corrupt one another
    when either frees it.
    """

    tensor = tensor.detach().contiguous()
    if tensor.device.type == "cpu":
        return mx.array(tensor)
    if tensor.device.type == "mps":
        # The copy above is asynchronous; ``from_dlpack`` reads the raw buffer.
        torch.mps.synchronize()
    return mx.from_dlpack(tensor)


def diagonal_extrema(array):
    """Return ``(min, max)`` of ``array``'s diagonal, reduced on the CPU stream.

    A Cholesky factor from LAPACK is CPU resident. Reducing it inside an MLX
    CPU stream keeps the work on the CPU; exporting the factor to torch first
    would place it on the MPS device, where each probe op costs a kernel
    launch (~0.4 ms, which dominates the whole factorization at small sizes).
    Only the two scalars cross back to Python.
    """

    with mx.stream(mx.cpu):
        diagonal = mx.diagonal(array)
        low = mx.min(diagonal)
        high = mx.max(diagonal)
        mx.eval(low, high)
    return float(low.item()), float(high.item())


def diagonal_first_nonpositive(array) -> int:
    """1-based index of the first non-finite or non-positive diagonal entry.

    Returns ``0`` when every entry is finite and positive. Only the failure
    path of the Cholesky probes calls this, so its extra dispatch is free in
    practice.
    """

    with mx.stream(mx.cpu):
        diagonal = mx.diagonal(array)
        bad = mx.logical_or(mx.logical_not(mx.isfinite(diagonal)), mx.less_equal(diagonal, 0.0))
        any_bad = mx.any(bad)
        index = mx.argmax(bad.astype(mx.int32))
        mx.eval(any_bad, index)
    if not bool(any_bad.item()):
        return 0
    return int(index.item()) + 1


def move_to_torch(array, *, device=None, dtype=None) -> torch.Tensor:
    """Move a GPU-resident MLX kernel result to ``device``/``dtype``.

    A host destination gets an owned copy: it is faster than DLPack plus a
    device copy, and it never leaves a torch view aliasing MLX storage. A
    Metal destination keeps the zero-copy DLPack view, which the kernels need
    to hit their speed target.
    """

    if device is not None and torch.device(device).type == "cpu":
        return array_to_torch(array, device=device, dtype=dtype)
    # ``torch.from_dlpack`` synchronizes the producing MLX stream itself; a
    # blanket ``mx.synchronize()`` can block on an unrelated stuck stream.
    result = torch.from_dlpack(array)
    if dtype is not None:
        result = result.to(dtype=dtype)
    if device is not None:
        result = result.to(device=device)
    return result


def to_torch(array, like: torch.Tensor) -> torch.Tensor:
    """Move an MLX kernel result to ``like``'s device and dtype."""

    return move_to_torch(array, device=like.device, dtype=like.dtype)


def _torch_dtype_of(array) -> torch.dtype:
    """Return the torch dtype matching ``array``'s MLX dtype."""

    name = str(array.dtype).rsplit(".", 1)[-1]
    try:
        return _MLX_TO_TORCH[name]
    except KeyError as exc:
        raise TypeError(f"no torch dtype for MLX {array.dtype}") from exc


def array_to_torch(array, *, device=None, dtype=None) -> torch.Tensor:
    """Copy an MLX array into a torch tensor that owns its memory.

    ``torch.from_dlpack`` on an MLX array hands the same unified-memory block
    to two allocators: whichever frees last walks a corrupted free list, and
    the damage surfaces later as a segfault inside Metal's shader compiler
    (``MTLCompilerFSCache``). Copy through the buffer protocol instead: one
    memcpy, no NumPy, and the result belongs entirely to torch. The copy is
    faster than ``from_dlpack(...).cpu()`` above 2K rows.
    """

    if mx is None:
        raise RuntimeError("mlx.core is required to convert MLX arrays")

    def capture() -> bytearray:
        mx.eval(array)
        mx.synchronize()
        # ``contiguous`` may materialize a fresh buffer; keep it alive until
        # the bytes have been copied out.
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


def same_float_dtype(*tensors: torch.Tensor) -> bool:
    """Whether every tensor is floating point and shares one dtype."""

    if not tensors:
        return False
    dtype = tensors[0].dtype
    return dtype.is_floating_point and all(tensor.dtype is dtype for tensor in tensors)


def same_device(*tensors: torch.Tensor) -> bool:
    """Whether every tensor lives on the same device."""

    if not tensors:
        return False
    device = tensors[0].device
    return all(tensor.device == device for tensor in tensors)


def matrix_ok(tensor: torch.Tensor, *, dims: int = 2, square: bool = False) -> bool:
    """Whether ``tensor`` has ``dims`` dimensions and an optional square tail."""

    if tensor.dim() != dims:
        return False
    return not square or tensor.shape[-1] == tensor.shape[-2]


def aligned(value: int, block: int) -> bool:
    """Whether ``value`` is a positive multiple of ``block``."""

    return value > 0 and value % block == 0


__all__ = [
    "DISABLE_ENV",
    "LEGACY_DISABLE_ENV",
    "aligned",
    "array_to_torch",
    "kernel",
    "matrix_ok",
    "metal_available",
    "metal_enabled",
    "move_to_torch",
    "mx",
    "require_metal",
    "same_device",
    "same_float_dtype",
    "to_mx",
    "to_torch",
]
