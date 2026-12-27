# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Device primitives for :mod:`gptqmodel.weight_loader`.

Nothing here allocates, probes or frees device memory behind the caller's
back. In particular no helper in this package ever empties a device cache:
:func:`clear_device_cache` exists only for callers that ask for it by name.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional, Union

import torch

from ..utils.host import to_cpu


DeviceLike = Union[int, str, torch.device]

__all__ = [
    "ACCEL",
    "DeviceLike",
    "accelerator_count",
    "accelerator_device",
    "accelerator_free_memory",
    "accelerator_type",
    "clear_device_cache",
    "convert_bytes",
    "convert_file_size_to_int",
    "find_device",
    "normalize_device",
    "send_to_device",
]


def normalize_device(device: Optional[DeviceLike]) -> Optional[Union[torch.device, str]]:
    """Return ``device`` as a :class:`torch.device`.

    ``None`` stays ``None``; ``"disk"`` stays the string ``"disk"`` (it is a
    storage tier, not a torch device). A bare ``int`` is an ordinal of the
    current accelerator family, exactly like ``torch.device(int)``.
    """

    if device is None or isinstance(device, torch.device):
        return device
    if isinstance(device, str) and device == "disk":
        return device
    if isinstance(device, int):
        return torch.device(device)
    return torch.device(device)


def _honor_type(obj, generator):
    # namedtuples take positional fields, plain tuples/lists take an iterable.
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*list(generator))
    return type(obj)(generator)


def send_to_device(data: Any, device: DeviceLike, non_blocking: bool = False, skip_keys=None):
    """Recursively move every tensor (or ``.to``-capable object) in ``data``.

    Tuples, lists and mappings are rebuilt with their own type. Mapping keys in
    ``skip_keys`` are passed through untouched.
    """

    if isinstance(data, torch.Tensor) or hasattr(data, "to"):
        target = normalize_device(device)
        if isinstance(data, torch.Tensor) and data.is_cuda and isinstance(target, torch.device) and target.type == "cpu":
            return to_cpu(data, non_blocking=non_blocking)
        try:
            return data.to(target, non_blocking=non_blocking)
        except TypeError:
            return data.to(target)
    if isinstance(data, (tuple, list)):
        return _honor_type(
            data,
            (send_to_device(item, device, non_blocking=non_blocking, skip_keys=skip_keys) for item in data),
        )
    if isinstance(data, Mapping):
        if isinstance(skip_keys, str):
            skip = {skip_keys}
        else:
            skip = set(skip_keys or ())
        return type(data)(
            {
                key: value if key in skip else send_to_device(
                    value, device, non_blocking=non_blocking, skip_keys=skip_keys
                )
                for key, value in data.items()
            }
        )
    return data


def find_device(data: Any) -> Optional[torch.device]:
    """Device of the first tensor found in a (nested) container, else ``None``."""

    if isinstance(data, torch.Tensor):
        return data.device
    if isinstance(data, Mapping):
        values = data.values()
    elif isinstance(data, (tuple, list)):
        values = data
    else:
        return None
    for value in values:
        device = find_device(value)
        if device is not None:
            return device
    return None


def clear_device_cache(garbage_collection: bool = False) -> None:
    """Empty the caching allocator of every initialized accelerator backend.

    Only ever called explicitly. The hooks and loaders in this package never
    call it, because GPT-QModel drives modules from several threads at once
    and a flush per tensor move is both unsafe and slow.
    """

    if garbage_collection:
        import gc

        gc.collect()
    for backend_name in ("cuda", "xpu", "mps", "npu", "mlu", "musa"):
        backend = getattr(torch, backend_name, None)
        if backend is None:
            continue
        is_available = getattr(backend, "is_available", None)
        try:
            if is_available is None or not is_available():
                continue
        except Exception:
            continue
        empty_cache = getattr(backend, "empty_cache", None)
        if empty_cache is not None:
            empty_cache()


def convert_file_size_to_int(size: Union[int, str]) -> int:
    """Parse ``5GB`` / ``5GiB`` / ``500MB`` / ``123`` into a byte count.

    A lower-case ``b`` suffix (``5Gb``) means bits, as in Accelerate.
    """

    err = f"`size` {size!r} is not in a valid format. Use an integer for bytes, or a string with a unit (like '5.0GB')."
    if isinstance(size, bool):
        raise ValueError(err)
    if isinstance(size, int):
        if size < 0:
            raise ValueError(err)
        return size
    if not isinstance(size, str):
        raise ValueError(err)
    text = size.strip()
    upper = text.upper()
    binary = {"GIB": 2**30, "MIB": 2**20, "KIB": 2**10}
    decimal = {"GB": 10**9, "MB": 10**6, "KB": 10**3}
    try:
        for suffix, scale in binary.items():
            if upper.endswith(suffix):
                return int(float(text[:-3]) * scale)
        for suffix, scale in decimal.items():
            if upper.endswith(suffix):
                value = int(float(text[:-2]) * scale)
                return value // 8 if text.endswith("b") else value
        value = int(text)
    except ValueError:
        raise ValueError(err) from None
    if value < 0:
        raise ValueError(err)
    return value


def convert_bytes(size: float) -> str:
    """Render a byte count with the largest unit that keeps it below 1024."""

    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if size < 1024.0:
            return f"{round(size, 2)} {unit}"
        size /= 1024.0
    return f"{round(size, 2)} PB"


# ``accel`` is the backend-neutral accelerator family in placement configs:
# ``accel:1`` is ``cuda:1`` on CUDA/ROCm, ``xpu:1`` on Intel, ``npu:1`` on
# Ascend and so on, so one placement works on every accelerator backend.
ACCEL = "accel"


def accelerator_type() -> Optional[str]:
    """torch device type of this process' accelerator, or ``None``.

    ``None`` also when the build has an accelerator backend but no device is
    visible: ``current_accelerator()`` reports the backend the wheel was built
    for even with ``device_count() == 0`` (#6165).
    """

    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None:
        try:
            current = accelerator.current_accelerator()
        except Exception:
            current = None
        if current is not None:
            try:
                visible = int(accelerator.device_count())
            except Exception:
                backend = getattr(torch, current.type, None)
                visible = int(backend.device_count()) if hasattr(backend, "device_count") else 0
            return current.type if visible > 0 else None
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return "cuda"
    return None


def accelerator_count() -> int:
    kind = accelerator_type()
    if kind is None:
        return 0
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None and hasattr(accelerator, "device_count"):
        return int(accelerator.device_count())
    backend = getattr(torch, kind, None)
    return int(backend.device_count()) if backend is not None and hasattr(backend, "device_count") else 0


def accelerator_device(index: int) -> torch.device:
    """``accel:<index>`` as a concrete torch device; raises when it does not exist."""

    kind = accelerator_type()
    if kind is None:
        raise ValueError(f"`{ACCEL}:{index}` requested but this host has no accelerator.")
    count = accelerator_count()
    if not 0 <= index < count:
        raise ValueError(f"`{ACCEL}:{index}` requested but only {count} {kind} device(s) are visible.")
    return torch.device(kind, index)


def accelerator_free_memory(device: torch.device) -> int:
    """Free bytes on ``device`` (used only by the ``accel:auto`` policy)."""

    accelerator = getattr(torch, "accelerator", None)
    getter = getattr(accelerator, "get_memory_info", None) if accelerator is not None else None
    if getter is not None:
        try:
            free, _total = getter(device)
            return int(free)
        except Exception:
            pass
    backend = getattr(torch, device.type, None)
    getter = getattr(backend, "mem_get_info", None)
    if getter is not None:
        free, _total = getter(device.index or 0)
        return int(free)
    properties = getattr(backend, "get_device_properties", None)
    if properties is not None:
        return int(properties(device.index or 0).total_memory)
    raise ValueError(f"Cannot read free memory of {device}.")
