# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Small shared enums and helpers the ports used to import from the framework.

These are the version-stable parts of ``transformers.utils.generic``: the
``return_tensors`` / padding enums and two runtime helpers used in forward and
feature-extraction paths. ``ModelOutput`` deliberately stays the framework
class (the framework and its generation code share instances of it).
"""

from __future__ import annotations

from collections import UserDict
from collections.abc import Callable, MutableMapping
from contextlib import nullcontext
from enum import Enum

import numpy as np
import pcre
import torch


class GeneralInterface(MutableMapping):
    """Dict-like object with a class-wide registry and per-instance overrides."""

    _global_mapping = {}

    def __init__(self):
        self._local_mapping = {}

    def __getitem__(self, key):
        if key in self._local_mapping:
            return self._local_mapping[key]
        return self._global_mapping[key]

    def __setitem__(self, key, value):
        self._local_mapping.update({key: value})

    def __delitem__(self, key):
        del self._local_mapping[key]

    def __iter__(self):
        return iter({**self._global_mapping, **self._local_mapping})

    def __len__(self):
        return len(self._global_mapping.keys() | self._local_mapping.keys())

    @classmethod
    def register(cls, key: str, value: Callable):
        cls._global_mapping.update({key: value})

    def valid_keys(self) -> list[str]:
        return list(self.keys())


def is_torch_device(x) -> bool:
    return isinstance(x, torch.device)


def is_torch_dtype(x) -> bool:
    if isinstance(x, str):
        if hasattr(torch, x):
            x = getattr(torch, x)
        else:
            return False
    return isinstance(x, torch.dtype)


def is_torch_tensor(x) -> bool:
    return isinstance(x, torch.Tensor)


def is_numpy_array(x) -> bool:
    return isinstance(x, np.ndarray)


def is_tensor_or_array_like(value) -> bool:
    """Whether ``value`` is a tensor, array, scalar, or nested list of those."""
    if is_numpy_array(value) or is_torch_tensor(value):
        return True
    if isinstance(value, (int, float, bool, np.number)):
        return True
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return True
        return is_tensor_or_array_like(value[0])
    return False


def to_numpy(obj):
    """Convert a PyTorch tensor, NumPy array or Python list to a NumPy array."""
    if isinstance(obj, (dict, UserDict)):
        return {key: to_numpy(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return np.array(obj)
    if is_torch_tensor(obj):
        return obj.detach().cpu().numpy()
    if is_numpy_array(obj):
        return obj
    return obj


def to_py_obj(obj):
    """Convert tensors, numpy arrays and containers to plain Python objects."""

    if isinstance(obj, (int, float)):
        return obj
    if isinstance(obj, (dict, UserDict)):
        return {key: to_py_obj(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        if all(isinstance(item, (int, float, np.number)) for item in obj):
            return list(obj)
        return [to_py_obj(item) for item in obj]
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.number):
        return obj.tolist()
    return obj


class ExplicitEnum(str, Enum):
    """Enum with a more explicit error message for an unknown value."""

    @classmethod
    def _missing_(cls, value):
        raise ValueError(
            f"{value} is not a valid {cls.__name__}, please select one of {list(cls._value2member_map_.keys())}"
        )


class TensorType(ExplicitEnum):
    """Values for ``return_tensors``, useful for IDE tab-completion."""

    PYTORCH = "pt"
    NUMPY = "np"
    MLX = "mlx"


class PaddingStrategy(ExplicitEnum):
    """Values for the ``padding`` argument, useful for IDE tab-completion."""

    LONGEST = "longest"
    MAX_LENGTH = "max_length"
    DO_NOT_PAD = "do_not_pad"


class TruncationStrategy(ExplicitEnum):
    """Values for the ``truncation`` argument, useful for IDE tab-completion."""

    ONLY_FIRST = "only_first"
    ONLY_SECOND = "only_second"
    LONGEST_FIRST = "longest_first"
    DO_NOT_TRUNCATE = "do_not_truncate"


def is_flash_attention_requested(
    config=None, requested_attention_implementation: str | None = None, version: int | list[int] | None = None
) -> bool:
    """Whether a flash-attention implementation is requested, optionally a specific version.

    Exactly one of ``config`` (read ``config._attn_implementation``) or
    ``requested_attention_implementation`` may be given.
    """
    if config is not None and requested_attention_implementation is not None:
        raise ValueError(
            "Requested attention implementation is ambiguous: "
            "Please pass either the config or the name of the attention implementation, not both."
        )

    if config is not None:
        checked_attention_implementation = config._attn_implementation
    else:
        checked_attention_implementation = requested_attention_implementation

    # Theoretically can happen, equivalent to the default implementation (sdpa/eager)
    if checked_attention_implementation is None:
        return False

    # If a specific version is requested, look for a pattern of type "flash...{version}"
    if version is not None:
        if isinstance(version, int):
            version = [version]
        return any(
            pcre.compile(r".*flash.*" + str(v)).search(checked_attention_implementation) is not None for v in version
        )

    # Otherwise, just check "flash" is in the attention implementation
    return "flash" in checked_attention_implementation


def maybe_autocast(
    device_type: str,
    dtype: torch.dtype | None = None,
    enabled: bool = True,
    cache_enabled: bool | None = None,
):
    """Autocast only when it would do something, or when explicitly enabled.

    Avoiding a no-op ``autocast`` keeps ``torch.compile`` graph splits flexible.
    """
    if device_type == "meta":
        return nullcontext()
    if torch.is_autocast_enabled(device_type) or enabled:
        return torch.autocast(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)
    return nullcontext()


__all__ = [
    "ExplicitEnum",
    "GeneralInterface",
    "PaddingStrategy",
    "TensorType",
    "TruncationStrategy",
    "is_flash_attention_requested",
    "is_numpy_array",
    "is_tensor_or_array_like",
    "is_torch_device",
    "is_torch_dtype",
    "is_torch_tensor",
    "maybe_autocast",
    "to_py_obj",
    "to_numpy",
]
