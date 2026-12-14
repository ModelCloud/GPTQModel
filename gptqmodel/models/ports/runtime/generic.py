# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Small shared enums and helpers the ports used to import from the framework.

These are the version-stable parts of ``transformers.utils.generic``: the
``return_tensors`` / padding enums and two runtime helpers used in forward and
feature-extraction paths. ``ModelOutput`` deliberately stays the framework
class (the framework and its generation code share instances of it).
"""

from __future__ import annotations

from contextlib import nullcontext
from enum import Enum

import pcre
import torch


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
    "PaddingStrategy",
    "TensorType",
    "is_flash_attention_requested",
    "maybe_autocast",
]
