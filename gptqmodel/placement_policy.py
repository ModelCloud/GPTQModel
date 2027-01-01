# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native module placement boundaries and checkpoint precision declarations."""

from collections.abc import Collection

import torch


def _entries(value: Collection[str] | None) -> Collection[str]:
    return (value,) if isinstance(value, str) else value or ()


class PlacementPolicy:
    """Class declarations inherit independently. Each model binds its own union."""

    no_split_modules: Collection[str] = ()
    placement_skip_keys: Collection[str] = ()
    fp32_patterns: Collection[str] = ()
    strict_fp32_patterns: Collection[str] = ()

    def bind_placement_policy(self, children):
        """Aggregate child policies without modifying shared class declarations."""
        fields = ("no_split_modules", "placement_skip_keys", "fp32_patterns", "strict_fp32_patterns")
        merged = {key: set(_entries(getattr(self, key))) for key in fields}
        for child in children:
            for key in fields:
                merged[key].update(_entries(getattr(child, key, ())))
        for key, values in merged.items():
            setattr(self, key, frozenset(values))


def checkpoint_fp32_patterns(model, dtype: torch.dtype) -> tuple[str, ...]:
    """FP16 honors both declarations. BF16 only requires the strict patterns."""
    if dtype not in (torch.float16, torch.bfloat16):
        return ()
    strict = _entries(getattr(model, "strict_fp32_patterns", ()))
    regular = _entries(getattr(model, "fp32_patterns", ())) if dtype == torch.float16 else ()
    return (*regular, *strict)
