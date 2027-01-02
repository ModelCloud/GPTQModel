# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Expert bank properties used when expanding checkpoint projections."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class DefusionBinding:
    """An explicit structural replacement for components needing a custom wrapper."""

    build: Callable


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpertStorageTraits:
    transposed: bool = False
    concatenated: bool = True
    expert_major_inputs: bool = False
    preserve_routing_dtype: bool = False
    accumulate_fp32: bool = False

    def __post_init__(self):
        if sum((self.expert_major_inputs, self.preserve_routing_dtype, self.accumulate_fp32)) > 1:
            raise ValueError("Incompatible expert input and reduction declarations")
