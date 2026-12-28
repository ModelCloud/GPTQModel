# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Shared configuration validation for the GigaChat family."""

from .rope_parameters import ROPE_INIT_FUNCTIONS


NORM_TYPES = ("LlamaRMSNorm", "ZeroCenteredRMSNorm", "GatedNorm", "ZeroCenteredGatedNorm")
GATING_TYPES = (
    "gated_rmsnorm",
    "gated_rmsnorm_sigmoid",
    "gated_rmsnorm_sigmoid_zero_centered",
    "sigmoid_gate",
)
ROPE_TYPES = frozenset(ROPE_INIT_FUNCTIONS) | {"default"}


def validate_layer_indices(name: str, values: list[int] | None, depth: int) -> list[int]:
    if values is None:
        return []
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a list of layer indices")
    result = list(values)
    seen = set()
    for index in result:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"{name} must contain integers, got {index!r}")
        if index < 0 or index >= depth:
            raise ValueError(f"{name} contains out-of-range layer index {index}")
        if index in seen:
            raise ValueError(f"{name} contains duplicate layer index {index}")
        seen.add(index)
    return result
