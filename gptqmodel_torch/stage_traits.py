# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Distributed storage and stage declarations independent of process groups."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointTraits:
    dense_slices: bool = False
    split_experts: bool = False
    packed_slices: bool = False

    @classmethod
    def resolve(cls, config):
        # Only declarations on the port may enable distributed loaders.
        storage = getattr(type(config), "checkpoint_traits", None)
        if not isinstance(storage, cls):
            raise ValueError("Missing distributed checkpoint storage declaration")
        return storage


@dataclass(frozen=True, slots=True, kw_only=True)
class ResidualLayout:
    streams: int
    cache_factory: Callable
    input_embedding: str
    output_modules: tuple[str, ...]
    run_layers: Callable
    project_logits: Callable

    def __post_init__(self):
        if self.streams < 1 or not all(map(callable, (self.cache_factory, self.run_layers, self.project_logits))):
            raise ValueError("Residual transport requires positive stream count and callable stage operations")


@dataclass(frozen=True, slots=True, kw_only=True)
class LayerPartition:
    kv_heads: int
    expert_bank: str | None = None
