# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Owner-specific model initialization and token table binding."""

from dataclasses import dataclass
from math import isfinite

from torch import nn


@dataclass(frozen=True, slots=True)
class InitializationTraits:
    std: float

    def __post_init__(self):
        if self.std < 0 or not isfinite(self.std):
            raise ValueError("Initialization standard deviation must be finite and nonnegative")

    @classmethod
    def from_config(cls, config):
        """Normalize checkpoint conventions once. Explicit traits can request zero."""
        if hasattr(config, "initializer_range"):
            return cls(config.initializer_range or 0.02)
        for field in ("init_std", "initializer_factor"):
            value = getattr(config, field, None)
            if value is not None:
                return cls(value)
        return cls(getattr(config.get_text_config(), "initializer_range", 0.02))


@dataclass(frozen=True, slots=True)
class EmbeddingSlot:
    owner: nn.Module
    name: str | None = None

    def read(self) -> nn.Module:
        if self.name is None:
            return self.owner.get_input_embeddings()
        return getattr(self.owner, self.name)

    def write(self, replacement: nn.Module) -> None:
        if self.name is None:
            self.owner.set_input_embeddings(replacement)
        else:
            setattr(self.owner, self.name, replacement)
