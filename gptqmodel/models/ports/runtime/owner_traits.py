# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Owner-specific model initialization and token table binding."""

from dataclasses import dataclass
from itertools import cycle
from math import isfinite

import pcre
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


@dataclass(slots=True)
class ParameterAliasPlan:
    """Concrete target-to-owner paths for one model instance."""

    pairs: dict[str, str]
    local_only: bool = False

    def restrict_to_stage(self, model):
        self.local_only = True
        if not self.pairs:
            return
        names = {key for key, _ in model.named_parameters(remove_duplicate=False)}
        names.update(key for key, _ in model.named_buffers(remove_duplicate=False))
        self.pairs = {k: v for k, v in self.pairs.items() if k in names and v in names}

    @staticmethod
    def expand(model, tied_mapping):
        common_case = all(
            name.endswith(("weight", "bias")) and name.replace(".", "").replace("_", "").isalnum()
            for name in tied_mapping.keys() | tied_mapping.values()
        )
        if common_case:
            return tied_mapping.copy()

        expanded = {}
        names = {name for name, _ in model.named_parameters(remove_duplicate=False)} | {
            name for name, _ in model.named_buffers(remove_duplicate=False)
        }
        for target, source in tied_mapping.items():
            source_pattern = pcre.escape(source) if source.replace(".", "").replace("_", "").isalnum() else source
            target_pattern = pcre.escape(target) if target.replace(".", "").replace("_", "").isalnum() else target
            sources = sorted(filter(pcre.compile(source_pattern).match, names))
            targets = sorted(filter(pcre.compile(target_pattern).match, names))
            if not sources or not targets or len(targets) % len(sources) != 0:
                raise ValueError(f"Invalid tie_weights_keys mapping {source}:{target}")
            for target_name, source_name in zip(targets, cycle(sources)):
                expanded[target_name] = expanded.get(source_name, source_name)
        return expanded
