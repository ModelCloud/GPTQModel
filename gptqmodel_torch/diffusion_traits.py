# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Diffusion execution properties owned by each generation head."""

from dataclasses import dataclass
from enum import Enum, auto


class Sampling(Enum):
    CANVAS = auto()
    BLOCK = auto()
    SEQUENCE = auto()
    EDIT = auto()


@dataclass(frozen=True)
class DiffusionTraits:
    """Incremental heads yield sampler steps and manage their own cache."""

    sampling: Sampling
    incremental: bool

    def __post_init__(self):
        if not isinstance(self.sampling, Sampling) or type(self.incremental) is not bool:
            raise TypeError("expected a Sampling strategy and a boolean incremental flag")
