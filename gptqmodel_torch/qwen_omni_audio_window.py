# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass
class AudioWindowConfig(FlatConfigGroup):
    """Chunk geometry for the Omni encoder's sinusoidal position table."""

    half_window: int = 100
    max_positions: int = 1500

    wire_fields = {"n_window": "half_window", "max_source_positions": "max_positions"}

    @property
    def chunk_frames(self):
        return 2 * self.half_window


@dataclass
class SpatialAudioWindowConfig(AudioWindowConfig):
    half_window: int = 50
