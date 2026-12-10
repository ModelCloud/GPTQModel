# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Reformer axial position table geometry."""

import math
from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass
class AxialPositionConfig(FlatConfigGroup):
    enabled: bool = True
    lengths: list[int] | tuple[int, ...] = (64, 64)
    widths: list[int] | tuple[int, ...] = (64, 192)
    init_std: float = 1.0

    wire_fields = {
        "axial_pos_embds": "enabled",
        "axial_pos_shape": "lengths",
        "axial_pos_embds_dim": "widths",
        "axial_norm_std": "init_std",
    }

    def __post_init__(self):
        if self.enabled and (
            not isinstance(self.lengths, (tuple, list)) or not isinstance(self.widths, (tuple, list))
            or not self.lengths or len(self.lengths) != len(self.widths)
            or any(type(x) is not int or x <= 0 for x in (*self.lengths, *self.widths))
        ):
            raise ValueError("Reformer axial table requires a positive length and width for every axis")

    def validate_coverage(self, positions, hidden_size):
        if self.enabled and (math.prod(self.lengths) < positions or sum(self.widths) != hidden_size):
            raise ValueError("Reformer axial table must cover position and hidden dimensions")
