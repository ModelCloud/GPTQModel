# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass
class VisionWindowConfig(FlatConfigGroup):
    """Spatial window width and the layers that attend across the entire frame."""

    pixels: int = 112
    full_attention_layers: list[int] | tuple[int, ...] = (7, 15, 23, 31)
    wire_fields = {"window_size": "pixels", "fullatt_block_indexes": "full_attention_layers"}
