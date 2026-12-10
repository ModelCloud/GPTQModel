# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass
class AltUpConfig(FlatConfigGroup):
    """Gemma 3n alternate-stream prediction and correction settings."""

    inputs: int = 4
    active_index: int = 0
    coefficient_clip: float | None = 120.0
    correct_scale: bool = True

    wire_fields = {
        "altup_num_inputs": "inputs",
        "altup_active_idx": "active_index",
        "altup_coef_clip": "coefficient_clip",
        "altup_correct_scale": "correct_scale",
    }
