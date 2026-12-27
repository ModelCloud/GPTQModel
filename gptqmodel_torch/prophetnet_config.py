# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ProphetNet relative-position geometry shared by content and prediction streams."""

from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass
class RelativePositionConfig(FlatConfigGroup):
    buckets: int = 32
    max_distance: int = 128

    wire_fields = {"num_buckets": "buckets", "relative_max_distance": "max_distance"}

    def __post_init__(self):
        if type(self.buckets) is not int or self.buckets < 2 or self.max_distance <= self.buckets // 2:
            raise ValueError("Invalid ProphetNet relative-position buckets or maximum distance")
