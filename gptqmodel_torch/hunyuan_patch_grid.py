# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass(frozen=True)
class PatchGridConfig(FlatConfigGroup):
    patch_edge: int = 16
    merge_edge: int = 2
    frames_per_patch: int = 1
    max_image_edge: int = 2048

    wire_fields = {
        "patch_size": "patch_edge", "spatial_merge_size": "merge_edge",
        "temporal_patch_size": "frames_per_patch", "max_image_size": "max_image_edge",
    }

    @property
    def patches_per_edge(self):
        return self.max_image_edge // self.patch_edge
