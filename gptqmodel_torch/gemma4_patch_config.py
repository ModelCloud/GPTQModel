# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass
class VisionPatchConfig(FlatConfigGroup):
    edge: int = 16
    pooling_kernel: int = 3
    positions: int = 10240

    wire_fields = {
        "patch_size": "edge",
        "pooling_kernel_size": "pooling_kernel",
        "position_embedding_size": "positions",
    }
