# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass
class PatchEmbeddingConfig(FlatConfigGroup):
    embedding_dim: int = 3840
    positions: int = 1120

    wire_fields = {
        "mm_embed_dim": "embedding_dim",
        "mm_posemb_size": "positions",
    }
