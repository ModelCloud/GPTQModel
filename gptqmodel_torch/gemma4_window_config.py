# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass
class AudioWindowConfig(FlatConfigGroup):
    """Chunk length and inclusive context bounds shared by audio attention and its mask."""

    chunk_size: int = 12
    context_left: int = 13
    context_right: int = 0

    wire_fields = {
        "attention_chunk_size": "chunk_size",
        "attention_context_left": "context_left",
        "attention_context_right": "context_right",
    }
