# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass
class ConformerAttentionConfig(FlatConfigGroup):
    """Local audio attention; left context includes the current frame."""

    heads: int = 8
    chunk_size: int = 12
    context_left: int = 13
    context_right: int = 0
    logit_cap: float = 50.0

    wire_fields = {
        "conf_num_attention_heads": "heads",
        "conf_attention_chunk_size": "chunk_size",
        "conf_attention_context_left": "context_left",
        "conf_attention_context_right": "context_right",
        "conf_attention_logit_cap": "logit_cap",
    }
