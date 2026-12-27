# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from ..config_group import FlatConfigGroup


@dataclass
class CandidateSelectionConfig(FlatConfigGroup):
    """Compressed-attention block selection shared by the source and its readers."""

    source_layer_id: int | None = None
    topk_blocks: int = 0
    block_size: int = 1

    wire_fields = {
        "candidate_source_layer_id": "source_layer_id",
        "candidate_topk_blocks": "topk_blocks",
        "candidate_block_size": "block_size",
    }

    def __post_init__(self):
        if self.source_layer_id == -1:
            self.source_layer_id = None
