# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map published mBART positions, projections, and pre-norm leaves."""

from ..speech_to_text.checkpoint import fairseq_text_checkpoint_key


_STACK_LEAVES = {
    "embed_positions": "position_embedding",
    "layernorm_embedding": "token_embedding_layernorm",
}


def checkpoint_key(name):
    if name.startswith("classification_head."):
        return name
    return fairseq_text_checkpoint_key(".".join(_STACK_LEAVES.get(part, part) for part in name.split(".")))
