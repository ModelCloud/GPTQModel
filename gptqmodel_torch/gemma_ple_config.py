# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass
class GemmaPleConfig(FlatConfigGroup):
    """Dimensions of Gemma's per-layer token embeddings."""

    vocab: int = 262144
    embed_dim: int = 256

    wire_fields = {
        "vocab_size_per_layer_input": "vocab",
        "hidden_size_per_layer_input": "embed_dim",
    }
