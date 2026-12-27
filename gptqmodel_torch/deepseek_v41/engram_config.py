# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from ..config_group import FlatConfigGroup


@dataclass
class EngramConfig(FlatConfigGroup):
    """N-gram hashing and embedding table geometry in checkpoint layer order."""

    layer_ids: list[int] | tuple[int, ...] = ()
    table_rows: list[int] | tuple[int, ...] = ()
    max_ngram_size: int = 1
    vocab: int = 0
    heads: int = 0
    head_dim: int = 0
    pad_token_id: int = 2
    compressed_vocab: int = 0

    wire_fields = {
        "engram_layer_ids": "layer_ids",
        "engram_num_embeddings": "table_rows",
        "engram_max_ngram_size": "max_ngram_size",
        "engram_vocab_size": "vocab",
        "engram_n_heads": "heads",
        "engram_head_dim": "head_dim",
        "engram_pad_token_id": "pad_token_id",
        "engram_compressed_vocab_size": "compressed_vocab",
    }
