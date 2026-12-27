# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Nanbeige's optional n-gram embedding tables and layer fusion."""

from dataclasses import dataclass, field

from .config_group import FlatConfigGroup


@dataclass
class NgramEmbeddingConfig(FlatConfigGroup):
    order: int | None = None
    splits: int | None = None
    vocab_ratio: float | None = None
    force_prime: bool = False
    embedding_dim: int | None = None
    fusion: str = "average"
    tensor_parallel: int | None = None
    compressed_tokenizer: bool = False
    skip_input: bool = False
    layer_ids: list[int] = field(default_factory=list)
    all_layers: bool = False
    downproject_dim: int | None = None

    wire_fields = {
        "emb_neighbor_num": "order",
        "emb_split_num": "splits",
        "ngram_vocab_size_ratio": "vocab_ratio",
        "ngram_mod_force_prime": "force_prime",
        "ngram_embedding_hidden_size": "embedding_dim",
        "ngram_fused_mode": "fusion",
        "emb_tp_num": "tensor_parallel",
        "ngram_compressed_tokenizer": "compressed_tokenizer",
        "skip_ngram_for_input": "skip_input",
        "insert_ngram_layer_idx": "layer_ids",
        "ngram_insert_all_layers": "all_layers",
        "ngram_layer_downproject_size": "downproject_dim",
    }

    def __post_init__(self):
        geometry = self.order, self.splits, self.vocab_ratio
        if any(value is not None for value in geometry):
            if any(value is None or value < 1 for value in geometry) or self.order < 2:
                raise ValueError("N-gram embeddings require positive ratio/split and emb_neighbor_num >= 2 together.")
        if self.all_layers and self.layer_ids:
            raise ValueError("ngram_insert_all_layers cannot be used with insert_ngram_layer_idx.")
        if self.downproject_dim is not None and self.downproject_dim <= 0:
            raise ValueError("ngram_layer_downproject_size must be greater than 0 when set.")
        if self.embedding_dim is not None and self.embedding_dim <= 0:
            raise ValueError("ngram_embedding_hidden_size must be greater than 0 when set.")
        if self.fusion not in ("average", "concat"):
            raise ValueError("ngram_fused_mode must be one of: average, concat.")

    @property
    def enabled(self):
        return self.order is not None

    @property
    def history_length(self):
        return self.order - 1 if self.enabled else 0

    @property
    def tables(self):
        return self.splits * self.history_length if self.enabled else 0

    def table_dim(self, hidden_size):
        dim, remainder = divmod(self.embedding_dim or hidden_size, self.tables)
        if remainder:
            raise ValueError("N-gram embedding hidden size must be divisible by the number of embedders.")
        return dim

    @classmethod
    def from_members(cls, config, members):
        group = cls(**members)
        if group.enabled:
            group.table_dim(config.get("hidden_size", 4096))
        return group
