# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 compressed-attention geometry and its flat checkpoint fields."""

from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass(frozen=True)
class Qwen4IndexerConfig(FlatConfigGroup):
    heads: int | None = 16
    key_value_heads: int | None = 1
    head_dim: int | None = 256
    budget: int | None = 2048
    compress_ratio: int | None = 4

    wire_fields = {
        "indexer_n_heads": "heads",
        "indexer_kv_heads": "key_value_heads",
        "indexer_head_dim": "head_dim",
        "indexer_budget": "budget",
        "indexer_compress_ratio": "compress_ratio",
    }

    def validate_group(self):
        # An entirely unset indexer is disabled; there is no geometry to validate yet.
        if all(value is None for value in vars(self).values()):
            return
        for member, value in vars(self).items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"indexer.{member} must be a positive integer")
        if self.key_value_heads != 1:
            raise ValueError("Qwen4 indexer requires one key/value head")
        if self.budget % self.compress_ratio:
            raise ValueError("Qwen4 indexer budget must contain whole compression groups")

    @property
    def group_budget(self):
        return self.budget // self.compress_ratio


@dataclass(frozen=True)
class RoutedQwen4IndexerConfig(Qwen4IndexerConfig):
    # A routed standalone text export must explicitly enable its indexer.
    heads: int | None = None

    def validate_group(self):
        if self.heads is None:
            return
        super().validate_group()


@dataclass(frozen=True)
class MoeQwen4IndexerConfig(Qwen4IndexerConfig):
    heads: int = 4
