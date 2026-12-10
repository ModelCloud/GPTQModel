# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 per-layer n-gram embeddings and their published checkpoint fields."""

from dataclasses import dataclass, field, replace
from typing import ClassVar

from .config_group import FlatConfigGroup


QWEN4_TEXT_TYPES = {
    "qwen4": "qwen4_text",
    "qwen4_dense": "qwen4_text",
    "qwen4dense": "qwen4_text",
    "qwen4_exp": "qwen4_exp_text",
    "qwen4_moe": "qwen4_moe_text",
    "qwen4moe": "qwen4_moe_text",
}
QWEN4_TEXT_FAMILIES = frozenset((*QWEN4_TEXT_TYPES.values(), "qwen4_dense_text"))

QWEN4_PLE_FIELDS = {
    "ple_layer_ids": "layer_ids",
    "ple_embed_dim": "embed_dim",
    "ple_conv_kernel_size": "conv_kernel_size",
    "ngram_size": "ngram_size",
    "heads_per_ngram": "heads_per_ngram",
    "ngram_vocab_size_base": "vocab_base",
    "make_ngram_vocab_size_divisible_by": "vocab_multiple",
    "seed": "seed",
    "split_ngram_parts": "split_parts",
    "engram_bits": "engram_bits",
}


@dataclass(frozen=True)
class Qwen4PLEConfig(FlatConfigGroup):
    wire_fields: ClassVar = QWEN4_PLE_FIELDS
    layer_ids: list[int] = field(default_factory=list)
    embed_dim: int | None = None
    conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    vocab_base: int = 20_000_000
    vocab_multiple: int = 128
    seed: int = 1234
    split_parts: int = 512
    engram_bits: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "layer_ids", list(self.layer_ids or ()))


def normalize_qwen4_ple(config, *, sort_layers=False):
    ple = Qwen4PLEConfig.from_config(config, "ple")
    if sort_layers:
        ple = replace(ple, layer_ids=sorted(set(ple.layer_ids)))
    if ple.embed_dim is None and "hidden_size" in config:
        ple = replace(ple, embed_dim=config["hidden_size"])
    return {key: value for key, value in config.items() if key not in QWEN4_PLE_FIELDS} | {"ple": ple}


def checkpoint_qwen4_ple(config, *, source=None):
    if "ple" not in config:
        return config
    result = dict(config)
    ple = result.pop("ple")
    fields = ple.to_checkpoint()
    if source is not None and "ple" not in source:
        original = normalize_qwen4_ple(source)["ple"].to_checkpoint()
        fields = {
            key: source[key] if key in source and value == original[key] else value
            for key, value in fields.items() if key in source or value != original[key]
        }
    return result | fields
