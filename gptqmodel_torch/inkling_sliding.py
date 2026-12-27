# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inkling's sliding-attention projection dimensions."""

from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass(frozen=True)
class SlidingAttentionConfig(FlatConfigGroup):
    attention_heads: int = 64
    key_value_heads: int = 16
    head_dim: int = 128

    wire_fields = {
        "swa_num_attention_heads": "attention_heads",
        "swa_num_key_value_heads": "key_value_heads",
        "swa_head_dim": "head_dim",
    }

    @classmethod
    def translate(cls, config, group_name, *, checkpoint, source=None):
        super().translate(config, group_name, checkpoint=checkpoint, source=source)
        if not checkpoint:
            geometry = config[group_name]
            if any(type(n) is not int or n <= 0 for n in vars(geometry).values()):
                raise ValueError("Sliding attention projection dimensions must be positive integers")
            if geometry.attention_heads % geometry.key_value_heads:
                raise ValueError("Sliding attention heads must divide into KV groups")


@dataclass(frozen=True)
class Inkling2SlidingAttentionConfig(SlidingAttentionConfig):
    default_hidden_size = 4608
    attention_heads: int = 48
    key_value_heads: int = 8

    @classmethod
    def from_members(cls, config, members):
        heads = config.get("attention_heads", config.get("num_attention_heads", cls.attention_heads))
        kv_heads = config.get("key_value_heads", config.get("num_key_value_heads", cls.key_value_heads))
        head_dim = config.get("head_dim", cls.head_dim)
        if head_dim is None:
            head_dim = config.get("hidden_size", cls.default_hidden_size) // heads
        for member, value in (("attention_heads", heads), ("key_value_heads", kv_heads), ("head_dim", head_dim)):
            if members.get(member) is None:
                members[member] = value
        return cls(**members)

    @classmethod
    def translate(cls, config, group_name, *, checkpoint, source=None):
        super().translate(config, group_name, checkpoint=checkpoint, source=source)
        if checkpoint and source is not None:
            original = cls.from_config(source, group_name)
            for wire in cls.wire_fields:
                if wire in source and source[wire] is None and config.get(wire) == original.checkpoint_value(wire):
                    config[wire] = None


@dataclass(frozen=True)
class Inkling2LoopSlidingAttentionConfig(Inkling2SlidingAttentionConfig):
    default_hidden_size = 2304
    attention_heads: int = 24
