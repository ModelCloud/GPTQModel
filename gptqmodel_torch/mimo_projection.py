# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiMo query, key and value projection geometry."""

from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass(frozen=True)
class MiMoProjectionConfig(FlatConfigGroup):
    attention_heads: int
    key_value_heads: int
    head_dim: int
    value_dim: int

    wire_fields = {
        "swa_num_attention_heads": "attention_heads", "swa_num_key_value_heads": "key_value_heads",
        "swa_head_dim": "head_dim", "swa_v_head_dim": "value_dim",
    }

    @classmethod
    def full_attention(cls, config):
        fused = config.get("model_type") == "mimo_v2"
        return cls(config.get("attention_heads", config.get("num_attention_heads", 128 if fused else 64)),
                   config.get("key_value_heads", config.get("num_key_value_heads", 8 if fused else 4)),
                   config.get("head_dim", 192), config.get("v_head_dim", 128))

    @classmethod
    def from_members(cls, config, members):
        return cls(**(vars(cls.full_attention(config)) | members))

    def validate(self):
        if any(type(value) is not int or value <= 0 for value in vars(self).values()):
            raise ValueError("MiMo V2 requires positive attention projection dimensions")
        if self.attention_heads % self.key_value_heads or self.head_dim % 2:
            raise ValueError("MiMo V2 requires whole query groups and even Q/K head widths")
