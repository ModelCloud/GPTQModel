# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Projection geometry for the shared gated DeltaNet operator."""

from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass(frozen=True)
class DeltaNetConfig(FlatConfigGroup):
    key_heads: int = 16
    value_heads: int = 32
    key_head_dim: int = 128
    value_head_dim: int = 128
    conv_kernel_dim: int = 4

    wire_fields = {
        "linear_num_key_heads": "key_heads",
        "linear_num_value_heads": "value_heads",
        "linear_key_head_dim": "key_head_dim",
        "linear_value_head_dim": "value_head_dim",
        "linear_conv_kernel_dim": "conv_kernel_dim",
    }

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"DeltaNet {name} must be a positive integer")

    def validate_group(self):
        if self.value_heads % self.key_heads:
            raise ValueError("DeltaNet value heads must be a multiple of key heads")

    @property
    def key_dim(self):
        return self.key_heads * self.key_head_dim

    @property
    def value_dim(self):
        return self.value_heads * self.value_head_dim

    @property
    def qkv_dims(self):
        return self.key_dim, self.key_dim, self.value_dim

    @property
    def head_groups(self):
        return self.value_heads // self.key_heads

    @property
    def conv_dim(self):
        return 2 * self.key_dim + self.value_dim


@dataclass(frozen=True)
class AgnesDeltaNetConfig(DeltaNetConfig):
    value_heads: int = 48


@dataclass(frozen=True)
class LaraDeltaNetConfig(DeltaNetConfig):
    key_heads: int = 8
    value_heads: int = 16


@dataclass(frozen=True)
class OlmoDeltaNetConfig(DeltaNetConfig):
    key_heads: int = 30
    value_heads: int = 30
    key_head_dim: int = 96
    value_head_dim: int = 192

    @classmethod
    def from_members(cls, config, members):
        heads = config.get("attention_heads", config.get("num_attention_heads", cls.key_heads))
        if members.get("key_heads") is None:
            members["key_heads"] = heads
        if members.get("value_heads") is None:
            members["value_heads"] = heads
        if members.get("key_head_dim") is None:
            keys = members["key_heads"]
            if type(keys) is not int or keys <= 0:
                raise ValueError("DeltaNet key_heads must be a positive integer")
            members["key_head_dim"] = 3 * config.get("hidden_size", 3840) // (4 * keys)
        if members.get("value_head_dim") is None:
            members["value_head_dim"] = 2 * members["key_head_dim"]
        return cls(**members)

    @classmethod
    def translate(cls, config, group_name, *, checkpoint, source=None):
        super().translate(config, group_name, checkpoint=checkpoint, source=source)
        if checkpoint and source is not None:
            original = cls.from_config(source, group_name).to_checkpoint()
            for wire in cls.wire_fields:
                if wire in source and source[wire] is None and config.get(wire) == original[wire]:
                    config[wire] = None
