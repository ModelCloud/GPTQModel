# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Selective-scan geometry for Jamba and the head-partitioned Zamba mixer."""

from dataclasses import dataclass, replace

from .config_group import FlatConfigGroup


@dataclass(frozen=True)
class JambaMixerConfig(FlatConfigGroup):
    default_hidden_size = 4096
    expand: int = 2
    state_size: int = 16
    conv_kernel: int = 4
    time_step_rank: int | str = "auto"
    conv_bias: bool = True
    projection_bias: bool = False

    wire_fields = {
        "mamba_expand": "expand",
        "mamba_d_state": "state_size",
        "mamba_d_conv": "conv_kernel",
        "mamba_dt_rank": "time_step_rank",
        "mamba_conv_bias": "conv_bias",
        "mamba_proj_bias": "projection_bias",
    }

    @classmethod
    def from_config(cls, config, group_name):
        group = super().from_config(config, group_name)
        width = config.get("hidden_size", cls.default_hidden_size)
        if group.time_step_rank == "auto":
            group = replace(group, time_step_rank=(width + 15) // 16)
        if any(type(value) is not int or value < 1 for value in
               (group.expand, group.state_size, group.conv_kernel, group.time_step_rank)):
            raise ValueError("Mamba mixer dimensions must be positive integers")
        return group

    @classmethod
    def translate(cls, config, group_name, *, checkpoint, source=None):
        super().translate(config, group_name, checkpoint=checkpoint, source=source)
        if checkpoint and source is not None and source.get("mamba_dt_rank") == "auto":
            if config.get("mamba_dt_rank") == cls.from_config(source, group_name).time_step_rank:
                config["mamba_dt_rank"] = "auto"


@dataclass(frozen=True)
class ZambaMixerConfig(JambaMixerConfig):
    default_hidden_size = 3712
    heads: int = 2
    wire_fields = {**JambaMixerConfig.wire_fields, "n_mamba_heads": "heads"}

    @classmethod
    def from_config(cls, config, group_name):
        group = super().from_config(config, group_name)
        width = config.get("hidden_size", cls.default_hidden_size)
        if type(group.heads) is not int or group.heads < 1 or width * group.expand % group.heads:
            raise ValueError("Zamba Mamba heads must divide the expanded width")
        return group
