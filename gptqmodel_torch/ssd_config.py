# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Head and state partitions for a grouped Mamba2 scan."""

from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass(frozen=True)
class Zamba2MixerConfig(FlatConfigGroup):
    heads: int = 8
    groups: int = 1
    state_size: int = 64
    conv_kernel: int = 4
    chunk_size: int = 256
    conv_bias: bool = True
    projection_bias: bool = False

    wire_fields = {
        "n_mamba_heads": "heads", "mamba_ngroups": "groups", "mamba_d_state": "state_size",
        "mamba_d_conv": "conv_kernel", "chunk_size": "chunk_size", "use_conv_bias": "conv_bias",
        "add_bias_linear": "projection_bias",
    }

    @property
    def state_channels(self):
        return self.groups * self.state_size

    def projection_options(self):
        return {
            "heads": self.heads, "n_groups": self.groups, "state_size": self.state_size,
            "conv_kernel": self.conv_kernel, "chunk_size": self.chunk_size,
            "use_conv_bias": self.conv_bias, "use_bias": self.projection_bias,
        }


@dataclass(frozen=True)
class BambaMixerConfig(Zamba2MixerConfig):
    heads: int = 128
    state_size: int = 256

    wire_fields = {
        "mamba_n_heads": "heads", "mamba_n_groups": "groups", "mamba_d_state": "state_size",
        "mamba_d_conv": "conv_kernel", "mamba_chunk_size": "chunk_size", "mamba_conv_bias": "conv_bias",
        "mamba_proj_bias": "projection_bias",
    }
