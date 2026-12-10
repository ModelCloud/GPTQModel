# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Vision geometry resolved from checkpoint configuration."""

import torch


def _axial_dimension(config):
    hidden_size = getattr(config, "embed_dim", config.hidden_size)
    return hidden_size // config.num_heads // 2


class AxialVisionConfig:
    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.axial_rotary_dim = _axial_dimension(self)


def axial_rope_parameters(config, **kwargs):
    # Direct construction also accepts framework configs.
    width = config.axial_rotary_dim if isinstance(config, AxialVisionConfig) else _axial_dimension(config)
    exponents = torch.arange(0, width, 2, dtype=torch.float32) / width
    return 1 / config.rope_parameters["rope_theta"] ** exponents, 1.0
