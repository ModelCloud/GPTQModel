# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Vision geometry resolved from checkpoint configuration."""

import torch


class AxialVisionConfig:
    embed_dim = None

    @property
    def axial_rotary_dim(self):
        hidden = self.hidden_size if self.embed_dim is None else self.embed_dim
        return hidden // self.num_heads // 2


def axial_rope_parameters(config, **kwargs):
    if isinstance(config, AxialVisionConfig):
        width = config.axial_rotary_dim
    else:
        # Direct construction also accepts framework configs.
        width = getattr(config, "embed_dim", config.hidden_size) // config.num_heads // 2
    exponents = torch.arange(0, width, 2, dtype=torch.float32) / width
    return 1 / config.rope_parameters["rope_theta"] ** exponents, 1.0
