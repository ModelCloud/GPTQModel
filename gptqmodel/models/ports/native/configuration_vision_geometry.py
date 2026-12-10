# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Vision geometry resolved from checkpoint configuration."""

import torch


def axial_rope_parameters(config, **kwargs):
    hidden_size = getattr(config, "embed_dim", config.hidden_size)
    width = hidden_size // config.num_heads // 2
    exponents = torch.arange(0, width, 2, dtype=torch.float32) / width
    return 1 / config.rope_parameters["rope_theta"] ** exponents, 1.0
