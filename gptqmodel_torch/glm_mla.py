# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM decoders with multi-head latent attention."""

from .deepseek import StandaloneDeepseekV3, _DeepseekLayer, _fp32_router_keys, _GlmRoutedMLP
from .deepseek_config import glm4_moe_lite_config


class _Glm4MoeLiteLayer(_DeepseekLayer):
    routed_mlp_class = _GlmRoutedMLP


class StandaloneGlm4MoeLite(StandaloneDeepseekV3):
    """GLM-4.7-Flash uses latent attention and a configurable dense/expert schedule."""

    layer_class = _Glm4MoeLiteLayer

    def __init__(self, config):
        super().__init__(glm4_moe_lite_config(config))
        self.config.update(model_type="glm4_moe_lite", architectures=config.get("architectures"))
        self.keep_in_fp32 = _fp32_router_keys(self)
