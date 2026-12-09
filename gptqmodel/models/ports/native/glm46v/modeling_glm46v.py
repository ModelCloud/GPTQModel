# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-4.6V conditional generation with the GLM-4V vision and text towers."""

from .._qwen2_multimodal import ConditionalGeneration
from ..glm4v.modeling_glm4v import Glm4vModel, Glm4vPreTrainedModel
from .configuration_glm46v import Glm46VConfig


class Glm46VPreTrainedModel(Glm4vPreTrainedModel):
    config_class = Glm46VConfig


class Glm46VModel(Glm4vModel, Glm46VPreTrainedModel):
    config_class = Glm46VConfig


class Glm46VForConditionalGeneration(ConditionalGeneration, Glm46VPreTrainedModel):
    config_class = Glm46VConfig
    composite_class = Glm46VModel


__all__ = ["Glm46VModel", "Glm46VPreTrainedModel", "Glm46VForConditionalGeneration"]
