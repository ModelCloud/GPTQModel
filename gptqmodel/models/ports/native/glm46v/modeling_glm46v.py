# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-4.6V conditional generation with the GLM-4V vision and text towers."""

from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from .._qwen2_multimodal import ConditionalGeneration
from ..glm4v.modeling_glm4v import Glm4vModel, Glm4vModelBase
from .configuration_glm46v import Glm46VConfig


class Glm46VModelBase(Glm4vModelBase):
    config_class = Glm46VConfig


class Glm46VModel(Glm4vModel, Glm46VModelBase):
    config_class = Glm46VConfig


class Glm46VForConditionalGeneration(ConditionalGeneration, Glm46VModelBase):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = Glm46VConfig
    composite_class = Glm46VModel


__all__ = ["Glm46VModel", "Glm46VModelBase", "Glm46VForConditionalGeneration"]
