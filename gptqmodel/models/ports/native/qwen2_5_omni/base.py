# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Public base classes for the Qwen2_5Omni models."""

from .._qwen_omni_thinker import OmniRotaryPositions
from ..qwen2.modeling_qwen2 import Qwen2PreTrainedModel
from .configuration_qwen2_5_omni import Qwen2_5OmniConfig


class Qwen2_5OmniPreTrainedModel(Qwen2PreTrainedModel):
    config_class = Qwen2_5OmniConfig


class Qwen2_5OmniPreTrainedModelForConditionalGeneration(OmniRotaryPositions, Qwen2_5OmniPreTrainedModel):
    newer = False

    def __init__(self, config):
        super().__init__(config)
        vision = getattr(config, "vision_config", config)
        self.spatial_merge_size = getattr(vision, "spatial_merge_size", 2)
