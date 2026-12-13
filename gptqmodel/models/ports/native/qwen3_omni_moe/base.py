# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Public base classes for the Qwen3OmniMoe models."""

from .._qwen_omni_thinker import OmniRotaryPositions
from ..qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoePreTrainedModel
from .configuration_qwen3_omni_moe import Qwen3OmniMoeConfig, Qwen3OmniMoeTextConfig


class Qwen3OmniMoePreTrainedModel(Qwen3VLMoePreTrainedModel):
    config_class = Qwen3OmniMoeConfig


class Qwen3OmniMoePreTrainedModelForConditionalGeneration(OmniRotaryPositions, Qwen3OmniMoePreTrainedModel):
    newer = True


class Qwen3OmniMoeThinkerTextPreTrainedModel(Qwen3VLMoePreTrainedModel):
    config_class = Qwen3OmniMoeTextConfig
