# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel_torch.execution_traits import MEDIA_FORWARD, TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..qwen4.modeling_qwen4 import (
    Qwen4Cache,
    Qwen4ForCausalLM,
    Qwen4ForConditionalGeneration,
    Qwen4Model,
    Qwen4TextModel,
    Qwen4VisionModel,
)
from ..runtime import get_checkpoint_conversion_mapping, is_prefix_change
from .configuration_qwen4_moe import Qwen4MoeConfig, Qwen4MoeTextConfig, Qwen4MoeVisionConfig


class Qwen4MoeTextModel(Qwen4TextModel):
    config_class = Qwen4MoeTextConfig

    supports_experts = True

class Qwen4MoeVisionModel(Qwen4VisionModel):
    config_class = Qwen4MoeVisionConfig

    supports_experts = True

class Qwen4MoeModel(Qwen4Model):
    config_class = Qwen4MoeConfig
    text_model_class = Qwen4MoeTextModel
    vision_model_class = Qwen4MoeVisionModel

    supports_experts = True

class _LoadShardedPLE:
    def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
        rules = get_checkpoint_conversion_mapping("qwen4_exp_text")
        if self.retain_language_model_prefix:
            rules = [rule for rule in rules if not is_prefix_change(rule)]
        selected = replace(load_config, weight_mapping=[*rules, *(load_config.weight_mapping or ())])
        return super()._load_checkpoint_weights(state_dict, checkpoint_files, selected)


class Qwen4MoeForCausalLM(_LoadShardedPLE, Qwen4ForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    retain_language_model_prefix = False
    config_class = Qwen4MoeTextConfig
    model_class = Qwen4MoeTextModel
    residual_cache = Qwen4Cache

    @property
    def residual_streams(self):
        return self.config.hc_count

    supports_experts = True

class Qwen4MoeForConditionalGeneration(_LoadShardedPLE, Qwen4ForConditionalGeneration):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    retain_language_model_prefix = True
    config_class = Qwen4MoeConfig
    model_class = Qwen4MoeModel

    supports_experts = True
