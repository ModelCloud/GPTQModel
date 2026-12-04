# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.core_model_loading import PrefixChange

from ..qwen4.modeling_qwen4 import (
    Qwen4ForCausalLM,
    Qwen4ForConditionalGeneration,
    Qwen4Model,
    Qwen4TextModel,
    Qwen4VisionModel,
)
from .configuration_qwen4_moe import Qwen4MoeConfig, Qwen4MoeTextConfig, Qwen4MoeVisionConfig


class Qwen4MoeTextModel(Qwen4TextModel):
    config_class = Qwen4MoeTextConfig


class Qwen4MoeVisionModel(Qwen4VisionModel):
    config_class = Qwen4MoeVisionConfig


class Qwen4MoeModel(Qwen4Model):
    config_class = Qwen4MoeConfig
    text_model_class = Qwen4MoeTextModel
    vision_model_class = Qwen4MoeVisionModel


class _LoadShardedPLE:
    @classmethod
    def _load_pretrained_model(cls, model, state_dict, checkpoint_files, load_config, expected_keys=None):
        rules = get_checkpoint_conversion_mapping("qwen4_exp_text")
        if model.config.model_type == "qwen4_moe":
            rules = [rule for rule in rules if not isinstance(rule, PrefixChange)]
        selected = replace(load_config, weight_mapping=[*rules, *(load_config.weight_mapping or ())])
        return super()._load_pretrained_model(model, state_dict, checkpoint_files, selected, expected_keys)


class Qwen4MoeForCausalLM(_LoadShardedPLE, Qwen4ForCausalLM):
    config_class = Qwen4MoeTextConfig
    model_class = Qwen4MoeTextModel


class Qwen4MoeForConditionalGeneration(_LoadShardedPLE, Qwen4ForConditionalGeneration):
    config_class = Qwen4MoeConfig
    model_class = Qwen4MoeModel
