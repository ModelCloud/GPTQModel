# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Public base classes for the Qwen3OmniMoe models."""

from dataclasses import replace

from transformers.core_model_loading import WeightConverter

from .._qwen_omni_thinker import OmniRotaryPositions
from ..qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoePreTrainedModel
from .configuration_qwen3_omni_moe import Qwen3OmniMoeConfig, Qwen3OmniMoeTextConfig


class Qwen3OmniMoePreTrainedModel(Qwen3VLMoePreTrainedModel):
    config_class = Qwen3OmniMoeConfig

    @staticmethod
    def _load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
        # The framework merges split experts after source-key renaming, so the
        # converter itself must target the port's canonical fused parameter.
        conversions = [
            conversion.copy(
                conversion.source_patterns.copy(),
                ["mlp.experts.down"],
                operations=conversion.operations,
            )
            if isinstance(conversion, WeightConverter) and conversion.target_patterns == ["mlp.experts.down_proj"]
            else conversion
            for conversion in load_config.weight_mapping or ()
        ]
        return Qwen3VLMoePreTrainedModel._load_pretrained_model(
            model, state_dict, checkpoint_files, replace(load_config, weight_mapping=conversions), expected_keys
        )


class Qwen3OmniMoePreTrainedModelForConditionalGeneration(OmniRotaryPositions, Qwen3OmniMoePreTrainedModel):
    newer = True


class Qwen3OmniMoeThinkerTextPreTrainedModel(Qwen3VLMoePreTrainedModel):
    config_class = Qwen3OmniMoeTextConfig
