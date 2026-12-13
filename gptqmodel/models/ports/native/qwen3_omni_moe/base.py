# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Public base classes for the Qwen3OmniMoe models."""

from copy import copy
from dataclasses import replace
from re import escape

from transformers.core_model_loading import WeightConverter, WeightRenaming, apply_renamings

from gptqmodel.weight_loader import safe_open
from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping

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
        # The conditional head's stock checkpoint flattens its towers. Resolve
        # canonical leaves after structural renames add the runtime prefixes.
        if state_dict is not None:
            source_keys = list(state_dict)
        else:
            source_keys = []
            for path in checkpoint_files or ():
                if str(path).endswith(".safetensors"):
                    with safe_open(path, framework="pt") as checkpoint:
                        source_keys.extend(checkpoint.keys())
        renamings = [copy(conversion) for conversion in conversions if isinstance(conversion, WeightRenaming)]
        structural_keys = (apply_renamings(key, renamings) for key in source_keys)
        canonical_keys = native_checkpoint_key_mapping(model.state_dict(), structural_keys)
        conversions.extend(WeightRenaming(f"^{escape(source)}$", target) for source, target in canonical_keys.items())
        return Qwen3VLMoePreTrainedModel._load_pretrained_model(
            model, state_dict, checkpoint_files, replace(load_config, weight_mapping=conversions), expected_keys
        )


class Qwen3OmniMoePreTrainedModelForConditionalGeneration(OmniRotaryPositions, Qwen3OmniMoePreTrainedModel):
    newer = True


class Qwen3OmniMoeThinkerTextPreTrainedModel(Qwen3VLMoePreTrainedModel):
    config_class = Qwen3OmniMoeTextConfig
