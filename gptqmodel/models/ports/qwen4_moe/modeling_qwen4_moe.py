# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import torch

from gptqmodel_torch.execution_traits import MEDIA_FORWARD, TOKEN_FORWARD
from gptqmodel_torch.stage_traits import ResidualLayout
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


def _run_stream_layers(decoder, indices, hidden, input_ids, cache):
    seen = cache.get_seq_length(indices.start)
    batch, length = input_ids.shape
    positions = torch.arange(seen, seen + length, device=hidden.device).expand(3, batch, length)
    phases = decoder.rotary_emb(hidden, positions)
    valid = torch.ones((batch, seen + length), device=hidden.device, dtype=torch.bool)
    for index in indices:
        hidden = decoder.layers[index](
            hidden, position_embeddings=phases, compression_mask=valid, cache=cache, ple_input_ids=input_ids,
        )
    return hidden


def _project_streams(model, hidden):
    return model.lm_head(model.base_model.hyper_connection_mixer(hidden)[:, -1:])


class Qwen4MoeForCausalLM(_LoadShardedPLE, Qwen4ForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    retain_language_model_prefix = False
    config_class = Qwen4MoeTextConfig
    model_class = Qwen4MoeTextModel

    @property
    def residual_layout(self):
        return ResidualLayout(
            streams=self.config.hc_count, cache_factory=Qwen4Cache,
            input_embedding="model.token_embedding", output_modules=("model.hyper_connection_mixer", "lm_head"),
            run_layers=_run_stream_layers, project_logits=_project_streams,
        )

    supports_experts = True

class Qwen4MoeForConditionalGeneration(_LoadShardedPLE, Qwen4ForConditionalGeneration):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    retain_language_model_prefix = True
    config_class = Qwen4MoeConfig
    model_class = Qwen4MoeModel

    supports_experts = True
