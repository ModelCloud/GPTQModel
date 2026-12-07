# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM mixture-of-experts decoder built on the shared grouped router and expert kernels."""

from transformers.utils.output_capturing import OutputRecorder

from ..deepseek_v3 import modeling_deepseek_v3 as core
from .configuration_glm4_moe_lite import Glm4MoeLiteConfig


Glm4MoeLiteAttention = core.DeepseekV3Attention
Glm4MoeLiteRotaryEmbedding = core.DeepseekV3RotaryEmbedding

Glm4MoeLiteRMSNorm = core.DeepseekV3RMSNorm
Glm4MoeLiteTopkRouter = core.DeepseekV3TopkRouter
Glm4MoeLiteExperts = core.DeepseekV3Experts
Glm4MoeLiteMLP = core.DeepseekV3MLP
Glm4MoeLiteMoE = core.DeepseekV3MoE


class Glm4MoeLiteDecoderLayer(core.DeepseekV3DecoderLayer):
    attention_class = Glm4MoeLiteAttention


class Glm4MoeLitePreTrainedModel(core.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "gate.weight"]
    _keys_to_ignore_on_load_unexpected = [r"model\.layers\.47.*"]
    config_class = Glm4MoeLiteConfig
    _no_split_modules = ["Glm4MoeLiteDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": Glm4MoeLiteDecoderLayer,
        "attentions": Glm4MoeLiteAttention,
        "router_logits": OutputRecorder(Glm4MoeLiteTopkRouter, index=0),
    }


class Glm4MoeLiteModel(Glm4MoeLitePreTrainedModel, core.DeepseekV3Model):
    layer_class = Glm4MoeLiteDecoderLayer
    rotary_class = Glm4MoeLiteRotaryEmbedding


class Glm4MoeLiteForCausalLM(Glm4MoeLitePreTrainedModel, core.DeepseekV3ForCausalLM):
    decoder_class = Glm4MoeLiteModel


__all__ = ["Glm4MoeLiteForCausalLM", "Glm4MoeLiteModel", "Glm4MoeLitePreTrainedModel"]
