# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM mixture-of-experts decoder built on the shared grouped router and expert kernels."""

from transformers.utils.output_capturing import OutputRecorder

from ..deepseek_v3 import modeling_deepseek_v3 as core
from .configuration_glm4_moe_lite import Glm4MoeLiteConfig


class Glm4MoeLiteRMSNorm(core.DeepseekV3RMSNorm):
    pass


class Glm4MoeLiteAttention(core.DeepseekV3Attention):
    norm_class = Glm4MoeLiteRMSNorm


class Glm4MoeLiteRotaryEmbedding(core.DeepseekV3RotaryEmbedding):
    pass


class Glm4MoeLiteTopkRouter(core.DeepseekV3TopkRouter):
    pass


class Glm4MoeLiteExperts(core.DeepseekV3Experts):
    pass


class Glm4MoeLiteMLP(core.DeepseekV3MLP):
    pass


class Glm4MoeLiteMoE(core.DeepseekV3MoE):
    experts_class = Glm4MoeLiteExperts
    router_class = Glm4MoeLiteTopkRouter
    mlp_class = Glm4MoeLiteMLP


class Glm4MoeLiteDecoderLayer(core.DeepseekV3DecoderLayer):
    attention_class = Glm4MoeLiteAttention
    norm_class = Glm4MoeLiteRMSNorm
    mlp_class = Glm4MoeLiteMLP
    moe_class = Glm4MoeLiteMoE


class Glm4MoeLitePreTrainedModel(core.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "router.weight"]
    _keys_to_ignore_on_load_unexpected = [r"model\.layers\.47.*"]
    config_class = Glm4MoeLiteConfig
    _no_split_modules = ["Glm4MoeLiteDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": Glm4MoeLiteDecoderLayer,
        "attentions": Glm4MoeLiteAttention,
        "router_logits": OutputRecorder(Glm4MoeLiteTopkRouter, index=0),
    }


class Glm4MoeLiteModel(Glm4MoeLitePreTrainedModel, core.DeepseekV3Model):
    norm_class = Glm4MoeLiteRMSNorm
    layer_class = Glm4MoeLiteDecoderLayer
    rotary_class = Glm4MoeLiteRotaryEmbedding


class Glm4MoeLiteForCausalLM(Glm4MoeLitePreTrainedModel, core.DeepseekV3ForCausalLM):
    decoder_class = Glm4MoeLiteModel


__all__ = ["Glm4MoeLiteForCausalLM", "Glm4MoeLiteModel", "Glm4MoeLitePreTrainedModel"]
