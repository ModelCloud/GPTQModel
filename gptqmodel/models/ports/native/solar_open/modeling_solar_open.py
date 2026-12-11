# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Solar Open grouped-query decoder with shared and routed experts."""

import torch
from transformers.utils.output_capturing import OutputRecorder

from ..deepseek_v3 import modeling_deepseek_v3 as moe
from ..llama.modeling_llama import (
    LlamaAttention,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
    rotate_half,
)
from ..mistral.modeling_mistral import MistralDecoderLayer
from .configuration_solar_open import SolarOpenConfig


class SolarOpenMLP(moe.DeepseekV3MLP):
    pass


class SolarOpenTopkRouter(moe.DeepseekV3TopkRouter):
    def __init__(self, config):
        super().__init__(config)
        self.num_group = config.n_group
        self.topk_group = config.topk_group
        self.top_k = config.experts_per_token
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor


class SolarOpenExperts(moe.DeepseekV3Experts):
    pass


class SolarOpenMoE(moe.DeepseekV3MoE):
    experts_class = SolarOpenExperts
    router_class = SolarOpenTopkRouter
    mlp_class = SolarOpenMLP


class SolarOpenAttention(LlamaAttention):
    pass


class SolarOpenRMSNorm(moe.DeepseekV3RMSNorm):
    pass


class SolarOpenRotaryEmbedding(moe.DeepseekV3RotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config, **kwargs):
        params = config.rope_parameters
        width = int(config.head_dim * params.get("partial_rotary_factor", 1.0))
        powers = torch.arange(0, width, 2, dtype=torch.float32, device=kwargs.get("device")) / width
        return (params["rope_theta"] ** powers).reciprocal(), 1.0


class SolarOpenDecoderLayer(MistralDecoderLayer):
    attention_class = SolarOpenAttention
    mlp_class = SolarOpenMoE
    norm_class = SolarOpenRMSNorm


class SolarOpenPreTrainedModel(moe.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "router.weight"]

    config_class = SolarOpenConfig
    _no_split_modules = ["SolarOpenDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": SolarOpenDecoderLayer,
        "attentions": SolarOpenAttention,
        "router_logits": OutputRecorder(SolarOpenTopkRouter, index=0),
    }


class SolarOpenModel(SolarOpenPreTrainedModel, moe.DeepseekV3Model):
    layer_class = SolarOpenDecoderLayer
    rotary_class = SolarOpenRotaryEmbedding
    norm_class = SolarOpenRMSNorm


class SolarOpenForCausalLM(SolarOpenPreTrainedModel, moe.DeepseekV3ForCausalLM):
    decoder_class = SolarOpenModel


__all__ = ["SolarOpenPreTrainedModel", "SolarOpenModel", "SolarOpenForCausalLM"]
