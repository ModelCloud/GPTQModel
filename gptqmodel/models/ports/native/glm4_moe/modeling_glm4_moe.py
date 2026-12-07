# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM mixture-of-experts decoder built on the shared grouped router and expert kernels."""

import torch
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.output_capturing import OutputRecorder

from ..deepseek_v3 import modeling_deepseek_v3 as core
from ..gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb
from ..llama.modeling_llama import eager_attention_forward
from ..phi.modeling_phi import PhiRotaryEmbedding
from .configuration_glm4_moe import Glm4MoeConfig


class Glm4MoeRotaryEmbedding(PhiRotaryEmbedding):
    pass


class Glm4MoeAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        query_width = self.head_dim * config.num_attention_heads
        kv_width = self.head_dim * config.num_key_value_heads
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=False)
        if getattr(config, "use_qk_norm", False):
            self.q_norm = Glm4MoeRMSNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = Glm4MoeRMSNorm(self.head_dim, config.rms_norm_eps)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]

        def project(linear):
            projected = linear(hidden_states)
            return projected.reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        query, key = project(self.q_proj), project(self.k_proj)
        if getattr(self.config, "use_qk_norm", False):
            query, key = self.q_norm(query), self.k_norm(key)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        value = project(self.v_proj)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(context.reshape(batch, length, -1)), weights


class Glm4MoeRMSNorm(core.DeepseekV3RMSNorm):
    pass


class Glm4MoeTopkRouter(core.DeepseekV3TopkRouter):
    pass


class Glm4MoeExperts(core.DeepseekV3Experts):
    pass


class Glm4MoeMLP(core.DeepseekV3MLP):
    pass


class Glm4MoeMoE(core.DeepseekV3MoE):
    experts_class = Glm4MoeExperts
    router_class = Glm4MoeTopkRouter
    mlp_class = Glm4MoeMLP


class Glm4MoeDecoderLayer(core.DeepseekV3DecoderLayer):
    attention_class = Glm4MoeAttention
    norm_class = Glm4MoeRMSNorm
    mlp_class = Glm4MoeMLP
    moe_class = Glm4MoeMoE


class Glm4MoePreTrainedModel(core.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "gate.weight"]
    _keys_to_ignore_on_load_unexpected = [r"model\.layers\.92.*", r"model\.layers\.46.*"]
    config_class = Glm4MoeConfig
    _no_split_modules = ["Glm4MoeDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": Glm4MoeDecoderLayer,
        "attentions": Glm4MoeAttention,
        "router_logits": OutputRecorder(Glm4MoeTopkRouter, index=0),
    }


class Glm4MoeModel(Glm4MoePreTrainedModel, core.DeepseekV3Model):
    norm_class = Glm4MoeRMSNorm
    layer_class = Glm4MoeDecoderLayer
    rotary_class = Glm4MoeRotaryEmbedding


class Glm4MoeForCausalLM(Glm4MoePreTrainedModel, core.DeepseekV3ForCausalLM):
    decoder_class = Glm4MoeModel


__all__ = ["Glm4MoeForCausalLM", "Glm4MoeModel", "Glm4MoePreTrainedModel"]
