# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""HYV3 checkpoint decoder implemented for GPT-QModel."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.utils.output_capturing import OutputRecorder, capture_outputs
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.masking_utils import create_masks_for_generate, create_compression_mask
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.deprecation import deprecate_kwarg
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.cache_utils import DynamicCache
from ..deepseek_v3 import modeling_deepseek_v3 as mla
from ..deepseek_v32 import modeling_deepseek_v32 as indexed
from ..qwen3 import modeling_qwen3 as qwen
from ..mistral import modeling_mistral as mistral
from .configuration_hy_v3 import HYV3Config

class HYV3RMSNorm(mistral.MistralRMSNorm):
    pass

class HYV3RotaryEmbedding(mla.DeepseekV3RotaryEmbedding):
    pass

class HYV3MLP(mla.DeepseekV3MLP):
    pass

class HYV3Experts(mla.DeepseekV3Experts):
    pass

class HYV3Attention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.scaling = self.head_dim ** -0.5
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.layer_type = config.layer_types[layer_idx] if hasattr(config,"layer_types") else "full_attention"
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.is_causal = True
        query_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)

        self.q_norm = HYV3RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = HYV3RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).reshape(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).reshape(shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).reshape(shape).transpose(1, 2)
        if isinstance(attention_mask,dict):
            attention_mask = attention_mask[self.layer_type]
        q, k = qwen.apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, qwen.eager_attention_forward)
        context, weights = attention(self, q, k, v, attention_mask, scaling=self.scaling,
                                     sliding_window=self.sliding_window,
                                     dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.o_proj(context.reshape(batch, length, -1)), weights



class HYV3TopKRouter(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(config.num_experts,config.hidden_size))
        nn.init.normal_(self.weight,std=config.initializer_range)
        self.top_k=config.num_experts_per_tok
        self.router_scaling_factor=config.router_scaling_factor

    def forward(self,hidden_states,e_score_correction_bias):
        scores=F.linear(hidden_states.reshape(-1,self.weight.size(1)).float(),self.weight.float())
        probs=scores.sigmoid()
        ids=(probs+e_score_correction_bias).topk(self.top_k,sorted=False).indices
        weights=probs.gather(1,ids)
        return scores, weights / weights.sum(-1,keepdim=True)*self.router_scaling_factor, ids

class HYV3MoE(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.register_buffer("e_score_correction_bias",torch.zeros(config.num_experts))
        self.gate=HYV3TopKRouter(config)
        self.experts=HYV3Experts(config)
        self.shared_experts=HYV3MLP(config, config.moe_intermediate_size * config.num_shared_experts)
        self.enable_moe_fp32_combine=config.enable_moe_fp32_combine

    def forward(self,hidden_states):
        _, weights, ids = self.gate(hidden_states,self.e_score_correction_bias)
        routed = self.experts(hidden_states.flatten(0,1),ids,weights).reshape_as(hidden_states)
        return routed+self.shared_experts(hidden_states)

class HYV3DecoderLayer(mistral.MistralDecoderLayer):
    def __init__(self,config,index):
        nn.Module.__init__(self)
        self.self_attn=HYV3Attention(config,index)
        self.mlp=HYV3MLP(config) if config.mlp_layer_types[index]=="dense" else HYV3MoE(config)
        self.input_layernorm=HYV3RMSNorm(config.hidden_size,config.rms_norm_eps)
        self.post_attention_layernorm=HYV3RMSNorm(config.hidden_size,config.rms_norm_eps)

class HYV3PreTrainedModel(mla.DeepseekV3PreTrainedModel):
    config_class = HYV3Config
    _no_split_modules = ["HYV3DecoderLayer"]
    _can_record_outputs = {"hidden_states": HYV3DecoderLayer, "attentions": HYV3Attention,
                           "router_logits": OutputRecorder(HYV3TopKRouter, index=0)}

class HYV3Model(HYV3PreTrainedModel, mla.DeepseekV3Model):
    layer_class = HYV3DecoderLayer
    rotary_class = HYV3RotaryEmbedding
    norm_class = HYV3RMSNorm


class HYV3ForCausalLM(HYV3PreTrainedModel, mla.DeepseekV3ForCausalLM):
    decoder_class = HYV3Model



