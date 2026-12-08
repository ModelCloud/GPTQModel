# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dots1 checkpoint decoder implemented for GPT-QModel."""

from torch import nn
from transformers.masking_utils import create_masks_for_generate
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.output_capturing import OutputRecorder

from ..deepseek_v3 import modeling_deepseek_v3 as mla
from ..llama.modeling_llama import LlamaRotaryEmbedding
from ..mistral import modeling_mistral as mistral
from ..qwen3 import modeling_qwen3 as qwen
from .configuration_dots1 import Dots1Config


class Dots1RMSNorm(mistral.MistralRMSNorm):
    pass


class Dots1RotaryEmbedding(LlamaRotaryEmbedding):
    pass


class Dots1MLP(mla.DeepseekV3MLP):
    pass


class Dots1Experts(mla.DeepseekV3Experts):
    pass


class Dots1Attention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.scaling = self.head_dim**-0.5
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else "full_attention"
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.is_causal = True
        query_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)

        self.q_norm = Dots1RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Dots1RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).reshape(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).reshape(shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).reshape(shape).transpose(1, 2)
        if isinstance(attention_mask, dict):
            attention_mask = attention_mask[self.layer_type]
        q, k = qwen.apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, qwen.eager_attention_forward
        )
        context, weights = attention(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(context.reshape(batch, length, -1)), weights


class Dots1TopkRouter(mla.DeepseekV3TopkRouter):
    def __init__(self, config):
        super().__init__(config)
        self.top_k = config.num_experts_per_tok
        self.num_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor


class Dots1MoE(mla.DeepseekV3MoE):
    experts_class = Dots1Experts
    router_class = Dots1TopkRouter
    mlp_class = Dots1MLP


class Dots1DecoderLayer(mla.DeepseekV3DecoderLayer):
    attention_class = Dots1Attention
    norm_class = Dots1RMSNorm
    moe_class = Dots1MoE
    mlp_class = Dots1MLP


class Dots1PreTrainedModel(mla.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "gate.weight"]

    config_class = Dots1Config
    _no_split_modules = ["Dots1DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": Dots1DecoderLayer,
        "attentions": Dots1Attention,
        "router_logits": OutputRecorder(Dots1TopkRouter, index=0),
    }


class Dots1Model(Dots1PreTrainedModel, mla.DeepseekV3Model):
    layer_class = Dots1DecoderLayer
    rotary_class = Dots1RotaryEmbedding
    norm_class = Dots1RMSNorm

    @staticmethod
    def prepare_attention_mask(config, states, mask, cache, position_ids):
        return create_masks_for_generate(config, states, mask, cache, position_ids=position_ids)


class Dots1ForCausalLM(Dots1PreTrainedModel, mla.DeepseekV3ForCausalLM):
    decoder_class = Dots1Model
