# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LongcatFlash checkpoint decoder implemented for GPT-QModel."""

import torch
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.output_capturing import OutputRecorder

from ..deepseek_v3 import modeling_deepseek_v3 as mla
from ..mistral import modeling_mistral as mistral
from .configuration_longcat_flash import LongcatFlashConfig


class LongcatFlashRMSNorm(mistral.MistralRMSNorm):
    pass


class LongcatFlashRotaryEmbedding(mla.DeepseekV3RotaryEmbedding):
    pass


class LongcatFlashMLP(mla.DeepseekV3MLP):
    pass


class LongcatFlashExperts(mla.DeepseekV3Experts):
    pass


class LongcatFlashMLA(mla.DeepseekV3Attention):
    norm_class = LongcatFlashRMSNorm

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        latent_q = None
        if self.q_lora_rank is None:
            query = self.q_proj(hidden_states)
        else:
            latent_q = self.q_a_layernorm(self.q_a_proj(hidden_states))
            query = self.q_b_proj(latent_q) * (self.config.hidden_size / self.q_lora_rank) ** 0.5
        q, qr = (
            query.reshape(batch, length, self.num_heads, -1)
            .transpose(1, 2)
            .split([self.qk_nope_head_dim, self.qk_rope_head_dim], -1)
        )
        kv, kr = self.kv_a_proj_with_mqa(hidden_states).split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        qr, kr = self.rotate_queries_keys(qr, kr.unsqueeze(1), position_embeddings)
        kv = (self.kv_a_layernorm(kv) * (self.config.hidden_size / self.kv_lora_rank) ** 0.5).unsqueeze(1)
        if cache is not None:
            kv, kr = cache.update(kv, kr, self.layer_idx)
        key, value = self.expand_kv(kv, kr)
        query = torch.cat((q, qr), -1)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, mla.eager_attention_forward)
        result, weights = attend(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(result.reshape(batch, length, -1)), weights


class LongcatFlashTopkRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.moe_topk
        self.routed_scaling_factor = config.routed_scaling_factor
        total = config.n_routed_experts + config.zero_expert_num
        self.classifier = nn.Linear(config.hidden_size, total, bias=getattr(config, "router_bias", False))
        self.register_buffer("e_score_correction_bias", torch.zeros(total))

    def forward(self, hidden_states):
        logits = self.classifier(hidden_states.flatten(0, 1)).float()
        scores = logits.softmax(-1)
        indices = (scores + self.e_score_correction_bias).topk(self.top_k, dim=-1).indices
        return logits, scores.gather(-1, indices) * self.routed_scaling_factor, indices


class LongcatFlashMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = LongcatFlashExperts(config)
        self.router = LongcatFlashTopkRouter(config)
        self.num_routed_experts = config.n_routed_experts

    def forward(self, hidden_states):
        _, weights, indices = self.router(hidden_states)
        states = hidden_states.flatten(0, 1)
        identity = indices >= self.num_routed_experts
        routed = self.experts(states, indices.masked_fill(identity, 0), weights.masked_fill(identity, 0))
        return (routed + states * weights.masked_fill(~identity, 0).sum(-1, keepdim=True)).reshape_as(hidden_states)


class LongcatFlashDecoderLayer(mistral.MistralDecoderLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.mlp = LongcatFlashMoE(config)
        self.self_attn = nn.ModuleList(LongcatFlashMLA(config, 2 * layer_idx + i) for i in range(2))
        self.mlps = nn.ModuleList(LongcatFlashMLP(config, config.ffn_hidden_size) for _ in range(2))
        self.input_layernorm = nn.ModuleList(
            LongcatFlashRMSNorm(config.hidden_size, config.rms_norm_eps) for _ in range(2)
        )
        self.post_attention_layernorm = nn.ModuleList(
            LongcatFlashRMSNorm(config.hidden_size, config.rms_norm_eps) for _ in range(2)
        )

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        for i, attention in enumerate(self.self_attn):
            result, _ = attention(
                self.input_layernorm[i](hidden_states), position_embeddings, attention_mask, cache, **kwargs
            )
            hidden_states = hidden_states + result
            normalized = self.post_attention_layernorm[i](hidden_states)
            if i == 0:
                routed = self.mlp(normalized)
            hidden_states = hidden_states + self.mlps[i](normalized)
        return hidden_states + routed


class LongcatFlashPreTrainedModel(mla.DeepseekV3PreTrainedModel):
    config_class = LongcatFlashConfig
    _no_split_modules = ["LongcatFlashDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": OutputRecorder(LongcatFlashDecoderLayer, index=0, num_hidden_layers_key="num_layers"),
        "attentions": LongcatFlashMLA,
        "router_logits": OutputRecorder(LongcatFlashTopkRouter, index=0),
    }


class LongcatFlashModel(LongcatFlashPreTrainedModel, mla.DeepseekV3Model):
    layer_class = LongcatFlashDecoderLayer
    rotary_class = LongcatFlashRotaryEmbedding
    norm_class = LongcatFlashRMSNorm

    def __init__(self, config):
        LongcatFlashPreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(LongcatFlashDecoderLayer(config, idx) for idx in range(config.num_layers))
        self.norm = self.norm_class(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = self.rotary_class(config)
        self.gradient_checkpointing = False
        self.post_init()


class LongcatFlashForCausalLM(LongcatFlashPreTrainedModel, mla.DeepseekV3ForCausalLM):
    decoder_class = LongcatFlashModel
