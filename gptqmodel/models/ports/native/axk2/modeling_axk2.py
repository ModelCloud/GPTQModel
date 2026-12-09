# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AXK2 checkpoint decoder implemented for GPT-QModel."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.output_capturing import OutputRecorder

from ..deepseek_v3 import modeling_deepseek_v3 as mla
from ..deepseek_v32 import modeling_deepseek_v32 as indexed
from ..mistral import modeling_mistral as mistral
from .configuration_axk2 import AXK2Config


class AXK2RMSNorm(mistral.MistralRMSNorm):
    pass


class AXK2RotaryEmbedding(mla.DeepseekV3RotaryEmbedding):
    pass


class AXK2MLP(mla.DeepseekV3MLP):
    pass


class AXK2Experts(mla.DeepseekV3Experts):
    pass


class AXK2GateMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation_fn = nn.SiLU()
        self.fc1 = nn.Linear(config.hidden_size, config.gated_norm_rank, bias=False)
        self.fc2 = nn.Linear(config.gated_norm_rank, config.hidden_size, bias=False)

    def forward(self, hidden_states):
        return self.fc2(self.activation_fn(self.fc1(hidden_states)))


class AXK2GatedRMSNorm(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm = AXK2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = AXK2GateMLP(config)

    def forward(self, x):
        normalized = self.norm(x)
        return normalized * self.mlp(normalized).sigmoid()


class AXK2Indexer(indexed.DeepseekV32Indexer):
    pass


class AXK2Attention(indexed.DeepseekV32Attention):
    norm_class = AXK2RMSNorm

    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_key_value_groups = 1
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.q_lora_rank = config.q_lora_rank
        self.v_head_dim = config.v_head_dim
        self.is_causal = True
        self.scaling = mla.yarn_apply_mscale(config.rope_parameters, self.qk_head_dim**-0.5)
        query_width = self.num_heads * self.qk_head_dim
        self.q_a_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=config.attention_bias)
        self.q_a_layernorm = self.norm_class(self.q_lora_rank, config.rms_norm_eps)
        self.q_gate_proj = nn.Linear(2 * self.q_lora_rank, query_width + self.num_heads * self.v_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=config.attention_bias
        )
        self.kv_a_layernorm = self.norm_class(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=config.attention_bias)

        self.indexer = AXK2Indexer(config, layer_idx)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        raw = self.q_a_proj(hidden_states)
        latent_q = self.q_a_layernorm(raw)
        packed = self.q_gate_proj(torch.cat((latent_q, raw), -1))
        query, gate = packed.reshape(batch, length, self.num_heads, -1).split((self.qk_head_dim, self.v_head_dim), -1)
        q, qr = (
            query.reshape(batch, length, self.num_heads, -1)
            .transpose(1, 2)
            .split([self.qk_nope_head_dim, self.qk_rope_head_dim], -1)
        )
        kv, kr = self.kv_a_proj_with_mqa(hidden_states).split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        qr, kr = self.rotate_queries_keys(qr, kr.unsqueeze(1), position_embeddings)
        kv = self.kv_a_layernorm(kv).unsqueeze(1)
        if cache is not None:
            kv, kr = cache.update(kv, kr, self.layer_idx)
        key, value = self.expand_kv(kv, kr)
        query = torch.cat((q, qr), -1)
        if hasattr(self, "indexer"):
            attention_mask = self.indexed_mask(hidden_states, latent_q, position_embeddings, attention_mask, cache)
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
        return self.o_proj(result.reshape(batch, length, -1) * gate.reshape(batch, length, -1).sigmoid()), weights


class AXK2TopkRouter(mla.DeepseekV3TopkRouter):
    def forward(self, hidden_states):
        if self.config.n_group is not None:
            return super().forward(hidden_states)
        logits = F.linear(hidden_states.flatten(0, 1).float(), self.weight.float())
        scores = logits.sigmoid()
        indices = (scores + self.e_score_correction_bias).topk(self.config.num_experts_per_tok, sorted=False).indices
        weights = scores.gather(-1, indices)
        if self.config.norm_topk_prob:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return logits, weights * self.config.routed_scaling_factor, indices


class AXK2MoE(mla.DeepseekV3MoE):
    experts_class = AXK2Experts
    router_class = AXK2TopkRouter
    mlp_class = AXK2MLP


class AXK2DecoderLayer(mla.DeepseekV3DecoderLayer):
    attention_class = AXK2Attention
    mlp_class = AXK2MLP
    moe_class = AXK2MoE
    norm_class = AXK2RMSNorm

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.input_layernorm = AXK2GatedRMSNorm(config)
        if config.mlp_layer_types[layer_idx] == "sparse":
            self.post_attention_layernorm = AXK2GatedRMSNorm(config)


class AXK2PreTrainedModel(mla.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "gate.weight"]

    config_class = AXK2Config
    _no_split_modules = ["AXK2DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": AXK2DecoderLayer,
        "attentions": AXK2Attention,
        "router_logits": OutputRecorder(AXK2TopkRouter, index=0),
    }


class AXK2Model(AXK2PreTrainedModel, indexed.DeepseekV32Model):
    layer_class = AXK2DecoderLayer
    rotary_class = AXK2RotaryEmbedding
    norm_class = AXK2RMSNorm


class AXK2ForCausalLM(AXK2PreTrainedModel, mla.DeepseekV3ForCausalLM):
    decoder_class = AXK2Model


class AXK2ForSequenceClassification(AXK2PreTrainedModel, mistral.MistralForSequenceClassification):
    decoder_class = AXK2Model


class AXK2ForTokenClassification(AXK2PreTrainedModel, mistral.MistralForTokenClassification):
    decoder_class = AXK2Model
