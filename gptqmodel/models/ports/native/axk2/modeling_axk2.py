# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AXK2 checkpoint decoder implemented for GPT-QModel."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.attention import split_gated_query
from gptqmodel_torch.axk2 import _AXK2GatedNorm, _AXK2GateMLP
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.mla import scaled_index_scores
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import OutputRecorder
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


class AXK2GateMLP(_AXK2GateMLP):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.gated_norm_rank)


class AXK2GatedRMSNorm(_AXK2GatedNorm):
    norm_class = AXK2RMSNorm

    def __init__(self, config):
        super().__init__(config.hidden_size, config.gated_norm_rank, config.rms_norm_eps, mlp=AXK2GateMLP(config))


class AXK2Indexer(indexed.DeepseekV32Indexer):
    def combine_scores(self, dot, weights):
        return scaled_index_scores(dot, weights, self.head_dim)


class AXK2Attn(indexed.DeepseekV32Attn):
    norm_class = AXK2RMSNorm

    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.attn_heads = config.attn_heads
        self.kv_groups = 1
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.q_lora_rank = config.q_lora_rank
        self.value_head_dim = config.v_head_dim
        self.is_causal = True
        self.scaling = mla.yarn_apply_mscale(config.rope_parameters, self.qk_head_dim**-0.5)
        query_width = self.attn_heads * self.qk_head_dim
        self.q_a_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=config.attention_bias)
        self.q_a_layernorm = self.norm_class(self.q_lora_rank, config.rms_norm_eps)
        self.q_gate_proj = nn.Linear(2 * self.q_lora_rank, query_width + self.attn_heads * self.value_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=config.attention_bias
        )
        self.kv_a_layernorm = self.norm_class(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.attn_heads * (self.qk_nope_head_dim + self.value_head_dim), bias=False
        )
        self.out = nn.Linear(self.attn_heads * self.value_head_dim, config.hidden_size, bias=config.attention_bias)

        self.indexer = AXK2Indexer(config, layer_idx)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        raw = self.q_a_proj(hidden_states)
        latent_q = self.q_a_layernorm(raw)
        packed = self.q_gate_proj(torch.cat((latent_q, raw), -1))
        query, gate = split_gated_query(packed, self.qk_head_dim, self.value_head_dim)
        q, qr = query.transpose(1, 2).split((self.qk_nope_head_dim, self.qk_rope_head_dim), -1)
        kv, kr = self.kv_a_proj_with_mqa(hidden_states).split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        qr, kr = self.rotate_queries_keys(qr, kr.unsqueeze(1), position_embeddings)
        kv = self.kv_a_layernorm(kv).unsqueeze(1)
        if cache is not None:
            kv, kr = cache.update(kv, kr, self.layer_idx)
        key, value = self.expand_kv(kv, kr)
        query = torch.cat((q, qr), -1)
        if self.has_indexer:
            attention_mask = self.indexed_mask(hidden_states, latent_q, position_embeddings, attention_mask, cache)
        attend = self.config.attention_plan.kernel or mla.eager_attn_forward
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
        return self.out(result.reshape(batch, length, -1) * gate.reshape(batch, length, -1).sigmoid()), weights


class AXK2TopkRouter(mla.DeepseekV3TopkRouter):
    inactive_router_score = 0

    def forward(self, hidden_states):
        if self.config.n_group is not None:
            return super().forward(hidden_states)
        logits = F.linear(hidden_states.flatten(0, 1).float(), self.weight.float())
        scores = logits.sigmoid()
        indices = (scores + self.e_score_correction_bias).topk(self.config.experts_per_token, sorted=False).indices
        weights = scores.gather(-1, indices)
        if self.config.norm_topk_prob:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return logits, weights * self.config.routed_scaling_factor, indices


class AXK2MoE(mla.DeepseekV3MoE):
    experts_class = AXK2Experts
    router_class = AXK2TopkRouter
    mlp_class = AXK2MLP


class AXK2DecoderLayer(mla.DeepseekV3DecoderLayer):
    attn_class = AXK2Attn
    mlp_class = AXK2MLP
    moe_class = AXK2MoE
    norm_class = AXK2RMSNorm

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.input_layernorm = AXK2GatedRMSNorm(config)
        if config.mlp_layer_types[layer_idx] == "sparse":
            self.post_attn_layernorm = AXK2GatedRMSNorm(config)


class AXK2ModelBase(mla.DeepseekV3ModelBase):
    strict_fp32_patterns = ["e_score_correction_bias", "router.weight"]
    fp32_patterns = ["indexer.weights_proj"]

    config_class = AXK2Config
    no_split_modules = ["AXK2DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": AXK2DecoderLayer,
        "attentions": AXK2Attn,
        "router_logits": OutputRecorder(AXK2TopkRouter, index=0),
    }


class AXK2Model(AXK2ModelBase, indexed.DeepseekV32Model):
    layer_class = AXK2DecoderLayer
    rotary_class = AXK2RotaryEmbedding
    norm_class = AXK2RMSNorm


class AXK2ForCausalLM(AXK2ModelBase, mla.DeepseekV3ForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = AXK2Model


class AXK2ForSequenceClassification(AXK2ModelBase, mistral.MistralForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    decoder_class = AXK2Model


class AXK2ForTokenClassification(AXK2ModelBase, mistral.MistralForTokenClassification):
    objective = Objective.TOKEN_CLASSIFICATION
    decoder_class = AXK2Model
