# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel import capabilities as caps
from gptqmodel_torch.attention import eager_masked_grouped_attn
from gptqmodel_torch.nn import apply_rotary_pos_emb

from ..model_entry import TypedModelBase
from ..modernbert_decoder import (
    ModernBertDecoderConfig,
    ModernBertDecoderLayer,
    ModernBertEmbeddings,
    ModernBertRotaryEmbedding,
    _norm,
)
from ..runtime import BaseModelOutput, can_return_tuple, capture_outputs
from .checkpoint import checkpoint_key


class ModernBertConfig(ModernBertDecoderConfig):
    model_type = "modernbert"
    use_cache: bool = False


class ModernBertAttn(nn.Module):
    is_causal = False
    kv_groups = 1

    def __init__(self, config, index):
        super().__init__()
        self.config = config
        self.layer_idx = index
        self.head_dim = config.head_dim
        self.scaling = config.head_dim ** -0.5
        self.fused_qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.attention_bias)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.local = config.layer_types[index] == "sliding_attention"

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        batch, length, width = hidden_states.shape
        qkv = self.fused_qkv(hidden_states).view(batch, length, 3, -1, self.head_dim)
        query, key, value = qkv.transpose(1, 3).unbind(2)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        # Select the window here so calibration replay uses each layer's own mask.
        if self.local:
            positions = torch.arange(length, device=query.device)
            outside = (positions[:, None] - positions).abs() > self.config.sliding_window
            attention_mask = attention_mask.masked_fill(outside, torch.finfo(query.dtype).min)
        kernel = self.config.attention_plan.kernel or eager_masked_grouped_attn
        output, weights = kernel(
            self, query, key, value, attention_mask, scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
        )
        return self.out(output.reshape(batch, length, width)), weights


class ModernBertLayer(ModernBertDecoderLayer):
    attn_class = ModernBertAttn


class ModernBertModel(TypedModelBase):
    config_class = ModernBertConfig
    attn_features = caps.SDPA
    input_modalities = ("text",)
    no_split_modules = ["ModernBertLayer"]
    _can_record_outputs = {"attentions": ModernBertAttn, "hidden_states": ModernBertLayer}
    _owns_checkpoint_key_normalization = True

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {checkpoint_key(k): v for k, v in state_dict.items()}

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = ModernBertEmbeddings(config)
        self.layers = nn.ModuleList(ModernBertLayer(config, i) for i in range(config.layers_hidden))
        self.final_norm = _norm(config)
        self.rotary_emb = ModernBertRotaryEmbedding(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    @can_return_tuple
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
                **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply input_ids or inputs_embeds.")
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        x = self.embeddings.drop(self.embeddings.norm(x))
        if position_ids is None:
            position_ids = torch.arange(x.size(1), device=x.device)[None]
        rotary = self.rotary_emb(x, position_ids)
        if attention_mask is None:
            attention_mask = x.new_ones(x.shape[:2])
        mask = x.new_zeros(x.size(0), 1, 1, x.size(1))
        mask.masked_fill_(attention_mask[:, None, None, :] == 0, torch.finfo(x.dtype).min)
        for layer in self.layers:
            x = layer(x, position_embeddings=rotary, attention_mask=mask)
        x = self.final_norm(x)
        return BaseModelOutput(last_hidden_state=x)
