# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite with alternating full and sliding-window attention."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from transformers.masking_utils import create_masks_for_generate

from ..granite.modeling_granite import (
    GraniteAttention, GraniteDecoderLayer, GraniteForCausalLM, GraniteMLP, GraniteModel,
    GranitePreTrainedModel, GraniteRMSNorm, GraniteRotaryEmbedding, apply_rotary_pos_emb, repeat_kv, rotate_half,
)
from .configuration_granite_swa import GraniteSWAConfig


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    groups = module.num_key_value_groups
    scores = (query @ repeat_kv(key, groups).transpose(-2, -1)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=module.training)
    context = weights @ repeat_kv(value, groups)
    # A learned sink contributes to the denominator and has a zero value vector.
    evidence = scores.float().logsumexp(dim=-1, keepdim=True)
    share = (evidence - module.sinks.view(1, -1, 1, 1)).sigmoid().to(context.dtype)
    return (context * share).transpose(1, 2).contiguous(), weights


class GraniteSWAAttention(GraniteAttention):
    eager_attention = staticmethod(eager_attention_forward)

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.sinks = nn.Parameter(torch.zeros(config.num_attention_heads))
        self.layer_type = config.layer_types[layer_idx]
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        return super().forward(hidden_states, position_embeddings, attention_mask, cache,
                               s_aux=self.sinks, sliding_window=self.sliding_window, **kwargs)


class GraniteSWARMSNorm(GraniteRMSNorm):
    pass


class GraniteSWAMLP(GraniteMLP):
    pass


class GraniteSWADecoderLayer(GraniteDecoderLayer):
    attention_class = GraniteSWAAttention
    mlp_class = GraniteSWAMLP
    norm_class = GraniteSWARMSNorm


class GraniteSWAPreTrainedModel(GranitePreTrainedModel):
    config_class = GraniteSWAConfig
    _supports_sdpa = False
    _no_split_modules = ["GraniteSWADecoderLayer"]
    _can_record_outputs = {"hidden_states": GraniteSWADecoderLayer, "attentions": GraniteSWAAttention}
    _compatible_flash_implementations = ["kernels-community/vllm-flash-attn3", "flash_attention_4",
                                         "kernels-community/aiter-flash-attn"]


class GraniteSWARotaryEmbedding(GraniteRotaryEmbedding):
    pass


class GraniteSWAModel(GraniteModel, GraniteSWAPreTrainedModel):
    config_class = GraniteSWAConfig
    decoder_class = GraniteSWADecoderLayer
    norm_class = GraniteSWARMSNorm
    rotary_class = GraniteSWARotaryEmbedding

    def __init__(self, config):
        super().__init__(config)
        self.rotary_embs = nn.ModuleList()
        self._theta_indices = {}
        for theta in sorted(set(config.layer_rope_theta) - {0}):
            layer_config = deepcopy(config)
            layer_config.rope_parameters["rope_theta"] = theta
            self._theta_indices[theta] = len(self.rotary_embs)
            self.rotary_embs.append(self.rotary_class(layer_config))

    def _layer_inputs(self, hidden, attention_mask, cache, position_ids):
        masks = attention_mask if isinstance(attention_mask, dict) else create_masks_for_generate(
            self.config, hidden, attention_mask, cache, position_ids
        )
        rotations = [rotary(hidden, position_ids) for rotary in self.rotary_embs]
        return [(masks[kind], rotations[self._theta_indices[theta]] if theta else None)
                for kind, theta in zip(self.config.layer_types, self.config.layer_rope_theta)]


class GraniteSWAForCausalLM(GraniteForCausalLM, GraniteSWAPreTrainedModel):
    config_class = GraniteSWAConfig
    model_class = GraniteSWAModel


__all__ = ["GraniteSWAForCausalLM", "GraniteSWAModel", "GraniteSWAPreTrainedModel"]
