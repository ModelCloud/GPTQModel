# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn
from transformers.cache_utils import EncoderDecoderCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from ..native.roberta.modeling_roberta import RobertaSelfAttention, eager_attention_forward


def sinusoidal_positions(config):
    width = config.hidden_size // config.num_attention_heads
    inverse = 10000.0 ** (-torch.arange(0, width, 2, dtype=torch.float) / width)
    angles = torch.outer(torch.arange(config.max_position_embeddings, dtype=torch.float), inverse)
    result = nn.Embedding.from_pretrained(
        torch.cat((angles.sin(), angles.cos()), dim=-1).to(torch.get_default_dtype())
    )
    result._is_hf_initialized = True
    return result


def _rotate(value, sine, cosine):
    pairs = value.unflatten(-1, (-1, 2))
    swapped = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return value * cosine + swapped * sine


class RotaryAttention(RobertaSelfAttention):
    def __init__(self, config, layer_index):
        super().__init__(config, is_causal=True, layer_idx=layer_index)
        self.rotary_value = config.rotary_value

    def forward(self, hidden_states, attention_mask=None, cache=None, rotary_angles=None, **kwargs):
        shape = (*hidden_states.shape[:2], self.num_attention_heads, self.attention_head_size)
        query = self.query(hidden_states).view(shape).transpose(1, 2)
        key = self.key(hidden_states).view(shape).transpose(1, 2)
        value = self.value(hidden_states).view(shape).transpose(1, 2)
        sine, cosine = (v[:, None].repeat_interleave(2, dim=-1) for v in rotary_angles.chunk(2, dim=-1))
        query = _rotate(query, sine, cosine)
        key = _rotate(key, sine, cosine)
        if self.rotary_value:
            value = _rotate(value, sine, cosine)
        if cache is not None:
            kv = cache.self_attention_cache if isinstance(cache, EncoderDecoderCache) else cache
            key, value = kv.update(key, value, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        attended, weights = attention(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.dropout.p if self.training else 0.0,
        )
        return attended.reshape_as(hidden_states), weights
