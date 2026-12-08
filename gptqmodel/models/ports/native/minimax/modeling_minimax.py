# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniMax hybrid softmax and decayed linear attention decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ..llama.modeling_llama import (
    LlamaRMSNorm as MiniMaxRMSNorm,
    LlamaRotaryEmbedding as MiniMaxRotaryEmbedding,
    eager_attention_forward,
)
from ..mistral.modeling_mistral import MistralAttention
from ..mixtral.modeling_mixtral import (
    MixtralForCausalLM,
    MixtralForSequenceClassification,
    MixtralForTokenClassification,
    MixtralForQuestionAnswering,
    MixtralModel,
    MixtralPreTrainedModel,
    MixtralSparseMoeBlock,
    MixtralTopKRouter,
)
from .configuration_minimax import MiniMaxConfig


class MiniMaxCache(DynamicCache):
    def __init__(self):
        super().__init__()
        self.linear_cache = []

    def set_linear_cache(self, layer_idx, linear_cache):
        while len(self.linear_cache) <= layer_idx:
            self.linear_cache.append([])
        self.linear_cache[layer_idx] = linear_cache

    def get_linear_cache(self, layer_idx):
        return self.linear_cache[layer_idx] if layer_idx < len(self.linear_cache) else None

    def __len__(self):
        return max(super().__len__(), len(self.linear_cache))

    def batch_repeat_interleave(self, repeats):
        super().batch_repeat_interleave(repeats)
        self.linear_cache = [x.repeat_interleave(repeats, 0) if torch.is_tensor(x) else x for x in self.linear_cache]

    def batch_select_indices(self, indices):
        super().batch_select_indices(indices)
        self.linear_cache = [
            x.index_select(0, indices.to(x.device)) if torch.is_tensor(x) else x for x in self.linear_cache
        ]

    def crop(self, tokens_to_remove):
        raise ValueError("A recurrent attention state cannot be truncated")


class MiniMaxAttention(MistralAttention):
    pass


class MiniMaxLightningAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_attention_heads = config.num_attention_heads
        self.num_hidden_layers = config.num_hidden_layers
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.block_size = config.block_size
        self.layer_type = "linear_attention"
        width = self.num_attention_heads * self.head_dim
        self.act_fn = ACT2FN[config.hidden_act]
        self.norm = MiniMaxRMSNorm(width)
        self.qkv_proj = nn.Linear(config.hidden_size, width * 3, bias=False)
        self.out_proj = nn.Linear(width, config.hidden_size, bias=False)
        self.output_gate = nn.Linear(config.hidden_size, width, bias=False)
        slope = self.get_slope_rate()
        self.register_buffer("slope_rate", slope)
        for name, value in zip(("query_decay", "key_decay", "diagonal_decay"), self.decay_factors(slope)):
            self.register_buffer(name, value)

    def get_slope_rate(self, device=None):
        heads = self.num_attention_heads
        base = 2 ** math.floor(math.log2(heads))

        def powers(n, seq):
            return (2 ** (-8 / n)) ** seq

        rates = powers(base, torch.arange(1, base + 1, device=device).float())
        if heads > base:
            rates = torch.cat((rates, powers(2 * base, torch.arange(1, 2 * (heads - base), 2, device=device).float())))
        return rates[:, None, None] * (1 - self.layer_idx / (self.num_hidden_layers - 1 + 1e-5) + 1e-5)

    def decay_factors(self, slope_rate):
        times = torch.arange(self.block_size, device=slope_rate.device)
        query = (-(times + 1)[:, None] * slope_rate).exp()
        key = (-(self.block_size - 1 - times)[:, None] * slope_rate).exp()
        diagonal = (-(times[:, None] - times) * slope_rate).exp().tril()[None]
        return query, key, diagonal

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, seq, _ = hidden_states.shape
        packed = self.act_fn(self.qkv_proj(hidden_states)).reshape(
            batch, seq, self.num_attention_heads, 3 * self.head_dim
        )
        q, k, v = packed.transpose(1, 2).chunk(3, dim=-1)
        q, k, v = q.float(), k.float(), v.float()
        if attention_mask is not None and attention_mask.ndim == 2:
            valid = attention_mask[:, -seq:][:, None, :, None].to(v)
            q = q * valid
            v = v * valid
        memory = cache.get_linear_cache(self.layer_idx) if cache is not None else None
        if not torch.is_tensor(memory):
            memory = q.new_zeros(batch, self.num_attention_heads, self.head_dim, self.head_dim)
        if seq == 1:
            memory = memory * (-self.slope_rate).exp() + k.transpose(-1, -2) @ v
            result = q @ memory
        else:
            chunks = []
            for start in range(0, seq, self.block_size):
                end = min(start + self.block_size, seq)
                size = end - start
                query, key, value = q[:, :, start:end], k[:, :, start:end], v[:, :, start:end]
                diag = self.diagonal_decay[:, :, :size, :size]
                local = ((query @ key.transpose(-1, -2)) * diag) @ value
                carry = (query * self.query_decay[:, :size]) @ memory
                chunks.append(local + carry)
                decay = self.key_decay[:, -size:]
                memory = memory * (-size * self.slope_rate).exp() + (key * decay).transpose(-2, -1) @ value
            result = torch.cat(chunks, dim=2)
        if cache is not None:
            cache.set_linear_cache(self.layer_idx, memory)
        result = self.norm(result.transpose(1, 2).reshape(batch, seq, -1).to(hidden_states.dtype))
        return self.out_proj(result * self.output_gate(hidden_states).sigmoid()), memory


class MiniMaxDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.block_type = config.layer_types[layer_idx]
        linear = self.block_type == "linear_attention"
        self.self_attn = (MiniMaxLightningAttention if linear else MiniMaxAttention)(config, layer_idx)
        self.input_layernorm = MiniMaxRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = MiniMaxRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MixtralSparseMoeBlock(config)
        self.attn_alpha_factor = config.linear_attn_alpha_factor if linear else config.full_attn_alpha_factor
        self.attn_beta_factor = config.linear_attn_beta_factor if linear else config.full_attn_beta_factor
        self.mlp_alpha_factor = config.mlp_alpha_factor
        self.mlp_beta_factor = config.mlp_beta_factor

    def forward(
        self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs
    ):
        normed = self.input_layernorm(hidden_states)
        delta, _ = self.self_attn(
            normed, position_embeddings=position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs
        )
        state = normed * self.attn_alpha_factor + delta * self.attn_beta_factor
        state = self.post_attention_layernorm(state)
        return state * self.mlp_alpha_factor + self.mlp(state) * self.mlp_beta_factor


class MiniMaxPreTrainedModel(MixtralPreTrainedModel):
    config_class = MiniMaxConfig

    @classmethod
    def _can_set_attn_implementation(cls):
        return True

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, MiniMaxLightningAttention):
            slope = module.get_slope_rate(module.slope_rate.device)
            module.slope_rate.copy_(slope)
            for name, value in zip(("query_decay", "key_decay", "diagonal_decay"), module.decay_factors(slope)):
                getattr(module, name).copy_(value)

    _can_record_outputs = {
        "hidden_states": MiniMaxDecoderLayer,
        "attentions": [MiniMaxAttention, MiniMaxLightningAttention],
        "router_logits": OutputRecorder(MixtralTopKRouter, index=0, layer_name="mlp.gate"),
    }


class MiniMaxModel(MiniMaxPreTrainedModel, MixtralModel):
    layer_class = MiniMaxDecoderLayer
    rotary_class = MiniMaxRotaryEmbedding

    @deprecate_kwarg("past_key_values", "5.40", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply tokens or embeddings")
        state = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = MiniMaxCache()
        if position_ids is None:
            seen = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(seen, seen + state.size(1), device=state.device)[None]
        angles = self.rotary_emb(state, position_ids)
        full_mask = create_causal_mask(self.config, state, attention_mask, cache, position_ids)
        for layer in self.layers:
            mask = full_mask if layer.block_type == "full_attention" else attention_mask
            state = layer(
                state,
                position_embeddings=angles,
                attention_mask=mask,
                cache=cache,
                use_cache=use_cache,
                position_ids=position_ids,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(state), cache=cache)


class MiniMaxForCausalLM(MiniMaxPreTrainedModel, MixtralForCausalLM):
    decoder_class = MiniMaxModel
    forward = deprecate_kwarg("past_key_values", "5.40", new_name="cache")(MixtralForCausalLM.forward)

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False


class MiniMaxForSequenceClassification(MiniMaxPreTrainedModel, MixtralForSequenceClassification):
    decoder_class = MiniMaxModel


class MiniMaxForTokenClassification(MiniMaxPreTrainedModel, MixtralForTokenClassification):
    decoder_class = MiniMaxModel


class MiniMaxForQuestionAnswering(MiniMaxPreTrainedModel, MixtralForQuestionAnswering):
    decoder_class = MiniMaxModel


__all__ = [
    "MiniMaxPreTrainedModel",
    "MiniMaxModel",
    "MiniMaxForCausalLM",
    "MiniMaxForSequenceClassification",
    "MiniMaxForTokenClassification",
    "MiniMaxForQuestionAnswering",
]
