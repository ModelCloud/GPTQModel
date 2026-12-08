# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OPT decoder with learned positions and optional embedding projections."""

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults

from ..auto import NativePreTrainedModel
from .configuration_opt import OPTConfig


def eager_attention_forward(module, query, key, value, attention_mask=None, scaling=1.0, dropout=0.0, **kwargs):
    scores = (query @ key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
    context = F.dropout(weights, dropout, training=module.training) @ value
    return context.transpose(1, 2), weights


class OPTAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_causal = True
        width = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = width // self.num_heads
        for name in ("k_proj", "v_proj", "q_proj", "out_proj"):
            setattr(self, name, nn.Linear(width, width, bias=config.enable_bias))

    def forward(self, hidden_states, attention_mask, cache=None, **kwargs):
        def heads(projection):
            return projection(hidden_states).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

        query = heads(self.q_proj) * self.head_dim**-0.5
        key, value = heads(self.k_proj), heads(self.v_proj)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        dropout = self.config.attention_dropout if self.training else 0.0
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(self, query, key, value, attention_mask, scaling=1.0, dropout=dropout, **kwargs)
        return self.out_proj(context.reshape_as(hidden_states)), weights


class OPTDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = OPTAttention(config, layer_idx)
        self.activation_fn = ACT2FN[config.activation_function]
        self.do_layer_norm_before = config.do_layer_norm_before
        self.dropout = config.dropout
        width = config.hidden_size

        def norm():
            return nn.LayerNorm(width, elementwise_affine=config.layer_norm_elementwise_affine)

        self.self_attn_layer_norm = norm()
        self.fc1 = nn.Linear(width, config.ffn_dim, bias=config.enable_bias)
        self.fc2 = nn.Linear(config.ffn_dim, width, bias=config.enable_bias)
        self.final_layer_norm = norm()

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        before = self.do_layer_norm_before
        x = self.self_attn_layer_norm(hidden_states) if before else hidden_states
        x, weights = self.self_attn(x, attention_mask, cache, **kwargs)
        x = hidden_states + F.dropout(x, self.dropout, self.training)
        if not before:
            x = self.self_attn_layer_norm(x)
        residual = x
        x = self.final_layer_norm(x) if before else x
        x = self.fc2(self.activation_fn(self.fc1(x)))
        x = residual + F.dropout(x, self.dropout, self.training)
        return (x if before else self.final_layer_norm(x)), weights


class OPTPreTrainedModel(NativePreTrainedModel):
    config_class = OPTConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["OPTDecoderLayer"]


class OPTLearnedPositionalEmbedding(nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__(num_embeddings + 2, embedding_dim)

    def forward(self, attention_mask, past_key_values_length=0, position_ids=None):
        if position_ids is None:
            mask = attention_mask.long()
            position_ids = (mask.cumsum(-1) * mask - 1)[:, past_key_values_length:]
        return super().forward(position_ids + 2)


class OPTDecoder(OPTPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        width, embed = config.hidden_size, config.word_embed_proj_dim
        self.embed_tokens = nn.Embedding(config.vocab_size, embed, config.pad_token_id)
        self.embed_positions = OPTLearnedPositionalEmbedding(config.max_position_embeddings, width)
        self.project_out = nn.Linear(width, embed, bias=False) if embed != width else None
        self.project_in = nn.Linear(embed, width, bias=False) if embed != width else None
        self.final_layer_norm = None
        if config.do_layer_norm_before and not config._remove_final_layer_norm:
            self.final_layer_norm = nn.LayerNorm(width, elementwise_affine=config.layer_norm_elementwise_affine)
        self.layers = nn.ModuleList(OPTDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @merge_with_config_defaults
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        position_ids=None,
        output_hidden_states=None,
        output_attentions=None,
        **kwargs,
    ):
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError("Provide one input representation.")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        past = cache.get_seq_length() if cache is not None else 0
        batch, length = inputs_embeds.shape[:2]
        if attention_mask is None:
            attention_mask = torch.ones(batch, past + length, device=inputs_embeds.device, dtype=torch.long)
        positions = self.embed_positions(attention_mask, past, position_ids)
        mask = create_causal_mask(self.config, inputs_embeds, attention_mask, cache, position_ids)
        x = inputs_embeds if self.project_in is None else self.project_in(inputs_embeds)
        x = x + positions
        states, attentions = [], []
        for layer in self.layers:
            if output_hidden_states:
                states.append(x)
            if self.training and torch.rand(()) < self.config.layerdrop:
                continue
            x, weights = layer(x, mask, cache=cache, **kwargs)
            if output_attentions:
                attentions.append(weights)
        if self.final_layer_norm is not None:
            x = self.final_layer_norm(x)
        if self.project_out is not None:
            x = self.project_out(x)
        if output_hidden_states:
            states.append(x)
        return BaseModelOutputWithPast(
            last_hidden_state=x, cache=cache, hidden_states=tuple(states) or None, attentions=tuple(attentions) or None
        )


class OPTModel(OPTPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.decoder = OPTDecoder(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.decoder.embed_tokens

    def set_input_embeddings(self, value):
        self.decoder.embed_tokens = value

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        position_ids=None,
        **kwargs,
    ):
        return self.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            position_ids=position_ids,
            **kwargs,
        )


class OPTForCausalLM(OPTPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.decoder.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = OPTModel(config)
        self.lm_head = nn.Linear(config.word_embed_proj_dim, config.vocab_size, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        position_ids=None,
        logits_to_keep=0,
        **kwargs,
    ):
        out = self.model(input_ids, attention_mask, cache, inputs_embeds, use_cache, position_ids, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        loss = self.loss_function(logits, labels, self.config.vocab_size, **kwargs) if labels is not None else None
        return CausalLMOutputWithPast(
            loss=loss, logits=logits, cache=out.cache, hidden_states=out.hidden_states, attentions=out.attentions
        )


class OPTForSequenceClassification(GenericForSequenceClassification, OPTPreTrainedModel):
    def __init__(self, config):
        OPTPreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.model = OPTModel(config)
        self.score = nn.Linear(config.word_embed_proj_dim, config.num_labels, bias=False)
        self.post_init()


class OPTForQuestionAnswering(GenericForQuestionAnswering, OPTPreTrainedModel):
    def __init__(self, config):
        OPTPreTrainedModel.__init__(self, config)
        self.model = OPTModel(config)
        self.qa_outputs = nn.Linear(config.word_embed_proj_dim, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)


__all__ = [
    "OPTModel",
    "OPTPreTrainedModel",
    "OPTForCausalLM",
    "OPTForSequenceClassification",
    "OPTForQuestionAnswering",
]
