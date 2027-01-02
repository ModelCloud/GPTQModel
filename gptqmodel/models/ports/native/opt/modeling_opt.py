# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OPT decoder with learned positions and optional embedding projections."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GradientCheckpointingLayer,
    can_return_tuple,
    create_causal_mask,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..auto import NativeModelBase
from .configuration_opt import OPTConfig


def eager_attn_forward(module, query, key, value, attention_mask=None, scaling=1.0, dropout=0.0, **kwargs):
    scores = (query @ key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
    context = F.dropout(weights, dropout, training=module.training) @ value
    return context.transpose(1, 2), weights


class OPTAttn(nn.Module):
    def __init__(self, config, layer_idx, pre_scale_query=True):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_causal = True
        self.pre_scale_query = pre_scale_query
        width = config.hidden_size
        self.attn_heads = config.attn_heads
        self.head_dim = width // self.attn_heads
        self.scaling = self.head_dim**-0.5
        for name in ("k", "v", "q", "out"):
            setattr(self, name, nn.Linear(width, width, bias=config.enable_bias))

    def forward(self, hidden_states, attention_mask, cache=None, **kwargs):
        def heads(projection):
            return projection(hidden_states).unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

        query = heads(self.q)
        if self.pre_scale_query:
            query = query * self.scaling
            scaling = 1.0
        else:
            scaling = self.scaling
        key, value = heads(self.k), heads(self.v)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        dropout = self.config.attention_dropout if self.training else 0.0
        attn = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attn(
            self, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs
        )
        return self.out(context.reshape_as(hidden_states)), weights


class OPTDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = OPTAttn(config, layer_idx)
        self.activation_fn = ACT2FN[config.activation_function]
        self.do_layer_norm_before = config.do_layer_norm_before
        self.dropout = config.dropout
        width = config.hidden_size

        def norm():
            return nn.LayerNorm(width, elementwise_affine=config.layer_norm_elementwise_affine)

        self.self_attn_layer_norm = norm()
        self.up = nn.Linear(width, config.ffn_dim, bias=config.enable_bias)
        self.down = nn.Linear(config.ffn_dim, width, bias=config.enable_bias)
        self.final_layernorm = norm()

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        before = self.do_layer_norm_before
        x = self.self_attn_layer_norm(hidden_states) if before else hidden_states
        x, weights = self.self_attn(x, attention_mask, cache, **kwargs)
        x = hidden_states + F.dropout(x, self.dropout, self.training)
        if not before:
            x = self.self_attn_layer_norm(x)
        residual = x
        x = self.final_layernorm(x) if before else x
        x = self.down(self.activation_fn(self.up(x)))
        x = residual + F.dropout(x, self.dropout, self.training)
        return (x if before else self.final_layernorm(x)), weights


class OPTModelBase(NativeModelBase):
    config_class = OPTConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    attn_features = SDPA
    no_split_modules = ["OPTDecoderLayer"]


class OPTLearnedPositionalEmbedding(nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__(num_embeddings + 2, embedding_dim)

    def forward(self, attention_mask, cache_length=0, position_ids=None):
        if position_ids is None:
            mask = attention_mask.long()
            position_ids = (mask.cumsum(-1) * mask - 1)[:, cache_length:]
        return super().forward(position_ids + 2)


class OPTDecoder(OPTModelBase):
    def __init__(self, config):
        super().__init__(config)
        width, embed = config.hidden_size, config.word_embed_proj_dim
        self.token_embedding = nn.Embedding(config.vocab, embed, config.pad_token_id)
        self.embed_positions = OPTLearnedPositionalEmbedding(config.max_position_embeddings, width)
        self.project_out = nn.Linear(width, embed, bias=False) if embed != width else None
        self.project_in = nn.Linear(embed, width, bias=False) if embed != width else None
        self.final_layernorm = None
        if config.do_layer_norm_before and not config._remove_final_layer_norm:
            self.final_layernorm = nn.LayerNorm(width, elementwise_affine=config.layer_norm_elementwise_affine)
        self.layers = nn.ModuleList(OPTDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.gradient_checkpointing = False
        self.post_init()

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
            inputs_embeds = self.token_embedding(input_ids)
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
        if self.final_layernorm is not None:
            x = self.final_layernorm(x)
        if self.project_out is not None:
            x = self.project_out(x)
        if output_hidden_states:
            states.append(x)
        return BaseModelOutputWithPast(
            last_hidden_state=x, cache=cache, hidden_states=tuple(states) or None, attentions=tuple(attentions) or None
        )


class OPTModel(OPTModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.decoder = OPTDecoder(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.decoder.token_embedding

    def set_input_embeddings(self, value):
        self.decoder.token_embedding = value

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


class OPTForCausalLM(OPTModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.decoder.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = OPTModel(config)
        self.lm_head = nn.Linear(config.word_embed_proj_dim, config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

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
        loss = self.loss_function(logits, labels, self.config.vocab, **kwargs) if labels is not None else None
        return CausalLMOutputWithPast(
            loss=loss, logits=logits, cache=out.cache, hidden_states=out.hidden_states, attentions=out.attentions
        )


class OPTForSequenceClassification(GenericForSequenceClassification, OPTModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        OPTModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = OPTModel(config)
        self.score = nn.Linear(config.word_embed_proj_dim, config.labels, bias=False)
        self.post_init()


class OPTForQuestionAnswering(GenericForQuestionAnswering, OPTModelBase):
    objective = Objective.QUESTION_ANSWERING
    def __init__(self, config):
        OPTModelBase.__init__(self, config)
        self.model = OPTModel(config)
        self.qa_outputs = nn.Linear(config.word_embed_proj_dim, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)


__all__ = [
    "OPTModel",
    "OPTModelBase",
    "OPTForCausalLM",
    "OPTForSequenceClassification",
    "OPTForQuestionAnswering",
]
