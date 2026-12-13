# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTNeo decoder and task heads implemented for GPTQModel."""

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from ...runtime import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
)
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults

from gptqmodel_torch.activations import ACT2FN

from ...runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    GradientCheckpointingLayer,
    slice_logits_to_keep,
)
from ..auto import NativePreTrainedModel
from .configuration_gpt_neo import GPTNeoConfig


class GPTNeoSelfAttention(nn.Module):
    def __init__(self, config, attention_type, layer_id=None):
        super().__init__()
        self.config = config
        self.attention_type = attention_type
        self.is_causal = True
        self.layer_id = layer_id
        self.embed_dim = config.hidden_size
        self.num_heads = config.attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.attn_dropout = nn.Dropout(config.attention_dropout)
        self.resid_dropout = nn.Dropout(config.resid_dropout)
        self.k = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.v = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.q = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.out = nn.Linear(self.embed_dim, self.embed_dim)

    def _split_heads(self, tensor, num_heads, attn_head_size):
        return tensor.unflatten(-1, (num_heads, attn_head_size)).transpose(1, 2)

    def _merge_heads(self, tensor, num_heads, attn_head_size):
        return tensor.transpose(1, 2).reshape(*tensor.shape[:1], tensor.size(2), num_heads * attn_head_size)

    def _attn(self, query, key, value, attention_mask, query_offset, key_offset):
        scores = query.float() @ key.float().transpose(-1, -2)
        query_positions = torch.arange(query.size(-2), device=query.device) + query_offset
        key_positions = torch.arange(key.size(-2), device=key.device) + key_offset
        distance = query_positions[:, None] - key_positions
        visible = distance >= 0
        if self.attention_type == "local":
            visible = visible & (distance < self.config.window_size)
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                visible = visible & attention_mask
            else:
                visible = visible & (attention_mask > torch.finfo(attention_mask.dtype).min)
                scores = scores + attention_mask
        scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
        weights = self.attn_dropout(scores.softmax(dim=-1).to(value.dtype))
        return weights @ value, weights

    def forward(self, hidden_states, attention_mask=None, layer_past=None, use_cache=False, output_attentions=False, **kwargs):
        def project(layer):
            return self._split_heads(layer(hidden_states), self.num_heads, self.head_dim)
        query, key, value = project(self.q), project(self.k), project(self.v)
        query_offset = key_offset = 0
        if layer_past is not None:
            # The static cache updates its offset tensor in place.
            query_offset = layer_past.get_query_offset(self.layer_id) + 0
            _, key_offset = layer_past.get_mask_sizes(query.size(-2), self.layer_id)
            key, value = layer_past.update(key, value, self.layer_id)
        context, weights = self._attn(query, key, value, attention_mask, query_offset, key_offset)
        merged = self._merge_heads(context, self.num_heads, self.head_dim)
        return self.resid_dropout(self.out(merged)), weights


class GPTNeoFlashAttention2(GPTNeoSelfAttention):
    def _attn(self, query, key, value, attention_mask, query_offset, key_offset):
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, None)
        window = self.config.window_size if self.attention_type == "local" else None
        context, weights = backend(self, query, key, value, attention_mask, scaling=1.0,
                                   dropout=self.attn_dropout.p if self.training else 0.0, sliding_window=window)
        return context.transpose(1, 2), weights


GPT_NEO_ATTENTION_CLASSES = {"eager": GPTNeoSelfAttention, "flash_attention_2": GPTNeoFlashAttention2}


class GPTNeoAttention(nn.Module):
    def __init__(self, config, layer_id=0):
        super().__init__()
        self.layer_id = layer_id
        self.attention_type = config.attention_layers[layer_id]
        attention = GPT_NEO_ATTENTION_CLASSES[config._attn_implementation or "eager"]
        self.attention = attention(config, self.attention_type, layer_id)

    def forward(self, hidden_states, layer_past=None, attention_mask=None, use_cache=False, output_attentions=False, **kwargs):
        return self.attention(hidden_states, attention_mask, layer_past, use_cache, output_attentions, **kwargs)


class GPTNeoMLP(nn.Module):
    def __init__(self, intermediate_size, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, intermediate_size)
        self.down = nn.Linear(intermediate_size, config.hidden_size)
        self.act = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.resid_dropout)

    def forward(self, hidden_states):
        return self.dropout(self.down(self.act(self.up(hidden_states))))


class GPTNeoBlock(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.self_attn = GPTNeoAttention(config, layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mlp = GPTNeoMLP(config.intermediate_size or 4 * config.hidden_size, config)

    def forward(self, hidden_states, layer_past=None, attention_mask=None, use_cache=False, output_attentions=False, **kwargs):
        attended, weights = self.self_attn(self.input_layernorm(hidden_states), layer_past, attention_mask, use_cache, output_attentions, **kwargs)
        hidden_states = hidden_states + attended
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states)), weights


class GPTNeoPreTrainedModel(NativePreTrainedModel):
    @classmethod
    def _can_set_attn_implementation(cls):
        # GPT-Neo chooses the attention module when constructing each layer.
        return False

    config_class = GPTNeoConfig
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = True
    _no_split_modules = ["GPTNeoBlock"]
    _supports_flash_attn = True
    _can_compile_fullgraph = True


class GPTNeoModel(GPTNeoPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.vocab_size = config.vocab
        self.embed_dim = config.hidden_size
        self.token_embedding = nn.Embedding(self.vocab_size, self.embed_dim)
        self.wpe = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.drop = nn.Dropout(config.embed_dropout)
        self.h = nn.ModuleList(GPTNeoBlock(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @merge_with_config_defaults
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        cache=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds.")
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + offset).unsqueeze(0)
        mask = create_causal_mask(self.config, inputs_embeds, attention_mask, cache, position_ids)
        hidden = inputs_embeds + self.wpe(position_ids)
        if token_type_ids is not None:
            hidden = hidden + self.token_embedding(token_type_ids)
        hidden = self.drop(hidden)
        states = [] if output_hidden_states else None
        attentions = [] if output_attentions else None
        for layer in self.h:
            if states is not None:
                states.append(hidden)
            hidden, weights = layer(hidden, layer_past=cache, attention_mask=mask, use_cache=use_cache,
                                    output_attentions=output_attentions, **kwargs)
            if attentions is not None:
                attentions.append(weights)
        hidden = self.final_layernorm(hidden)
        if states is not None:
            states.append(hidden)
        return BaseModelOutputWithPast(last_hidden_state=hidden, cache=cache,
              hidden_states=tuple(states) if states is not None else None,
              attentions=tuple(attentions) if attentions is not None else None)


class GPTNeoForCausalLM(GPTNeoPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "transformer.token_embedding.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.transformer = GPTNeoModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        cache=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        result = self.transformer(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=result.cache,
            hidden_states=result.hidden_states,
            attentions=result.attentions,
        )


class GPTNeoForSequenceClassification(GenericForSequenceClassification, GPTNeoPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        GPTNeoPreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = GPTNeoModel(config)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class GPTNeoForQuestionAnswering(GenericForQuestionAnswering, GPTNeoPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        GPTNeoPreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = GPTNeoModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.transformer.token_embedding

    def set_input_embeddings(self, value):
        self.transformer.token_embedding = value


class GPTNeoForTokenClassification(GenericForTokenClassification, GPTNeoPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        GPTNeoPreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = GPTNeoModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout or 0.0)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @property
    def score(self):
        return self.classifier


__all__ = [
    "GPTNeoForTokenClassification",
    "GPTNeoForCausalLM",
    "GPTNeoModel",
    "GPTNeoPreTrainedModel",
    "GPTNeoForQuestionAnswering",
    "GPTNeoForSequenceClassification",
]
