# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT2 decoder and task heads implemented for GPTQModel."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask
from transformers.modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions, CausalLMOutputWithCrossAttentions
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.pytorch_utils import Conv1D
from transformers.utils import ModelOutput, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import repeat_kv as repeat_kv

from ..auto import NativePreTrainedModel
from .configuration_gpt2 import GPT2Config


def eager_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    groups = query.size(1) // key.size(1)
    if module.reorder_and_upcast_attn:
        with torch.autocast(device_type=query.device.type, enabled=False):
            scores = query.float() @ key.float().transpose(-1, -2)
    else:
        scores = query @ repeat_kv(key, groups).transpose(-1, -2)
    scores = scores * (module.scaling if scaling is None else scaling)
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = F.dropout(scores.softmax(dim=-1).to(value.dtype), dropout, module.training)
    return (weights @ repeat_kv(value, groups)).transpose(1, 2), weights


class GPT2Attention(nn.Module):
    def __init__(self, config, is_cross_attention=False, layer_idx=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_cross_attention = is_cross_attention
        self.embed_dim = config.hidden_size
        self.num_heads = config.attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.split_size = self.embed_dim
        self.is_causal = True
        self.scale_attn_weights = config.scale_attn_weights
        self.scaling = self.head_dim ** -0.5 if self.scale_attn_weights else 1.0
        self.scale_attn_by_inverse_layer_idx = config.scale_attn_by_inverse_layer_idx
        if self.scale_attn_by_inverse_layer_idx:
            self.scaling /= layer_idx + 1
        self.reorder_and_upcast_attn = config.reorder_and_upcast_attn
        self.fused_qkv = Conv1D(self.embed_dim * (2 if is_cross_attention else 3), self.embed_dim)
        if is_cross_attention:
            self.q = Conv1D(self.embed_dim, self.embed_dim)
        self.out = Conv1D(self.embed_dim, self.embed_dim)
        self.attn_dropout = nn.Dropout(config.attn_pdrop)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, hidden_states, cache=None, attention_mask=None, encoder_hidden_states=None,
                encoder_attention_mask=None, output_attentions=False, **kwargs):
        def heads(tensor):
            return tensor.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        cross = encoder_hidden_states is not None
        if cross:
            query = heads(self.q(hidden_states))
            attention_mask = encoder_attention_mask
            store = cache.cross_attention_cache if hasattr(cache, "cross_attention_cache") else None
            if store is not None and cache.is_updated.get(self.layer_idx, False):
                key, value = store.layers[self.layer_idx].keys, store.layers[self.layer_idx].values
            else:
                key, value = map(heads, self.fused_qkv(encoder_hidden_states).chunk(2, dim=-1))
                if store is not None:
                    key, value = store.update(key, value, self.layer_idx)
                    cache.is_updated[self.layer_idx] = True
        else:
            packed = self.fused_qkv(hidden_states)
            query, key, value = map(heads, packed.chunk(3, dim=-1))
            store = cache.self_attention_cache if hasattr(cache, "cross_attention_cache") else cache
            if store is not None:
                key, value = store.update(key, value, self.layer_idx)
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = backend(self, query, key, value, attention_mask, scaling=self.scaling,
                                   dropout=self.config.attn_pdrop if self.training else 0.0,
                                   is_causal=self.is_causal and not cross, **kwargs)
        context = context.reshape(*hidden_states.shape)
        return self.resid_dropout(self.out(context)), weights


class GPT2MLP(nn.Module):
    def __init__(self, intermediate_size, config):
        super().__init__()
        self.up = Conv1D(intermediate_size, config.hidden_size)
        self.down = Conv1D(config.hidden_size, intermediate_size)
        self.act = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, hidden_states):
        return self.dropout(self.down(self.act(self.up(hidden_states))))


class GPT2Block(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.self_attn = GPT2Attention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        if config.add_cross_attention:
            self.crossattention = GPT2Attention(config, is_cross_attention=True, layer_idx=layer_idx)
            self.ln_cross_attn = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mlp = GPT2MLP(config.n_inner or 4 * config.hidden_size, config)

    def forward(self, hidden_states, cache=None, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                use_cache=False, **kwargs):
        attended, _ = self.self_attn(self.input_layernorm(hidden_states), cache, attention_mask, **kwargs)
        hidden_states = hidden_states + attended
        if encoder_hidden_states is not None:
            cross, _ = self.crossattention(self.ln_cross_attn(hidden_states), cache, attention_mask,
                                            encoder_hidden_states, encoder_attention_mask, **kwargs)
            hidden_states = hidden_states + cross
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class GPT2PreTrainedModel(NativePreTrainedModel):
    config_class = GPT2Config
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = True
    _no_split_modules = ["GPT2Block"]
    _supports_flash_attn = True
    _can_compile_fullgraph = True

    _supports_sdpa = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": GPT2Block,
        "attentions": OutputRecorder(GPT2Attention, index=1, layer_name=".self_attn"),
        "cross_attentions": OutputRecorder(GPT2Attention, index=1, layer_name=".crossattention"),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (GPT2Attention, GPT2MLP)):
            residual = module.out if isinstance(module, GPT2Attention) else module.down
            nn.init.normal_(residual.weight, std=self.config.initializer_range / (2 * self.config.layers_hidden) ** 0.5)


class GPT2Model(GPT2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.vocab_size = config.vocab
        self.embed_dim = config.hidden_size
        self.token_embedding = nn.Embedding(self.vocab_size, self.embed_dim)
        self.wpe = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList(GPT2Block(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        cache=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        use_cache=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds.")
        if inputs_embeds is None:
            original_shape = input_ids.shape
            inputs_embeds = self.token_embedding(input_ids.reshape(-1, original_shape[-1]))
        else:
            original_shape = inputs_embeds.shape[:-1]
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
            if self.config.add_cross_attention:
                cache = EncoderDecoderCache(cache, DynamicCache(config=self.config))
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + offset).unsqueeze(0)
        mask = create_causal_mask(self.config, inputs_embeds, attention_mask, cache, position_ids)
        hidden = inputs_embeds + self.wpe(position_ids)
        if token_type_ids is not None:
            hidden = hidden + self.token_embedding(token_type_ids.reshape(-1, original_shape[-1]))
        hidden = self.drop(hidden)
        if encoder_hidden_states is not None:
            encoder_attention_mask = create_bidirectional_mask(self.config, hidden, encoder_attention_mask,
                                                                encoder_hidden_states=encoder_hidden_states)
        for layer in self.h:
            hidden = layer(hidden, cache=cache, attention_mask=mask, encoder_hidden_states=encoder_hidden_states,
                           encoder_attention_mask=encoder_attention_mask, use_cache=use_cache, **kwargs)
        last = self.final_layernorm(hidden).reshape(*original_shape, self.embed_dim)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=last, cache=cache)


class GPT2LMHeadModel(GPT2PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "transformer.token_embedding.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.transformer = GPT2Model(config)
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
        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=logits,
            cache=result.cache,
            hidden_states=result.hidden_states,
            attentions=result.attentions,
            cross_attentions=result.cross_attentions,
        )


class GPT2ForSequenceClassification(GenericForSequenceClassification, GPT2PreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        GPT2PreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = GPT2Model(config)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class GPT2ForQuestionAnswering(GenericForQuestionAnswering, GPT2PreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        GPT2PreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = GPT2Model(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.transformer.token_embedding

    def set_input_embeddings(self, value):
        self.transformer.token_embedding = value


class GPT2ForTokenClassification(GenericForTokenClassification, GPT2PreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        GPT2PreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = GPT2Model(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @property
    def score(self):
        return self.classifier


@dataclass
class GPT2DoubleHeadsModelOutput(ModelOutput):
    loss: torch.Tensor | None = None
    mc_loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    mc_logits: torch.Tensor | None = None
    cache: object | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None


class GPT2SequenceSummary(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.summary_type = config.summary_type
        width = config.labels if config.summary_proj_to_labels and config.labels > 0 else config.hidden_size
        self.summary = nn.Linear(config.hidden_size, width) if config.summary_use_proj else nn.Identity()
        self.activation = ACT2FN[config.summary_activation] if config.summary_activation else nn.Identity()
        self.first_dropout = nn.Dropout(config.summary_first_dropout) if config.summary_first_dropout else nn.Identity()
        p = config.summary_last_dropout
        self.last_dropout = nn.Dropout(p) if p else nn.Identity()

    def forward(self, hidden_states, cls_index=None):
        if self.summary_type == "mean":
            pooled = hidden_states.mean(dim=-2)
        elif self.summary_type == "first":
            pooled = hidden_states[..., 0, :]
        elif self.summary_type == "last" or cls_index is None:
            pooled = hidden_states[..., -1, :]
        else:
            indices = cls_index[..., None, None].expand(*cls_index.shape, 1, hidden_states.size(-1))
            pooled = hidden_states.gather(-2, indices).squeeze(-2)
        return self.last_dropout(self.activation(self.summary(self.first_dropout(pooled))))


class GPT2DoubleHeadsModel(GPT2PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "transformer.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        config.labels = 1
        self.transformer = GPT2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.multiple_choice_head = GPT2SequenceSummary(config)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, cache=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, mc_token_ids=None, labels=None, mc_labels=None, use_cache=None, **kwargs):
        result = self.transformer(input_ids=input_ids, cache=cache, attention_mask=attention_mask,
                                  token_type_ids=token_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds,
                                  use_cache=use_cache, **kwargs)
        logits = self.lm_head(result.last_hidden_state)
        choices = self.multiple_choice_head(result.last_hidden_state, mc_token_ids).squeeze(-1)
        loss = None if labels is None else F.cross_entropy(logits[..., :-1, :].reshape(-1, logits.size(-1)), labels[..., 1:].reshape(-1))
        mc_loss = None if mc_labels is None else F.cross_entropy(choices.reshape(-1, choices.size(-1)), mc_labels.reshape(-1))
        return GPT2DoubleHeadsModelOutput(loss, mc_loss, logits, choices, result.cache, result.hidden_states, result.attentions)


__all__ = [
    "GPT2ForTokenClassification",
    "GPT2DoubleHeadsModel",
    "GPT2LMHeadModel",
    "GPT2Model",
    "GPT2PreTrainedModel",
    "GPT2ForQuestionAnswering",
    "GPT2ForSequenceClassification",
]
