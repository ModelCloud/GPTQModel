# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTBigCode decoder and task heads implemented for GPTQModel."""

from torch.nn import functional as F
from transformers.utils.output_capturing import capture_outputs, OutputRecorder
import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_bidirectional_mask
from transformers.modeling_layers import (
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions, CausalLMOutputWithCrossAttentions
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults

from ..auto import NativePreTrainedModel
from .configuration_gpt_bigcode import GPTBigCodeConfig


def repeat_kv(hidden_states, n_rep):
    return hidden_states.repeat_interleave(n_rep, dim=1) if n_rep != 1 else hidden_states


def eager_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    groups = query.size(1) // key.size(1)
    scores = query @ repeat_kv(key, groups).transpose(-1, -2)
    scores = scores * (module.scaling if scaling is None else scaling)
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = F.dropout(scores.softmax(dim=-1).to(value.dtype), dropout, module.training)
    return (weights @ repeat_kv(value, groups)).transpose(1, 2), weights


class GPTBigCodeAttention(nn.Module):
    def __init__(self, config, is_cross_attention=False, layer_idx=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_cross_attention = is_cross_attention
        self.embed_dim = config.hidden_size
        self.num_heads = config.n_head
        self.head_dim = self.embed_dim // self.num_heads
        self.split_size = self.embed_dim
        self.is_causal = True
        self.scale_attn_weights = config.scale_attn_weights
        self.scaling = self.head_dim ** -0.5 if self.scale_attn_weights else 1.0
        self.multi_query = config.multi_query
        self.kv_heads = 1 if config.multi_query else self.num_heads
        self.kv_dim = self.kv_heads * self.head_dim
        self.num_key_value_groups = self.num_heads // self.kv_heads
        self.attention_softmax_in_fp32 = config.attention_softmax_in_fp32
        self.scale_attention_softmax_in_fp32 = config.scale_attention_softmax_in_fp32
        self.attn_pdrop = self.attn_dropout = config.attn_pdrop
        self.c_attn = nn.Linear(self.embed_dim, 2 * self.kv_dim + (0 if is_cross_attention else self.embed_dim))
        if is_cross_attention:
            self.q_attn = nn.Linear(self.embed_dim, self.embed_dim)
        self.c_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, hidden_states, layer_past=None, attention_mask=None, encoder_hidden_states=None,
                encoder_attention_mask=None, output_attentions=False, **kwargs):
        def heads(tensor):
            return tensor.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        cache = layer_past
        cross = encoder_hidden_states is not None
        if cross:
            query = heads(self.q_attn(hidden_states))
            attention_mask = encoder_attention_mask
            store = cache.cross_attention_cache if isinstance(cache, EncoderDecoderCache) else None
            if store is not None and cache.is_updated.get(self.layer_idx, False):
                key, value = store.layers[self.layer_idx].keys, store.layers[self.layer_idx].values
            else:
                key, value = map(heads, self.c_attn(encoder_hidden_states).chunk(2, dim=-1))
                if store is not None:
                    key, value = store.update(key, value, self.layer_idx)
                    cache.is_updated[self.layer_idx] = True
        else:
            packed = self.c_attn(hidden_states)
            if self.multi_query:
                query, key, value = map(heads, packed.split([self.embed_dim, self.kv_dim, self.kv_dim], dim=-1))
            else:
                query, key, value = packed.unflatten(-1, (self.num_heads, 3 * self.head_dim)).transpose(1, 2).chunk(3, dim=-1)
            store = cache.self_attention_cache if isinstance(cache, EncoderDecoderCache) else cache
            if store is not None:
                key, value = store.update(key, value, self.layer_idx)
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = backend(self, query, key, value, attention_mask, scaling=self.scaling,
                                   dropout=self.config.attn_pdrop if self.training else 0.0,
                                   is_causal=self.is_causal and not cross, **kwargs)
        context = context.reshape(*hidden_states.shape)
        return self.resid_dropout(self.c_proj(context)), weights


class GPTBigCodeMLP(nn.Module):
    def __init__(self, intermediate_size, config):
        super().__init__()
        self.c_fc = nn.Linear(config.hidden_size, intermediate_size)
        self.c_proj = nn.Linear(intermediate_size, config.hidden_size)
        self.act = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, hidden_states):
        return self.dropout(self.c_proj(self.act(self.c_fc(hidden_states))))


class GPTBigCodeBlock(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.attn = GPTBigCodeAttention(config, layer_idx=layer_idx)
        self.ln_2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        if config.add_cross_attention:
            self.crossattention = GPTBigCodeAttention(config, is_cross_attention=True, layer_idx=layer_idx)
            self.ln_cross_attn = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mlp = GPTBigCodeMLP(config.n_inner or 4 * config.hidden_size, config)

    def forward(self, hidden_states, cache=None, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                use_cache=False, **kwargs):
        attended, _ = self.attn(self.ln_1(hidden_states), cache, attention_mask, **kwargs)
        hidden_states = hidden_states + attended
        if encoder_hidden_states is not None:
            cross, _ = self.crossattention(self.ln_cross_attn(hidden_states), cache, attention_mask,
                                            encoder_hidden_states, encoder_attention_mask, **kwargs)
            hidden_states = hidden_states + cross
        return hidden_states + self.mlp(self.ln_2(hidden_states))


class GPTBigCodePreTrainedModel(NativePreTrainedModel):
    config_class = GPTBigCodeConfig
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = True
    _no_split_modules = ["GPTBigCodeBlock"]
    _supports_flash_attn = True
    _can_compile_fullgraph = True

    _supports_sdpa = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": GPTBigCodeBlock,
        "attentions": OutputRecorder(GPTBigCodeAttention, index=1, layer_name=".attn"),
        "cross_attentions": OutputRecorder(GPTBigCodeAttention, index=1, layer_name=".crossattention"),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (GPTBigCodeAttention, GPTBigCodeMLP)):
            nn.init.normal_(module.c_proj.weight, std=self.config.initializer_range / (2 * self.config.n_layer) ** 0.5)
        if isinstance(module, GPTBigCodeModel):
            module.bias.copy_(torch.ones_like(module.bias).tril())


class GPTBigCodeModel(GPTBigCodePreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.multi_query = config.multi_query
        self.register_buffer("bias", torch.ones(config.n_positions, config.n_positions, dtype=torch.bool).tril(), persistent=False)
        self.embed_dim = config.hidden_size
        self.wte = nn.Embedding(self.vocab_size, self.embed_dim)
        self.wpe = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList(GPTBigCodeBlock(config, i) for i in range(config.num_hidden_layers))
        self.ln_f = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, value):
        self.wte = value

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
            inputs_embeds = self.wte(input_ids.reshape(-1, original_shape[-1]))
        else:
            original_shape = inputs_embeds.shape[:-1]
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + offset).unsqueeze(0)
        mask = create_causal_mask(self.config, inputs_embeds, attention_mask, cache, position_ids)
        hidden = inputs_embeds + self.wpe(position_ids)
        if token_type_ids is not None:
            hidden = hidden + self.wte(token_type_ids)
        hidden = self.drop(hidden)
        if encoder_hidden_states is not None:
            encoder_attention_mask = create_bidirectional_mask(self.config, hidden, encoder_attention_mask,
                                                                encoder_hidden_states=encoder_hidden_states)
        for layer in self.h:
            hidden = layer(hidden, cache=cache, attention_mask=mask, encoder_hidden_states=encoder_hidden_states,
                           encoder_attention_mask=encoder_attention_mask, use_cache=use_cache, **kwargs)
        last = self.ln_f(hidden).reshape(*original_shape, self.embed_dim)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=last, cache=cache)


class GPTBigCodeForCausalLM(GPTBigCodePreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.transformer = GPTBigCodeModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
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


class GPTBigCodeForSequenceClassification(GenericForSequenceClassification, GPTBigCodePreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        GPTBigCodePreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.transformer = GPTBigCodeModel(config)
        self.score = nn.Linear(config.hidden_size, config.num_labels, bias=False)
        self.post_init()


class GPTBigCodeForTokenClassification(GenericForTokenClassification, GPTBigCodePreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        GPTBigCodePreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.transformer = GPTBigCodeModel(config)
        self.dropout = nn.Dropout(getattr(config, "classifier_dropout", None) or 0.1)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @property
    def score(self):
        return self.classifier


__all__ = [
    "GPTBigCodeForTokenClassification",
    "GPTBigCodeForCausalLM",
    "GPTBigCodeModel",
    "GPTBigCodePreTrainedModel",
    "GPTBigCodeForSequenceClassification",
]
