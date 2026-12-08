# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Falcon decoder and task heads implemented for GPTQModel."""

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
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import (
    BaseModelOutputWithPastAndCrossAttentions,
    CausalLMOutputWithCrossAttentions,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from ..gpt_neox.modeling_gpt_neox import GPTNeoXRotaryEmbedding, apply_rotary_pos_emb
from .configuration_falcon import FalconConfig


class FalconRotaryEmbedding(GPTNeoXRotaryEmbedding):
    pass


def build_alibi_tensor(attention_mask, num_heads, dtype):
    power = 2 ** (num_heads.bit_length() - 1)
    exponents = torch.arange(1, power + 1, device=attention_mask.device) * (8 / power)
    extra = torch.arange(num_heads - power, device=attention_mask.device) * 2 + 1
    slopes = torch.exp2(-torch.cat((exponents, extra * (4 / power))))
    positions = (attention_mask.cumsum(-1) - 1) * attention_mask
    return (slopes[None, :, None] * positions[:, None]).reshape(-1, 1, positions.size(-1)).to(dtype)


class FalconLinear(nn.Linear):
    def forward(self, x):
        output = x @ self.weight.T
        return output if self.bias is None else output + self.bias


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    scores = (query @ key.transpose(-1, -2)) / module.head_dim**0.5
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = F.dropout(scores.softmax(-1, dtype=query.dtype), dropout, module.training)
    return (weights @ value).transpose(1, 2), weights


class FalconAttention(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_causal = True
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.scaling = self.head_dim**-0.5
        self.num_kv_heads = (
            config.num_kv_heads if config.new_decoder_architecture else (1 if config.multi_query else self.num_heads)
        )
        self.query_key_value = FalconLinear(
            config.hidden_size, (self.num_heads + 2 * self.num_kv_heads) * self.head_dim, bias=config.bias
        )
        self.dense = FalconLinear(config.hidden_size, config.hidden_size, bias=config.bias)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        layer_past=None,
        use_cache=False,
        output_attentions=False,
        position_embeddings=None,
        **kwargs,
    ):
        batch, length, width = hidden_states.shape
        groups = self.num_heads // self.num_kv_heads
        packed = self.query_key_value(hidden_states).reshape(
            batch, length, self.num_kv_heads, groups + 2, self.head_dim
        )
        query = packed[:, :, :, :groups].reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key, value = (packed[:, :, :, index].transpose(1, 2) for index in (-2, -1))
        if position_embeddings is not None:
            query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        if layer_past is not None:
            key, value = layer_past.update(key, value, self.layer_idx)
        if self.config.new_decoder_architecture:
            key, value = (tensor.repeat_interleave(groups, dim=1) for tensor in (key, value))
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        if output_attentions:
            backend = eager_attention_forward
        context, weights = backend(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training and self.config.alibi else 0.0,
        )
        return self.dense(context.reshape(batch, length, width)), weights


class FalconMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense_h_to_4h = FalconLinear(config.hidden_size, config.ffn_hidden_size, bias=config.bias)
        self.dense_4h_to_h = FalconLinear(config.ffn_hidden_size, config.hidden_size, bias=config.bias)
        self.act = ACT2FN[config.activation]

    def forward(self, x):
        return self.dense_4h_to_h(self.act(self.dense_h_to_4h(x)))


class FalconDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.config = config
        self.self_attention = FalconAttention(config, layer_idx)
        self.mlp = FalconMLP(config)

        def norm():
            return nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)

        if config.new_decoder_architecture and config.num_ln_in_parallel_attn is None:
            config.num_ln_in_parallel_attn = 2
        if config.new_decoder_architecture and config.num_ln_in_parallel_attn == 2:
            self.ln_attn = norm()
            self.ln_mlp = norm()
        else:
            self.input_layernorm = norm()
            if not config.parallel_attn:
                self.post_attention_layernorm = norm()

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        layer_past=None,
        use_cache=False,
        output_attentions=False,
        position_embeddings=None,
        **kwargs,
    ):
        normalized = self.ln_attn(hidden_states) if hasattr(self, "ln_attn") else self.input_layernorm(hidden_states)
        attended, _ = self.self_attention(
            normalized,
            attention_mask,
            layer_past=layer_past,
            position_embeddings=position_embeddings,
            output_attentions=output_attentions,
        )
        if not self.config.parallel_attn and not self.config.new_decoder_architecture:
            hidden_states = hidden_states + F.dropout(attended, self.config.attention_dropout, self.training)
            return hidden_states + F.dropout(
                self.mlp(self.post_attention_layernorm(hidden_states)), self.config.hidden_dropout, self.training
            )
        feed = self.mlp(self.ln_mlp(hidden_states) if hasattr(self, "ln_mlp") else normalized)
        return F.dropout(feed + attended, self.config.hidden_dropout, self.training) + hidden_states


class FalconPreTrainedModel(NativePreTrainedModel):
    config_class = FalconConfig
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = True
    _no_split_modules = ["FalconDecoderLayer"]
    _supports_sdpa = True
    _can_record_outputs = {"hidden_states": FalconDecoderLayer, "attentions": FalconAttention}


class FalconModel(FalconPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.h = nn.ModuleList(FalconDecoderLayer(config, index) for index in range(config.num_hidden_layers))
        self.ln_f = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.rotary_emb = FalconRotaryEmbedding(config) if not config.alibi else None
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.word_embeddings

    def set_input_embeddings(self, value):
        self.word_embeddings = value

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        cache=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds.")
        hidden = self.word_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        offset = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = (torch.arange(hidden.size(1), device=hidden.device) + offset).unsqueeze(0)
        need_additive = self.config.alibi or kwargs.get("output_attentions", self.config.output_attentions)
        mask = create_causal_mask(
            self.config, hidden, attention_mask, cache, position_ids, allow_is_causal_skip=not need_additive
        )
        if need_additive and mask is not None and mask.dtype == torch.bool:
            mask = hidden.new_zeros(mask.shape).masked_fill_(~mask, torch.finfo(hidden.dtype).min)
        rotations = self.rotary_emb(hidden, position_ids) if self.rotary_emb is not None else None
        if self.config.alibi:
            padding = (
                attention_mask
                if attention_mask is not None
                else hidden.new_ones(hidden.size(0), hidden.size(1) + offset)
            )
            bias = build_alibi_tensor(padding, self.config.num_attention_heads, hidden.dtype)
            mask = (
                bias.reshape(hidden.size(0), self.config.num_attention_heads, 1, -1) * self.h[0].self_attention.scaling
                + mask
            )
        for layer in self.h:
            hidden = layer(hidden, attention_mask=mask, layer_past=cache, position_embeddings=rotations, **kwargs)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=self.ln_f(hidden), cache=cache)


class FalconForCausalLM(FalconPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "transformer.word_embeddings.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.transformer = FalconModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        result = self.transformer(
            input_ids=input_ids,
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
        )


class FalconForSequenceClassification(GenericForSequenceClassification, FalconPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        FalconPreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.transformer = FalconModel(config)
        self.score = nn.Linear(config.hidden_size, config.num_labels, bias=False)
        self.post_init()


class FalconForTokenClassification(GenericForTokenClassification, FalconPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        FalconPreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.transformer = FalconModel(config)
        probability = getattr(config, "classifier_dropout", None)
        if probability is None:
            probability = getattr(config, "hidden_dropout", 0.1)
        self.dropout = nn.Dropout(probability)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @property
    def score(self):
        return self.classifier


class FalconForQuestionAnswering(GenericForQuestionAnswering, FalconPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        FalconPreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.transformer = FalconModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.transformer.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.transformer.set_input_embeddings(value)


__all__ = [
    "FalconForQuestionAnswering",
    "FalconForCausalLM",
    "FalconModel",
    "FalconPreTrainedModel",
    "FalconForSequenceClassification",
    "FalconForTokenClassification",
]
