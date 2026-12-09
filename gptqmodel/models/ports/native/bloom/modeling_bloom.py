# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bloom decoder and task heads implemented for GPTQModel."""

import torch
from torch import nn
from torch.nn import functional as F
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
from transformers.modeling_utils import slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from .configuration_bloom import BloomConfig


def _get_alibi_slopes(num_heads, device):
    base_heads = 2 ** (num_heads.bit_length() - 1)
    first = torch.arange(1, base_heads + 1, device=device)
    tail = torch.arange(num_heads - base_heads, device=device) * 2 + 1
    return torch.cat(((2 ** (-8 / base_heads)) ** first.float(), (2 ** (-4 / base_heads)) ** tail.float()))


def build_alibi_tensor(attention_mask, num_heads, dtype):
    positions = (attention_mask.cumsum(-1) - 1) * attention_mask
    slopes = _get_alibi_slopes(num_heads, positions.device)
    return (slopes[None, :, None] * positions[:, None]).reshape(-1, 1, positions.size(-1)).to(dtype)


def _project_partial_sums(layer, inputs, config):
    if not config.slow_but_exact or config.pretraining_tp == 1:
        return layer(inputs)
    # Legacy tensor-parallel training accumulated each input-column shard separately.
    width = inputs.size(-1) // config.pretraining_tp
    result = inputs.new_zeros((*inputs.shape[:-1], layer.out_features))
    for start in range(0, inputs.size(-1), width):
        columns = slice(start, start + width)
        result = result + F.linear(inputs[..., columns], layer.weight[:, columns])
    return result


class BloomGelu(nn.Module):
    def forward(self, x):
        return x * 0.5 * (1.0 + torch.tanh(0.79788456 * x * (1.0 + 0.044715 * x * x)))


class BloomAttention(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.n_head
        self.head_dim = config.hidden_size // self.num_heads
        self.query_key_value = nn.Linear(config.hidden_size, config.hidden_size * 3)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.attention_dropout = nn.Dropout(config.attention_dropout)

    def forward(self, hidden_states, residual, alibi, attention_mask, layer_past=None, **kwargs):
        batch, length, width = hidden_states.shape
        packed = self.query_key_value(hidden_states).reshape(batch, length, self.num_heads, 3, self.head_dim)
        q, k, v = (tensor.transpose(1, 2) for tensor in packed.unbind(dim=3))
        if layer_past is not None:
            k, v = layer_past.update(k, v, self.layer_idx)
        scores = alibi.baddbmm(q.flatten(0, 1), k.flatten(0, 1).transpose(1, 2), alpha=self.head_dim**-0.5)
        scores = scores.reshape(batch, self.num_heads, length, -1)
        if attention_mask is not None:
            scores = scores + attention_mask
        probs = self.attention_dropout(scores.softmax(-1, dtype=torch.float32).to(v.dtype))
        context = (probs @ v).transpose(1, 2).reshape(batch, length, width)
        return residual + F.dropout(
            _project_partial_sums(self.dense, context, self.config), self.config.hidden_dropout, self.training
        ), probs


class BloomMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_dropout = config.hidden_dropout
        self.dense_h_to_4h = nn.Linear(config.hidden_size, config.hidden_size * 4)
        self.dense_4h_to_h = nn.Linear(config.hidden_size * 4, config.hidden_size)
        self.gelu_impl = BloomGelu()

    def forward(self, hidden_states, residual):
        feed = _project_partial_sums(self.dense_4h_to_h, self.gelu_impl(self.dense_h_to_4h(hidden_states)), self.config)
        return residual + F.dropout(feed, self.hidden_dropout, self.training)


class BloomBlock(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.apply_residual_connection_post_layernorm = config.apply_residual_connection_post_layernorm
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.self_attention = BloomAttention(config, layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mlp = BloomMLP(config)

    def forward(self, hidden_states, alibi, attention_mask, layer_past=None, **kwargs):
        norm = self.input_layernorm(hidden_states)
        residual = norm if self.apply_residual_connection_post_layernorm else hidden_states
        attended, _ = self.self_attention(norm, residual, alibi, attention_mask, layer_past=layer_past)
        norm = self.post_attention_layernorm(attended)
        return self.mlp(norm, norm if self.apply_residual_connection_post_layernorm else attended)


class BloomPreTrainedModel(NativePreTrainedModel):
    config_class = BloomConfig
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = True
    _no_split_modules = ["BloomBlock"]
    _supports_sdpa = False
    _can_record_outputs = {"hidden_states": BloomBlock, "attentions": BloomAttention}


class BloomModel(BloomPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.word_embeddings_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.h = nn.ModuleList(BloomBlock(config, index) for index in range(config.num_hidden_layers))
        self.ln_f = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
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
        mask = create_causal_mask(self.config, hidden, attention_mask, cache, position_ids)
        hidden = self.word_embeddings_layernorm(hidden)
        padding = (
            attention_mask if attention_mask is not None else hidden.new_ones(hidden.size(0), hidden.size(1) + offset)
        )
        alibi = build_alibi_tensor(padding, self.config.n_head, hidden.dtype)
        for layer in self.h:
            hidden = layer(hidden, attention_mask=mask, layer_past=cache, alibi=alibi, **kwargs)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=self.ln_f(hidden), cache=cache)


class BloomForCausalLM(BloomPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "transformer.word_embeddings.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.transformer = BloomModel(config)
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


class BloomForSequenceClassification(GenericForSequenceClassification, BloomPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        BloomPreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.transformer = BloomModel(config)
        self.score = nn.Linear(config.hidden_size, config.num_labels, bias=False)
        self.post_init()


class BloomForTokenClassification(GenericForTokenClassification, BloomPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        BloomPreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.transformer = BloomModel(config)
        probability = getattr(config, "classifier_dropout", None)
        if probability is None:
            probability = getattr(config, "hidden_dropout", 0.1)
        self.dropout = nn.Dropout(probability)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @property
    def score(self):
        return self.classifier


class BloomForQuestionAnswering(GenericForQuestionAnswering, BloomPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        BloomPreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.transformer = BloomModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.transformer.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.transformer.set_input_embeddings(value)


__all__ = [
    "BloomForQuestionAnswering",
    "BloomForCausalLM",
    "BloomModel",
    "BloomPreTrainedModel",
    "BloomForSequenceClassification",
    "BloomForTokenClassification",
]
