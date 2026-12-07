# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mpt decoder and task heads implemented for GPTQModel."""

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
from .configuration_mpt import MptConfig


def build_mpt_alibi_tensor(num_heads, sequence_length, alibi_bias_max=8, device=None):
    size = 2 ** ((num_heads - 1).bit_length())
    slopes = torch.exp2(-torch.arange(1, size + 1, dtype=torch.float32, device=device) * (alibi_bias_max / size))
    if size != num_heads:
        slopes = torch.cat((slopes[1::2], slopes[::2]))[:num_heads]
    positions = torch.arange(1 - sequence_length, 1, device=device)
    return slopes[:, None, None] * positions


class MptAttention(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // self.n_heads
        self.softmax_scale = config.attn_config.softmax_scale or self.head_dim**-0.5
        self.clip_qkv = config.attn_config.clip_qkv
        self.attn_dropout_p = config.attn_config.attn_pdrop
        self.Wqkv = nn.Linear(config.d_model, config.d_model * 3, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, hidden_states, position_bias, cache=None, attention_mask=None, **kwargs):
        packed = self.Wqkv(hidden_states)
        if self.clip_qkv is not None:
            packed = packed.clamp(-self.clip_qkv, self.clip_qkv)
        q, k, v = (
            part.unflatten(-1, (self.n_heads, self.head_dim)).transpose(1, 2) for part in packed.chunk(3, dim=-1)
        )
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        scores = (q @ k.transpose(-1, -2)) * self.softmax_scale
        scores = scores + position_bias[..., -k.size(-2) :]
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask.bool(), torch.finfo(scores.dtype).min)
        weights = F.dropout(scores.softmax(-1, dtype=torch.float32).to(v.dtype), self.attn_dropout_p, self.training)
        return self.out_proj((weights @ v).transpose(1, 2).reshape_as(hidden_states)), weights


class MptMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up_proj = nn.Linear(config.d_model, config.d_model * 4, bias=False)
        self.act = nn.GELU()
        self.down_proj = nn.Linear(config.d_model * 4, config.d_model, bias=False)
        self.dropout = config.attn_config.attn_pdrop

    def forward(self, hidden_states, residual):
        return residual + F.dropout(self.down_proj(self.act(self.up_proj(hidden_states))), self.dropout, self.training)


class MptBlock(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.norm_1 = nn.LayerNorm(config.d_model, bias=False, eps=config.layer_norm_epsilon)
        self.attn = MptAttention(config, layer_idx)
        self.norm_2 = nn.LayerNorm(config.d_model, bias=False, eps=config.layer_norm_epsilon)
        self.ffn = MptMLP(config)
        self.resid_attn_dropout = nn.Dropout(config.attn_config.attn_pdrop)

    def forward(self, hidden_states, position_bias, attention_mask, layer_past=None, **kwargs):
        attended, _ = self.attn(
            self.norm_1(hidden_states), position_bias, cache=layer_past, attention_mask=attention_mask
        )
        residual = hidden_states + self.resid_attn_dropout(attended)
        return self.ffn(self.norm_2(residual), residual)


class MptPreTrainedModel(NativePreTrainedModel):
    config_class = MptConfig
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = True
    _no_split_modules = ["MptBlock"]
    _supports_sdpa = False
    _can_record_outputs = {"hidden_states": MptBlock, "attentions": MptAttention}


class MptModel(MptPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.wte = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(MptBlock(config, index) for index in range(config.num_hidden_layers))
        self.norm_f = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon, bias=False)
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
        position_ids=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds.")
        hidden = self.wte(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        offset = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = (torch.arange(hidden.size(1), device=hidden.device) + offset).unsqueeze(0)
        mask = create_causal_mask(self.config, hidden, attention_mask, cache, position_ids)
        bias = build_mpt_alibi_tensor(
            self.config.n_heads, self.config.max_seq_len, self.config.attn_config.alibi_bias_max, hidden.device
        )
        for layer in self.blocks:
            hidden = layer(hidden, attention_mask=mask, layer_past=cache, position_bias=bias, **kwargs)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=self.norm_f(hidden), cache=cache)


class MptForCausalLM(MptPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.transformer = MptModel(config)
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


class MptForSequenceClassification(GenericForSequenceClassification, MptPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        MptPreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.transformer = MptModel(config)
        self.score = nn.Linear(config.hidden_size, config.num_labels, bias=False)
        self.post_init()


class MptForTokenClassification(GenericForTokenClassification, MptPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        MptPreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.transformer = MptModel(config)
        probability = getattr(config, "classifier_dropout", None)
        if probability is None:
            probability = getattr(config, "hidden_dropout", 0.1)
        self.dropout = nn.Dropout(probability)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @property
    def score(self):
        return self.classifier


class MptForQuestionAnswering(GenericForQuestionAnswering, MptPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        MptPreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.transformer = MptModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.transformer.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.transformer.set_input_embeddings(value)


__all__ = [
    "MptForQuestionAnswering",
    "MptForCausalLM",
    "MptModel",
    "MptPreTrainedModel",
    "MptForSequenceClassification",
    "MptForTokenClassification",
]
