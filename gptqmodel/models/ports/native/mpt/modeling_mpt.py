# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mpt decoder and task heads implemented for GPTQModel."""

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
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from gptqmodel_torch.mpt_layers import MptAttention, build_mpt_alibi_tensor
from gptqmodel_torch.mpt_layers import MptBlock as _MptBlock
from gptqmodel_torch.mpt_layers import MptMLP as MptMLP

from ...runtime import BaseModelOutputWithPastAndCrossAttentions, GradientCheckpointingLayer
from ..auto import NativePreTrainedModel
from ..causal_lm_forward import TransformerCausalLMForward
from .configuration_mpt import MptConfig


class MptBlock(_MptBlock, GradientCheckpointingLayer):
    pass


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
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size)
        self.blocks = nn.ModuleList(MptBlock(config, index) for index in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon, bias=False)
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
        position_ids=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds.")
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        offset = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = (torch.arange(hidden.size(1), device=hidden.device) + offset).unsqueeze(0)
        mask = create_causal_mask(self.config, hidden, attention_mask, cache, position_ids)
        bias = build_mpt_alibi_tensor(
            self.config.attention_heads, self.config.max_seq_len, self.config.attn_config.alibi_bias_max, hidden.device
        )
        for layer in self.blocks:
            hidden = layer(hidden, attention_mask=mask, layer_past=cache, position_bias=bias, **kwargs)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=self.final_layernorm(hidden), cache=cache)


class MptForCausalLM(TransformerCausalLMForward, MptPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "transformer.token_embedding.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.transformer = MptModel(config)
        self.vocab_size = config.vocab
        scale = config.logit_scale
        if scale == "inv_sqrt_d_model":
            scale = config.d_model**-0.5
        elif isinstance(scale, str):
            raise ValueError(f"Unsupported MPT logit_scale {scale!r}.")
        self.logit_scale = scale
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def _project_logits(self, hidden_states):
        logits = super()._project_logits(hidden_states)
        return logits if self.logit_scale in (None, 1.0) else logits * self.logit_scale


class MptForSequenceClassification(GenericForSequenceClassification, MptPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        MptPreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = MptModel(config)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class MptForTokenClassification(GenericForTokenClassification, MptPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        MptPreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = MptModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @property
    def score(self):
        return self.classifier


class MptForQuestionAnswering(GenericForQuestionAnswering, MptPreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        MptPreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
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
