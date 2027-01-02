# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mpt decoder and task heads implemented for GPTQModel."""

import torch
from torch import nn

from gptqmodel.capabilities import EAGER
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.mpt_layers import MptAttn, build_mpt_alibi_tensor
from gptqmodel_torch.mpt_layers import MptBlock as _MptBlock
from gptqmodel_torch.mpt_layers import MptMLP as MptMLP
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutputWithPastAndCrossAttentions,
    DynamicCache,
    GenerationMixin,
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
    capture_outputs,
    create_causal_mask,
    merge_with_config_defaults,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import TransformerCausalLMForward
from .configuration_mpt import MptConfig


def _mpt_causal_mask(config, hidden, attention_mask, cache, position_ids, prefix_mask):
    prefix_blocks = None
    if config.attn_config.prefix_lm:
        if prefix_mask is None:
            if attention_mask is None or attention_mask.ndim != 4:
                raise ValueError("prefix_mask is required when MPT prefix_lm is enabled.")
        else:
            if prefix_mask.ndim != 2 or prefix_mask.size(0) != hidden.size(0):
                raise ValueError("prefix_mask must have shape (batch_size, sequence_length).")
            prefix_blocks = torch.where(prefix_mask.to(device=hidden.device, dtype=torch.bool), 0, -1)
    return create_causal_mask(
        config, hidden, attention_mask, cache, position_ids, block_sequence_ids=prefix_blocks,
    )


class MptBlock(_MptBlock, GradientCheckpointingLayer):
    pass


class MptModelBase(NativeModelBase):
    config_class = MptConfig
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = True
    no_split_modules = ["MptBlock"]
    attn_features = EAGER
    _can_record_outputs = {"hidden_states": MptBlock, "attentions": MptAttn}


class MptModel(MptModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.wpe = (
            nn.Embedding(config.max_seq_len, config.hidden_size)
            if not config.attn_config.alibi and config.learned_pos_emb else None
        )
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size)
        # The released MPT model keeps no dropout module for ``emb_pdrop``; the
        # rate is applied functionally so the module tree matches Transformers.
        self.embedding_dropout_p = config.emb_pdrop
        self.blocks = nn.ModuleList(MptBlock(config, index) for index in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon, bias=False)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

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
        token_type_ids=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds.")
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
            if self.training and self.config.embedding_fraction != 1.0:
                frozen = inputs_embeds.detach()
                inputs_embeds = frozen + (inputs_embeds - frozen) * self.config.embedding_fraction
        hidden = inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        offset = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = (torch.arange(hidden.size(1), device=hidden.device) + offset).unsqueeze(0)
        if self.config.attn_config.prefix_lm:
            prefix_mask = kwargs.pop("prefix_mask", None)
            attention_mask = _mpt_causal_mask(self.config, hidden, attention_mask, cache, position_ids, prefix_mask)
        mask = create_causal_mask(self.config, hidden, attention_mask, cache, position_ids)
        if self.wpe is not None:
            hidden = hidden + self.wpe(position_ids)
        bias = None
        if self.config.attn_config.alibi:
            key_length = mask.size(-1) if mask is not None else hidden.size(1) + offset
            bias = build_mpt_alibi_tensor(
                self.config.attn_heads, key_length, self.config.attn_config.alibi_bias_max, hidden.device
            )
        if self.config.attn_config.attn_uses_sequence_id:
            if token_type_ids is None and self.training:
                raise ValueError("token_type_ids are required when attn_uses_sequence_id is enabled during training.")
            if token_type_ids is not None:
                ids = token_type_ids.to(hidden.device)
                queries = torch.arange(hidden.size(1), device=hidden.device) + offset
                if ids.size(1) < offset + hidden.size(1):
                    raise ValueError("token_type_ids must cover cached and current tokens.")
                capacity = mask.size(-1) if mask is not None else ids.size(1)
                key_ids = torch.nn.functional.pad(ids[:, :capacity], (0, max(0, capacity - ids.size(1))))
                same_document = key_ids[:, None, :] == ids.index_select(1, queries)[:, :, None]
                blocked = ~same_document[:, None]
                minimum = torch.finfo(hidden.dtype).min
                if mask is None:
                    keys = torch.arange(capacity, device=hidden.device)
                    blocked = blocked | (keys > queries[:, None])
                    mask = hidden.new_zeros(blocked.shape)
                elif mask.dtype == torch.bool:
                    blocked = blocked | ~mask
                    mask = hidden.new_zeros(blocked.shape)
                mask = mask.masked_fill(blocked, minimum)
        hidden = nn.functional.dropout(hidden, p=self.embedding_dropout_p, training=self.training)
        for layer in self.blocks:
            hidden = layer(hidden, attention_mask=mask, layer_past=cache, position_bias=bias, **kwargs)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=self.final_layernorm(hidden), cache=cache)


class MptForCausalLM(TransformerCausalLMForward, MptModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "transformer.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def _project_logits(self, hidden_states):
        logits = super()._project_logits(hidden_states)
        return logits if self.logit_scale in (None, 1.0) else logits * self.logit_scale

    def __init__(self, config):
        super().__init__(config)
        self.transformer = MptModel(config)
        self.vocab = config.vocab
        scale = config.logit_scale
        if scale == "inv_sqrt_d_model":
            scale = config.d_model**-0.5
        elif isinstance(scale, str):
            raise ValueError(f"Unsupported MPT logit_scale {scale!r}.")
        self.logit_scale = scale
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def prepare_inputs_for_generation(
        self, input_ids, next_sequence_length=None, cache=None, attention_mask=None,
        inputs_embeds=None, is_first_iteration=False, prefix_mask=None, **kwargs,
    ):
        if (
            self.config.attn_config.prefix_lm and cache is not None and cache.is_compileable
            and (attention_mask is None or attention_mask.ndim == 2)
        ):
            prompt = inputs_embeds if inputs_embeds is not None and is_first_iteration else input_ids
            query_length = next_sequence_length if next_sequence_length is not None else prompt.size(1)
            positions = kwargs.get("position_ids")
            if positions is not None:
                positions = positions[..., -query_length:]
            mask_inputs = torch.empty((prompt.size(0), query_length, 0), dtype=self.dtype, device=prompt.device)
            attention_mask = _mpt_causal_mask(self.config, mask_inputs, attention_mask, cache, positions, prefix_mask)
        return super().prepare_inputs_for_generation(
            input_ids,
            next_sequence_length=next_sequence_length,
            cache=cache,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            is_first_iteration=is_first_iteration,
            prefix_mask=prefix_mask,
            **kwargs,
        )


class MptForSequenceClassification(GenericForSequenceClassification, MptModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    base_model_prefix = "transformer"

    def __init__(self, config):
        MptModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = MptModel(config)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class MptForTokenClassification(GenericForTokenClassification, MptModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    base_model_prefix = "transformer"

    def __init__(self, config):
        MptModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = MptModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @property
    def score(self):
        return self.classifier


class MptForQuestionAnswering(GenericForQuestionAnswering, MptModelBase):
    objective = Objective.QUESTION_ANSWERING
    base_model_prefix = "transformer"

    def __init__(self, config):
        MptModelBase.__init__(self, config)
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
    "MptModelBase",
    "MptForSequenceClassification",
    "MptForTokenClassification",
]
