# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decoder layer base with gradient checkpointing.

Checkpointing wraps ``forward`` rather than ``__call__`` so module hooks stay
outside the recomputation, and subclasses of a layer are wrapped only once.
"""

import logging
from functools import partial, wraps
from typing import Unpack

import torch
from torch import nn

from gptqmodel_torch.execution_traits import Objective

from .decorators import can_return_tuple
from .kwargs import TransformersKwargs
from .outputs import QuestionAnsweringModelOutput, SequenceClassifierOutputWithPast, TokenClassifierOutput


log = logging.getLogger(__name__)
_WARNED = set()


class GradientCheckpointingLayer(nn.Module):
    """Layer that checkpoints its forward when gradient checkpointing is on."""

    gradient_checkpointing = False
    # Read-only cache layers may set this to keep the cache under checkpointing.
    _can_checkpoint_with_cache = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        forward = cls.forward

        @wraps(forward)
        def forward_with_checkpointing(self, *args, **kwargs):
            is_outermost = type(self).forward is forward_with_checkpointing
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and is_outermost:
                changed = False
                message = f"Caching is incompatible with gradient checkpointing in {self.__class__.__name__}. Setting"
                if kwargs.get("use_cache"):
                    kwargs["use_cache"] = False
                    message += " `use_cache=False`,"
                    changed = True
                if not self._can_checkpoint_with_cache:
                    for name in ("cache", "layer_past"):
                        if kwargs.get(name) is not None:
                            kwargs[name] = None
                            message += f" `{name}=None`,"
                            changed = True
                if changed:
                    message = message.rstrip(",") + "."
                    if self.__class__ not in _WARNED:
                        _WARNED.add(self.__class__)
                        log.warning(message)
                return self._gradient_checkpointing_func(partial(forward, self, **kwargs), *args)
            return forward(self, *args, **kwargs)

        cls.forward = forward_with_checkpointing


class _TaskHead:
    """Shared base-model construction for the generic task heads.

    Vendored families resolve through the package-local native registry; a
    hand-written family sets ``base_model_class`` explicitly.
    """

    base_model_prefix = "model"
    base_model_class = None

    def _build_base_model(self, config):
        if self.base_model_class is not None:
            return self.base_model_class(config)
        from ...native.auto import NativeModel

        return NativeModel.build(config)

    def _register_base_model(self, config):
        """Register the decoder under ``base_model_prefix``."""
        setattr(self, self.base_model_prefix, self._build_base_model(config))

    @property
    def base_model(self):
        """The decoder registered under ``base_model_prefix``."""
        return self._modules.get(self.base_model_prefix, self)


class GenericForSequenceClassification(_TaskHead):
    """Sequence-classification head over a decoder base model."""
    objective = Objective.SEQUENCE_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self._register_base_model(config)
        self._init_sequence_head(config)
        self.post_init()

    def _init_sequence_head(self, config):
        self.score = nn.Linear(config.get_text_config().hidden_size, self.num_labels, bias=False)

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        transformer_outputs = self.base_model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = transformer_outputs.last_hidden_state
        logits = self.score(hidden_states)

        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        pad_token_id = self.config.get_text_config().pad_token_id
        if pad_token_id is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")
        if pad_token_id is None:
            last_non_pad_token = -1
        elif input_ids is not None:
            non_pad_mask = (input_ids != pad_token_id).to(logits.device, torch.int32)
            token_indices = torch.arange(input_ids.shape[-1], device=logits.device, dtype=torch.int32)
            last_non_pad_token = (token_indices * non_pad_mask).argmax(-1)
        else:
            last_non_pad_token = -1

        pooled_logits = logits[torch.arange(batch_size, device=logits.device), last_non_pad_token]
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, pooled_logits=pooled_logits, config=self.config)

        return SequenceClassifierOutputWithPast(
            loss=loss,
            logits=pooled_logits,
            cache=transformer_outputs.cache,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )


class GenericForTokenClassification(_TaskHead):
    """Token-classification head over a decoder base model."""
    objective = Objective.TOKEN_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self._register_base_model(config)
        if getattr(config, "classifier_dropout", None) is not None:
            classifier_dropout = config.classifier_dropout
        elif getattr(config, "hidden_dropout", None) is not None:
            classifier_dropout = config.hidden_dropout
        else:
            classifier_dropout = 0.1
        self.dropout = nn.Dropout(classifier_dropout)
        self.score = nn.Linear(
            config.get_text_config().hidden_size,
            config.num_labels,
            bias=getattr(config, "token_classification_bias", True),
        )
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        *,
        num_items_in_batch: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        outputs = self.base_model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        sequence_output = self.dropout(outputs.last_hidden_state)
        logits = self.score(sequence_output)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.config, num_items_in_batch=num_items_in_batch)
        return TokenClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class GenericForQuestionAnswering(_TaskHead):
    """Extractive question-answering head over a decoder base model."""
    objective = Objective.QUESTION_ANSWERING

    def __init__(self, config):
        super().__init__(config)
        self._register_base_model(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.base_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.base_model.set_input_embeddings(value)

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        start_positions: torch.LongTensor | None = None,
        end_positions: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        outputs = self.base_model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        logits = self.qa_outputs(outputs.last_hidden_state)
        start_logits, end_logits = logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1).contiguous()
        end_logits = end_logits.squeeze(-1).contiguous()
        loss = None
        if start_positions is not None and end_positions is not None:
            loss = self.loss_function(start_logits, end_logits, start_positions, end_positions, **kwargs)
        return QuestionAnsweringModelOutput(
            loss=loss,
            start_logits=start_logits,
            end_logits=end_logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
