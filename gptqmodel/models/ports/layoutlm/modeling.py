# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LayoutLM document representations from token IDs and OCR boxes."""

import torch
from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..native.roberta.modeling_roberta import RobertaLMHead, RobertaModel, RobertaModelBase
from ..runtime import (
    BaseModelOutputWithPoolingAndCrossAttentions,
    MaskedLMOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from .configuration import LayoutLMConfig


class LayoutLMModel(RobertaModelBase):
    config_class = LayoutLMConfig
    base_model_prefix = "layoutlm"

    def __init__(self, config):
        super().__init__(config)
        self.layoutlm = RobertaModel(config)
        embed = self.layoutlm.embeddings
        for axis in ("x", "y", "h", "w"):
            embed.add_module(f"{axis}_position_embeddings", nn.Embedding(config.max_2d_position_embeddings, config.hidden_size))
        self.post_init()

    def get_input_embeddings(self):
        return self.layoutlm.embeddings.token_embedding

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids, bbox=None, attention_mask=None, token_type_ids=None, position_ids=None, **kwargs):
        if bbox is None:
            bbox = input_ids.new_zeros((*input_ids.shape, 4))
        if bbox.shape != (*input_ids.shape, 4) or bbox.dtype not in (torch.int32, torch.int64):
            raise ValueError("LayoutLM expects integer bbox coordinates [batch, tokens, 4]")
        if (bbox < 0).any() or (bbox >= self.config.max_2d_position_embeddings).any() or (bbox[..., :2] > bbox[..., 2:]).any():
            raise ValueError("LayoutLM bbox must contain ordered in-range left, top, right, bottom coordinates")
        left, top, right, bottom = bbox.unbind(-1)
        if position_ids is None:
            position_ids = torch.arange(input_ids.size(1), device=input_ids.device)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        embed = self.layoutlm.embeddings
        x = (
            embed.token_embedding(input_ids) + embed.position_embeddings(position_ids)
            + embed.x_position_embeddings(left) + embed.y_position_embeddings(top)
            + embed.x_position_embeddings(right) + embed.y_position_embeddings(bottom)
            + embed.h_position_embeddings(bottom - top) + embed.w_position_embeddings(right - left)
            + embed.token_type_embeddings(token_type_ids)
        )
        x = embed.dropout(embed.LayerNorm(x))
        mask = create_bidirectional_mask(self.config, x, attention_mask)
        states = self.layoutlm.encoder(x, attention_mask=mask).last_hidden_state
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=states, pooler_output=self.layoutlm.pooler(states)
        )


class LayoutLMForQuestionAnswering(LayoutLMModel):
    objective = Objective.QUESTION_ANSWERING
    def __init__(self, config):
        super().__init__(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    def forward(self, input_ids, bbox=None, attention_mask=None, token_type_ids=None, position_ids=None, **kwargs):
        encoded = super().forward(input_ids, bbox, attention_mask, token_type_ids, position_ids, **kwargs)
        start, end = self.qa_outputs(encoded.last_hidden_state).unbind(-1)
        return QuestionAnsweringModelOutput(
            start_logits=start.contiguous(), end_logits=end.contiguous(),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class LayoutLMClassifier(LayoutLMModel):
    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()


class LayoutLMForTokenClassification(LayoutLMClassifier):
    objective = Objective.TOKEN_CLASSIFICATION
    def forward(self, input_ids, bbox=None, attention_mask=None, token_type_ids=None, position_ids=None, **kwargs):
        encoded = super().forward(input_ids, bbox, attention_mask, token_type_ids, position_ids, **kwargs)
        return TokenClassifierOutput(
            logits=self.classifier(self.dropout(encoded.last_hidden_state)),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class LayoutLMForSequenceClassification(LayoutLMClassifier):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def forward(self, input_ids, bbox=None, attention_mask=None, token_type_ids=None, position_ids=None, **kwargs):
        encoded = super().forward(input_ids, bbox, attention_mask, token_type_ids, position_ids, **kwargs)
        return SequenceClassifierOutput(
            logits=self.classifier(self.dropout(encoded.pooler_output)),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class LayoutLMForMaskedLM(LayoutLMModel):
    objective = Objective.MASKED_LM
    def __init__(self, config):
        super().__init__(config)
        if config.hidden_act != "gelu":
            raise ValueError("LayoutLM masked prediction requires GELU")
        self.lm_head = RobertaLMHead(config)
        self._tied_weights_keys = {
            "lm_head.decoder.weight": "layoutlm.embeddings.token_embedding.weight",
            "lm_head.decoder.bias": "lm_head.bias",
        }
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    def forward(self, input_ids, bbox=None, attention_mask=None, token_type_ids=None, position_ids=None, labels=None, **kwargs):
        encoded = super().forward(input_ids, bbox, attention_mask, token_type_ids, position_ids, **kwargs)
        logits = self.lm_head(encoded.last_hidden_state)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten()) if labels is not None else None
        return MaskedLMOutput(
            loss=loss, logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
