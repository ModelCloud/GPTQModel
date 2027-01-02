# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel import capabilities as caps
from gptqmodel_torch.attention import eager_masked_grouped_attn
from gptqmodel_torch.execution_traits import Objective
from gptqmodel_torch.nn import apply_rotary_pos_emb

from ..model_entry import TypedModelBase
from ..modernbert_decoder import (
    ModernBertDecoderConfig,
    ModernBertDecoderLayer,
    ModernBertEmbeddings,
    ModernBertPredictionHead,
    ModernBertRotaryEmbedding,
    _norm,
)
from ..runtime import (
    BaseModelOutput,
    MaskedLMOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
    capture_outputs,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output
from .checkpoint import checkpoint_key


class ModernBertConfig(ModernBertDecoderConfig):
    model_type = "modernbert"
    use_cache: bool = False
    classifier_pooling: str = "cls"
    sparse_prediction: bool = False
    sparse_pred_ignore_index: int = -100


class ModernBertAttn(nn.Module):
    is_causal = False
    kv_groups = 1

    def __init__(self, config, index):
        super().__init__()
        self.config = config
        self.layer_idx = index
        self.head_dim = config.head_dim
        self.scaling = config.head_dim ** -0.5
        self.fused_qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.attention_bias)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.local = config.layer_types[index] == "sliding_attention"

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        batch, length, width = hidden_states.shape
        qkv = self.fused_qkv(hidden_states).view(batch, length, 3, -1, self.head_dim)
        query, key, value = qkv.transpose(1, 3).unbind(2)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        # Select the window here so calibration replay uses each layer's own mask.
        if self.local:
            positions = torch.arange(length, device=query.device)
            outside = (positions[:, None] - positions).abs() > self.config.sliding_window
            attention_mask = attention_mask.masked_fill(outside, torch.finfo(query.dtype).min)
        kernel = self.config.attention_plan.kernel or eager_masked_grouped_attn
        output, weights = kernel(
            self, query, key, value, attention_mask, scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
        )
        return self.out(output.reshape(batch, length, width)), weights


class ModernBertLayer(ModernBertDecoderLayer):
    attn_class = ModernBertAttn


class ModernBertModel(TypedModelBase):
    config_class = ModernBertConfig
    attn_features = caps.SDPA
    input_modalities = ("text",)
    no_split_modules = ["ModernBertLayer"]
    _can_record_outputs = {"attentions": ModernBertAttn, "hidden_states": ModernBertLayer}
    _owns_checkpoint_key_normalization = True

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {checkpoint_key(k): v for k, v in state_dict.items()}

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = ModernBertEmbeddings(config)
        self.layers = nn.ModuleList(ModernBertLayer(config, i) for i in range(config.layers_hidden))
        self.final_norm = _norm(config)
        self.rotary_emb = ModernBertRotaryEmbedding(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    @can_return_tuple
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
                **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply input_ids or inputs_embeds.")
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        x = self.embeddings.drop(self.embeddings.norm(x))
        if position_ids is None:
            position_ids = torch.arange(x.size(1), device=x.device)[None]
        rotary = self.rotary_emb(x, position_ids)
        if attention_mask is None:
            attention_mask = x.new_ones(x.shape[:2])
        mask = x.new_zeros(x.size(0), 1, 1, x.size(1))
        mask.masked_fill_(attention_mask[:, None, None, :] == 0, torch.finfo(x.dtype).min)
        for layer in self.layers:
            x = layer(x, position_embeddings=rotary, attention_mask=mask)
        x = self.final_norm(x)
        return BaseModelOutput(last_hidden_state=x)


class ModernBertTaskModel(TypedModelBase):
    config_class = ModernBertConfig
    base_model_prefix = "model"
    input_modalities = ("text",)
    attn_features = caps.SDPA
    no_split_modules = ModernBertModel.no_split_modules
    _owns_checkpoint_key_normalization = True
    _normalize_checkpoint_state_dict = staticmethod(ModernBertModel._normalize_checkpoint_state_dict)

    def __init__(self, config):
        super().__init__(config)
        self.model = ModernBertModel(config)
        self.head = ModernBertPredictionHead(config)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()


class ModernBertForMaskedLM(ModernBertTaskModel):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {"decoder.weight": "model.embeddings.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.decoder = nn.Linear(config.hidden_size, config.vocab, bias=config.decoder_bias)
        self.post_init()

    def get_output_embeddings(self):
        return self.decoder

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        states = encoded.last_hidden_state
        if self.config.sparse_prediction and labels is not None:
            active = labels != self.config.sparse_pred_ignore_index
            states, labels = states[active], labels[active]
        logits = self.decoder(self.head(states))
        return MaskedLMOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ModernBertClassifier(ModernBertTaskModel):
    output_size = None

    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, self.output_size or config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        return self._classify(encoded, attention_mask, labels)


class ModernBertForTokenClassification(ModernBertClassifier):
    objective = Objective.TOKEN_CLASSIFICATION

    def _classify(self, encoded, attention_mask, labels):
        logits = self.classifier(self.dropout(self.head(encoded.last_hidden_state)))
        return TokenClassifierOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ModernBertPooledClassifier(ModernBertClassifier):

    def __init__(self, config):
        super().__init__(config)
        if config.classifier_pooling not in ("cls", "mean"):
            raise ValueError("ModernBERT requires cls or mean pooling")

    @staticmethod
    def _cls_state(states, attention_mask):
        return states[:, 0]

    def _score(self, encoded, attention_mask):
        states = encoded.last_hidden_state
        if self.config.classifier_pooling == "cls":
            pooled = self._cls_state(states, attention_mask)
        elif attention_mask is None:
            pooled = states.mean(dim=1)
        else:
            weights = attention_mask.unsqueeze(-1).to(states.dtype)
            pooled = (states * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        return self.classifier(self.dropout(self.head(pooled)))


class ModernBertForSequenceClassification(ModernBertPooledClassifier):
    objective = Objective.SEQUENCE_CLASSIFICATION

    def _classify(self, encoded, attention_mask, labels):
        logits = self._score(encoded, attention_mask)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            logits=logits, loss=loss, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ModernBertForQuestionAnswering(ModernBertClassifier):
    objective = Objective.QUESTION_ANSWERING

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
                start_positions=None, end_positions=None, **kwargs):
        encoded = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        spans = self.classifier(self.dropout(self.head(encoded.last_hidden_state)))
        start, end = (scores.contiguous() for scores in spans.unbind(-1))
        return QuestionAnsweringModelOutput(
            loss=self.loss_function(start, end, start_positions, end_positions, **kwargs),
            start_logits=start, end_logits=end, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ModernBertForMultipleChoice(ModernBertPooledClassifier):
    output_size = 1

    @staticmethod
    def _cls_state(states, attention_mask):
        # Choices can be left padded. Sequence classification always uses position zero.
        if attention_mask is None:
            return states[:, 0]
        first = attention_mask.long().argmax(dim=1)
        return states[torch.arange(states.size(0), device=states.device), first]

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(
            input_ids, attention_mask, position_ids=position_ids, inputs_embeds=inputs_embeds,
        )
        encoded = self.model(**inputs, **kwargs)
        scores = self._score(encoded, inputs.get("attention_mask"))
        return multiple_choice_output(scores, choices, encoded, labels)
