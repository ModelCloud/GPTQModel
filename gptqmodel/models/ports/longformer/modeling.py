# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import EAGER
from gptqmodel_torch.execution_traits import Objective

from ..led.attention import LEDAttn, LEDAttnMask
from ..native.auto import NativeModelBase
from ..native.roberta.configuration_roberta import RobertaConfig
from ..native.roberta.modeling_roberta import (
    RobertaClassificationHead,
    RobertaEmbeddings,
    RobertaFFNOutput,
    RobertaIntermediate,
    RobertaLMHead,
    RobertaPooler,
)
from ..runtime import (
    BaseModelOutputWithPooling,
    MaskedLMOutput,
    MultipleChoiceModelOutput,
    OutputRecorder,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output
from .checkpoint import checkpoint_key


class LongformerConfig(RobertaConfig):
    model_type = "longformer"
    attention_window: int | tuple[int, ...] = 512
    max_position_embeddings: int = 4098
    type_vocab_size: int = 1
    sep_token_id: int = 2
    layer_norm_eps: float = 1e-5
    use_cache: bool = False


@dataclass
class LongformerOutput(BaseModelOutputWithPooling):
    global_attentions: tuple[torch.Tensor, ...] | None = None


class LongformerLayer(nn.Module):
    def __init__(self, config, window, padding_window):
        super().__init__()
        self.padding_window = padding_window
        self.self_attn = LEDAttn(config, window, dropout=config.attention_probs_dropout_prob)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.attn_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.intermediate = RobertaIntermediate(config)
        self.output = RobertaFFNOutput(config, config.intermediate_size)

    def forward(self, hidden_states, attention_mask, global_attention_mask, output_attentions=False, **kwargs):
        # Keep the replay boundary tensor-only for per-layer calibration.
        mask = LEDAttnMask.build(attention_mask, global_attention_mask, self.padding_window)
        context, _, _ = self.self_attn(hidden_states, mask, output_attentions=output_attentions)
        hidden = self.attn_norm(hidden_states + self.dropout(context))
        return self.output(self.intermediate(hidden), hidden)


class LongformerModel(NativeModelBase):
    config_class = LongformerConfig
    base_model_prefix = "longformer"
    attn_features = EAGER
    no_split_modules = ["LongformerLayer"]
    _can_record_outputs = {
        "hidden_states": LongformerLayer,
        "attentions": OutputRecorder(LEDAttn, index=1),
        "global_attentions": OutputRecorder(LEDAttn, index=2),
    }

    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        windows = config.attention_window
        if isinstance(windows, int):
            windows = [windows] * config.layers_hidden
        if len(windows) != config.layers_hidden or any(w <= 0 or w % 2 for w in windows):
            raise ValueError("Longformer needs one positive even attention window per layer")
        self.window = max(windows)
        self.embeddings = RobertaEmbeddings(config)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(LongformerLayer(config, w, self.window) for w in windows)
        self.pooler = RobertaPooler(config) if add_pooling_layer else None
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {checkpoint_key(name): value for name, value in state_dict.items()}

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.embeddings.token_embedding = value

    @merge_with_config_defaults
    def forward(self, input_ids=None, attention_mask=None, global_attention_mask=None, token_type_ids=None,
                position_ids=None, inputs_embeds=None, output_attentions=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Longformer requires exactly one of input_ids and inputs_embeds")
        hidden = self.embeddings(input_ids, token_type_ids, position_ids, inputs_embeds)
        shape = hidden.shape[:2]
        if not all(shape) or any(m is not None and m.shape != shape for m in (attention_mask, global_attention_mask)):
            raise ValueError("Longformer masks must match nonempty token rows")
        keep = torch.ones(shape, device=hidden.device, dtype=torch.bool)
        if attention_mask is not None:
            keep = attention_mask.to(keep)
        global_keep = torch.zeros_like(keep) if global_attention_mask is None else global_attention_mask.to(keep) & keep
        return self.run_layers(
            hidden, keep, global_keep, output_attentions=output_attentions,
            output_global_attentions=output_attentions and bool(global_keep.any()), **kwargs,
        )

    @capture_outputs
    def run_layers(self, hidden, keep, global_keep, *, output_attentions, **kwargs):
        for layer in self.encoder.layer:
            hidden = layer(
                hidden, attention_mask=keep, global_attention_mask=global_keep, output_attentions=output_attentions,
            )
        pooled = self.pooler(hidden) if self.pooler is not None else None
        return LongformerOutput(last_hidden_state=hidden, pooler_output=pooled)


class LongformerTaskModel(NativeModelBase):
    config_class = LongformerConfig
    base_model_prefix = "longformer"
    attn_features = EAGER
    no_split_modules = LongformerModel.no_split_modules
    _normalize_checkpoint_state_dict = staticmethod(LongformerModel._normalize_checkpoint_state_dict)

    def __init__(self, config, *, add_pooling_layer=False):
        super().__init__(config)
        self.longformer = LongformerModel(config, add_pooling_layer=add_pooling_layer)

    def get_input_embeddings(self):
        return self.longformer.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.longformer.set_input_embeddings(value)


@dataclass
class LongformerMaskedLMOutput(MaskedLMOutput):
    global_attentions: tuple[torch.Tensor, ...] | None = None


class LongformerForMaskedLM(LongformerTaskModel):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {
        "lm_head.decoder.weight": "longformer.embeddings.token_embedding.weight",
        "lm_head.decoder.bias": "lm_head.bias",
    }

    def __init__(self, config):
        super().__init__(config)
        self.lm_head = RobertaLMHead(config)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    def set_output_embeddings(self, value):
        self.lm_head.decoder = value
        self.lm_head.bias = value.bias

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, global_attention_mask=None, token_type_ids=None,
                position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        output = self.longformer(
            input_ids=input_ids, attention_mask=attention_mask, global_attention_mask=global_attention_mask,
            token_type_ids=token_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.lm_head(output.last_hidden_state)
        return LongformerMaskedLMOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=output.hidden_states, attentions=output.attentions,
            global_attentions=output.global_attentions,
        )


@dataclass
class LongformerSequenceOutput(SequenceClassifierOutput):
    global_attentions: tuple[torch.Tensor, ...] | None = None


class LongformerForSequenceClassification(LongformerTaskModel):
    objective = Objective.SEQUENCE_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.classifier = RobertaClassificationHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, global_attention_mask=None, token_type_ids=None,
                position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        tokens = input_ids if input_ids is not None else inputs_embeds
        if global_attention_mask is None and tokens is not None:
            # Let the classifier token read the entire sequence, including distant windows.
            global_attention_mask = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
            global_attention_mask[:, :1] = True
        output = self.longformer(
            input_ids=input_ids, attention_mask=attention_mask, global_attention_mask=global_attention_mask,
            token_type_ids=token_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(output.last_hidden_state)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return LongformerSequenceOutput(
            loss=loss, logits=logits, hidden_states=output.hidden_states, attentions=output.attentions,
            global_attentions=output.global_attentions,
        )


@dataclass
class LongformerTokenOutput(TokenClassifierOutput):
    global_attentions: tuple[torch.Tensor, ...] | None = None


class LongformerForTokenClassification(LongformerTaskModel):
    objective = Objective.TOKEN_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, global_attention_mask=None, token_type_ids=None,
                position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        output = self.longformer(
            input_ids=input_ids, attention_mask=attention_mask, global_attention_mask=global_attention_mask,
            token_type_ids=token_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(self.dropout(output.last_hidden_state))
        return LongformerTokenOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=output.hidden_states, attentions=output.attentions,
            global_attentions=output.global_attentions,
        )


def pair_separators(input_ids, separator):
    separators = input_ids.eq(separator)
    if not torch.all(separators.sum(-1) == 3):
        raise ValueError("Longformer requires three separators per pair or an explicit global_attention_mask")
    return separators


@dataclass
class LongformerQuestionAnsweringOutput(QuestionAnsweringModelOutput):
    global_attentions: tuple[torch.Tensor, ...] | None = None


class LongformerForQuestionAnswering(LongformerTaskModel):
    objective = Objective.QUESTION_ANSWERING

    def __init__(self, config):
        super().__init__(config)
        self.qa_outputs = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, global_attention_mask=None, token_type_ids=None,
                position_ids=None, inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        if global_attention_mask is None and input_ids is not None:
            separators = pair_separators(input_ids, self.config.sep_token_id)
            global_attention_mask = separators.cumsum(-1).eq(0)
        output = self.longformer(
            input_ids=input_ids, attention_mask=attention_mask, global_attention_mask=global_attention_mask,
            token_type_ids=token_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        start, end = (scores.contiguous() for scores in self.qa_outputs(output.last_hidden_state).unbind(-1))
        return LongformerQuestionAnsweringOutput(
            loss=self.loss_function(start, end, start_positions, end_positions, **kwargs),
            start_logits=start, end_logits=end, hidden_states=output.hidden_states, attentions=output.attentions,
            global_attentions=output.global_attentions,
        )


@dataclass
class LongformerChoiceOutput(MultipleChoiceModelOutput):
    global_attentions: tuple[torch.Tensor, ...] | None = None


class LongformerForMultipleChoice(LongformerTaskModel):
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, global_attention_mask=None, token_type_ids=None,
                position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(
            input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds,
            global_attention_mask=global_attention_mask,
        )
        if global_attention_mask is None and input_ids is not None:
            # The candidate follows the two separator tokens between the paired sequences.
            separators = pair_separators(inputs["input_ids"], self.config.sep_token_id)
            positions = torch.arange(separators.shape[-1], device=separators.device)
            inputs["global_attention_mask"] = positions > separators.long().argmax(-1, keepdim=True) + 1
        encoded = self.longformer(**inputs, **kwargs)
        scores = self.classifier(self.dropout(encoded.pooler_output))
        result = multiple_choice_output(scores, choices, encoded, labels)
        return LongformerChoiceOutput(**result, global_attentions=encoded.global_attentions)
