# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel_torch.execution_traits import Objective
from gptqmodel_torch.nn import positions_from_nonpadding_ids

from ..native.roberta.configuration_roberta import RobertaConfig
from ..native.roberta.modeling_roberta import (
    RobertaClassificationHead,
    RobertaEncoder,
    RobertaLMHead,
    RobertaModelBase,
    RobertaPooler,
)
from ..runtime import (
    BaseModelOutputWithPooling,
    MaskedLMOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output
from ..t5.modeling import T5RelativeAttnBias
from .checkpoint import checkpoint_key


class MPNetConfig(RobertaConfig):
    model_type = "mpnet"
    vocab_size: int = 30527
    max_position_embeddings: int = 514
    relative_attention_num_buckets: int = 32
    layer_norm_eps: float = 1e-5
    use_cache: bool = False


class MPNetEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size, config.pad_token_id)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids, position_ids, inputs_embeds):
        padding = self.token_embedding.padding_idx
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        if position_ids is None:
            if input_ids is None:
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + padding + 1
            else:
                position_ids = positions_from_nonpadding_ids(input_ids, padding, 0)
        return self.dropout(self.LayerNorm(inputs_embeds + self.position_embeddings(position_ids)))


class MPNetBias(T5RelativeAttnBias):
    def __init__(self, config):
        nn.Embedding.__init__(self, config.relative_attention_num_buckets, config.attn_heads)
        self.bidirectional = True
        self.max_distance = 128


class MPNetModel(RobertaModelBase):
    config_class = MPNetConfig
    base_model_prefix = "mpnet"

    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("MPNet requires bidirectional self-attention")
        self.embeddings = MPNetEmbeddings(config)
        self.encoder = RobertaEncoder(config)
        self.encoder.relative_attn_bias = MPNetBias(config)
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
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
                output_attentions=None, output_hidden_states=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("MPNet expects exactly one of input_ids and inputs_embeds")
        x = self.embeddings(input_ids, position_ids, inputs_embeds)
        # Relative distances use sequence offsets even for explicitly positioned tokens.
        offsets = torch.arange(x.shape[1], device=x.device)
        bias = self.encoder.relative_attn_bias(offsets, offsets)
        mask = create_bidirectional_mask(self.config, x, attention_mask)
        if mask is not None:
            if mask.dtype == torch.bool:
                bias = bias.masked_fill(~mask, torch.finfo(x.dtype).min)
            else:
                bias = bias + mask
        encoded = self.encoder(x, attention_mask=bias, **kwargs)
        hidden = encoded.last_hidden_state
        pooled = self.pooler(hidden) if self.pooler is not None else None
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=pooled)


class MPNetTaskModel(RobertaModelBase):
    config_class = MPNetConfig
    base_model_prefix = "mpnet"
    _normalize_checkpoint_state_dict = staticmethod(MPNetModel._normalize_checkpoint_state_dict)

    def __init__(self, config, *, add_pooling_layer=False):
        super().__init__(config)
        self.mpnet = MPNetModel(config, add_pooling_layer=add_pooling_layer)

    def get_input_embeddings(self):
        return self.mpnet.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.mpnet.set_input_embeddings(value)


class MPNetForMaskedLM(MPNetTaskModel):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {
        "lm_head.decoder.weight": "mpnet.embeddings.token_embedding.weight",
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
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        output = self.mpnet(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.lm_head(output.last_hidden_state)
        return MaskedLMOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=output.hidden_states, attentions=output.attentions,
        )


class MPNetForSequenceClassification(MPNetTaskModel):
    objective = Objective.SEQUENCE_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.classifier = RobertaClassificationHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        output = self.mpnet(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(output.last_hidden_state)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=output.hidden_states, attentions=output.attentions,
        )


class MPNetForTokenClassification(MPNetTaskModel):
    objective = Objective.TOKEN_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        output = self.mpnet(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(self.dropout(output.last_hidden_state))
        return TokenClassifierOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=output.hidden_states, attentions=output.attentions,
        )


class MPNetForQuestionAnswering(MPNetTaskModel):
    objective = Objective.QUESTION_ANSWERING

    def __init__(self, config):
        super().__init__(config)
        self.qa_outputs = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
                start_positions=None, end_positions=None, **kwargs):
        output = self.mpnet(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        spans = self.qa_outputs(output.last_hidden_state)
        start, end = (scores.contiguous() for scores in spans.unbind(-1))
        return QuestionAnsweringModelOutput(
            loss=self.loss_function(start, end, start_positions, end_positions, **kwargs),
            start_logits=start, end_logits=end, hidden_states=output.hidden_states, attentions=output.attentions,
        )


class MPNetForMultipleChoice(MPNetTaskModel):
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, inputs_embeds=inputs_embeds,
        )
        encoded = self.mpnet(**inputs, **kwargs)
        scores = self.classifier(self.dropout(encoded.pooler_output))
        return multiple_choice_output(scores, choices, encoded, labels)
