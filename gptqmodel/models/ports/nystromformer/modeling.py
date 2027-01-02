# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel.capabilities import EAGER
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import Objective

from ..bert_decoders.modeling import BertPredictionHead
from ..native.roberta.configuration_roberta import RobertaConfig
from ..native.roberta.modeling_roberta import (
    RobertaFFNOutput,
    RobertaIntermediate,
    RobertaModelBase,
    RobertaOutput,
    RobertaSelfAttn,
)
from ..runtime import (
    BaseModelOutput,
    GenericForQuestionAnswering,
    GradientCheckpointingLayer,
    MaskedLMOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output
from .checkpoint import checkpoint_key


class NystromformerConfig(RobertaConfig):
    model_type = "nystromformer"
    vocab_size: int = 30000
    hidden_act: str = "gelu_new"
    max_position_embeddings: int = 510
    layer_norm_eps: float = 1e-5
    num_landmarks: int = 64
    segment_means_seq_len: int = 64
    conv_kernel_size: int | None = 65


class NystromformerEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.token_embedding = nn.Embedding(config.vocab, width, config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings + 2, width)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, width)
        self.LayerNorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x, token_type_ids, position_ids):
        if token_type_ids is None:
            token_type_ids = torch.zeros(x.shape[:2], device=x.device, dtype=torch.long)
        if position_ids is None:
            position_ids = torch.arange(2, x.size(1) + 2, device=x.device)
        x = x + self.token_type_embeddings(token_type_ids) + self.position_embeddings(position_ids)
        return self.dropout(self.LayerNorm(x))


class NystromformerSelfAttn(RobertaSelfAttn):
    def __init__(self, config):
        super().__init__(config)
        size = config.conv_kernel_size
        self.conv = None
        if size is not None:
            if size < 1 or size % 2 == 0:
                raise ValueError("The value convolution requires a positive odd kernel size")
            self.conv = nn.Conv2d(
                self.attn_heads, self.attn_heads, (size, 1), padding=(size // 2, 0),
                groups=self.attn_heads, bias=False,
            )

    def forward(self, x, attention_mask=None):
        def split(tensor):
            return tensor.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

        scale = self.head_dim ** 0.25
        q, k, v = split(self.q(x)) / scale, split(self.k(x)) / scale, split(self.v(x))
        scores = q @ k.transpose(-1, -2)
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
        weights = self.dropout(scores.softmax(-1))
        context = weights @ v
        if self.conv is not None:
            context = context + self.conv(v)
        return context.transpose(1, 2).reshape_as(x), weights


class NystromformerLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.attn = nn.ModuleDict({
            "self": NystromformerSelfAttn(config),
            "output": RobertaOutput(config, config.hidden_size),
        })
        self.intermediate = RobertaIntermediate(config)
        self.output = RobertaFFNOutput(config, config.intermediate_size)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        context, _ = self.attn.self(hidden_states, attention_mask=attention_mask)
        x = self.attn.output(context, hidden_states)
        return self.output(self.intermediate(x), x)


class NystromformerModel(RobertaModelBase):
    config_class = NystromformerConfig
    base_model_prefix = "nystromformer"
    attn_features = EAGER
    no_split_modules = ["NystromformerLayer"]
    _can_record_outputs = {"hidden_states": NystromformerLayer, "attentions": NystromformerSelfAttn}

    def __init__(self, config):
        super().__init__(config)
        if config.num_landmarks != config.segment_means_seq_len:
            raise ValueError("Only Nystromformer full attention checkpoints are supported")
        if config.hidden_size % config.attn_heads:
            raise ValueError("The hidden width must divide evenly into attention heads")
        self.embeddings = NystromformerEmbeddings(config)
        self.encoder = nn.ModuleDict({"layer": nn.ModuleList(
            NystromformerLayer(config) for _ in range(config.layers_hidden)
        )})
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
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                output_attentions=None, output_hidden_states=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        x = self.embeddings.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        x = self.embeddings(x, token_type_ids, position_ids)
        mask = None if attention_mask is None else attention_mask[:, None, None, :].bool()
        for layer in self.encoder.layer:
            x = layer(x, attention_mask=mask)
        return BaseModelOutput(last_hidden_state=x)


class NystromformerTaskModel(RobertaModelBase):
    config_class = NystromformerConfig
    base_model_prefix = "nystromformer"
    attn_features = EAGER
    no_split_modules = NystromformerModel.no_split_modules

    def __init__(self, config):
        super().__init__(config)
        self.nystromformer = NystromformerModel(config)

    def get_input_embeddings(self):
        return self.nystromformer.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.nystromformer.set_input_embeddings(value)


class NystromformerForMaskedLM(NystromformerTaskModel):
    objective = Objective.MASKED_LM
    shared_parameters = {"cls.predictions.decoder.bias": "cls.predictions.bias"}
    _tied_weights_keys = {
        "cls.predictions.decoder.weight": "nystromformer.embeddings.token_embedding.weight",
    }

    def __init__(self, config):
        super().__init__(config)
        self.cls = nn.ModuleDict({"predictions": BertPredictionHead(config, with_transform=True)})
        self.post_init()

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.nystromformer(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.cls.predictions(encoded.last_hidden_state)
        return MaskedLMOutput(
            logits=logits, loss=None if labels is None else aligned_cross_entropy(logits, labels),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class NystromformerClassificationHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.labels)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, x):
        pooled = self.dense(self.dropout(x[:, 0]))
        return self.out_proj(self.dropout(self.activation(pooled)))


class NystromformerForSequenceClassification(NystromformerTaskModel):
    objective = Objective.SEQUENCE_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.classifier = NystromformerClassificationHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.nystromformer(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(encoded.last_hidden_state)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            logits=logits, loss=loss, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class NystromformerForTokenClassification(NystromformerTaskModel):
    objective = Objective.TOKEN_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.nystromformer(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            logits=logits, loss=None if labels is None else aligned_cross_entropy(logits, labels),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class NystromformerForQuestionAnswering(GenericForQuestionAnswering, RobertaModelBase):
    config_class = NystromformerConfig
    base_model_class = NystromformerModel
    base_model_prefix = "nystromformer"
    attn_features = EAGER
    no_split_modules = NystromformerModel.no_split_modules

    def __init__(self, config):
        if config.labels != 2:
            raise ValueError("Nystromformer question answering requires two scores per token")
        super().__init__(config)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, start_positions=start_positions,
            end_positions=end_positions, **kwargs,
        )


class NystromformerForMultipleChoice(NystromformerTaskModel):
    def __init__(self, config):
        super().__init__(config)
        self.pre_classifier = nn.Linear(config.hidden_size, config.hidden_size)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds)
        encoded = self.nystromformer(**inputs, **kwargs)
        pooled = self.pre_classifier(encoded.last_hidden_state[:, 0]).relu()
        return multiple_choice_output(self.classifier(pooled), choices, encoded, labels)
