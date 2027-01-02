# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ConvBERT encoders with parallel token attention and dynamic convolution."""

from copy import copy

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import encoder_eager_attn
from gptqmodel_torch.bert_layers import BertPredictionTransform
from gptqmodel_torch.execution_traits import Objective

from ..bert.checkpoint import checkpoint_key
from ..bert_decoders.configuration import BertConfig
from ..native.gpt2.modeling_gpt2 import GPT2SequenceSummary
from ..native.roberta.modeling_roberta import (
    RobertaAttn,
    RobertaClassificationHead,
    RobertaEmbeddings,
    RobertaEncoder,
    RobertaFFNOutput,
    RobertaIntermediate,
    RobertaLayer,
    RobertaModelBase,
    RobertaOutput,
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
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output


class ConvBertConfig(BertConfig):
    model_type = "convbert"
    embedding_size: int = 768
    head_ratio: int = 2
    conv_kernel_size: int = 9
    num_groups: int = 1
    use_cache: bool = False
    summary_type: str = "last"
    summary_use_proj: bool = False
    summary_proj_to_labels: bool = False
    summary_activation: str | None = None
    summary_first_dropout: float = 0.0
    summary_last_dropout: float = 0.0


class SpanKeys(nn.Module):
    def __init__(self, width, channels, kernel):
        super().__init__()
        self.depthwise = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width, bias=False)
        self.pointwise = nn.Conv1d(width, channels, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(channels, 1))

    def forward(self, x):
        features = self.pointwise(self.depthwise(x.transpose(1, 2)))
        return (features + self.bias).transpose(1, 2)


class ConvBertSelfAttn(nn.Module):
    is_causal = False

    def __init__(self, config, index):
        super().__init__()
        self.config = config
        self.layer_idx = index
        self.attn_heads = max(1, config.attn_heads // config.head_ratio)
        width = config.hidden_size
        channels = width // 2
        self.head_dim = channels // self.attn_heads
        self.kernel = config.conv_kernel_size
        self.scaling = self.head_dim**-0.5
        self.q = nn.Linear(width, channels)
        self.k = nn.Linear(width, channels)
        self.v = nn.Linear(width, channels)
        self.key_conv_attn_layer = SpanKeys(width, channels, self.kernel)
        self.conv_kernel_layer = nn.Linear(channels, self.attn_heads * self.kernel)
        self.conv_out_layer = nn.Linear(width, channels)

    def forward(self, hidden_states, attention_mask=None, cache=None, encoder_hidden_states=None, **kwargs):
        shape = (*hidden_states.shape[:2], self.attn_heads, self.head_dim)
        query = self.q(hidden_states)
        key = self.k(hidden_states)
        value = self.v(hidden_states)
        attn = self.config.attention_plan.kernel or encoder_eager_attn
        context, weights = attn(
            self, *(tensor.reshape(shape).transpose(1, 2) for tensor in (query, key, value)),
            attention_mask, scaling=self.scaling,
            dropout=self.config.attention_probs_dropout_prob if self.training else 0.0, **kwargs,
        )
        # Predict a separate distribution over neighbouring positions per token and head.
        logits = self.conv_kernel_layer(query * self.key_conv_attn_layer(hidden_states))
        kernels = logits.reshape(*shape[:-1], self.kernel).softmax(-1)
        radius = self.kernel // 2
        values = self.conv_out_layer(hidden_states).reshape(shape)
        spans = F.pad(values, (0, 0, 0, 0, radius, radius)).unfold(1, self.kernel, 1)
        local = (spans * kernels.unsqueeze(-2)).sum(-1)
        return torch.cat((context, local), dim=2).flatten(2), weights


class ConvBertAttn(nn.Module):
    forward = RobertaAttn.forward

    def __init__(self, config, index):
        super().__init__()
        self.self = ConvBertSelfAttn(config, index)
        self.output = RobertaOutput(config, config.hidden_size)


class ConvBertLayer(GradientCheckpointingLayer):
    forward = RobertaLayer.forward

    def __init__(self, config, index):
        super().__init__()
        self.attention = ConvBertAttn(config, index)
        self.intermediate = RobertaIntermediate(config)
        self.output = RobertaFFNOutput(config, config.intermediate_size)


class ConvBertEncoder(nn.Module):
    forward = RobertaEncoder.forward

    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList(ConvBertLayer(config, i) for i in range(config.layers_hidden))


class ConvBertModel(RobertaModelBase):
    config_class = ConvBertConfig
    base_model_prefix = "convbert"
    no_split_modules = ["ConvBertLayer"]
    _can_record_outputs = {"hidden_states": ConvBertLayer, "attentions": ConvBertSelfAttn}

    def __init__(self, config):
        super().__init__(config)
        if config.is_decoder or config.add_cross_attention or config.num_groups != 1:
            raise ValueError("ConvBERT requires a bidirectional encoder with ungrouped feed-forward layers")
        if config.head_ratio < 1 or config.hidden_size % (2 * max(1, config.attn_heads // config.head_ratio)):
            raise ValueError("ConvBERT needs equal head widths across both branches")
        if config.conv_kernel_size < 1 or config.conv_kernel_size % 2 == 0:
            raise ValueError("ConvBERT requires an odd positive kernel size")
        embedding_config = copy(config)
        embedding_config.hidden_size = config.embedding_size
        self.embeddings = RobertaEmbeddings(embedding_config)
        self.embeddings.position_embeddings.padding_idx = None
        self.embeddings_project = (nn.Linear(config.embedding_size, config.hidden_size)
                                   if config.embedding_size != config.hidden_size else nn.Identity())
        self.encoder = ConvBertEncoder(config)
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {checkpoint_key(name): value for name, value in state_dict.items()}

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, output_attentions=None, output_hidden_states=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide one input representation")
        if position_ids is None:
            tokens = input_ids if input_ids is not None else inputs_embeds
            position_ids = self.embeddings.position_ids[:, :tokens.shape[1]]
        x = self.embeddings_project(self.embeddings(input_ids, token_type_ids, position_ids, inputs_embeds))
        mask = create_bidirectional_mask(self.config, x, attention_mask)
        encoded = self.encoder(x, attention_mask=mask, **kwargs)
        return BaseModelOutput(last_hidden_state=encoded.last_hidden_state)


class ConvBertTaskModel(RobertaModelBase):
    config_class = ConvBertConfig
    base_model_prefix = "convbert"
    no_split_modules = ConvBertModel.no_split_modules
    _normalize_checkpoint_state_dict = staticmethod(ConvBertModel._normalize_checkpoint_state_dict)

    def __init__(self, config):
        super().__init__(config)
        self.convbert = ConvBertModel(config)

    def get_input_embeddings(self):
        return self.convbert.get_input_embeddings()


class ConvBertForMaskedLM(ConvBertTaskModel):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {"generator_lm_head.weight": "convbert.embeddings.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.generator_predictions = BertPredictionTransform(
            config.hidden_size, config.embedding_size, config.layer_norm_eps, ACT2FN["gelu"],
        )
        self.generator_lm_head = nn.Linear(config.embedding_size, config.vocab)
        self.post_init()

    def get_output_embeddings(self):
        return self.generator_lm_head

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.convbert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.generator_lm_head(self.generator_predictions(encoded.last_hidden_state))
        return MaskedLMOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ConvBertClassificationHead(RobertaClassificationHead):
    def __init__(self, config):
        super().__init__(config)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        pooled = self.activation(self.dense(self.dropout(hidden_states[:, 0])))
        return self.out_proj(self.dropout(pooled))


class ConvBertForSequenceClassification(ConvBertTaskModel):
    objective = Objective.SEQUENCE_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        self.classifier = ConvBertClassificationHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.convbert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(encoded.last_hidden_state)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            logits=logits, loss=loss, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ConvBertForTokenClassification(ConvBertTaskModel):
    objective = Objective.TOKEN_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config)
        probability = config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        self.dropout = nn.Dropout(probability)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.convbert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ConvBertForQuestionAnswering(GenericForQuestionAnswering, RobertaModelBase):
    config_class = ConvBertConfig
    base_model_class = ConvBertModel
    base_model_prefix = "convbert"
    no_split_modules = ConvBertModel.no_split_modules
    _normalize_checkpoint_state_dict = staticmethod(ConvBertModel._normalize_checkpoint_state_dict)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, start_positions=start_positions,
            end_positions=end_positions, **kwargs,
        )


class ConvBertForMultipleChoice(ConvBertTaskModel):
    def __init__(self, config):
        super().__init__(config)
        if config.summary_type not in {"first", "last", "mean", "cls_index"}:
            raise ValueError(f"Unsupported ConvBERT summary type {config.summary_type!r}")
        if config.summary_use_proj and config.summary_proj_to_labels and config.labels != config.hidden_size:
            raise ValueError("ConvBERT multiple choice requires a hidden-width summary")
        self.sequence_summary = GPT2SequenceSummary(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds)
        encoded = self.convbert(**inputs, **kwargs)
        scores = self.classifier(self.sequence_summary(encoded.last_hidden_state))
        return multiple_choice_output(scores, choices, encoded, labels)
