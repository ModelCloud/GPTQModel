# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import encoder_eager_attn
from gptqmodel_torch.bert_layers import BertPredictionTransform
from gptqmodel_torch.execution_traits import Objective

from ..bert.checkpoint import checkpoint_key
from ..bert_decoders.configuration import BertConfig
from ..native.roberta.modeling_roberta import RobertaModelBase
from ..runtime import (
    BaseModelOutputWithPooling,
    GenericForQuestionAnswering,
    MaskedLMOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime.loss import ForSequenceClassificationLoss, aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output


class MobileBertConfig(BertConfig):
    model_type = "mobilebert"
    hidden_size: int = 512
    embedding_size: int = 128
    intra_bottleneck_size: int = 128
    num_hidden_layers: int = 24
    num_attention_heads: int = 4
    intermediate_size: int = 512
    hidden_act: str = "relu"
    hidden_dropout_prob: float = 0.0
    normalization_type: str = "no_norm"
    num_feedforward_networks: int = 4
    trigram_input: bool = True
    classifier_activation: bool = False
    use_bottleneck: bool = True
    use_bottleneck_attention: bool = False
    key_query_shared_bottleneck: bool = True
    use_cache: bool = False


class Affine(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return x * self.weight + self.bias


def _norm(config, width):
    if config.normalization_type == "no_norm":
        return Affine(width)
    if config.normalization_type == "layer_norm":
        return nn.LayerNorm(width, eps=config.layer_norm_eps)
    raise ValueError("Unknown MobileBERT normalization")


class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab, config.embedding_size, config.pad_token_id)
        self.trigram = config.trigram_input
        self.embedding_transformation = nn.Linear(config.embedding_size * (3 if self.trigram else 1), config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.LayerNorm = _norm(config, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x, positions, types):
        if self.trigram:
            padded = F.pad(x, (0, 0, 1, 1))
            x = torch.cat((padded[:, 2:], x, padded[:, :-2]), -1)
        if self.trigram or x.size(-1) != self.position_embeddings.embedding_dim:
            x = self.embedding_transformation(x)
        if positions is None:
            positions = torch.arange(x.size(1), device=x.device)
        if types is None:
            types = torch.zeros(x.shape[:2], dtype=torch.long, device=x.device)
        x = x + self.position_embeddings(positions) + self.token_type_embeddings(types)
        return self.dropout(self.LayerNorm(x))


class Projection(nn.Module):
    def __init__(self, config, source, target, name="dense"):
        super().__init__()
        self.name = name
        self.add_module(name, nn.Linear(source, target))
        self.LayerNorm = _norm(config, target)

    def forward(self, x, residual=None):
        x = getattr(self, self.name)(x)
        return self.LayerNorm(x if residual is None else x + residual)


class MobileAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.intra_bottleneck_size
        self.attn_heads = config.attn_heads
        self.head_dim = width // self.attn_heads
        self.is_causal = False
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(config.hidden_size, width)

    def forward(self, shared, values, attention_mask=None, **kwargs):
        def split(x):
            return x.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

        kernel = self.config.attention_plan.kernel or encoder_eager_attn
        context, weights = kernel(
            self, split(self.q(shared)), split(self.k(shared)), split(self.v(values)), attention_mask,
            scaling=self.head_dim**-0.5, dropout=self.config.attention_probs_dropout_prob if self.training else 0.,
            **kwargs,
        )
        return context.reshape_as(shared), weights


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.intra_bottleneck_size
        self.intermediate = nn.Module()
        self.intermediate.up = nn.Linear(width, config.intermediate_size)
        self.activation = ACT2FN[config.hidden_act]
        self.output = Projection(config, config.intermediate_size, width, "down")

    def forward(self, x):
        return self.output(self.activation(self.intermediate.up(x)), x)


class MobileLayer(FeedForward):
    def __init__(self, config):
        super().__init__(config)
        width = config.intra_bottleneck_size
        self.bottleneck = nn.Module()
        self.bottleneck.input = Projection(config, config.hidden_size, width)
        self.bottleneck.attention = Projection(config, config.hidden_size, width)
        self.attention = nn.Module()
        self.attention.self = MobileAttn(config)
        self.attention.output = Projection(config, width, width, "out")
        self.ffn = nn.ModuleList(FeedForward(config) for _ in range(config.num_feedforward_networks - 1))
        self.output.bottleneck = Projection(config, width, config.hidden_size)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        residual = self.bottleneck.input(hidden_states)
        shared = self.bottleneck.attention(hidden_states)
        context, _ = self.attention.self(shared, hidden_states, attention_mask, **kwargs)
        x = self.attention.output(context, residual)
        for block in self.ffn:
            x = block(x)
        return self.output.bottleneck(super().forward(x), hidden_states)


class MobileBertModel(RobertaModelBase):
    config_class = MobileBertConfig
    base_model_prefix = "mobilebert"
    no_split_modules = ["MobileLayer"]
    _can_record_outputs = {"hidden_states": MobileLayer, "attentions": MobileAttn}

    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        if (config.is_decoder or config.add_cross_attention or not config.use_bottleneck
                or config.use_bottleneck_attention or not config.key_query_shared_bottleneck
                or config.intra_bottleneck_size % config.attn_heads or config.num_feedforward_networks < 1):
            raise ValueError("MobileBERT requires bidirectional shared Q/K bottlenecks and valid feed-forward depth")
        self.embeddings = Embeddings(config)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(MobileLayer(config) for _ in range(config.layers_hidden))
        self.pooler = nn.Module() if add_pooling_layer else None
        if add_pooling_layer and config.classifier_activation:
            self.pooler.dense = nn.Linear(config.hidden_size, config.hidden_size)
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
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        tokens = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        x = self.embeddings(tokens, position_ids, token_type_ids)
        mask = create_bidirectional_mask(self.config, x, attention_mask)
        for layer in self.encoder.layer:
            x = layer(x, attention_mask=mask, **kwargs)
        pooled = x[:, 0] if self.pooler is not None else None
        if hasattr(self.pooler, "dense"):
            pooled = self.pooler.dense(pooled).tanh()
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=pooled)


class MobileBertPredictionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.transform = BertPredictionTransform(
            config.hidden_size, config.hidden_size, config.layer_norm_eps, ACT2FN[config.hidden_act],
        )
        self.dense = nn.Linear(config.vocab, config.hidden_size - config.embedding_size, bias=False)
        self.decoder = nn.Linear(config.embedding_size, config.vocab)
        self.bias = self.decoder.bias

    def forward(self, hidden):
        # Only the first embedding_size columns share the input token table.
        weight = torch.cat((self.decoder.weight, self.dense.weight.t()), dim=1)
        return F.linear(self.transform(hidden), weight, self.bias)


class MobileBertTaskModel(RobertaModelBase):
    config_class = MobileBertConfig
    base_model_prefix = "mobilebert"
    no_split_modules = MobileBertModel.no_split_modules
    _normalize_checkpoint_state_dict = staticmethod(MobileBertModel._normalize_checkpoint_state_dict)

    def __init__(self, config, add_pooling_layer=False):
        super().__init__(config)
        self.mobilebert = MobileBertModel(config, add_pooling_layer=add_pooling_layer)

    def get_input_embeddings(self):
        return self.mobilebert.get_input_embeddings()


class MobileBertForMaskedLM(MobileBertTaskModel):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {
        "cls.predictions.decoder.weight": "mobilebert.embeddings.token_embedding.weight",
        "cls.predictions.decoder.bias": "cls.predictions.bias",
    }

    def __init__(self, config):
        super().__init__(config)
        self.cls = nn.Module()
        self.cls.predictions = MobileBertPredictionHead(config)
        self.post_init()

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.mobilebert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.cls.predictions(encoded.last_hidden_state)
        return MaskedLMOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class _MobileBertClassifier(MobileBertTaskModel):
    def __init__(self, config, add_pooling_layer):
        super().__init__(config, add_pooling_layer=add_pooling_layer)
        self.num_labels = config.num_labels
        self.dropout = nn.Dropout(
            config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        )
        self.classifier = nn.Linear(config.hidden_size, self.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.mobilebert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        return self._classify(encoded, labels)


class MobileBertForTokenClassification(_MobileBertClassifier):
    objective = Objective.TOKEN_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config, add_pooling_layer=False)

    def _classify(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class MobileBertForSequenceClassification(_MobileBertClassifier):
    objective = Objective.SEQUENCE_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)

    def _classify(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.pooler_output))
        return SequenceClassifierOutput(
            logits=logits, loss=ForSequenceClassificationLoss(labels, logits, self.config) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class MobileBertForQuestionAnswering(GenericForQuestionAnswering, RobertaModelBase):
    objective = Objective.QUESTION_ANSWERING
    config_class = MobileBertConfig
    base_model_prefix = "mobilebert"
    no_split_modules = MobileBertModel.no_split_modules
    _normalize_checkpoint_state_dict = staticmethod(MobileBertModel._normalize_checkpoint_state_dict)

    def _build_base_model(self, config):
        if config.num_labels != 2:
            raise ValueError("MobileBERT question answering requires two labels for start and end positions")
        return MobileBertModel(config, add_pooling_layer=False)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None,
                position_ids=None, inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds,
            start_positions=start_positions, end_positions=end_positions, **kwargs,
        )


class MobileBertForMultipleChoice(MobileBertTaskModel):
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)
        dropout = config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds)
        encoded = self.mobilebert(**inputs, **kwargs)
        scores = self.classifier(self.dropout(encoded.pooler_output))
        return multiple_choice_output(scores, choices, encoded, labels)
