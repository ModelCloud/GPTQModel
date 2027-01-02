# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..bert.checkpoint import checkpoint_key
from ..bert_decoders.modeling import BertPredictionHead
from ..configuration import ModelingConfig
from ..native.auto import NativeModelBase
from ..native.roberta.modeling_roberta import RobertaFFNOutput, RobertaIntermediate, RobertaPooler
from ..runtime import (
    BaseModelOutputWithPooling,
    GenericForQuestionAnswering,
    MaskedLMOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output


class FNetConfig(ModelingConfig):
    model_type = "fnet"
    vocab_size: int = 32000
    hidden_size: int = 768
    num_hidden_layers: int = 12
    intermediate_size: int = 3072
    hidden_act: str = "gelu_new"
    hidden_dropout_prob: float = 0.1
    max_position_embeddings: int = 512
    type_vocab_size: int = 4
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12
    pad_token_id: int = 3
    bos_token_id: int = 1
    eos_token_id: int = 2
    tie_word_embeddings: bool = True
    use_tpu_fourier_optimizations: bool = False

    @property
    def embedding_size(self):
        return self.hidden_size


class FNetEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.token_embedding = nn.Embedding(config.vocab, width, config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, width)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, width)
        self.LayerNorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.projection = nn.Linear(width, width)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids, token_type_ids, position_ids, inputs_embeds):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("FNet requires exactly one of input_ids and inputs_embeds")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if position_ids is None:
            position_ids = torch.arange(x.shape[1], device=x.device)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(position_ids)
        x = x + self.token_type_embeddings(token_type_ids) + self.position_embeddings(position_ids)
        return self.dropout(self.projection(self.LayerNorm(x)))


class FNetLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fourier = nn.Module()
        self.fourier.output = nn.Module()
        self.fourier.output.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.intermediate = RobertaIntermediate(config)
        self.output = RobertaFFNOutput(config, config.intermediate_size)

    def forward(self, hidden_states, **kwargs):
        # FFT spans tokens and channels independently for every sequence.
        x = hidden_states.float() if hidden_states.dtype in (torch.float16, torch.bfloat16) else hidden_states
        mixed = torch.fft.fftn(x, dim=(-2, -1)).real.to(hidden_states.dtype)
        x = self.fourier.output.LayerNorm(hidden_states + mixed)
        return self.output(self.intermediate(x), x)


class FNetModel(NativeModelBase):
    config_class = FNetConfig
    base_model_prefix = "fnet"
    _can_record_outputs = {"hidden_states": FNetLayer}
    no_split_modules = ["FNetLayer"]
    attn_features = frozenset()

    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        if config.use_tpu_fourier_optimizations:
            raise ValueError("FNet requires the FFT path without TPU Fourier optimizations")
        self.embeddings = FNetEmbeddings(config)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(FNetLayer(config) for _ in range(config.layers_hidden))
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
    def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                output_hidden_states=None, **kwargs):
        x = self.embeddings(input_ids, token_type_ids, position_ids, inputs_embeds)
        for layer in self.encoder.layer:
            x = layer(x)
        pooled = self.pooler(x) if self.pooler is not None else None
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=pooled)


class FNetTaskModel(NativeModelBase):
    config_class = FNetConfig
    base_model_prefix = "fnet"
    attn_features = frozenset()

    def __init__(self, config):
        super().__init__(config)
        self.fnet = FNetModel(config)

    def get_input_embeddings(self):
        return self.fnet.get_input_embeddings()

    @can_return_tuple
    def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.fnet(
            input_ids=input_ids, token_type_ids=token_type_ids, position_ids=position_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        return self._predict(encoded, labels)


class FNetForMaskedLM(FNetTaskModel):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {
        "cls.predictions.decoder.weight": "fnet.embeddings.token_embedding.weight",
        "cls.predictions.decoder.bias": "cls.predictions.bias",
    }

    def __init__(self, config):
        super().__init__(config)
        self.cls = nn.Module()
        self.cls.predictions = BertPredictionHead(config, with_transform=True)
        self.post_init()

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    def _predict(self, encoded, labels):
        logits = self.cls.predictions(encoded.last_hidden_state)
        return MaskedLMOutput(
            logits=logits, hidden_states=encoded.hidden_states,
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
        )


class FNetClassificationBase(FNetTaskModel):
    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()


class FNetForTokenClassification(FNetClassificationBase):
    objective = Objective.TOKEN_CLASSIFICATION

    def _predict(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            logits=logits, hidden_states=encoded.hidden_states,
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
        )


class FNetForSequenceClassification(FNetClassificationBase):
    objective = Objective.SEQUENCE_CLASSIFICATION

    def _predict(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.pooler_output))
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(logits=logits, loss=loss, hidden_states=encoded.hidden_states)


class FNetForQuestionAnswering(GenericForQuestionAnswering, NativeModelBase):
    config_class = FNetConfig
    base_model_prefix = "fnet"
    base_model_class = FNetModel
    attn_features = frozenset()

    def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, token_type_ids=token_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds,
            start_positions=start_positions, end_positions=end_positions, **kwargs,
        )


class FNetForMultipleChoice(FNetTaskModel):
    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(
            input_ids=input_ids, token_type_ids=token_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds,
        )
        encoded = self.fnet(**inputs, **kwargs)
        scores = self.classifier(self.dropout(encoded.pooler_output))
        return multiple_choice_output(scores, choices, encoded, labels)
