# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""mBART translation with learned positions and pre-norm attention."""

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import (
    BartClassificationHead,
    BartForQuestionAnswering,
    BartLearnedPositionalEmbedding,
    BartVocabularyMixin,
    _head_fields,
)
from ..runtime import (
    BaseModelOutput,
    GenerationMixin,
    Seq2SeqLMOutput,
    Seq2SeqModelOutput,
    Seq2SeqSequenceClassifierOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_padding_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..runtime.loss import seq2seq_logits_and_loss
from ..seq_decoders.configuration import MBartConfig
from ..speech_to_text.modeling import Speech2TextDecoder, Speech2TextStack
from .configuration import MBartStackConfig


def shift_translation_tokens(ids, pad_token_id):
    if ids.size(1) == 0:
        raise ValueError("mBART requires a nonempty token sequence")
    tokens = ids.masked_fill(ids == -100, pad_token_id)
    last = (tokens.ne(pad_token_id).sum(dim=1, keepdim=True) - 1).clamp_min(0)
    return torch.cat((tokens.gather(1, last), tokens[:, :-1]), dim=1)


class _MBartStack:
    @staticmethod
    def build_position_embedding(config):
        return BartLearnedPositionalEmbedding(config.max_position_embeddings, config.hidden_size)

    def _text_input_states(self, input_ids, inputs_embeds, seen):
        hidden = self.token_embedding(input_ids) * self.embedding_scale if inputs_embeds is None else inputs_embeds
        if hidden.size(1) == 0:
            raise ValueError("mBART requires a nonempty token sequence")
        positions = self.position_embedding(hidden, seen)
        return self.token_embedding_layernorm(hidden + positions.to(hidden))


class MBartEncoder(_MBartStack, Speech2TextStack):
    encoder_inputs = EncoderInputTraits("input_ids", ("attention_mask", "inputs_embeds"))

    config_class = MBartStackConfig

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.token_embedding_layernorm = nn.LayerNorm(config.hidden_size)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one mBART encoder input representation")
        hidden = self._text_input_states(input_ids, inputs_embeds, 0)
        mask = create_bidirectional_padding_mask(self.config, hidden, attention_mask)
        return BaseModelOutput(last_hidden_state=self.run_layers(hidden, mask))


class MBartDecoder(_MBartStack, Speech2TextDecoder):
    config_class = MBartStackConfig

    def __init__(self, config):
        embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        super().__init__(config, token_embedding=embedding)
        self.token_embedding_layernorm = nn.LayerNorm(config.hidden_size)
        self.post_init()

    def input_states(self, input_ids, inputs_embeds, attention_mask, seen):
        return self._text_input_states(input_ids, inputs_embeds, seen)


class MBartModel(TypedModelBase):
    config_class = MBartConfig
    attn_features = SDPA
    _tied_weights_keys = {
        "encoder.token_embedding.weight": "shared.weight",
        "decoder.token_embedding.weight": "shared.weight",
    }

    def __init__(self, config):
        super().__init__(config)
        self.shared = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.encoder = MBartEncoder(MBartStackConfig.from_mbart(config))
        self.decoder = MBartDecoder(MBartStackConfig.from_mbart(config, decoder=True))
        self.post_init()

    def get_input_embeddings(self):
        return self.shared

    def set_input_embeddings(self, embeddings):
        self.shared = self.encoder.token_embedding = self.decoder.token_embedding = embeddings

    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, inputs_embeds=None, decoder_inputs_embeds=None,
                use_cache=None, **kwargs):
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Decoder input is required without source token IDs or labels")
            decoder_input_ids = shift_translation_tokens(input_ids, self.config.pad_token_id)
        if encoder_outputs is None:
            encoder_outputs = self.encoder(input_ids, attention_mask, inputs_embeds=inputs_embeds, **kwargs)
        elif isinstance(encoder_outputs, (list, tuple)):
            encoder_outputs = BaseModelOutput(*encoder_outputs)
        decoded = self.decoder(
            decoder_input_ids, decoder_attention_mask, memory=encoder_outputs.last_hidden_state,
            memory_attention_mask=attention_mask, cache=cache, inputs_embeds=decoder_inputs_embeds,
            use_cache=use_cache, **kwargs,
        )
        return Seq2SeqModelOutput(
            last_hidden_state=decoded.last_hidden_state, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
            decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state, encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )


class MBartForQuestionAnswering(BartForQuestionAnswering):
    objective = Objective.QUESTION_ANSWERING
    config_class = MBartConfig
    backbone_class = MBartModel
    attn_features = SDPA
    no_split_modules = ["Speech2TextLayer"]


class MBartForSequenceClassification(TypedModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = MBartConfig
    base_model_prefix = "model"
    attn_features = SDPA
    no_split_modules = ["Speech2TextLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.model = MBartModel(config)
        self.classification_head = BartClassificationHead(
            config.hidden_size, config.hidden_size, config.labels, config.classifier_dropout,
        )
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, decoder_inputs_embeds=None, labels=None, use_cache=False, **kwargs):
        outputs = self.model(
            input_ids, attention_mask, decoder_input_ids, decoder_attention_mask, encoder_outputs,
            decoder_inputs_embeds=decoder_inputs_embeds, use_cache=False if labels is not None else use_cache, **kwargs,
        )
        pooled = self.classification_head.pool_eos(outputs, input_ids, self.config.eos_token_id)
        logits = self.classification_head(pooled)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return Seq2SeqSequenceClassifierOutput(loss=loss, logits=logits, **_head_fields(outputs))


class MBartForConditionalGeneration(BartVocabularyMixin, TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = MBartConfig
    base_model_prefix = "model"
    attn_features = SDPA
    supports_gradient_checkpointing = True
    no_split_modules = ["Speech2TextLayer"]
    _tied_weights_keys = {"lm_head.weight": "model.shared.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = MBartModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.register_buffer("final_logits_bias", torch.zeros(1, config.vocab))
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if module is self:
            init.zeros_(self.final_logits_bias)

    def _resize_translation_head(self, vocab, mean_resizing):
        super()._resize_translation_head(vocab, mean_resizing)
        self.config.decoder_vocab_size = vocab

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_translation_tokens(labels, self.config.pad_token_id)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, inputs_embeds=None, decoder_inputs_embeds=None, labels=None,
                use_cache=None, logits_to_keep=0, **kwargs):
        if labels is not None:
            use_cache = False
            if decoder_input_ids is None and decoder_inputs_embeds is None:
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        outputs = self.model(
            input_ids, attention_mask, decoder_input_ids, decoder_attention_mask, encoder_outputs,
            cache=cache, inputs_embeds=inputs_embeds, decoder_inputs_embeds=decoder_inputs_embeds,
            use_cache=use_cache, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(
            self.lm_head, outputs.last_hidden_state, labels, logits_to_keep, bias=self.final_logits_bias,
        )
        return Seq2SeqLMOutput(loss=loss, logits=logits, **_head_fields(outputs))
