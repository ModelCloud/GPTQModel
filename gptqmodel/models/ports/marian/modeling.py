# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Marian translation over the package's post-norm BART attention and cache."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import ForwardTraits

from ..native.bart.modeling_bart import (
    BartAttn,
    BartDecoder,
    BartDecoderLayer,
    BartEncoder,
    BartEncoderLayer,
    BartModelBase,
    BartVocabularyMixin,
    shift_tokens_right,
)
from ..runtime import (
    BaseModelOutput,
    GenerationMixin,
    Seq2SeqLMOutput,
    can_return_tuple,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..runtime.loss import seq2seq_logits_and_loss
from ..seq_decoders import _SinusoidalTable
from ..seq_decoders.configuration import MarianConfig


class _MarianFeedForward:
    def __init__(self, config, layer_idx, *, attn_cls=BartAttn):
        super().__init__(config, layer_idx, attn_cls=attn_cls)
        self.mlp = nn.ModuleDict({"up": self.up, "down": self.down})
        del self.up, self.down

    def feed_forward(self, state):
        inner = self.activation_fn(self.mlp.up(state))
        delta = self.mlp.down(F.dropout(inner, self.activation_dropout, self.training))
        return self.residual(state, delta, self.final_layernorm)


class MarianEncoderLayer(_MarianFeedForward, BartEncoderLayer):
    pass


class MarianDecoderLayer(_MarianFeedForward, BartDecoderLayer):
    pass


class _MarianStack:
    # BartEncoder and BartDecoder own the masking, layer traversal, and cache.
    # Marian supplies its own embeddings and layers for those forward paths.
    def __init__(self, config, embedding, layer_class, depth, layerdrop, *, scale_embeddings=False):
        BartModelBase.__init__(self, config)
        self.token_embedding = embedding
        self.position_embedding = _SinusoidalTable(config.max_position_embeddings, config.hidden_size)
        self.layers = nn.ModuleList(layer_class(config, idx) for idx in range(depth))
        self.gradient_checkpointing = False
        self.layerdrop = layerdrop
        self.dropout = config.dropout
        self.embedding_scale = math.sqrt(config.hidden_size) if config.scale_embedding else 1.0
        self.scale_embeddings = scale_embeddings
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, _SinusoidalTable):
            module.reset_parameters()
        else:
            super()._init_weights(module)

    def input_states(self, input_ids, inputs_embeds, seen=0):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply one input token sequence or its embeddings")
        state = inputs_embeds if input_ids is None else self.token_embedding(input_ids)
        if input_ids is not None or self.scale_embeddings:
            state = state * self.embedding_scale
        if state.size(1) == 0:
            raise ValueError("Marian requires a nonempty token sequence")
        indices = torch.arange(state.size(1), device=state.device) + seen
        return F.dropout(state + self.position_embedding(indices), self.dropout, self.training)


class MarianEncoder(_MarianStack, BartEncoder):
    config_class = MarianConfig

    def __init__(self, config, embedding):
        super().__init__(config, embedding, MarianEncoderLayer, config.encoder_layers, config.encoder_layerdrop)


class MarianDecoder(_MarianStack, BartDecoder):
    config_class = MarianConfig

    def __init__(self, config, embedding):
        super().__init__(config, embedding, MarianDecoderLayer, config.layers_hidden, config.decoder_layerdrop,
                         scale_embeddings=True)


class MarianModel(BartModelBase):
    config_class = MarianConfig

    def __init__(self, config):
        super().__init__(config)
        width, padding = config.hidden_size, config.pad_token_id
        if config.share_encoder_decoder_embeddings:
            self.shared = nn.Embedding(config.vocab, width, padding)
            self._tied_weights_keys = {
                "encoder.token_embedding.weight": "shared.weight",
                "decoder.token_embedding.weight": "shared.weight",
            }
        if config.share_encoder_decoder_embeddings and config.tie_word_embeddings and config.vocab != config.output_vocab_size:
            raise ValueError("Shared Marian embeddings require equal encoder and decoder vocabularies")
        self.encoder = MarianEncoder(config, nn.Embedding(config.vocab, width, padding))
        self.decoder = MarianDecoder(config, nn.Embedding(config.output_vocab_size, width, padding))
        self.post_init()

    def get_input_embeddings(self):
        if self.config.share_encoder_decoder_embeddings:
            return self.shared
        return self.encoder.token_embedding

    def set_input_embeddings(self, embeddings):
        self.encoder.token_embedding = embeddings
        if self.config.share_encoder_decoder_embeddings:
            self.shared = self.decoder.token_embedding = embeddings


class MarianMTModel(BartVocabularyMixin, BartModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    config_class = MarianConfig
    no_split_modules = ["MarianEncoderLayer", "MarianDecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.model = MarianModel(config)
        embedding = "shared" if config.share_encoder_decoder_embeddings else "decoder.token_embedding"
        self._tied_weights_keys = {"lm_head.weight": f"model.{embedding}.weight"}
        self.lm_head = nn.Linear(config.hidden_size, config.output_vocab_size, bias=False)
        self.register_buffer("final_logits_bias", torch.zeros(1, config.output_vocab_size))
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if module is self:
            init.zeros_(self.final_logits_bias)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, embeddings):
        self.model.set_input_embeddings(embeddings)

    def resize_token_embeddings(self, new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True):
        if self.config.share_encoder_decoder_embeddings:
            return super().resize_token_embeddings(new_num_tokens, pad_to_multiple_of, mean_resizing)
        embeddings = self.model.encoder.resize_token_embeddings(new_num_tokens, pad_to_multiple_of, mean_resizing)
        self.vocab_size = embeddings.num_embeddings
        return embeddings

    def resize_decoder_token_embeddings(self, new_num_tokens, mean_resizing=True):
        from ..runtime.checkpoint_io import _get_resized_embeddings

        if self.config.share_encoder_decoder_embeddings:
            raise ValueError("Use resize_token_embeddings for a shared Marian vocabulary.")
        embeddings = self.model.decoder.token_embedding
        if new_num_tokens is not None:
            _get_resized_embeddings(self, embeddings, new_num_tokens, mean_resizing=mean_resizing)
            self._resize_translation_head(embeddings.num_embeddings, mean_resizing)
        return embeddings

    def _resize_translation_head(self, vocab, mean_resizing):
        super()._resize_translation_head(vocab, mean_resizing)
        self.config.decoder_vocab_size = vocab

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, inputs_embeds=None, decoder_inputs_embeds=None, labels=None,
                use_cache=None, logits_to_keep=0, **kwargs):
        if labels is not None:
            use_cache = False
            if decoder_input_ids is None and decoder_inputs_embeds is None:
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        if encoder_outputs is None:
            encoder_outputs = self.model.encoder(input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds,
                                                 **kwargs)
        elif isinstance(encoder_outputs, (tuple, list)):
            encoder_outputs = BaseModelOutput(*encoder_outputs)
        decoded = self.model.decoder(
            decoder_input_ids, attention_mask=decoder_attention_mask, inputs_embeds=decoder_inputs_embeds,
            encoder_hidden_states=encoder_outputs.last_hidden_state, encoder_attention_mask=attention_mask,
            cache=cache, use_cache=use_cache, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(
            self.lm_head, decoded.last_hidden_state, labels, logits_to_keep, bias=self.final_logits_bias,
        )
        return Seq2SeqLMOutput(
            loss=loss, logits=logits, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
            decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state, encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )
