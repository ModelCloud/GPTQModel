# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Multilingual translation over the package's pre-norm Fairseq layers."""

from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import BartScaledWordEmbedding, shift_tokens_right
from ..runtime import (
    BaseModelOutput,
    GenerationMixin,
    Seq2SeqLMOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime.loss import seq2seq_logits_and_loss
from ..speech_to_text.modeling import Speech2TextDecoder, Speech2TextStack
from .configuration import M2M100Config, M2M100StackConfig


def _text_input_states(stack, input_ids, inputs_embeds, seen):
    hidden = stack.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
    if hidden.size(1) == 0:
        raise ValueError("M2M100 requires a nonempty token sequence")
    if input_ids is None:
        positions = stack.position_embedding.from_embeddings(hidden, seen)
    else:
        positions = stack.position_embedding(input_ids, seen)
    return hidden + positions.to(hidden)


class M2M100Encoder(Speech2TextStack):
    encoder_inputs = EncoderInputTraits("input_ids", ("attention_mask", "inputs_embeds"))

    config_class = M2M100StackConfig

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = BartScaledWordEmbedding(config.vocab, config.hidden_size, config.pad_token_id,
                                                      self.embedding_scale)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one M2M100 encoder input representation")
        hidden = _text_input_states(self, input_ids, inputs_embeds, seen=0)
        mask = create_bidirectional_mask(self.config, hidden, attention_mask)
        return BaseModelOutput(last_hidden_state=self.run_layers(hidden, mask))


class M2M100Decoder(Speech2TextDecoder):
    config_class = M2M100StackConfig

    def input_states(self, input_ids, inputs_embeds, attention_mask, seen):
        return _text_input_states(self, input_ids, inputs_embeds, seen)


class M2M100Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        config.encoder.resolved_attn = config.resolved_attn
        config.decoder.resolved_attn = config.resolved_attn
        self.encoder = M2M100Encoder(config.encoder)
        self.decoder = M2M100Decoder(config.decoder, token_embedding=self.encoder.token_embedding)


class M2M100ForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = M2M100Config
    base_model_prefix = "model"
    attn_features = SDPA
    supports_gradient_checkpointing = True
    no_split_modules = ["Speech2TextLayer"]
    _tied_weights_keys = {
        "model.decoder.token_embedding.weight": "model.encoder.token_embedding.weight",
        "lm_head.weight": "model.encoder.token_embedding.weight",
    }

    def __init__(self, config):
        super().__init__(config)
        self.model = M2M100Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def get_encoder(self):
        return self.model.encoder

    def get_decoder(self):
        return self.model.decoder

    def get_input_embeddings(self):
        return self.model.encoder.token_embedding

    def set_input_embeddings(self, embeddings):
        self.model.encoder.token_embedding = self.model.decoder.token_embedding = embeddings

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
            encoder_outputs = self.model.encoder(input_ids, attention_mask, inputs_embeds=inputs_embeds, **kwargs)
        elif isinstance(encoder_outputs, (list, tuple)):
            encoder_outputs = BaseModelOutput(*encoder_outputs)
        decoded = self.model.decoder(
            decoder_input_ids, decoder_attention_mask, memory=encoder_outputs.last_hidden_state,
            memory_attention_mask=attention_mask, cache=cache, inputs_embeds=decoder_inputs_embeds,
            use_cache=use_cache, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(
            self.lm_head, decoded.last_hidden_state, labels, logits_to_keep,
        )
        return Seq2SeqLMOutput(
            loss=loss, logits=logits, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
            decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state, encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )
