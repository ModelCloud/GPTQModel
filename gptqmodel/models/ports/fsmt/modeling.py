# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native FSMT translation using package-owned post-norm attention and caches."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FLASH
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.trocr_positions import TokenPositions

from ..marian.modeling import MarianDecoderLayer, MarianEncoderLayer
from ..native.bart.modeling_bart import BartDecoder, BartEncoder, BartModelBase, PreScaledBartAttn
from ..runtime import BaseModelOutput, GenerationMixin, Seq2SeqLMOutput, can_return_tuple, merge_with_config_defaults
from ..runtime import initialization as init
from ..runtime.loss import seq2seq_logits_and_loss
from .checkpoint import TIED_EMBEDDING_KEYS
from .configuration import FSMTConfig


class FSMTPositionEmbedding(nn.Embedding):
    def _position_rows(self, indices):
        phase = TokenPositions(self.embedding_dim, self.padding_idx)
        rows = phase._encode(indices)
        return rows.masked_fill(indices.eq(self.padding_idx).unsqueeze(-1), 0)

    def reset_parameters(self):
        indices = torch.arange(self.num_embeddings, device=self.weight.device)
        init.copy_(self.weight, self._position_rows(indices))
        self.weight.requires_grad_(False)

    def forward(self, visible, seen):
        offset, seen = seen if isinstance(seen, tuple) else (seen, seen)
        indices = (visible.cumsum(dim=-1) + offset) * visible + self.padding_idx
        if visible.shape[-1] + seen + self.padding_idx >= self.num_embeddings:
            return self._position_rows(indices).to(self.weight)
        return super().forward(indices)


class _FSMTStack:
    config_class = FSMTConfig

    def __init__(self, config, *, decoder=False):
        BartModelBase.__init__(self, config)
        vocab = config.tgt_vocab_size if decoder else config.vocab
        width, padding = config.hidden_size, config.pad_token_id
        layer_class = MarianDecoderLayer if decoder else MarianEncoderLayer
        depth = config.layers_hidden if decoder else config.encoder_layers
        self.token_embedding = nn.Embedding(vocab, width, padding)
        self.position_embedding = FSMTPositionEmbedding(config.max_position_embeddings + padding + 1, width, padding)
        self.layers = nn.ModuleList(
            layer_class(config, index, attn_cls=PreScaledBartAttn) for index in range(depth)
        )
        self.gradient_checkpointing = False
        self.layerdrop = config.decoder_layerdrop if decoder else config.encoder_layerdrop
        self.dropout = config.dropout
        self.embedding_scale = sqrt(width) if config.scale_embedding else 1.0
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, FSMTPositionEmbedding):
            module.reset_parameters()
        else:
            super()._init_weights(module)

    def input_states(self, input_ids, inputs_embeds, seen=0):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one FSMT input sequence or its embeddings")
        if input_ids is None:
            tokens = inputs_embeds
            sample = tokens[..., 0]
            visible = sample.ne(0) & sample.ne(self.config.pad_token_id)
        else:
            tokens = self.token_embedding(input_ids)
            visible = input_ids.ne(self.config.pad_token_id)
        if tokens.shape[1] == 0:
            raise ValueError("FSMT requires a nonempty token sequence")
        positions = self.position_embedding(visible, seen).to(tokens)
        return F.dropout(tokens * self.embedding_scale + positions, self.dropout, self.training)


class FSMTEncoder(_FSMTStack, BartEncoder):
    pass


class FSMTDecoder(_FSMTStack, BartDecoder):
    def __init__(self, config):
        super().__init__(config, decoder=True)

    def _decoder_position_offset(self, seen, attention_mask):
        # The physical length still bounds the position table lookup.
        if seen and attention_mask is not None and attention_mask.ndim == 2 and attention_mask.size(1) > seen:
            return attention_mask[:, :seen].bool().sum(-1, keepdim=True), seen
        return seen


class FSMTModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = FSMTEncoder(config)
        self.decoder = FSMTDecoder(config)


class FSMTForConditionalGeneration(BartModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = FSMTConfig
    attn_features = BartModelBase.attn_features - FLASH
    no_split_modules = ["MarianEncoderLayer", "MarianDecoderLayer"]
    _tied_weights_keys = TIED_EMBEDDING_KEYS

    def __init__(self, config):
        super().__init__(config)
        self.model = FSMTModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.tgt_vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.encoder.token_embedding

    def get_encoder(self):
        return self.model.encoder

    def get_decoder(self):
        return self.model.decoder

    def set_input_embeddings(self, embeddings):
        self.model.encoder.token_embedding = embeddings

    def resize_token_embeddings(self, new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True):
        from ..runtime.checkpoint_io import _get_resized_embeddings

        embeddings = self.get_input_embeddings()
        if new_num_tokens is None and pad_to_multiple_of is None:
            return embeddings
        _get_resized_embeddings(self, embeddings, new_num_tokens, pad_to_multiple_of, mean_resizing)
        vocab = embeddings.num_embeddings
        self.config.vocab = self.vocab_size = vocab
        if self.config.tie_word_embeddings:
            self.config.tgt_vocab_size = vocab
            self.get_decoder().token_embedding.num_embeddings = vocab
            self.lm_head.out_features = vocab
            self.tie_weights()
        return embeddings

    def prepare_decoder_input_ids_from_labels(self, labels):
        padding = self.config.pad_token_id
        labels = labels.masked_fill(labels.eq(-100), padding)
        visible = labels.ne(padding)
        indices = torch.arange(labels.shape[-1], device=labels.device)
        final_index = torch.where(visible, indices, 0).amax(-1, keepdim=True)
        final_token = labels.gather(-1, final_index)
        final_token = torch.where(visible.any(-1, keepdim=True), final_token, self.config.decoder_start_token_id)
        return torch.cat((final_token, labels[:, :-1]), dim=-1)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(
        self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
        encoder_outputs=None, cache=None, inputs_embeds=None, decoder_inputs_embeds=None, labels=None,
        use_cache=None, logits_to_keep=0, **kwargs,
    ):
        if labels is not None:
            use_cache = False
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            source = input_ids if labels is None else labels
            if source is None or not source.shape[-1]:
                raise ValueError("FSMT requires decoder input tokens, embeddings or nonempty labels")
            decoder_input_ids = self.prepare_decoder_input_ids_from_labels(source)
        if decoder_attention_mask is None and decoder_input_ids is not None and cache is None:
            decoder_attention_mask = decoder_input_ids.ne(self.config.pad_token_id)
        if encoder_outputs is None:
            encoder_outputs = self.model.encoder(
                input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs,
            )
        elif isinstance(encoder_outputs, (tuple, list)):
            encoder_outputs = BaseModelOutput(*encoder_outputs)
        decoded = self.model.decoder(
            decoder_input_ids, attention_mask=decoder_attention_mask, inputs_embeds=decoder_inputs_embeds,
            encoder_hidden_states=encoder_outputs.last_hidden_state, encoder_attention_mask=attention_mask,
            cache=cache, use_cache=use_cache, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(self.lm_head, decoded.last_hidden_state, labels, logits_to_keep)
        return Seq2SeqLMOutput(
            loss=loss, logits=logits, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
            decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states, encoder_attentions=encoder_outputs.attentions,
        )
