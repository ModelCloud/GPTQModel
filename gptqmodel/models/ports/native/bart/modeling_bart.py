# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BART encoder, autoregressive decoder and task heads."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.activations import ACT2FN
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutput, BaseModelOutputWithPastAndCrossAttentions, CausalLMOutputWithCrossAttentions,
    Seq2SeqLMOutput, Seq2SeqModelOutput, Seq2SeqQuestionAnsweringModelOutput, Seq2SeqSequenceClassifierOutput,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ..auto import NativePreTrainedModel
from .configuration_bart import BartConfig


def shift_tokens_right(input_ids, pad_token_id, decoder_start_token_id):
    if pad_token_id is None:
        raise ValueError("Shifting decoder labels requires a padding token")
    shifted = torch.empty_like(input_ids)
    shifted[:, 0] = decoder_start_token_id
    shifted[:, 1:] = input_ids[:, :-1]
    return shifted.masked_fill_(shifted == -100, pad_token_id)


class BartScaledWordEmbedding(nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim, padding_idx, embed_scale=1.0):
        super().__init__(num_embeddings, embedding_dim, padding_idx)
        self.embed_scale = embed_scale

    def forward(self, input_ids):
        return super().forward(input_ids) * self.embed_scale


class BartLearnedPositionalEmbedding(nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim):
        self.offset = 2
        super().__init__(num_embeddings + self.offset, embedding_dim)

    def forward(self, input_ids, cache_length=0, position_ids=None):
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=self.weight.device) + cache_length
            position_ids = position_ids.expand(input_ids.shape[0], -1)
        return super().forward(position_ids + self.offset)


def _eager_attention(module, query, key, value, attention_mask, scaling, dropout, **kwargs):
    scores = (query @ key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = F.dropout(scores.softmax(-1), dropout, module.training)
    return (weights @ value).transpose(1, 2).contiguous(), weights


class BartAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0, is_decoder=False, bias=True, is_causal=False,
                 config=None, layer_idx=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim * num_heads != embed_dim:
            raise ValueError("Attention heads must divide the embedding width")
        self.scaling = self.head_dim ** -0.5
        self.config = config
        self.layer_idx = layer_idx
        self.is_causal = is_causal
        self.is_decoder = is_decoder
        self.dropout = dropout
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(self, hidden_states, key_value_states=None, cache=None, attention_mask=None, **kwargs):
        def split_heads(projected):
            return projected.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

        cross = key_value_states is not None
        source = key_value_states if cross else hidden_states
        query = split_heads(self.q_proj(hidden_states))
        bank = cache
        if isinstance(cache, EncoderDecoderCache):
            bank = cache.cross_attention_cache if cross else cache.self_attention_cache
        if cross and isinstance(cache, EncoderDecoderCache) and cache.is_updated.get(self.layer_idx, False):
            entry = bank.layers[self.layer_idx]
            key, value = entry.keys, entry.values
        else:
            key, value = split_heads(self.k_proj(source)), split_heads(self.v_proj(source))
            if bank is not None:
                key, value = bank.update(key, value, self.layer_idx)
                if cross and isinstance(cache, EncoderDecoderCache):
                    cache.is_updated[self.layer_idx] = True
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, _eager_attention)
        context, weights = attend(self, query, key, value, attention_mask, scaling=self.scaling,
                                  dropout=self.dropout if self.training else 0.0, **kwargs)
        return self.out_proj(context.reshape_as(hidden_states)), weights


class BartEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx=None, *, decoder=False):
        super().__init__()
        width = config.d_model
        heads = config.decoder_attention_heads if decoder else config.encoder_attention_heads
        self.self_attn = BartAttention(width, heads, config.attention_dropout, is_decoder=decoder,
                                       is_causal=decoder, config=config, layer_idx=layer_idx)
        self.self_attn_layer_norm = nn.LayerNorm(width)
        if decoder:
            self.encoder_attn = BartAttention(width, heads, config.attention_dropout, is_decoder=True,
                                              config=config, layer_idx=layer_idx)
            self.encoder_attn_layer_norm = nn.LayerNorm(width)
        self.activation_fn = ACT2FN[config.activation_function]
        inner = config.decoder_ffn_dim if decoder else config.encoder_ffn_dim
        self.fc1 = nn.Linear(width, inner)
        self.fc2 = nn.Linear(inner, width)
        self.final_layer_norm = nn.LayerNorm(width)
        self.dropout = config.dropout
        self.activation_dropout = config.activation_dropout

    def residual(self, state, delta, norm):
        return norm(state + F.dropout(delta, self.dropout, self.training))

    def feed_forward(self, state):
        inner = self.activation_fn(self.fc1(state))
        delta = self.fc2(F.dropout(inner, self.activation_dropout, self.training))
        return self.residual(state, delta, self.final_layer_norm)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        delta, _ = self.self_attn(hidden_states, attention_mask=attention_mask, **kwargs)
        state = self.feed_forward(self.residual(hidden_states, delta, self.self_attn_layer_norm))
        if state.dtype == torch.float16 and not torch.isfinite(state).all():
            limit = torch.finfo(state.dtype).max - 1000
            state = state.clamp(-limit, limit)
        return state


class BartDecoderLayer(BartEncoderLayer):
    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx, decoder=True)

    def forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                cache=None, use_cache=True, **kwargs):
        delta, _ = self.self_attn(hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)
        state = self.residual(hidden_states, delta, self.self_attn_layer_norm)
        if encoder_hidden_states is not None:
            delta, _ = self.encoder_attn(state, key_value_states=encoder_hidden_states,
                                         attention_mask=encoder_attention_mask, cache=cache, **kwargs)
            state = self.residual(state, delta, self.encoder_attn_layer_norm)
        return self.feed_forward(state)


class BartPreTrainedModel(NativePreTrainedModel):
    config_class = BartConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _no_split_modules = ["BartEncoderLayer", "BartDecoderLayer"]


BartPretrainedModel = BartPreTrainedModel
PretrainedBartModel = BartPreTrainedModel


def _word_table(config):
    scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0
    return BartScaledWordEmbedding(config.vocab_size, config.d_model, config.pad_token_id, scale)


class _BartStack(BartPreTrainedModel):
    def __init__(self, config, layer_class, depth, layerdrop):
        super().__init__(config)
        self.embed_tokens = _word_table(config)
        self.embed_positions = BartLearnedPositionalEmbedding(config.max_position_embeddings, config.d_model)
        self.layers = nn.ModuleList(layer_class(config, i) for i in range(depth))
        self.layernorm_embedding = nn.LayerNorm(config.d_model)
        self.gradient_checkpointing = False
        self.layerdrop = layerdrop
        self.dropout = config.dropout
        self.post_init()

    def input_states(self, input_ids, inputs_embeds, seen=0):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply one input token sequence or its embeddings")
        tokens = inputs_embeds if input_ids is None else self.embed_tokens(input_ids)
        state = self.layernorm_embedding(tokens + self.embed_positions(tokens, seen))
        return F.dropout(state, self.dropout, self.training)

    def active_layers(self):
        for layer in self.layers:
            if self.training and torch.rand(()) < self.layerdrop:
                continue
            yield layer


class BartEncoder(_BartStack):
    _can_record_outputs = {"hidden_states": BartEncoderLayer, "attentions": BartAttention}

    def __init__(self, config):
        super().__init__(config, BartEncoderLayer, config.encoder_layers, config.encoder_layerdrop)

    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        state = self.input_states(input_ids, inputs_embeds)
        mask = create_bidirectional_mask(config=self.config, inputs_embeds=state, attention_mask=attention_mask)
        for layer in self.active_layers():
            state = layer(state, attention_mask=mask, **kwargs)
        return BaseModelOutput(last_hidden_state=state)


class BartDecoder(_BartStack):
    _can_record_outputs = {
        "hidden_states": BartDecoderLayer,
        "attentions": OutputRecorder(BartAttention, index=1, layer_name="self_attn"),
        "cross_attentions": OutputRecorder(BartAttention, index=1, layer_name="encoder_attn"),
    }

    def __init__(self, config):
        super().__init__(config, BartDecoderLayer, config.decoder_layers, config.decoder_layerdrop)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                cache=None, inputs_embeds=None, use_cache=None, **kwargs):
        if cache is None and use_cache:
            cache = DynamicCache(config=self.config)
            if self.config.is_encoder_decoder or encoder_hidden_states is not None:
                cache = EncoderDecoderCache(cache, DynamicCache(config=self.config))
        state = self.input_states(input_ids, inputs_embeds, cache.get_seq_length() if cache is not None else 0)
        mask = create_causal_mask(config=self.config, inputs_embeds=state, attention_mask=attention_mask, cache=cache)
        cross_mask = create_bidirectional_mask(config=self.config, inputs_embeds=state, attention_mask=encoder_attention_mask,
                                               encoder_hidden_states=encoder_hidden_states)
        for layer in self.active_layers():
            state = layer(state, attention_mask=mask, encoder_hidden_states=encoder_hidden_states,
                          encoder_attention_mask=cross_mask, cache=cache, use_cache=use_cache, **kwargs)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=state, cache=cache)


class BartModel(BartPreTrainedModel):
    _tied_weights_keys = {"decoder.embed_tokens.weight": "shared.weight", "encoder.embed_tokens.weight": "shared.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.shared = _word_table(config)
        self.encoder = BartEncoder(config)
        self.decoder = BartDecoder(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.shared

    def set_input_embeddings(self, value):
        self.shared = self.encoder.embed_tokens = self.decoder.embed_tokens = value

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, inputs_embeds=None, decoder_inputs_embeds=None, use_cache=None,
                **kwargs):
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Decoder input is required when encoder tokens are unavailable")
            decoder_input_ids = shift_tokens_right(input_ids, self.config.pad_token_id, self.config.decoder_start_token_id)
        if encoder_outputs is None:
            encoder_outputs = self.encoder(input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs)
        elif isinstance(encoder_outputs, (tuple, list)):
            encoder_outputs = BaseModelOutput(*encoder_outputs)
        decoded = self.decoder(decoder_input_ids, attention_mask=decoder_attention_mask,
                               encoder_hidden_states=encoder_outputs.last_hidden_state, encoder_attention_mask=attention_mask,
                               cache=cache, inputs_embeds=decoder_inputs_embeds, use_cache=use_cache, **kwargs)
        return Seq2SeqModelOutput(last_hidden_state=decoded.last_hidden_state, cache=decoded.cache,
                                  decoder_hidden_states=decoded.hidden_states, decoder_attentions=decoded.attentions,
                                  cross_attentions=decoded.cross_attentions, encoder_last_hidden_state=encoder_outputs.last_hidden_state,
                                  encoder_hidden_states=encoder_outputs.hidden_states, encoder_attentions=encoder_outputs.attentions)


def _head_fields(outputs):
    return {key: value for key, value in outputs.items() if key != "last_hidden_state"}


class BartForConditionalGeneration(BartPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.shared.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = BartModel(config)
        self.register_buffer("final_logits_bias", torch.zeros(1, config.vocab_size))
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.post_init()

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

    def resize_token_embeddings(self, *args, **kwargs):
        embeddings = super().resize_token_embeddings(*args, **kwargs)
        target_size = embeddings.num_embeddings
        bias = self.final_logits_bias
        self.final_logits_bias = F.pad(bias[:, :target_size], (0, max(0, target_size - bias.size(1))))
        return embeddings

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, inputs_embeds=None, decoder_inputs_embeds=None, labels=None,
                use_cache=None, **kwargs):
        if labels is not None:
            use_cache = False
            if decoder_input_ids is None and decoder_inputs_embeds is None:
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        outputs = self.model(input_ids, attention_mask, decoder_input_ids, decoder_attention_mask, encoder_outputs,
                             cache, inputs_embeds, decoder_inputs_embeds, use_cache, **kwargs)
        logits = self.lm_head(outputs.last_hidden_state) + self.final_logits_bias
        loss = None if labels is None else F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        return Seq2SeqLMOutput(logits=logits, loss=loss, **_head_fields(outputs))


class BartDecoderWrapper(BartPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.decoder = BartDecoder(config)


class BartForCausalLM(BartPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.decoder.embed_tokens.weight"}

    def __init__(self, config):
        config = copy.deepcopy(config)
        config.is_decoder = True
        config.is_encoder_decoder = False
        super().__init__(config)
        self.model = BartDecoderWrapper(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.decoder.embed_tokens

    def set_input_embeddings(self, value):
        self.model.decoder.embed_tokens = value

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                cache=None, inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        outputs = self.model.decoder(input_ids, attention_mask, encoder_hidden_states, encoder_attention_mask, cache,
                                     inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        selected = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(outputs.last_hidden_state[:, selected])
        loss = None if labels is None else F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        return CausalLMOutputWithCrossAttentions(loss=loss, logits=logits, **_head_fields(outputs))


class BartClassificationHead(nn.Module):
    def __init__(self, input_dim, inner_dim, num_classes, pooler_dropout):
        super().__init__()
        self.dense = nn.Linear(input_dim, inner_dim)
        self.dropout = nn.Dropout(pooler_dropout)
        self.out_proj = nn.Linear(inner_dim, num_classes)

    def forward(self, hidden_states):
        return self.out_proj(self.dropout(self.dense(self.dropout(hidden_states)).tanh()))


class BartForSequenceClassification(BartPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.model = BartModel(config)
        self.classification_head = BartClassificationHead(config.d_model, config.d_model, config.num_labels, config.classifier_dropout)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, inputs_embeds=None, decoder_inputs_embeds=None, labels=None, use_cache=None, **kwargs):
        if input_ids is None:
            raise NotImplementedError("Pooling the final EOS requires token IDs")
        outputs = self.model(input_ids, attention_mask, decoder_input_ids, decoder_attention_mask, encoder_outputs,
                             inputs_embeds=inputs_embeds, decoder_inputs_embeds=decoder_inputs_embeds,
                             use_cache=False if labels is not None else use_cache, **kwargs)
        mask = input_ids.eq(self.config.eos_token_id)
        if mask.sum(1).unique().numel() != 1:
            raise ValueError("Each sequence must contain the same number of EOS tokens")
        pooled = outputs.last_hidden_state[mask].reshape(input_ids.size(0), -1, self.config.d_model)[:, -1]
        logits = self.classification_head(pooled)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return Seq2SeqSequenceClassifierOutput(loss=loss, logits=logits, **_head_fields(outputs))


class BartForQuestionAnswering(BartPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.model = BartModel(config)
        self.qa_outputs = nn.Linear(config.d_model, 2)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, start_positions=None, end_positions=None, inputs_embeds=None,
                decoder_inputs_embeds=None, use_cache=None, **kwargs):
        labeled = start_positions is not None and end_positions is not None
        outputs = self.model(input_ids, attention_mask, decoder_input_ids, decoder_attention_mask, encoder_outputs,
                             inputs_embeds=inputs_embeds, decoder_inputs_embeds=decoder_inputs_embeds,
                             use_cache=False if labeled else use_cache, **kwargs)
        start, end = self.qa_outputs(outputs.last_hidden_state).unbind(-1)
        loss = None if not labeled else self.loss_function(start, end, start_positions, end_positions, **kwargs)
        return Seq2SeqQuestionAnsweringModelOutput(loss=loss, start_logits=start.contiguous(), end_logits=end.contiguous(),
                                                   **_head_fields(outputs))


__all__ = ["BartForCausalLM", "BartForConditionalGeneration", "BartForQuestionAnswering", "BartForSequenceClassification",
           "BartModel", "BartPreTrainedModel", "BartPretrainedModel", "PretrainedBartModel"]
