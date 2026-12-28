# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Speech2Text with gated temporal subsampling and a pre-norm text decoder."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.trocr_positions import TokenPositions

from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import BartAttention, BartScaledWordEmbedding, shift_tokens_right
from ..runtime import (
    BaseModelOutput,
    BaseModelOutputWithPastAndCrossAttentions,
    DynamicCache,
    EncoderDecoderCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    Seq2SeqLMOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_padding_mask,
    create_causal_mask,
    merge_with_config_defaults,
)
from ..runtime.loss import seq2seq_logits_and_loss
from .configuration import Speech2TextConfig, Speech2TextStackConfig


class SpeechSubsampler(nn.Module):
    def __init__(self, config):
        super().__init__()
        kernels = config.conv_kernel_sizes
        widths = [config.input_features, *([config.conv_channels // 2] * (len(kernels) - 1)), config.hidden_size]
        self.layers = nn.ModuleList(
            nn.Conv1d(widths[i], 2 * widths[i + 1], kernel_size=kernel, stride=2, padding=kernel // 2)
            for i, kernel in enumerate(kernels)
        )

    def forward(self, inputs):
        hidden = inputs.transpose(1, 2).contiguous().to(self.layers[0].weight)
        for layer in self.layers:
            hidden = F.glu(layer(hidden), dim=1)
        return hidden.transpose(1, 2).contiguous()

    def attention_mask(self, mask, frames):
        if mask.ndim == 3:
            mask = mask[..., -1]
        lengths = mask.sum(-1, keepdim=True)
        for layer in self.layers:
            lengths = (lengths + 2 * layer.padding[0] - layer.kernel_size[0]) // 2 + 1
        return torch.arange(frames, device=mask.device) < lengths


class Speech2TextMLP(nn.Module):
    def __init__(self, config, activation_function=None, *, hidden_size=None, bias=True):
        super().__init__()
        width = config.hidden_size if hidden_size is None else hidden_size
        self.up = nn.Linear(width, config.intermediate_size, bias=bias)
        self.down = nn.Linear(config.intermediate_size, width, bias=bias)
        self.activation = ACT2FN[config.activation_function if activation_function is None else activation_function]
        self.dropout = nn.Dropout(config.activation_dropout)

    def forward(self, hidden):
        return self.down(self.dropout(self.activation(self.up(hidden))))


class Speech2TextLayer(GradientCheckpointingLayer):
    def __init__(self, config, index, *, attention_bias=True):
        super().__init__()
        width = config.hidden_size
        attention = {
            "embed_dim": width, "num_heads": config.attention_heads, "dropout": config.attention_dropout,
            "is_decoder": config.is_causal, "config": config, "layer_idx": index, "bias": attention_bias,
        }
        self.self_attn = BartAttention(**attention, is_causal=config.is_causal)
        self.input_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        if config.is_causal:
            self.cross_attn = BartAttention(**attention)
            self.cross_attn_layer_norm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.pre_mlp_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.mlp = Speech2TextMLP(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states, attention_mask=None, memory=None, memory_mask=None, cache=None, **kwargs):
        update, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask, cache=cache)
        hidden = hidden_states + self.dropout(update)
        if memory is not None:
            update, _ = self.cross_attn(self.cross_attn_layer_norm(hidden), key_value_states=memory,
                                        attention_mask=memory_mask, cache=cache)
            hidden = hidden + self.dropout(update)
        return hidden + self.dropout(self.mlp(self.pre_mlp_layernorm(hidden)))


class Speech2TextStack(TypedModelBase):
    config_class = Speech2TextStackConfig
    layer_type = Speech2TextLayer
    _supports_sdpa = True
    _can_record_outputs = {
        "hidden_states": Speech2TextLayer,
        "attentions": OutputRecorder(BartAttention, index=1, layer_name="self_attn"),
        "cross_attentions": OutputRecorder(BartAttention, index=1, layer_name="cross_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList(self.layer_type(config, index) for index in range(config.layers_hidden))
        self.position_embedding = self.build_position_embedding(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)
        self.embedding_scale = math.sqrt(config.hidden_size) if config.scale_embedding else 1.0

    @staticmethod
    def build_position_embedding(config):
        return TokenPositions(config.hidden_size, config.pad_token_id)

    def run_layers(self, hidden, attention_mask, **kwargs):
        hidden = self.dropout(hidden)
        for layer in self.layers:
            if self.training and self.config.layerdrop and torch.rand((), device=hidden.device) < self.config.layerdrop:
                continue
            hidden = layer(hidden, attention_mask=attention_mask, **kwargs)
            if not self.config.is_causal and hidden.dtype == torch.float16:
                limit = torch.finfo(hidden.dtype).max - 1000
                hidden = hidden.clamp(-limit, limit)
        return self.final_layernorm(hidden)


@dataclass
class Speech2TextEncoderOutput(BaseModelOutput):
    attention_mask: torch.Tensor | None = None

    @classmethod
    def from_tuple(cls, values):
        memory, *traces = values
        # Native outputs insert the frame mask before the optional recording
        # hooks append their traces. Standard encoder tuples omit the mask.
        mask = None
        if traces and torch.is_tensor(traces[0]) and traces[0].ndim == 2:
            mask = traces.pop(0)
        # When only attentions were requested, no hidden-state slot is present.
        if traces and isinstance(traces[0], tuple):
            first = traces[0]
            if not first or (torch.is_tensor(first[0]) and first[0].ndim == 4):
                traces.insert(0, None)
        return cls(memory, *traces[:2], attention_mask=mask)


class Speech2TextEncoder(Speech2TextStack):
    main_input_name = "input_features"

    def __init__(self, config):
        super().__init__(config)
        self.subsampler = SpeechSubsampler(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_features, attention_mask=None, **kwargs):
        if input_features.ndim != 3 or input_features.shape[1] == 0:
            raise ValueError("Speech2Text needs nonempty [batch, frames, channels] input features")
        hidden = self.subsampler(input_features) * self.embedding_scale
        keep = None if attention_mask is None else self.subsampler.attention_mask(attention_mask, hidden.shape[1])
        position_symbols = torch.full(hidden.shape[:2], self.config.pad_token_id + 1,
                                      device=hidden.device, dtype=torch.long)
        if keep is not None:
            position_symbols = position_symbols.masked_fill(~keep, self.config.pad_token_id)
        hidden = hidden + self.position_embedding(position_symbols, 0).to(hidden)
        mask = create_bidirectional_padding_mask(self.config, hidden, keep)
        return Speech2TextEncoderOutput(last_hidden_state=self.run_layers(hidden, mask), attention_mask=keep)


class Speech2TextDecoder(Speech2TextStack):
    def __init__(self, config, token_embedding=None):
        super().__init__(config)
        if token_embedding is None:
            token_embedding = BartScaledWordEmbedding(config.vocab, config.hidden_size, config.pad_token_id,
                                                       self.embedding_scale)
        self.token_embedding = token_embedding
        self.post_init()

    def input_states(self, input_ids, inputs_embeds, attention_mask, seen):
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if input_ids is None:
            input_ids = torch.full(hidden.shape[:2], self.config.pad_token_id + 1, device=hidden.device, dtype=torch.long)
            if attention_mask is not None and attention_mask.ndim == 2:
                input_ids = input_ids.masked_fill(~attention_mask[:, -hidden.shape[1]:].bool(), self.config.pad_token_id)
        return hidden + self.position_embedding(input_ids, seen).to(hidden)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, memory=None, memory_attention_mask=None,
                cache=None, inputs_embeds=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one decoder input representation")
        if use_cache and cache is None:
            cache = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache())
        seen = cache.get_seq_length() if cache is not None else 0
        hidden = self.input_states(input_ids, inputs_embeds, attention_mask, seen)
        self_cache = None if cache is None else cache.self_attention_cache
        mask = create_causal_mask(self.config, hidden, attention_mask, self_cache)
        memory_mask = create_bidirectional_padding_mask(
            self.config, hidden, memory_attention_mask, encoder_hidden_states=memory
        )
        hidden = self.run_layers(hidden, mask, memory=memory, memory_mask=memory_mask, cache=cache)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=hidden, cache=cache)


class Speech2TextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        config.encoder._attn_implementation = config._attn_implementation
        config.decoder._attn_implementation = config._attn_implementation
        self.encoder = Speech2TextEncoder(config.encoder)
        self.decoder = Speech2TextDecoder(config.decoder)


class Speech2TextForConditionalGeneration(TypedModelBase, GenerationMixin):
    config_class = Speech2TextConfig
    base_model_prefix = "model"
    main_input_name = "input_features"
    _supports_sdpa = True
    _no_split_modules = ["Speech2TextLayer"]
    _tied_weights_keys = {"lm_head.weight": "model.decoder.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Speech2TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def get_encoder(self):
        return self.model.encoder

    def get_decoder(self):
        return self.model.decoder

    def get_input_embeddings(self):
        return self.model.decoder.token_embedding

    def set_input_embeddings(self, embeddings):
        self.model.decoder.token_embedding = embeddings

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_features=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, decoder_inputs_embeds=None, labels=None, use_cache=None,
                logits_to_keep=0, *, input_ids=None, **kwargs):
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = input_ids
            if decoder_input_ids is None and labels is not None:
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        if encoder_outputs is None:
            encoder_outputs = self.model.encoder(input_features, attention_mask, **kwargs)
        elif isinstance(encoder_outputs, (list, tuple)):
            encoder_outputs = Speech2TextEncoderOutput.from_tuple(encoder_outputs)
        memory = encoder_outputs.last_hidden_state
        keep = encoder_outputs.get("attention_mask")
        if keep is None and attention_mask is not None:
            keep = self.model.encoder.subsampler.attention_mask(attention_mask, memory.shape[1])
        decoded = self.model.decoder(
            decoder_input_ids, decoder_attention_mask, memory=memory, memory_attention_mask=keep, cache=cache,
            inputs_embeds=decoder_inputs_embeds, use_cache=use_cache, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(
            self.lm_head, decoded.last_hidden_state, labels, logits_to_keep,
        )
        return Seq2SeqLMOutput(loss=loss, logits=logits, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
                              decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
                              encoder_last_hidden_state=memory, encoder_hidden_states=encoder_outputs.hidden_states,
                              encoder_attentions=encoder_outputs.attentions)
