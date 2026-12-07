# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Whisper speech encoder, text decoder and audio classification head."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers.activations import ACT2FN
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutput, BaseModelOutputWithPastAndCrossAttentions, CausalLMOutputWithCrossAttentions,
    Seq2SeqLMOutput, Seq2SeqModelOutput, SequenceClassifierOutput,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ..auto import NativePreTrainedModel
from ..bart.modeling_bart import _eager_attention, shift_tokens_right
from .configuration_whisper import WhisperConfig
from .generation_whisper import WhisperGenerationMixin


def sinusoids(length, channels, max_timescale=10000):
    if channels % 2:
        raise ValueError("Sinusoidal positions require an even channel count")
    step = math.log(max_timescale) / (channels // 2 - 1)
    phase = torch.arange(length)[:, None] * torch.exp(-step * torch.arange(channels // 2))[None, :]
    return torch.cat((phase.sin(), phase.cos()), dim=1)


class WhisperPositionalEmbedding(nn.Embedding):
    def forward(self, input_ids, cache_length=0, position_ids=None):
        if position_ids is None:
            return self.weight[cache_length:cache_length + input_ids.shape[1]]
        return self.weight[position_ids]


class WhisperAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0, is_decoder=False, bias=True, is_causal=False,
                 layer_idx=None, config=None):
        super().__init__()
        self.config = config
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim * num_heads != embed_dim:
            raise ValueError("Head count must divide the embedding width")
        self.scaling = self.head_dim ** -0.5
        self.layer_idx = layer_idx
        self.is_causal = is_causal
        self.is_decoder = is_decoder
        self.dropout = dropout
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(self, hidden_states, key_value_states=None, cache=None, attention_mask=None, output_attentions=False, **kwargs):
        def heads(x):
            return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

        query = heads(self.q_proj(hidden_states) * self.scaling)
        cross = key_value_states is not None
        bank = cache
        if isinstance(cache, EncoderDecoderCache):
            bank = cache.cross_attention_cache if cross else cache.self_attention_cache
        if cross and isinstance(cache, EncoderDecoderCache) and cache.is_updated.get(self.layer_idx, False):
            entry = bank.layers[self.layer_idx]
            key, value = entry.keys, entry.values
        else:
            source = key_value_states if cross else hidden_states
            key, value = heads(self.k_proj(source)), heads(self.v_proj(source))
            if bank is not None:
                key, value = bank.update(key, value, self.layer_idx)
                if cross and isinstance(cache, EncoderDecoderCache):
                    cache.is_updated[self.layer_idx] = True
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, _eager_attention)
        attended, weights = attend(self, query, key, value, attention_mask, scaling=1.0,
                                   dropout=self.dropout if self.training else 0.0, **kwargs)
        return self.out_proj(attended.reshape_as(hidden_states)), weights


class WhisperEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx=None, *, decoder=False):
        super().__init__()
        width = config.d_model
        heads = config.decoder_attention_heads if decoder else config.encoder_attention_heads
        inner = config.decoder_ffn_dim if decoder else config.encoder_ffn_dim
        self.self_attn = WhisperAttention(width, heads, config.attention_dropout, is_decoder=decoder,
                                          is_causal=decoder, config=config, layer_idx=layer_idx)
        self.self_attn_layer_norm = nn.LayerNorm(width)
        if decoder:
            self.encoder_attn = WhisperAttention(width, heads, config.attention_dropout, is_decoder=True,
                                                config=config, layer_idx=layer_idx)
            self.encoder_attn_layer_norm = nn.LayerNorm(width)
        self.activation_fn = ACT2FN[config.activation_function]
        self.fc1 = nn.Linear(width, inner)
        self.fc2 = nn.Linear(inner, width)
        self.final_layer_norm = nn.LayerNorm(width)
        self.dropout = config.dropout
        self.activation_dropout = config.activation_dropout

    def add(self, state, delta):
        return state + F.dropout(delta, self.dropout, self.training)

    def feed_forward(self, state):
        inner = self.activation_fn(self.fc1(self.final_layer_norm(state)))
        return self.add(state, self.fc2(F.dropout(inner, self.activation_dropout, self.training)))

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        delta, _ = self.self_attn(self.self_attn_layer_norm(hidden_states), attention_mask=attention_mask, **kwargs)
        state = self.feed_forward(self.add(hidden_states, delta))
        if state.dtype == torch.float16 and not torch.isfinite(state).all():
            limit = torch.finfo(state.dtype).max - 1000
            state = state.clamp(-limit, limit)
        return state


class WhisperDecoderLayer(WhisperEncoderLayer):
    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx, decoder=True)

    def forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None, cache=None, **kwargs):
        delta, _ = self.self_attn(self.self_attn_layer_norm(hidden_states), attention_mask=attention_mask, cache=cache, **kwargs)
        state = self.add(hidden_states, delta)
        if encoder_hidden_states is not None:
            delta, _ = self.encoder_attn(self.encoder_attn_layer_norm(state), key_value_states=encoder_hidden_states,
                                         cache=cache, **kwargs)
            state = self.add(state, delta)
        return self.feed_forward(state)


class WhisperPreTrainedModel(NativePreTrainedModel):
    config_class = WhisperConfig
    base_model_prefix = "model"
    main_input_name = "input_features"
    input_modalities = ("audio", "text")
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _no_split_modules = ["WhisperEncoderLayer", "WhisperDecoderLayer"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, WhisperEncoder):
            with torch.no_grad():
                module.embed_positions.weight.copy_(sinusoids(self.config.max_source_positions, self.config.d_model))

    def _get_feat_extract_output_lengths(self, input_lengths):
        return (input_lengths + 1) // 2


class WhisperEncoder(WhisperPreTrainedModel):
    _can_record_outputs = {"hidden_states": WhisperEncoderLayer, "attentions": WhisperAttention}

    def __init__(self, config):
        super().__init__(config)
        self.dropout = config.dropout
        self.layerdrop = config.encoder_layerdrop
        self.max_source_positions = config.max_source_positions
        self.conv1 = nn.Conv1d(config.num_mel_bins, config.d_model, 3, padding=1)
        self.conv2 = nn.Conv1d(config.d_model, config.d_model, 3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(config.max_source_positions, config.d_model)
        self.embed_positions.requires_grad_(False)
        self.layers = nn.ModuleList(WhisperEncoderLayer(config, i) for i in range(config.encoder_layers))
        self.layer_norm = nn.LayerNorm(config.d_model)
        self.gradient_checkpointing = False
        self.post_init()

    def _freeze_parameters(self):
        self.requires_grad_(False)
        self._requires_grad = False

    @capture_outputs
    def forward(self, input_features, attention_mask=None, **kwargs):
        frames = self.max_source_positions * self.conv1.stride[0] * self.conv2.stride[0]
        if input_features.size(-1) != frames:
            raise ValueError(f"Whisper expects {frames} mel frames per segment, received {input_features.size(-1)}")
        features = F.gelu(self.conv2(F.gelu(self.conv1(input_features)))).transpose(1, 2)
        state = F.dropout(features + self.embed_positions.weight, self.dropout, self.training)
        for layer in self.layers:
            if self.training and torch.rand(()) < self.layerdrop:
                continue
            state = layer(state, **kwargs)
        return BaseModelOutput(last_hidden_state=self.layer_norm(state))


class WhisperDecoder(WhisperPreTrainedModel):
    main_input_name = "input_ids"
    _can_record_outputs = {
        "hidden_states": WhisperDecoderLayer,
        "attentions": OutputRecorder(WhisperAttention, index=1, layer_name="self_attn"),
        "cross_attentions": OutputRecorder(WhisperAttention, index=1, layer_name="encoder_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model, config.pad_token_id)
        self.embed_positions = WhisperPositionalEmbedding(config.max_target_positions, config.d_model)
        self.layers = nn.ModuleList(WhisperDecoderLayer(config, i) for i in range(config.decoder_layers))
        self.layer_norm = nn.LayerNorm(config.d_model)
        self.gradient_checkpointing = False
        self.layerdrop = config.decoder_layerdrop
        self.dropout = config.dropout
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, encoder_hidden_states=None, cache=None,
                inputs_embeds=None, position_ids=None, use_cache=None, **kwargs):
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError("Whisper decoder requires tokens or input embeddings")
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
            if self.config.is_encoder_decoder or encoder_hidden_states is not None:
                cache = EncoderDecoderCache(cache, DynamicCache(config=self.config))
        state = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        seen = cache.get_seq_length() if cache is not None else 0
        state = F.dropout(state + self.embed_positions(state, seen, position_ids), self.dropout, self.training)
        mask = create_causal_mask(config=self.config, inputs_embeds=state, attention_mask=attention_mask, cache=cache, position_ids=position_ids)
        for layer in self.layers:
            if self.training and torch.rand(()) < self.layerdrop:
                continue
            state = layer(state, attention_mask=mask, encoder_hidden_states=encoder_hidden_states, cache=cache, **kwargs)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=self.layer_norm(state), cache=cache)


def _compute_mask_indices(shape, mask_prob, mask_length, attention_mask=None, min_masks=0):
    batch, size = shape
    if not 1 <= mask_length <= size:
        raise ValueError("Mask span must fit within the selected axis")
    lengths = [size] * batch if attention_mask is None else attention_mask.sum(-1).tolist()
    mask = np.zeros(shape, dtype=bool)
    rounding = np.random.uniform()
    for row, length in enumerate(lengths):
        starts = max(0, length - mask_length + 1)
        count = min(max(min_masks, int(mask_prob * length / mask_length + rounding)), size // mask_length, starts)
        if count:
            indices = np.random.choice(starts, count, replace=False)
            mask[row, indices[:, None] + np.arange(mask_length)] = True
    return mask


class WhisperModel(WhisperPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.encoder = WhisperEncoder(config)
        self.decoder = WhisperDecoder(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.decoder.embed_tokens

    def set_input_embeddings(self, value):
        self.decoder.embed_tokens = value

    def freeze_encoder(self):
        self.encoder._freeze_parameters()

    def _mask_input_features(self, input_features, attention_mask=None):
        if self.training and self.config.apply_spec_augment:
            batch, channels, frames = input_features.shape
            for axis, size, valid in (("time", frames, attention_mask), ("feature", channels, None)):
                prob = getattr(self.config, f"mask_{axis}_prob")
                if prob > 0:
                    selected = _compute_mask_indices((batch, size), prob, getattr(self.config, f"mask_{axis}_length"),
                                                     valid, getattr(self.config, f"mask_{axis}_min_masks"))
                    mask = torch.from_numpy(selected).to(input_features.device)
                    input_features.masked_fill_(mask[:, None, :] if axis == "time" else mask[:, :, None], 0)
        return input_features

    @can_return_tuple
    def forward(self, input_features=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, decoder_inputs_embeds=None, decoder_position_ids=None, use_cache=None, **kwargs):
        if encoder_outputs is None:
            encoder_outputs = self.encoder(self._mask_input_features(input_features, attention_mask), **kwargs)
        elif isinstance(encoder_outputs, (tuple, list)):
            encoder_outputs = BaseModelOutput(*encoder_outputs)
        decoded = self.decoder(input_ids=decoder_input_ids, attention_mask=decoder_attention_mask,
                               encoder_hidden_states=encoder_outputs.last_hidden_state, cache=cache, inputs_embeds=decoder_inputs_embeds,
                               position_ids=decoder_position_ids, use_cache=use_cache, **kwargs)
        return Seq2SeqModelOutput(last_hidden_state=decoded.last_hidden_state, cache=decoded.cache,
                                  decoder_hidden_states=decoded.hidden_states, decoder_attentions=decoded.attentions,
                                  cross_attentions=decoded.cross_attentions, encoder_last_hidden_state=encoder_outputs.last_hidden_state,
                                  encoder_hidden_states=encoder_outputs.hidden_states, encoder_attentions=encoder_outputs.attentions)


class _WhisperLM(WhisperPreTrainedModel):
    _tied_weights_keys = {"proj_out.weight": "model.decoder.embed_tokens.weight"}

    def get_input_embeddings(self):
        return self.model.decoder.embed_tokens

    def set_input_embeddings(self, value):
        self.model.decoder.embed_tokens = value

    def get_output_embeddings(self):
        return self.proj_out

    def set_output_embeddings(self, value):
        self.proj_out = value


class WhisperForConditionalGeneration(_WhisperLM, WhisperGenerationMixin):
    def __init__(self, config):
        super().__init__(config)
        self.model = WhisperModel(config)
        self.proj_out = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.post_init()

    def freeze_encoder(self):
        self.model.freeze_encoder()

    def prepare_inputs_for_generation(self, input_ids, cache=None, attention_mask=None, **kwargs):
        mask = kwargs.get("decoder_attention_mask")
        if mask is not None and kwargs.get("decoder_position_ids") is None:
            kwargs["decoder_position_ids"] = (mask.long().cumsum(-1) - 1).clamp_min(0)
        prepared = super().prepare_inputs_for_generation(input_ids, cache=cache, attention_mask=attention_mask, **kwargs)
        if "decoder_position_ids" in prepared:
            prepared["decoder_position_ids"] = prepared["decoder_position_ids"].contiguous()
        return prepared

    @can_return_tuple
    def forward(self, input_features=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, decoder_inputs_embeds=None, decoder_position_ids=None, labels=None, use_cache=None, **kwargs):
        if labels is not None:
            if labels.size(1) > self.config.max_target_positions:
                raise ValueError("The label sequence exceeds the decoder context")
            if decoder_input_ids is None and decoder_inputs_embeds is None:
                decoder_input_ids = shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)
        output = self.model(input_features, attention_mask, decoder_input_ids, decoder_attention_mask, encoder_outputs, cache,
                            decoder_inputs_embeds, decoder_position_ids, use_cache, **kwargs)
        logits = self.proj_out(output.last_hidden_state)
        loss = None if labels is None else F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        fields = {k: v for k, v in output.items() if k != "last_hidden_state"}
        return Seq2SeqLMOutput(loss=loss, logits=logits, **fields)


class WhisperDecoderWrapper(WhisperPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.decoder = WhisperDecoder(config)


class WhisperForCausalLM(_WhisperLM, GenerationMixin):
    main_input_name = "input_ids"

    def __init__(self, config):
        config.is_encoder_decoder = False
        super().__init__(config)
        self.model = WhisperDecoderWrapper(config)
        self.proj_out = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, encoder_outputs=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, **kwargs):
        audio = encoder_outputs[0] if encoder_outputs is not None else None
        output = self.model.decoder(input_ids, attention_mask=attention_mask, encoder_hidden_states=audio, cache=cache,
                                    inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        logits = self.proj_out(output.last_hidden_state)
        loss = None if labels is None else F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        fields = {k: v for k, v in output.items() if k != "last_hidden_state"}
        return CausalLMOutputWithCrossAttentions(loss=loss, logits=logits, **fields)


class WhisperForAudioClassification(WhisperPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.encoder = WhisperEncoder(config)
        if config.use_weighted_layer_sum:
            count = config.encoder_layers + 1
            self.layer_weights = nn.Parameter(torch.full((count,), 1 / count))
        self.projector = nn.Linear(config.d_model, config.classifier_proj_size)
        self.classifier = nn.Linear(config.classifier_proj_size, config.num_labels)
        self.post_init()

    def freeze_encoder(self):
        self.encoder._freeze_parameters()

    def get_input_embeddings(self):
        return self.encoder.conv1

    def set_input_embeddings(self, value):
        self.encoder.conv1 = value

    @can_return_tuple
    def forward(self, input_features=None, encoder_outputs=None, labels=None, **kwargs):
        if self.config.use_weighted_layer_sum:
            kwargs["output_hidden_states"] = True
        if encoder_outputs is None:
            encoder_outputs = self.encoder(input_features, **kwargs)
        elif isinstance(encoder_outputs, (tuple, list)):
            encoder_outputs = BaseModelOutput(*encoder_outputs)
        state = encoder_outputs.last_hidden_state
        if self.config.use_weighted_layer_sum:
            layers = torch.stack(encoder_outputs.hidden_states, dim=1)
            state = (layers * self.layer_weights.softmax(0)[None, :, None, None]).sum(dim=1)
        logits = self.classifier(self.projector(state).mean(dim=1))
        loss = None if labels is None else F.cross_entropy(logits, labels)
        return SequenceClassifierOutput(loss=loss, logits=logits, hidden_states=encoder_outputs.hidden_states,
                                       attentions=encoder_outputs.attentions)


__all__ = ["WhisperForCausalLM", "WhisperForConditionalGeneration", "WhisperModel", "WhisperPreTrainedModel",
           "WhisperForAudioClassification"]
