# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SpeechT5 ASR with relative-key acoustic attention and cached text decoding."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.trocr_positions import TokenPositions

from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import BartAttn, BartScaledWordEmbedding, shift_tokens_right
from ..runtime import (
    BaseModelOutputWithPastAndCrossAttentions,
    DynamicCache,
    EncoderDecoderCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    Seq2SeqLMOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    create_causal_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..runtime.loss import seq2seq_logits_and_loss
from ..speech_to_text.modeling import Speech2TextEncoderOutput, Speech2TextMLP
from ..wav2vec2.modeling import (
    Wav2Vec2FeatureEncoder,
    Wav2Vec2FeatureProjection,
    Wav2Vec2MaskEmbedding,
    Wav2Vec2PositionEmbedding,
)
from .configuration import SpeechT5Config, SpeechT5DecoderConfig, SpeechT5EncoderConfig


def speecht5_eager_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, relative_keys=None,
                              **kwargs):
    batch, heads, frames, width = query.shape
    query = (query * scaling).flatten(0, 1)
    scores = torch.bmm(query, key.flatten(0, 1).transpose(1, 2))
    if relative_keys is not None:
        # One relative key per (query frame, key frame), shared by all heads.
        scores = scores + torch.bmm(query.transpose(0, 1), relative_keys.transpose(1, 2)).transpose(0, 1)
    scores = scores.unflatten(0, (batch, heads))
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(-1)
    probabilities = F.dropout(weights, dropout, training=module.training)
    context = torch.bmm(probabilities.flatten(0, 1), value.flatten(0, 1))
    return context.reshape(batch, heads, frames, width).transpose(1, 2), weights


class SpeechT5Attn(BartAttn):
    eager_attn = staticmethod(speecht5_eager_attn)


class SpeechT5Layer(GradientCheckpointingLayer):
    def __init__(self, config, index, *, decoder=False):
        super().__init__()
        width = config.hidden_size
        attn = {"config": config, "layer_idx": index, "is_decoder": decoder}
        self.self_attn = SpeechT5Attn(width, config.attn_heads, config.attention_dropout,
                                           is_causal=decoder, **attn)
        self.post_attn_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        if decoder:
            self.cross_attn = SpeechT5Attn(width, config.attn_heads, config.attention_dropout, **attn)
            self.cross_attn_layer_norm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.mlp = Speech2TextMLP(config)
        self.final_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states, attention_mask=None, memory=None, memory_mask=None, cache=None,
                relative_keys=None, **kwargs):
        update, _ = self.self_attn(hidden_states, attention_mask=attention_mask, cache=cache,
                                   relative_keys=relative_keys)
        state = self.post_attn_layernorm(hidden_states + self.dropout(update))
        if memory is not None:
            update, _ = self.cross_attn(state, key_value_states=memory, attention_mask=memory_mask, cache=cache)
            state = self.cross_attn_layer_norm(state + self.dropout(update))
        return self.final_layernorm(state + self.dropout(self.mlp(state)))


class SpeechT5ModelBase(TypedModelBase):
    def _check_and_adjust_attn_implementation(
        self, attn_implementation, is_init_check=False, allow_all_kernels=False,
    ):
        if attn_implementation not in (None, "eager"):
            raise ValueError("SpeechT5 requires eager attention for relative-key scores. Use `attn=EagerAttn()`.")
        return "eager"


class SpeechT5Stack(SpeechT5ModelBase):
    _can_record_outputs = {
        "hidden_states": SpeechT5Layer,
        "attentions": OutputRecorder(SpeechT5Attn, index=1, layer_name="self_attn"),
        "cross_attentions": OutputRecorder(SpeechT5Attn, index=1, layer_name="cross_attn"),
    }
    supports_gradient_checkpointing = True

    def __init__(self, config, *, decoder=False):
        super().__init__(config)
        self.layers = nn.ModuleList(SpeechT5Layer(config, index, decoder=decoder) for index in range(config.layers_hidden))

    def run_layers(self, state, **kwargs):
        for layer in self.layers:
            if self.training and self.config.layerdrop and torch.rand((), device=state.device) < self.config.layerdrop:
                continue
            state = layer(state, **kwargs)
        return state


class SpeechT5Encoder(SpeechT5Stack):
    encoder_inputs = EncoderInputTraits("input_values", ("attention_mask", "mask_time_indices"))

    config_class = SpeechT5EncoderConfig
    main_input_name = "input_values"

    def __init__(self, config):
        super().__init__(config)
        self.feature_encoder = Wav2Vec2FeatureEncoder(config)
        self.feature_projection = Wav2Vec2FeatureProjection(config)
        self.position_embedding = Wav2Vec2PositionEmbedding(config)
        self.token_positions = TokenPositions(config.hidden_size, config.pad_token_id)
        self.relative_position_embedding = nn.Embedding(2 * config.relative_position_limit,
                                                         config.hidden_size // config.attn_heads)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)
        self.mask_embedding = (
            Wav2Vec2MaskEmbedding(config.hidden_size) if config.mask_time_prob or config.mask_feature_prob else None
        )
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Wav2Vec2PositionEmbedding):
            params = module.conv.parametrizations.weight
            init.normal_(params.original1, std=2 * (self.config.position_kernel * self.config.hidden_size) ** -0.5)
            init.copy_(params.original0, torch.linalg.vector_norm(params.original1, dim=(0, 1), keepdim=True))
            init.zeros_(module.conv.bias)
        elif isinstance(module, Wav2Vec2FeatureProjection):
            bound = module.projection.in_features ** -0.5
            init.uniform_(module.projection.weight, a=-bound, b=bound)
            init.uniform_(module.projection.bias, a=-bound, b=bound)
        elif isinstance(module, Wav2Vec2MaskEmbedding):
            init.uniform_(module.weight)

    def feature_mask(self, attention_mask, frames):
        lengths = attention_mask.sum(-1)
        for kernel, stride in zip(self.config.conv_kernel, self.config.conv_stride, strict=True):
            lengths = (lengths - kernel) // stride + 1
        return torch.arange(frames, device=lengths.device) < lengths[:, None]

    def relative_keys(self, state):
        positions = torch.arange(state.size(1), device=state.device)
        limit = self.config.relative_position_limit
        offsets = (positions[:, None] - positions[None, :]).clamp(min=-limit, max=limit - 1)
        return self.relative_position_embedding(offsets + limit)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_values, attention_mask=None, mask_time_indices=None, **kwargs):
        state = self.feature_projection(self.feature_encoder(input_values))
        keep = None if attention_mask is None else self.feature_mask(attention_mask, state.size(1))
        if self.config.apply_spec_augment and mask_time_indices is not None and self.mask_embedding is not None:
            state = self.mask_embedding(state, mask_time_indices)
        state = state + self.position_embedding(state)
        position_ids = (
            torch.zeros(state.shape[:2], dtype=torch.long, device=state.device) if keep is None else (~keep).long()
        )
        state = self.dropout(self.layernorm(state + self.token_positions(position_ids, 0).to(state)))
        mask = create_bidirectional_mask(self.config, state, keep)
        hidden = self.run_layers(state, attention_mask=mask, relative_keys=self.relative_keys(state))
        return Speech2TextEncoderOutput(last_hidden_state=hidden, attention_mask=keep)


class SpeechT5Decoder(SpeechT5Stack):
    config_class = SpeechT5DecoderConfig

    def __init__(self, config):
        super().__init__(config, decoder=True)
        scale = math.sqrt(config.hidden_size) if config.scale_embedding else 1.0
        self.token_embedding = BartScaledWordEmbedding(config.vocab, config.hidden_size, config.pad_token_id, scale)
        self.token_positions = TokenPositions(config.hidden_size, config.pad_token_id)
        self.dropout = nn.Dropout(config.positional_dropout)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids, attention_mask=None, memory=None, memory_attention_mask=None, cache=None,
                use_cache=None, **kwargs):
        if input_ids is None or input_ids.ndim != 2 or input_ids.numel() == 0:
            raise ValueError("SpeechT5 needs nonempty decoder token IDs")
        if use_cache and cache is None:
            cache = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache())
        self_cache = None if cache is None else cache.self_attention_cache
        seen = 0 if self_cache is None else self_cache.get_seq_length()
        state = self.token_embedding(input_ids)
        state = self.dropout(state + self.token_positions(input_ids, seen).to(state))
        mask = create_causal_mask(self.config, state, attention_mask, self_cache)
        memory_mask = create_bidirectional_mask(self.config, state, memory_attention_mask, encoder_hidden_states=memory)
        hidden = self.run_layers(state, attention_mask=mask, memory=memory, memory_mask=memory_mask, cache=cache)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=hidden, cache=cache)


class SpeechT5ForSpeechToText(SpeechT5ModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    config_class = SpeechT5Config
    base_model_prefix = "model"
    main_input_name = "input_values"
    supports_gradient_checkpointing = True
    no_split_modules = ["SpeechT5Layer"]
    _tied_weights_keys = {"lm_head.weight": "model.decoder.token_embedding.weight"}
    _keys_to_ignore_on_load_unexpected = [r"^(?:speecht5\.decoder\.prenet|model\.decoder)\.embed_positions\.weights$"]

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Module()
        self.model.encoder = SpeechT5Encoder(config.encoder)
        self.model.decoder = SpeechT5Decoder(config.decoder)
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
    def forward(self, input_values=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, labels=None, use_cache=None, logits_to_keep=0, *, input_ids=None,
                **kwargs):
        if decoder_input_ids is None:
            decoder_input_ids = input_ids
            if decoder_input_ids is None and labels is not None:
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        if encoder_outputs is None:
            encoder_outputs = self.model.encoder(input_values, attention_mask, **kwargs)
        memory = encoder_outputs.last_hidden_state
        keep = encoder_outputs.get("attention_mask")
        if keep is None and attention_mask is not None:
            keep = self.model.encoder.feature_mask(attention_mask, memory.shape[1])
        decoded = self.model.decoder(decoder_input_ids, decoder_attention_mask, memory=memory,
                                     memory_attention_mask=keep, cache=cache, use_cache=use_cache, **kwargs)
        logits, loss = seq2seq_logits_and_loss(self.lm_head, decoded.last_hidden_state, labels, logits_to_keep)
        return Seq2SeqLMOutput(loss=loss, logits=logits, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
                              decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
                              encoder_last_hidden_state=memory, encoder_hidden_states=encoder_outputs.hidden_states,
                              encoder_attentions=encoder_outputs.attentions)
