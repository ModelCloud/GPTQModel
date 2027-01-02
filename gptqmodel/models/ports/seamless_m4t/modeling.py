# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native SeamlessM4T v1 speech translation with a pre-norm text decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits

from ..m2m100.modeling import M2M100Decoder
from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import BartAttn
from ..runtime import GradientCheckpointingLayer, OutputRecorder, capture_outputs, create_bidirectional_mask
from ..runtime import initialization as init
from ..speech_to_text.modeling import Speech2TextEncoderOutput, Speech2TextForConditionalGeneration, Speech2TextMLP
from ..wav2vec2_conformer.modeling import (
    Wav2Vec2ConformerAttn,
    Wav2Vec2ConformerEncoderLayer,
    Wav2Vec2ConformerRelativePositions,
)
from .configuration import SeamlessM4TConfig, SeamlessM4TEncoderConfig


class SeamlessM4TAdapterLayer(GradientCheckpointingLayer):
    def __init__(self, config, *, hidden_size=None, padding=None, mlp_dropout=0.0):
        super().__init__()
        width = config.hidden_size if hidden_size is None else hidden_size
        eps = config.layer_norm_eps
        kernel = config.adapter_kernel
        geometry = {"kernel_size": kernel, "stride": config.adapter_stride,
                    "padding": kernel // 2 if padding is None else padding}
        self.residual_layer_norm = nn.LayerNorm(width, eps=eps)
        self.residual_conv = nn.Conv1d(width, width * 2, **geometry)
        self.self_attn_layer_norm = nn.LayerNorm(width, eps=eps)
        self.self_attn_conv = nn.Conv1d(width, width * 2, **geometry)
        self.self_attn = BartAttn(width, config.attn_heads, config.attention_dropout, config=config)
        self.pre_mlp_layernorm = nn.LayerNorm(width, eps=eps)
        self.mlp = Speech2TextMLP(config, activation_function=config.adapter_activation, hidden_size=width)
        self.dropout = nn.Dropout(config.adapter_dropout)
        self.mlp_dropout = nn.Dropout(mlp_dropout)

    def feature_lengths(self, lengths):
        layer = self.residual_conv
        return (lengths + 2 * layer.padding[0] - layer.kernel_size[0]) // layer.stride[0] + 1

    def forward(self, state, lengths):
        residual = F.glu(self.residual_conv(self.residual_layer_norm(state).transpose(1, 2)), dim=1).transpose(1, 2)
        state = F.glu(self.self_attn_conv(self.self_attn_layer_norm(state).transpose(1, 2)), dim=1).transpose(1, 2)
        if lengths is None:
            keep = None
        else:
            lengths = self.feature_lengths(lengths)
            keep = torch.arange(state.shape[1], device=state.device) < lengths[:, None]
        mask = create_bidirectional_mask(self.self_attn.config, state, keep)
        update, _ = self.self_attn(state, attention_mask=mask)
        state = residual + self.dropout(update)
        return state + self.mlp_dropout(self.mlp(self.pre_mlp_layernorm(state))), lengths


class SeamlessM4TSubsampler(nn.Module):
    def __init__(self, config, *, hidden_size=None, padding=None, mlp_dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList(
            SeamlessM4TAdapterLayer(config, hidden_size=hidden_size, padding=padding, mlp_dropout=mlp_dropout)
            for _ in range(config.adapter_layers)
        )

    def attn_mask(self, mask, frames):
        lengths = mask.sum(-1)
        for layer in self.layers:
            lengths = layer.feature_lengths(lengths)
        return torch.arange(frames, device=mask.device) < lengths[:, None]

    def forward(self, state, attention_mask):
        lengths = None if attention_mask is None else attention_mask.sum(-1)
        for layer in self.layers:
            state, lengths = layer(state, lengths)
        return state


class SeamlessM4TConformer(nn.Module):
    layer_class = Wav2Vec2ConformerEncoderLayer

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            self.layer_class(config, index) for index in range(config.layers_hidden)
        )
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.positions = self._make_positions(config)
        self.dropout = nn.Dropout(config.dropout)

    @staticmethod
    def _make_positions(config):
        return Wav2Vec2ConformerRelativePositions()

    def _attn_mask(self, state, attention_mask):
        return create_bidirectional_mask(self.config, state, attention_mask)

    def forward(self, state, attention_mask=None):
        if attention_mask is not None:
            state = state.masked_fill(~attention_mask[:, :, None].bool(), 0)
        mask = self._attn_mask(state, attention_mask)
        state = self.dropout(state)
        positions = self.positions(state)
        for layer in self.layers:
            if self.training and self.config.layerdrop and torch.rand((), device=state.device) < self.config.layerdrop:
                continue
            state = layer(state, attention_mask=mask, position_embeddings=positions, conv_attention_mask=attention_mask)
        return self.layernorm(state)


class SeamlessM4TFeatureProjection(nn.Module):
    def __init__(self, config, *, dropout=None):
        super().__init__()
        self.layernorm = nn.LayerNorm(config.input_features, eps=config.layer_norm_eps)
        self.projection = nn.Linear(config.input_features, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout if dropout is None else dropout)

    def forward(self, state, *, return_features=False):
        features = self.layernorm(state.to(self.projection.weight))
        projected = self.dropout(self.projection(features))
        return (projected, features) if return_features else projected


class SeamlessM4TSpeechEncoder(TypedModelBase):
    encoder_inputs = EncoderInputTraits("input_features", ("attention_mask",))

    config_class = SeamlessM4TEncoderConfig
    encoder_class = SeamlessM4TConformer
    main_input_name = "input_features"
    _can_record_outputs = {
        "hidden_states": Wav2Vec2ConformerEncoderLayer,
        "attentions": OutputRecorder(Wav2Vec2ConformerAttn, index=1, layer_name="self_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        self.feature_projection = SeamlessM4TFeatureProjection(config)
        self.encoder = self.encoder_class(config)
        self.mlp = Speech2TextMLP(config, activation_function="relu")
        self.subsampler = self._make_subsampler(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    @staticmethod
    def _make_subsampler(config):
        return SeamlessM4TSubsampler(config)

    def _init_weights(self, module):
        super()._init_weights(module)
        if self.config.position_mode == "relative" and isinstance(module, Wav2Vec2ConformerAttn):
            init.xavier_uniform_(module.bias_u)
            init.xavier_uniform_(module.bias_v)

    @capture_outputs
    def forward(self, input_features, attention_mask=None, **kwargs):
        if input_features.ndim != 3 or input_features.size(1) == 0:
            raise ValueError("SeamlessM4T requires nonempty [batch, frames, channels] speech features")
        hidden = self.feature_projection(input_features)
        hidden = self.encoder(hidden, attention_mask)
        hidden = hidden + 0.5 * self.mlp(hidden)
        hidden = self.final_layernorm(self.subsampler(hidden, attention_mask))
        keep = None if attention_mask is None else self.subsampler.attn_mask(attention_mask, hidden.shape[1])
        return Speech2TextEncoderOutput(last_hidden_state=hidden, attention_mask=keep)


class SeamlessM4TModel(nn.Module):
    speech_encoder_class = SeamlessM4TSpeechEncoder

    def __init__(self, config):
        super().__init__()
        config.decoder.resolved_attn = config.resolved_attn
        self.encoder = self.speech_encoder_class(config.encoder)
        self.decoder = M2M100Decoder(config.decoder)


class SeamlessM4TForSpeechToText(Speech2TextForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    config_class = SeamlessM4TConfig
    model_class = SeamlessM4TModel
    no_split_modules = ["Wav2Vec2ConformerEncoderLayer", "SeamlessM4TAdapterLayer", "Speech2TextLayer"]
    _keys_to_ignore_on_load_unexpected = [r"^(?:text_encoder|t2u_model|vocoder)\."]

    def __init__(self, config):
        TypedModelBase.__init__(self, config)
        self.model = self.model_class(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def generate(self, inputs=None, *, tgt_lang=None, generation_config=None, **kwargs):
        if tgt_lang is not None:
            config = self.generation_config if generation_config is None else generation_config
            features = inputs if inputs is not None else kwargs.get("input_features")
            kwargs["decoder_input_ids"] = target_language_prompt(config, tgt_lang, features, kwargs.get("encoder_outputs"))
        return super().generate(inputs, generation_config=generation_config, **kwargs)


def target_language_prompt(config, tgt_lang, source, encoded):
    languages = getattr(config, "text_decoder_lang_to_code_id", None)
    if not languages:
        raise ValueError("SeamlessM4T target languages require the checkpoint generation configuration")
    language = tgt_lang.removeprefix("__").removesuffix("__")
    if language not in languages:
        raise ValueError(f"Unsupported SeamlessM4T target language {tgt_lang!r}")
    if source is None:
        if encoded is None:
            raise ValueError("Supply SeamlessM4T inputs or encoder outputs")
        source = encoded[0]
    return torch.full((source.shape[0], 1), languages[language], device=source.device, dtype=torch.long)
