# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Conformer acoustic encoder and CTC, RNN-T and TDT speech recognition heads."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.audio_traits import AudioGeneration
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits, Objective

from ...runtime import (
    BaseModelOutputWithPooling,
    CausalLMOutput,
    GenerationMixin,
    GradientCheckpointingLayer,
    ModelOutput,
    can_return_tuple,
    capture_outputs,
)
from ...runtime import initialization as init
from ..auto import NativeModelBase
from .configuration_parakeet import ParakeetCTCConfig, ParakeetEncoderConfig, ParakeetRNNTConfig, ParakeetTDTConfig
from .generation_parakeet import ParakeetRNNTDecoderCache, ParakeetRNNTGenerationMixin, ParakeetTDTGenerationMixin


@dataclass
class ParakeetEncoderModelOutput(BaseModelOutputWithPooling):
    attention_mask: torch.Tensor | None = None


@dataclass
class ParakeetCTCGenerateOutput(ModelOutput):
    sequences: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    attentions: tuple | None = None
    hidden_states: tuple | None = None


ParakeetGenerateOutput = ParakeetCTCGenerateOutput


@dataclass
class ParakeetRNNTOutput(BaseModelOutputWithPooling):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    decoder_cache: ParakeetRNNTDecoderCache | None = None


class ParakeetEncoderSubsamplingConv2D(nn.Module):
    def __init__(self, config):
        super().__init__()
        channels = config.subsampling_conv_channels
        kernel = config.subsampling_conv_kernel_size
        stride = config.subsampling_conv_stride
        depth = int(math.log2(config.subsampling_factor))
        self.layers = nn.ModuleList([nn.Conv2d(1, channels, kernel, stride, padding=kernel // 2), nn.ReLU()])
        for _ in range(depth - 1):
            self.layers.extend(
                [
                    nn.Conv2d(channels, channels, kernel, stride, padding=kernel // 2, groups=channels),
                    nn.Conv2d(channels, channels, 1),
                    nn.ReLU(),
                ]
            )
        bins = config.mel_bins
        for _ in range(depth):
            bins = (bins + 2 * (kernel // 2) - kernel) // stride + 1
        self.linear = nn.Linear(bins * channels, config.hidden_size)

    def forward(self, input_features, attention_mask=None):
        state = input_features.to(self.layers[0].weight).unsqueeze(1)
        lengths = None if attention_mask is None else attention_mask.sum(-1)
        for layer in self.layers:
            state = layer(state)
            if isinstance(layer, nn.Conv2d) and lengths is not None:
                lengths = (lengths + 2 * layer.padding[0] - layer.kernel_size[0]) // layer.stride[0] + 1
                valid = torch.arange(state.size(2), device=state.device)[None] < lengths[:, None]
                state = state.masked_fill(~valid[:, None, :, None], 0)
        return self.linear(state.transpose(1, 2).flatten(2))


class ParakeetEncoderRelPositionalEncoding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer(
            "inv_freq",
            1 / (10000 ** (torch.arange(0, config.hidden_size, 2).float() / config.hidden_size)),
            persistent=False,
        )

    def forward(self, hidden_states, cached_frames=0, compute_dtype=None):
        length = hidden_states.size(1) + cached_frames
        indices = torch.arange(length - 1, -length, -1, device=hidden_states.device)
        angles = indices[:, None] * self.inv_freq.to(device=hidden_states.device, dtype=compute_dtype)[None]
        return (
            torch.stack((angles.sin(), angles.cos()), -1)
            .flatten(-2)
            .to(hidden_states.dtype)
            .expand(hidden_states.size(0), -1, -1)
        )


class ParakeetEncoderFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.attention_bias)
        self.activation = ACT2FN[config.hidden_act]
        self.linear2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.attention_bias)
        self.dropout = config.activation_dropout

    def forward(self, hidden_states):
        inner = F.dropout(self.activation(self.linear1(hidden_states)), self.dropout, self.training)
        return self.linear2(inner)


class ParakeetEncoderAttn(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.config = config
        self.is_causal = False
        self.layer_idx = layer_idx
        heads = config.attn_heads
        width = config.hidden_size
        self.head_dim = width // heads
        self.bias_u = nn.Parameter(torch.empty(heads, self.head_dim))
        self.bias_v = nn.Parameter(torch.empty(heads, self.head_dim))
        self.q = nn.Linear(width, width, bias=config.attention_bias)
        self.k = nn.Linear(width, width, bias=config.attention_bias)
        self.v = nn.Linear(width, width, bias=config.attention_bias)
        self.out = nn.Linear(width, width, bias=config.attention_bias)
        self.relative_k_proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        def heads(x):
            return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q = heads(self.q(hidden_states))
        k = heads(self.k(hidden_states))
        v = heads(self.v(hidden_states))
        if cache is not None and self.layer_idx is not None:
            k, v = cache.update(k, v, self.layer_idx)
        position = heads(self.relative_k_proj(position_embeddings))
        rel = (q + self.bias_v[:, None]) @ position.transpose(-2, -1)
        length = hidden_states.size(1)
        key_length = k.size(-2)
        q_positions = torch.arange(length, device=q.device)
        k_positions = torch.arange(key_length, device=q.device)
        indices = length - 1 - q_positions[:, None] + k_positions[None, :]
        rel = rel.gather(-1, indices.expand(*rel.shape[:-2], length, key_length))
        scale = self.head_dim**-0.5
        backend = self.config.attention_plan.kernel
        if backend is not None:
            bias = rel * scale
            if attention_mask is not None:
                bias = bias.masked_fill(~attention_mask, torch.finfo(bias.dtype).min)
            context, weights = backend(
                self,
                q + self.bias_u[:, None],
                k,
                v,
                bias,
                scaling=scale,
                dropout=self.config.attention_dropout if self.training else 0.0,
                **kwargs,
            )
            return self.out(context.reshape_as(hidden_states)), weights
        scores = ((q + self.bias_u[:, None]) @ k.transpose(-1, -2)) * scale
        scores = scores + rel * scale
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
        weights = F.dropout(scores.softmax(-1), self.config.attention_dropout, self.training)
        state = (weights @ v).transpose(1, 2).reshape_as(hidden_states)
        return self.out(state), weights


class ParakeetEncoderConvolutionModule(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        bias = config.convolution_bias
        self.activation = ACT2FN[config.hidden_act]
        self.pointwise_conv1 = nn.Conv1d(width, 2 * width, 1, bias=bias)
        self.depthwise_conv = nn.Conv1d(
            width, width, config.conv_kernel_size, padding=config.conv_kernel_size // 2, groups=width, bias=bias
        )
        self.norm = nn.BatchNorm1d(width)
        self.pointwise_conv2 = nn.Conv1d(width, width, 1, bias=bias)

    def forward(self, hidden_states, attention_mask=None):
        state = F.glu(self.pointwise_conv1(hidden_states.transpose(1, 2)), dim=1)
        if attention_mask is not None:
            state = state.masked_fill(~attention_mask[:, 0].any(-1)[:, None], 0)
        state = self.activation(self.norm(self.depthwise_conv(state)))
        return self.pointwise_conv2(state).transpose(1, 2)


class ParakeetEncoderBlock(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.feed_forward1 = ParakeetEncoderFeedForward(config)
        self.self_attn = ParakeetEncoderAttn(config)
        self.conv = ParakeetEncoderConvolutionModule(config)
        self.feed_forward2 = ParakeetEncoderFeedForward(config)
        self.norm_feed_forward1 = nn.LayerNorm(config.hidden_size)
        self.norm_self_att = nn.LayerNorm(config.hidden_size)
        self.norm_conv = nn.LayerNorm(config.hidden_size)
        self.norm_feed_forward2 = nn.LayerNorm(config.hidden_size)
        self.norm_out = nn.LayerNorm(config.hidden_size)
        self.dropout = config.dropout

    def residual(self, x, update, scale=1.0):
        return x + scale * F.dropout(update, self.dropout, self.training)

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, **kwargs):
        state = self.residual(hidden_states, self.feed_forward1(self.norm_feed_forward1(hidden_states)), 0.5)
        delta, _ = self.self_attn(self.norm_self_att(state), position_embeddings, attention_mask, **kwargs)
        state = self.residual(state, delta)
        state = self.residual(state, self.conv(self.norm_conv(state), attention_mask))
        return self.norm_out(self.residual(state, self.feed_forward2(self.norm_feed_forward2(state)), 0.5))


class ParakeetModelBase(NativeModelBase):
    config_class = ParakeetEncoderConfig
    main_input_name = "input_features"
    supports_gradient_checkpointing = True
    attn_features = SDPA

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, ParakeetEncoderRelPositionalEncoding):
            width = module.inv_freq.numel() * 2
            exponent = torch.arange(0, width, 2, device=module.inv_freq.device).float() / width
            init.copy_(module.inv_freq, 1 / (10000**exponent))
        if isinstance(module, ParakeetEncoderAttn):
            std = self.config.initializer_range
            init.normal_(module.bias_u, std=std)
            init.normal_(module.bias_v, std=std)

    def _get_subsampling_output_length(self, input_lengths):
        return self.encoder._get_subsampling_output_length(input_lengths)

    def _get_output_attn_mask(self, attention_mask, target_length=None):
        lengths = self._get_subsampling_output_length(attention_mask.sum(-1))
        if target_length is None:
            target_length = self._get_subsampling_output_length(attention_mask.size(1))
        return torch.arange(target_length, device=lengths.device)[None] < lengths[:, None]


class ParakeetEncoder(ParakeetModelBase):
    encoder_inputs = EncoderInputTraits("input_features", ("attention_mask", "output_attention_mask"))

    def _get_subsampling_output_length(self, input_lengths):
        factor = self.config.subsampling_factor
        return (input_lengths + factor - 1) // factor

    _can_record_outputs = {"hidden_states": ParakeetEncoderBlock, "attentions": ParakeetEncoderAttn}

    def __init__(self, config):
        super().__init__(config)
        self.subsampling = ParakeetEncoderSubsamplingConv2D(config)
        self.encode_positions = ParakeetEncoderRelPositionalEncoding(config)
        self.layers = nn.ModuleList(ParakeetEncoderBlock(config) for _ in range(config.layers_hidden))
        self.gradient_checkpointing = False
        self.post_init()

    @capture_outputs
    def forward(self, input_features, attention_mask=None, output_attention_mask=True, **kwargs):
        state = self.subsampling(input_features, attention_mask)
        if self.config.scale_input:
            state = state * math.sqrt(self.config.hidden_size)
        positions = self.encode_positions(state)
        positions = F.dropout(positions, self.config.dropout_positions, self.training)
        state = F.dropout(state, self.config.dropout, self.training)
        valid = self._get_output_attn_mask(attention_mask, state.size(1)) if attention_mask is not None else None
        mask = None if valid is None else (valid[:, None, :, None] & valid[:, None, None, :])
        for layer in self.layers:
            if self.training and torch.rand(()) < self.config.layerdrop:
                continue
            state = layer(state, attention_mask=mask, position_embeddings=positions, **kwargs)
        return ParakeetEncoderModelOutput(
            last_hidden_state=state,
            attention_mask=valid.int() if output_attention_mask and valid is not None else None,
        )


class ParakeetEncoderCTCHead(nn.Conv1d):
    def forward(self, hidden_states):
        return super().forward(hidden_states.transpose(1, 2)).transpose(1, 2)


class ParakeetForCTC(ParakeetModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, inputs_embeds=True)
    objective = Objective.CTC
    config_class = ParakeetCTCConfig

    def __init__(self, config):
        super().__init__(config)
        self.encoder = ParakeetEncoder(config.encoder_config)
        self.ctc_head = ParakeetEncoderCTCHead(config.encoder_config.hidden_size, config.vocab, 1)
        self.post_init()

    def get_input_embeddings(self):
        return None

    def get_output_embeddings(self):
        return self.ctc_head

    @can_return_tuple
    def forward(self, input_features, attention_mask=None, labels=None, **kwargs):
        if labels is not None:
            kwargs["output_attention_mask"] = True
        output = self.encoder(input_features, attention_mask=attention_mask, **kwargs)
        logits = self.ctc_head(output.last_hidden_state)
        loss = None
        if labels is not None:
            lengths = (
                output.attention_mask.sum(-1)
                if output.attention_mask is not None
                else logits.new_full((logits.size(0),), logits.size(1), dtype=torch.long)
            )
            loss = self.loss_function(
                logits,
                labels,
                lengths,
                self.config.pad_token_id,
                self.config.ctc_loss_reduction,
                self.config.ctc_zero_infinity,
            )
        return CausalLMOutput(
            loss=loss, logits=logits, hidden_states=output.hidden_states, attentions=output.attentions
        )

    @torch.no_grad()
    def generate(
        self, input_features=None, attention_mask=None, return_dict_in_generate=False, compile_config=None,
        *, inputs=None, **kwargs,
    ):
        if inputs is not None:
            if input_features is not None:
                raise ValueError("Pass Parakeet audio features once, using inputs or input_features")
            input_features = inputs
        if input_features is None:
            raise ValueError("Parakeet CTC requires input_features")
        output = self(input_features, attention_mask=attention_mask, **kwargs)
        tokens = output.logits.argmax(-1)
        if attention_mask is not None:
            valid = self._get_output_attn_mask(attention_mask, tokens.size(1))
            tokens = tokens.masked_fill(~valid, self.config.pad_token_id)
        if return_dict_in_generate:
            return ParakeetCTCGenerateOutput(tokens, output.logits, output.attentions, output.hidden_states)
        return tokens


class ParakeetRNNTDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.decoder_hidden_size
        self.embedding = nn.Embedding(config.vocab, width)
        self.lstm = nn.LSTM(width, width, config.decoder_layers, batch_first=True)
        self.decoder_projector = nn.Linear(width, width)

    def forward(self, input_ids, cache=None):
        embeds = self.embedding(input_ids)
        initial = (cache.hidden_state, cache.cell_state) if cache is not None and cache.is_initialized else None
        state, (hidden, cell) = self.lstm(embeds, initial)
        projected = self.decoder_projector(state)
        if cache is not None:
            update = input_ids[:, -1] != self.config.blank_token_id if cache.is_initialized else None
            cache.update(projected[:, -1:], hidden, cell, update)
            return cache.cache
        return projected


class ParakeetRNNTJointNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation = ACT2FN[config.hidden_act]
        self.head = nn.Linear(config.decoder_hidden_size, config.vocab + len(config.durations))

    def forward(self, decoder_hidden_states, encoder_hidden_states):
        return self.head(self.activation(encoder_hidden_states.unsqueeze(2) + decoder_hidden_states.unsqueeze(1)))


class ParakeetForRNNT(ParakeetModelBase, ParakeetRNNTGenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True)
    objective = Objective.TRANSDUCER
    audio_generation = AudioGeneration.TRANSDUCER
    config_class = ParakeetRNNTConfig
    encoder_class = ParakeetEncoder

    def __init__(self, config):
        super().__init__(config)
        self.encoder = self.encoder_class(config.encoder_config)
        width = config.decoder_hidden_size
        self.encoder_projector = nn.Linear(config.encoder_config.hidden_size, width)
        self.decoder = ParakeetRNNTDecoder(config)
        self.joint = ParakeetRNNTJointNetwork(config)
        self.max_symbols_per_step = config.max_symbols_per_step
        self.post_init()

    def get_input_embeddings(self):
        return self.decoder.embedding

    def get_output_embeddings(self):
        return self.joint.head

    def get_audio_features(self, input_features, attention_mask=None, **kwargs):
        out = self.encoder(input_features, attention_mask=attention_mask, **kwargs)
        out.pooler_output = self.encoder_projector(out.last_hidden_state)
        return out

    @can_return_tuple
    def forward(
        self,
        input_features=None,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_cache=None,
        use_decoder_cache=None,
        encoder_outputs=None,
        labels=None,
        **kwargs,
    ):
        if encoder_outputs is None:
            encoder_outputs = self.get_audio_features(input_features, attention_mask, **kwargs)
        if use_decoder_cache and decoder_cache is None:
            decoder_cache = ParakeetRNNTDecoderCache(self.config)
        states = self.decoder(decoder_input_ids, decoder_cache)
        logits = self.joint(states, encoder_outputs.pooler_output)
        loss = None
        if labels is not None:
            lengths = (
                encoder_outputs.attention_mask.sum(-1)
                if encoder_outputs.attention_mask is not None
                else logits.new_full((logits.size(0),), logits.size(1), dtype=torch.long)
            )
            args = {
                "labels": labels,
                "logit_lengths": lengths,
                "label_lengths": (labels >= 0).sum(-1),
                "blank_token_id": self.config.blank_token_id,
            }
            if isinstance(self.config, ParakeetTDTConfig):
                loss = self.loss_function(
                    logits[..., : self.config.vocab],
                    logits[..., self.config.vocab :],
                    durations=self.config.durations,
                    **args,
                )
            else:
                loss = self.loss_function(logits=logits, **args)
        if decoder_cache is not None and logits.size(1) == 1:
            logits = logits.squeeze(1)
        return ParakeetRNNTOutput(
            last_hidden_state=encoder_outputs.last_hidden_state,
            pooler_output=encoder_outputs.pooler_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
            loss=loss,
            logits=logits,
            decoder_cache=decoder_cache,
        )


class ParakeetForTDT(ParakeetTDTGenerationMixin, ParakeetForRNNT):
    forward_traits = ForwardTraits(attention_mask=True)
    objective = Objective.DURATION_TRANSDUCER
    audio_generation = AudioGeneration.DURATION_TRANSDUCER
    config_class = ParakeetTDTConfig


__all__ = ["ParakeetForCTC", "ParakeetForRNNT", "ParakeetForTDT", "ParakeetEncoder", "ParakeetModelBase"]
