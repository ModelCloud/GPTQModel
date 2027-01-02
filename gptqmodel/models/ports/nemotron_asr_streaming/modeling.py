# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import math
from collections.abc import Iterator
from dataclasses import dataclass
from weakref import WeakKeyDictionary

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits, Objective

from ..native.parakeet.generation_parakeet import ParakeetRNNTDecoderCache, ParakeetRNNTGenerateOutput
from ..native.parakeet.modeling_parakeet import (
    ParakeetEncoderAttn,
    ParakeetEncoderModelOutput,
    ParakeetEncoderRelPositionalEncoding,
    ParakeetForRNNT,
    ParakeetModelBase,
    ParakeetRNNTOutput,
)
from ..runtime import GradientCheckpointingLayer, can_return_tuple, capture_outputs
from ..runtime.cache import Cache, DynamicSlidingWindowLayer
from .configuration import NemotronAsrStreamingConfig, NemotronAsrStreamingEncoderConfig


class NemotronStreamingCache(Cache):
    """K/V windows and causal convolution context owned by one recognition session."""

    def __init__(self, config, lookahead):
        super().__init__(
            layers=[DynamicSlidingWindowLayer(config.sliding_window) for _ in range(config.layers_hidden)]
        )
        self.lookahead = config.resolve_lookahead(lookahead)
        self.convolution_context = WeakKeyDictionary()
        self.valid_keys = None
        self.window = config.sliding_window - 1
        self.input_layout = None

    def prepend_context(self, state, owner, initial, retained, dimension):
        previous = self.convolution_context.get(owner)
        if previous is None:
            shape = list(state.shape)
            shape[dimension] = initial
            previous = state.new_zeros(shape)
        padded = torch.cat((previous, state), dim=dimension)
        # A view of the tail would retain the entire chunk's storage.
        self.convolution_context[owner] = padded.narrow(
            dimension, padded.size(dimension) - retained, retained
        ).clone()
        return padded

    def reset(self):
        super().reset()
        self.convolution_context.clear()
        self.valid_keys = None
        self.input_layout = None


def _invalidate_subsampled_frames(state, lengths):
    mask = torch.arange(state.size(2), device=state.device) < lengths[:, None]
    return state.masked_fill(~mask[:, None, :, None], 0)


class NemotronCausalSubsamplingConv(nn.Conv2d):
    def forward(self, state, cache=None):
        kernel, stride = self.kernel_size[0], self.stride[0]
        state = F.pad(state, (kernel - 1, stride - 1))
        if cache is None:
            state = F.pad(state, (0, 0, kernel - 1, stride - 1))
        else:
            state = cache.prepend_context(state, self, kernel - 1, kernel - stride, 2)
        return super().forward(state)


class NemotronSubsamplingLayer(nn.Module):
    def __init__(self, channels, kernel, stride):
        super().__init__()
        self.depthwise_conv = NemotronCausalSubsamplingConv(
            channels, channels, kernel, stride, groups=channels
        )
        self.pointwise_conv = nn.Conv2d(channels, channels, 1)

    def forward(self, state, cache):
        return self.pointwise_conv(self.depthwise_conv(state, cache))


class NemotronSubsampling(nn.Module):
    def __init__(self, config):
        super().__init__()
        kernel = config.subsampling_conv_kernel_size
        stride = config.subsampling_conv_stride
        channels = config.subsampling_conv_channels
        depth = config.subsampling_factor.bit_length() - 1
        self.conv_in = NemotronCausalSubsamplingConv(1, channels, kernel, stride)
        self.layers = nn.ModuleList(NemotronSubsamplingLayer(channels, kernel, stride) for _ in range(depth - 1))
        bins = self.output_lengths(config.mel_bins, depth)
        self.projection = nn.Linear(channels * bins, config.hidden_size)

    @staticmethod
    def output_lengths(lengths, depth):
        for _ in range(depth):
            lengths = lengths // 2 + 1
        return lengths

    def forward(self, input_features, lengths, cache, first):
        state = input_features.to(self.conv_in.weight).unsqueeze(1)
        for stage in (self.conv_in, *self.layers):
            state = stage(state, cache)
            if cache is None:
                lengths = self.output_lengths(lengths, 1)
            elif first:
                lengths = (lengths + 1) // 2
            else:
                lengths = lengths // 2
            state = F.relu(_invalidate_subsampled_frames(state, lengths))
        return self.projection(state.transpose(1, 2).flatten(2))


class NemotronAcousticMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.attention_bias)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.attention_bias)
        self.activation = ACT2FN[config.hidden_act]
        self.dropout = config.activation_dropout

    def forward(self, state):
        return self.down(F.dropout(self.activation(self.up(state)), self.dropout, self.training))


class NemotronConformerConvolution(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        kernel = config.conv_kernel_size
        bias = config.convolution_bias
        self.up_conv = nn.Conv1d(width, 2 * width, 1, bias=bias)
        self.depth_conv = nn.Conv1d(width, width, kernel, groups=width, bias=bias)
        self.norm = nn.LayerNorm(width)
        self.down_conv = nn.Conv1d(width, width, 1, bias=bias)
        self.activation = ACT2FN[config.hidden_act]
        self.left_context = kernel - 1

    def forward(self, state, valid_queries, cache):
        state = F.glu(self.up_conv(state.transpose(1, 2)), dim=1)
        state = state.masked_fill(~valid_queries[:, None], 0)
        if cache is None:
            state = F.pad(state, (self.left_context, 0))
        else:
            state = cache.prepend_context(state, self, self.left_context, self.left_context, 2)
        state = self.norm(self.depth_conv(state).transpose(1, 2))
        return self.down_conv(self.activation(state).transpose(1, 2)).transpose(1, 2)


class NemotronConformerLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.mlp_before = NemotronAcousticMLP(config)
        self.self_attn = ParakeetEncoderAttn(config, layer_idx=layer_idx)
        self.conv = NemotronConformerConvolution(config)
        self.mlp = NemotronAcousticMLP(config)
        self.mlp_before_layernorm = nn.LayerNorm(config.hidden_size)
        self.self_attn_layer_norm = nn.LayerNorm(config.hidden_size)
        self.conv_layernorm = nn.LayerNorm(config.hidden_size)
        self.mlp_layernorm = nn.LayerNorm(config.hidden_size)
        self.final_layernorm = nn.LayerNorm(config.hidden_size)
        self.dropout = config.dropout

    def residual(self, state, update, weight=1.0):
        return state + weight * F.dropout(update, self.dropout, self.training)

    def forward(self, state, position_embeddings, attention_mask, cache=None, **kwargs):
        state = self.residual(state, self.mlp_before(self.mlp_before_layernorm(state)), 0.5)
        update, _ = self.self_attn(
            self.self_attn_layer_norm(state), position_embeddings, attention_mask, cache=cache, **kwargs
        )
        state = self.residual(state, update)
        state = self.residual(state, self.conv(self.conv_layernorm(state), attention_mask[:, 0].any(-1), cache))
        return self.final_layernorm(self.residual(state, self.mlp(self.mlp_layernorm(state)), 0.5))


@dataclass
class NemotronEncoderOutput(ParakeetEncoderModelOutput):
    cache: NemotronStreamingCache | None = None


@dataclass
class NemotronRNNTOutput(ParakeetRNNTOutput):
    encoder_cache: NemotronStreamingCache | None = None


class NemotronAsrStreamingEncoder(ParakeetModelBase):
    encoder_inputs = EncoderInputTraits("input_features", ("attention_mask", "num_lookahead_tokens", "output_attention_mask"))

    config_class = NemotronAsrStreamingEncoderConfig
    _can_record_outputs = {"hidden_states": NemotronConformerLayer, "attentions": ParakeetEncoderAttn}

    def __init__(self, config):
        super().__init__(config)
        self.subsampling = NemotronSubsampling(config)
        self.encode_positions = ParakeetEncoderRelPositionalEncoding(config)
        self.layers = nn.ModuleList(NemotronConformerLayer(config, index) for index in range(config.layers_hidden))
        self.gradient_checkpointing = False
        self.post_init()

    def _get_subsampling_output_length(self, input_lengths):
        return self.subsampling.output_lengths(input_lengths, len(self.subsampling.layers) + 1)

    def _prepare_stream(self, input_features, lookahead, cache):
        offset = cache.get_seq_length()
        expected = self.config.subsampling_factor * (lookahead + int(offset != 0)) + int(offset == 0)
        layout = (input_features.size(0), input_features.device, self.dtype, id(self))
        if cache.lookahead != lookahead or cache.input_layout not in (None, layout):
            raise ValueError("Nemotron streaming requires a fresh cache or the same batch, device and lookahead.")
        if input_features.size(1) != expected:
            raise ValueError(f"Nemotron requires {expected} mel frames for this streaming chunk.")
        cache.input_layout = layout
        return offset

    @capture_outputs
    def forward(
        self,
        input_features,
        attention_mask=None,
        num_lookahead_tokens=None,
        cache=None,
        use_cache=False,
        output_attention_mask=True,
        **kwargs,
    ):
        if input_features.ndim != 3 or not input_features.size(1) or input_features.size(-1) != self.config.mel_bins:
            raise ValueError("Nemotron expects nonempty [batch, frames, mel_bins] input features.")
        if attention_mask is not None and attention_mask.shape != input_features.shape[:2]:
            raise ValueError("Nemotron attention_mask must match the batch and mel frame dimensions.")
        lookahead = self.config.resolve_lookahead(num_lookahead_tokens)
        if use_cache and cache is None:
            cache = NemotronStreamingCache(self.config, lookahead)
        if cache is not None and self.training:
            raise ValueError("Nemotron streaming caches require evaluation mode.")
        offset = 0 if cache is None else self._prepare_stream(input_features, lookahead, cache)
        has_mask = attention_mask is not None
        input_lengths = (
            attention_mask.sum(-1) if has_mask else input_features.new_full(
                (input_features.size(0),), input_features.size(1), dtype=torch.long
            )
        )
        state = self.subsampling(input_features, input_lengths, cache, first=offset == 0)
        if self.config.scale_input:
            state = state * math.sqrt(self.config.hidden_size)
        count = state.size(1)
        count_keys, key_offset = (count, 0) if cache is None else cache.get_mask_sizes(count, 0)
        lengths = self._get_subsampling_output_length(input_lengths)
        if cache is not None and offset:
            lengths = input_lengths // self.config.subsampling_factor
        valid = torch.arange(count, device=state.device) < lengths[:, None]
        key_valid = valid
        if cache is not None:
            if cache.valid_keys is not None:
                key_valid = torch.cat((cache.valid_keys, valid), dim=1)
            cache.valid_keys = key_valid[:, max(0, count_keys - cache.window) :].clone() if cache.window else key_valid[:, :0].clone()
        chunk_size = lookahead + 1
        q_chunks = (torch.arange(count, device=state.device) + offset) // chunk_size
        k_chunks = (torch.arange(count_keys, device=state.device) + key_offset) // chunk_size
        delta = q_chunks[:, None] - k_chunks[None, :]
        left_chunks = (self.config.sliding_window - 1) // chunk_size
        mask = (delta >= 0) & (delta <= left_chunks) & key_valid[:, None]
        if count_keys > self.config.max_position_embeddings:
            raise ValueError("Nemotron attention exceeds its configured relative position window.")
        positions = F.dropout(
            self.encode_positions(state, cached_frames=count_keys - count, compute_dtype=torch.float32),
            self.config.dropout_positions,
            self.training,
        )
        state = F.dropout(state, self.config.dropout, self.training)
        for layer in self.layers:
            if self.training and torch.rand(()) < self.config.layerdrop:
                continue
            state = layer(
                state, position_embeddings=positions, attention_mask=mask[:, None], cache=cache, **kwargs
            )
        return NemotronEncoderOutput(
            last_hidden_state=state,
            attention_mask=valid.int() if output_attention_mask and (has_mask or cache is not None) else None,
            cache=cache,
        )


class NemotronAsrStreamingForRNNT(ParakeetForRNNT):
    forward_traits = ForwardTraits(attention_mask=True)
    audio_generation = None  # Streaming encoder state requires a separate dispatcher.
    config_class = NemotronAsrStreamingConfig
    encoder_class = NemotronAsrStreamingEncoder

    def __init__(self, config):
        super().__init__(config)
        self.objective = Objective.TRANSDUCER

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
        num_lookahead_tokens=None,
        cache=None,
        use_cache=False,
        **kwargs,
    ):
        if encoder_outputs is None:
            encoder_outputs = self.get_audio_features(
                input_features,
                attention_mask,
                num_lookahead_tokens=num_lookahead_tokens,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )
        output = super().forward(
            decoder_input_ids=decoder_input_ids,
            decoder_cache=decoder_cache,
            use_decoder_cache=use_decoder_cache,
            encoder_outputs=encoder_outputs,
            labels=labels,
            return_dict=True,
        )
        logits = output.logits.squeeze(2) if output.logits.ndim == 4 else output.logits
        return NemotronRNNTOutput(
            loss=output.loss,
            logits=logits,
            last_hidden_state=output.last_hidden_state,
            pooler_output=output.pooler_output,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
            decoder_cache=output.decoder_cache,
            encoder_cache=encoder_outputs.cache if isinstance(encoder_outputs, NemotronEncoderOutput) else None,
        )


    @torch.no_grad()
    def generate(self, inputs=None, generation_config=None, **kwargs):
        """Recognize a full mel tensor or an iterator of fixed-size mel chunks."""
        features = kwargs.get("input_features", inputs)
        if not isinstance(features, Iterator):
            return super().generate(inputs=inputs, generation_config=generation_config, **kwargs)

        kwargs.pop("input_features", None)
        lookahead = kwargs.pop("num_lookahead_tokens", None)
        if lookahead is None:
            raise ValueError("Pass num_lookahead_tokens explicitly when generating from Nemotron mel chunks.")
        kwargs.pop("return_dict_in_generate", None)
        kwargs.pop("disable_compile", None)
        pad_id = kwargs.pop("pad_token_id", self.config.pad_token_id)
        max_new_tokens = kwargs.pop("max_new_tokens", None)
        if generation_config is not None or kwargs:
            raise ValueError("Nemotron chunked generation supports greedy RNN-T decoding and max_new_tokens.")
        return self._generate_chunks(features, lookahead, pad_id, max_new_tokens)

    def _generate_chunks(self, chunks, lookahead, pad_id, max_new_tokens):
        if max_new_tokens is not None and max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive.")
        encoder_cache = NemotronStreamingCache(self.encoder.config, lookahead)
        decoder_cache = ParakeetRNNTDecoderCache(self.config)
        blank_id = self.config.blank_token_id
        tokens, durations = [], []
        for chunk in chunks:
            encoded = self.get_audio_features(
                chunk.to(device=self.device),
                num_lookahead_tokens=lookahead,
                cache=encoder_cache,
            )
            acoustic = encoded.pooler_output
            batch_size, length = acoustic.shape[:2]
            rows = torch.arange(batch_size, device=acoustic.device)
            frame = torch.zeros_like(rows)
            symbols = torch.zeros_like(rows)
            if not tokens:
                blank = torch.full_like(rows, blank_id)
                tokens.append(blank)
                durations.append(torch.zeros_like(rows))
                prediction = self.decoder(blank[:, None], decoder_cache)

            while bool((frame < length).any()):
                active = frame < length
                current = acoustic[rows, frame.clamp(max=length - 1), None, :]
                candidate = self.joint(prediction, current)[:, 0, 0].argmax(dim=-1)
                advance = active & ((candidate == blank_id) | (symbols + 1 == self.max_symbols_per_step))
                tokens.append(torch.where(active, candidate, pad_id))
                durations.append(advance.long())
                if max_new_tokens is not None and len(tokens) > max_new_tokens:
                    break
                prediction = self.decoder(torch.where(active, candidate, blank)[:, None], decoder_cache)
                symbols = torch.where(advance, 0, symbols + active)
                frame = frame + advance
            if max_new_tokens is not None and len(tokens) > max_new_tokens:
                break

        if not tokens:
            raise ValueError("Nemotron streaming generation requires at least one mel chunk.")
        return ParakeetRNNTGenerateOutput(
            sequences=torch.stack(tokens, dim=1),
            durations=torch.stack(durations, dim=1),
        )
