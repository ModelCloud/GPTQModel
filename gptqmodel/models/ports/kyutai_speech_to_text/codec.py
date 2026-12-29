# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dense Mimi codec used by the Kyutai speech recognizer."""

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN

from ..native.mistral.modeling_mistral import MistralAttention, MistralRotaryEmbedding
from ..runtime import DynamicCache, GradientCheckpointingLayer, create_sliding_window_causal_mask


@dataclass
class MimiEncoderState:
    cache: DynamicCache
    convolution_history: dict = field(default_factory=dict)


class CausalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride=1, *, dilation=1, bias=True, replicate=False):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel, stride, dilation=dilation, bias=bias)
        self.stride = stride
        self.context = (kernel - 1) * dilation + 1 - stride
        self.pad_mode = "replicate" if replicate else "constant"

    def forward(self, states, history=None):
        if history is None:
            states = F.pad(states, (self.context, -states.shape[-1] % self.stride), mode=self.pad_mode)
        else:
            previous = history.get(self)
            if previous is None:
                states = F.pad(states, (self.context, 0), mode=self.pad_mode)
            else:
                states = torch.cat((previous, states), dim=-1)
            if self.context:
                history[self] = states[..., -self.context:].clone()
        return self.conv(states)


class CausalUpsample(nn.Module):
    def __init__(self, in_channels, out_channels, stride, *, groups=1, bias=True):
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, 2 * stride, stride, groups=groups, bias=bias)
        self.trim = stride

    def forward(self, states, history=None):
        return self.conv(states)[..., :-self.trim]


class CodecResidualBlock(nn.Module):
    def __init__(self, config, width, index):
        super().__init__()
        compressed = width // config.compress
        self.block = nn.ModuleList((
            nn.ELU(),
            CausalConv(width, compressed, config.residual_kernel_size, dilation=config.dilation_growth_rate ** index),
            nn.ELU(),
            CausalConv(compressed, width, 1),
        ))
        self.shortcut = CausalConv(width, width, 1) if config.use_conv_shortcut else None

    def forward(self, states, history=None):
        residual = states if self.shortcut is None else self.shortcut(states, history)
        for index in (0, 2):
            states = self.block[index + 1](self.block[index](states), history)
        return residual + states


class CodecWaveformStack(nn.Module):
    def __init__(self, config, decode=False):
        super().__init__()
        if decode:
            width = config.num_filters * 2 ** len(config.upsampling_ratios)
            layers = [CausalConv(config.hidden_size, width, config.kernel_size)]
            for stride in config.upsampling_ratios:
                layers.extend((nn.ELU(), CausalUpsample(width, width // 2, stride)))
                width //= 2
                layers.extend(CodecResidualBlock(config, width, index) for index in range(config.num_residual_layers))
            final_width = config.audio_channels
        else:
            width = config.num_filters
            layers = [CausalConv(config.audio_channels, width, config.kernel_size)]
            for stride in reversed(config.upsampling_ratios):
                layers.extend(CodecResidualBlock(config, width, index) for index in range(config.num_residual_layers))
                layers.extend((nn.ELU(), CausalConv(width, 2 * width, 2 * stride, stride)))
                width *= 2
            final_width = config.hidden_size
        self.layers = nn.ModuleList((*layers, nn.ELU(), CausalConv(width, final_width, config.last_kernel_size)))

    def forward(self, states, history=None):
        for layer in self.layers:
            states = layer(states) if isinstance(layer, nn.ELU) else layer(states, history)
        return states


class CodecLayerScale(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.initial_value = config.layer_scale_initial_scale
        self.scale = nn.Parameter(torch.full((config.hidden_size,), self.initial_value))

    def forward(self, states):
        return states * self.scale


class CodecMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.activate = ACT2FN[config.hidden_act]

    def forward(self, states):
        return self.down(self.activate(self.up(states)))


class CodecTransformerLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.self_attn = MistralAttention(config, index)
        self.mlp = CodecMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.self_attn_layer_scale = CodecLayerScale(config)
        self.mlp_layer_scale = CodecLayerScale(config)

    def forward(self, states, rotary, mask, cache):
        attended, _ = self.self_attn(self.input_layernorm(states), rotary, mask, cache=cache)
        states = states + self.self_attn_layer_scale(attended)
        return states + self.mlp_layer_scale(self.mlp(self.post_attention_layernorm(states)))


class CodecTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(CodecTransformerLayer(config, index) for index in range(config.layers_hidden))
        self.rotary_emb = MistralRotaryEmbedding(config)

    def forward(self, states, cache=None):
        start = 0 if cache is None else cache.get_seq_length()
        positions = (torch.arange(states.shape[1], device=states.device) + start).unsqueeze(0)
        mask = create_sliding_window_causal_mask(self.config, states, None, cache, positions)
        rotary = self.rotary_emb(states, positions)
        for layer in self.layers:
            states = layer(states, rotary, mask, cache)
        return states


class MimiCodebook(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.register_buffer("initialized", torch.ones(1))
        self.register_buffer("cluster_usage", torch.ones(config.codebook_size))
        self.register_buffer("embed_sum", torch.zeros(config.codebook_size, config.codebook_dim))

    def centroids(self):
        return self.embed_sum / self.cluster_usage.clamp_min(1e-5).unsqueeze(-1)


class CodecQuantizerLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.codebook = MimiCodebook(config)


class ResidualCodecQuantizer(nn.Module):
    def __init__(self, config, books):
        super().__init__()
        self.layers = nn.ModuleList(CodecQuantizerLayer(config) for _ in range(books))
        width = config.vector_quantization_hidden_dimension
        self.input_projection = nn.Conv1d(config.hidden_size, width, 1, bias=False)
        self.output_projection = nn.Conv1d(width, config.hidden_size, 1, bias=False)

    def encode(self, states, books):
        states = self.input_projection(states).transpose(1, 2).contiguous()
        codes = []
        for layer in self.layers[:books]:
            centroids = layer.codebook.centroids()
            flat = states.flatten(0, 1)
            codes_for_layer = torch.cdist(flat[None].float(), centroids[None].float())[0].argmin(-1)
            codes_for_layer = codes_for_layer.reshape(states.shape[:2])
            codes.append(codes_for_layer)
            states = states - F.embedding(codes_for_layer, centroids)
        return torch.stack(codes, dim=1)

    def decode(self, codes):
        states = sum(F.embedding(ids, layer.codebook.centroids())
                     for ids, layer in zip(codes.unbind(dim=1), self.layers))
        return self.output_projection(states.transpose(1, 2))


class SplitCodecQuantizer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.semantic_books = config.num_semantic_quantizers
        self.semantic_residual_vector_quantizer = ResidualCodecQuantizer(config, self.semantic_books)
        acoustic_books = config.num_quantizers - self.semantic_books
        self.acoustic_residual_vector_quantizer = ResidualCodecQuantizer(config, acoustic_books)

    def encode(self, states, books):
        semantic = self.semantic_residual_vector_quantizer.encode(states, self.semantic_books)
        if books == self.semantic_books:
            return semantic
        acoustic = self.acoustic_residual_vector_quantizer.encode(states, books - self.semantic_books)
        return torch.cat((semantic, acoustic), dim=1)

    def decode(self, codes):
        states = self.semantic_residual_vector_quantizer.decode(codes[:, :self.semantic_books])
        if codes.shape[1] > self.semantic_books:
            states = states + self.acoustic_residual_vector_quantizer.decode(codes[:, self.semantic_books:])
        return states


class MimiCodec(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = CodecWaveformStack(config)
        self.encoder_transformer = CodecTransformer(config)
        self.downsample = CausalConv(config.hidden_size, config.hidden_size, 4, 2, bias=False, replicate=True)
        self.quantizer = SplitCodecQuantizer(config)
        self.upsample = CausalUpsample(config.hidden_size, config.hidden_size, 2, groups=config.upsample_groups, bias=False)
        self.decoder_transformer = CodecTransformer(config)
        self.decoder = CodecWaveformStack(config, decode=True)

    def new_encoder_state(self):
        return MimiEncoderState(DynamicCache(config=self.config))

    def encode(self, waveform, books, state=None):
        waveform = waveform.to(self.encoder.layers[0].conv.weight)
        if state is not None and waveform.shape[-1] % self.config.frame_size:
            raise ValueError("Each streaming Mimi block must contain complete audio frames")
        history = None if state is None else state.convolution_history
        cache = None if state is None else state.cache
        states = self.encoder(waveform, history)
        states = self.encoder_transformer(states.transpose(1, 2), cache)
        return self.quantizer.encode(self.downsample(states.transpose(1, 2), history), books)

    def decode(self, codes):
        states = self.upsample(self.quantizer.decode(codes))
        states = self.decoder_transformer(states.transpose(1, 2))
        return self.decoder(states.transpose(1, 2))
