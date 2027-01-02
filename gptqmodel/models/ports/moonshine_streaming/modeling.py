# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Moonshine Streaming waveform encoding and learned decoder memory positions."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..moonshine.modeling import (
    EncoderMLP,
    MoonshineAttn,
    MoonshineDecoder,
    MoonshineDecoderLayer,
    MoonshineEncoderOutput,
    MoonshineForConditionalGeneration,
)
from ..runtime import (
    GradientCheckpointingLayer,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from .configuration import MoonshineStreamingConfig, MoonshineStreamingEncoderConfig


def frame_validity(mask, frames, frame_length):
    positions = torch.arange(frames, device=mask.device)
    return positions < (mask.sum(dim=-1, keepdim=True) // frame_length)


def convolve_validity(mask):
    # A causal convolution emits a valid frame if any of its five inputs are valid.
    return F.max_pool1d(F.pad(mask[:, None].float(), (4, 0)), 5, stride=2)[:, 0].bool()


class WaveformCompression(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_k = nn.Parameter(torch.full((), math.log(0.75)))

    def forward(self, frames):
        return torch.asinh(frames * self.log_k.exp())


class WaveformFrontend(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.frame_length = config.frame_length
        width = config.hidden_size
        self.compression = WaveformCompression()
        self.frame_projection = nn.Linear(self.frame_length, width, bias=False)
        self.conv1 = nn.Conv1d(width, 2 * width, 5, stride=2)
        self.conv2 = nn.Conv1d(2 * width, width, 5, stride=2)

    def forward(self, waveform, sample_mask):
        frames = waveform.unflatten(-1, (-1, self.frame_length))
        centered = frames - frames.mean(-1, keepdim=True)
        frames = centered * (centered.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        hidden = F.silu(self.frame_projection(self.compression(frames).to(self.frame_projection.weight.dtype)))
        keep = None
        if sample_mask is not None:
            keep = frame_validity(sample_mask, hidden.shape[1], self.frame_length)
            hidden = hidden * keep.unsqueeze(-1)
        hidden = hidden.transpose(1, 2)
        for conv in (self.conv1, self.conv2):
            hidden = conv(F.pad(hidden, (4, 0)))
            if keep is not None:
                keep = convolve_validity(keep)
                hidden = hidden * keep.unsqueeze(1)
            if conv is self.conv1:
                hidden = F.silu(hidden)
        return hidden.transpose(1, 2), keep


class OffsetLayerNorm(nn.Module):
    initialize_unit_gain = True

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))

    def forward(self, hidden):
        return F.layer_norm(hidden, (self.weight.numel(),)) * (1 + self.weight)


class MoonshineStreamingEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_index):
        super().__init__()
        self.self_attn = MoonshineAttn(config, layer_index)
        self.mlp = EncoderMLP(config)
        self.input_layernorm = OffsetLayerNorm(config.hidden_size)
        self.post_attn_layernorm = OffsetLayerNorm(config.hidden_size)

    def forward(self, hidden, attention_mask):
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), attention_mask)[0]
        return hidden + self.mlp(self.post_attn_layernorm(hidden))


def local_window(left, right):
    def in_window(batch_index, head_index, query_index, key_index):
        relative = key_index - query_index
        return (relative >= 1 - left) & (relative <= max(right - 1, 0))

    return in_window


class MoonshineStreamingEncoder(TypedModelBase):
    encoder_inputs = EncoderInputTraits("input_values", ("attention_mask",))

    config_class = MoonshineStreamingEncoderConfig
    main_input_name = "input_values"
    attn_features = SDPA
    _can_record_outputs = {"attentions": MoonshineAttn, "hidden_states": MoonshineStreamingEncoderLayer}

    def __init__(self, config):
        super().__init__(config)
        self.waveform_frontend = WaveformFrontend(config)
        self.layers = nn.ModuleList(MoonshineStreamingEncoderLayer(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = OffsetLayerNorm(config.hidden_size)
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, OffsetLayerNorm):
            init.zeros_(module.weight)
        elif isinstance(module, WaveformCompression):
            init.constant_(module.log_k, math.log(0.75))
        else:
            super()._init_weights(module)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_values, attention_mask=None, **kwargs):
        frame_length = self.config.frame_length
        if input_values is None or input_values.ndim != 2 or input_values.shape[1] == 0:
            raise ValueError("Moonshine Streaming requires nonempty [batch, samples] waveforms")
        if input_values.shape[1] % frame_length:
            raise ValueError(f"Pad Moonshine Streaming waveforms to a multiple of {frame_length} samples")
        if attention_mask is not None and attention_mask.shape != input_values.shape:
            raise ValueError("Moonshine Streaming attention_mask must match the waveform shape")
        hidden, keep = self.waveform_frontend(input_values, attention_mask)
        masks = {}
        for layer, window in zip(self.layers, self.config.sliding_windows, strict=True):
            window = tuple(window)
            if keep is not None and window not in masks:
                masks[window] = create_bidirectional_mask(
                    self.config, hidden, keep, and_mask_function=local_window(*window)
                )
            hidden = layer(hidden, masks.get(window))
        return MoonshineEncoderOutput(last_hidden_state=self.final_layernorm(hidden), attention_mask=keep)


class MoonshineStreamingDecoder(MoonshineDecoder):
    config_class = MoonshineStreamingConfig

    def __init__(self, config):
        super().__init__(config)
        encoder_width = config.encoder_config.hidden_size
        self.encoder_position_embedding = nn.Embedding(config.max_position_embeddings, encoder_width)
        self.encoder_projection = (
            nn.Linear(encoder_width, config.hidden_size, bias=False)
            if encoder_width != config.hidden_size else nn.Identity()
        )
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, *, memory, **kwargs):
        if memory.shape[1] > self.encoder_position_embedding.num_embeddings:
            raise ValueError("Moonshine Streaming audio exceeds the learned encoder position limit")
        positions = torch.arange(memory.shape[1], device=self.encoder_position_embedding.weight.device)
        positioned = memory + self.encoder_position_embedding(positions).to(memory)
        memory = self.encoder_projection(positioned)
        return super().forward(input_ids, attention_mask, memory=memory, **kwargs)


class MoonshineStreamingModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        config.encoder_config.resolved_attn = config.resolved_attn
        self.encoder = MoonshineStreamingEncoder(config.encoder_config)
        self.decoder = MoonshineStreamingDecoder(config)


class MoonshineStreamingForConditionalGeneration(MoonshineForConditionalGeneration):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = MoonshineStreamingConfig
    backbone_class = MoonshineStreamingModel
    no_split_modules = [MoonshineStreamingEncoderLayer.__name__, MoonshineDecoderLayer.__name__]

    def frame_attn_mask(self, mask, frames):
        if mask is None:
            return None
        frame_length = self.config.encoder_config.frame_length
        keep = frame_validity(mask, math.ceil(mask.shape[1] / frame_length), frame_length)
        return convolve_validity(convolve_validity(keep))[:, :frames]
