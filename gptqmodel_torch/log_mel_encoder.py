# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared convolutions and attention for log-Mel acoustic encoders."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .attention import repeat_kv, split_heads
from .nn import apply_rotary_prefix


def chunk_log_mel_frames(recordings, chunk_frames):
    """Split each recording independently and right-pad the resulting time-major chunks."""
    chunks = [chunk for frames in recordings for chunk in frames.split(chunk_frames)]
    return nn.utils.rnn.pad_sequence(chunks, batch_first=True).transpose(1, 2), [chunk.size(0) for chunk in chunks]


def log_mel_convolutions(mel_bins, width):
    return nn.Conv1d(mel_bins, width, 3, padding=1), nn.Conv1d(width, width, 3, stride=2, padding=1)


def audio_sinusoids(length, width, device=None, *, max_timescale=10000.0):
    """Build a split sine and cosine table up to the family's longest timescale."""
    if width < 4 or width % 2:
        raise ValueError("Sinusoidal audio positions need an even width of at least four")
    half = width // 2
    inverse = (-math.log(max_timescale) / (half - 1) * torch.arange(half, device=device)).exp()
    phase = torch.arange(length, device=device)[:, None] * inverse
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


def log_mel_frames(input_features, conv1, conv2, *, frame_lengths=None):
    # Feature extractors can emit float32 while the encoder weights are loaded
    # in a lower precision; match the first convolution's dtype and device.
    frames = F.gelu(conv1(input_features.to(conv1.weight)))
    if frame_lengths is not None:
        lengths = torch.as_tensor(frame_lengths, device=frames.device)
        valid = torch.arange(frames.size(-1), device=frames.device) < lengths[:, None]
        # Padding in the input still receives the learned conv1 bias.
        frames = frames.masked_fill(~valid[:, None], 0)
    return F.gelu(conv2(frames)).transpose(1, 2)


def spatial_audio_token_count(frames, chunk_frames):
    """Count tokens when the spatial audio convolutions restart at each chunk."""
    chunks, tail = divmod(frames, chunk_frames)
    return chunks * ((chunk_frames + 7) // 8) + (tail + 7) // 8


def spatial_audio_attention_lengths(frame_lengths, chunk_frames, window_frames):
    """Size the independent attention blocks in each convolution-encoded recording."""
    longest_chunk = min(chunk_frames, max(frame_lengths))
    # An attention block accommodates at least one convolution chunk.
    window = max(1, window_frames // chunk_frames) * spatial_audio_token_count(longest_chunk, chunk_frames)
    lengths = []
    for frames in frame_lengths:
        blocks, tail = divmod(spatial_audio_token_count(frames, chunk_frames), window)
        lengths.extend([window] * blocks)
        if tail:
            lengths.append(tail)
    return lengths


def log_mel_embeddings(input_features, conv1, conv2, positions):
    expected = positions.num_embeddings * conv1.stride[0] * conv2.stride[0]
    if input_features.ndim != 3 or input_features.shape[1:] != (conv1.in_channels, expected):
        raise ValueError(f"input_features must have shape [audio, {conv1.in_channels}, {expected}]")
    return log_mel_frames(input_features, conv1, conv2) + positions.weight


class _AudioAttention(nn.Module):
    output_projection_name = "out"

    def __init__(self, width, heads, *, kv_heads=None, key_bias=False):
        super().__init__()
        kv_heads = heads if kv_heads is None else kv_heads
        if width % heads or heads % kv_heads:
            raise ValueError("Audio encoder requires head counts that divide its width and query heads")
        self.head_dim = width // heads
        self.repeats = heads // kv_heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, self.head_dim * kv_heads, bias=key_bias)
        self.v = nn.Linear(width, self.head_dim * kv_heads)
        self.add_module(self.output_projection_name, nn.Linear(width, width))

    def forward(self, x, mask, *, rotary=None):
        q, k, v = (
            split_heads(proj(x), self.head_dim).transpose(1, 2) for proj in (self.q, self.k, self.v)
        )
        if rotary is not None:
            q, k = apply_rotary_prefix(q, *rotary), apply_rotary_prefix(k, *rotary)
        frames = F.scaled_dot_product_attention(q, repeat_kv(k, self.repeats), repeat_kv(v, self.repeats), attn_mask=mask)
        return getattr(self, self.output_projection_name)(frames.transpose(1, 2).reshape_as(x))


class _AudioLayer(nn.Module):
    def __init__(self, config, activation, *, clamp_overflow_only=True, key_bias=False):
        super().__init__()
        width = config["d_model"]
        inner = config["encoder_ffn_dim"]
        self.self_attn = _AudioAttention(width, config["encoder_attention_heads"], key_bias=key_bias)
        self.self_attn_layer_norm = nn.LayerNorm(width)
        self.final_layernorm = nn.LayerNorm(width)
        self.up = nn.Linear(width, inner)
        self.down = nn.Linear(inner, width)
        self.activation = activation
        self.clamp_overflow_only = clamp_overflow_only

    def forward(self, x, mask):
        x = x + self.self_attn(self.self_attn_layer_norm(x), mask)
        x = x + self.down(self.activation(self.up(self.final_layernorm(x))))
        if x.dtype == torch.float16 and (not self.clamp_overflow_only or not torch.isfinite(x).all()):
            limit = torch.finfo(x.dtype).max - 1000
            x = x.clamp(-limit, limit)
        return x


class LogMelEncoder(nn.Module):
    activation_factory = staticmethod(ACT2FN.__getitem__)

    def __init__(self, config):
        super().__init__()
        width = config["d_model"]
        mel_bins = config.get("mel_bins", config.get("num_mel_bins"))
        if mel_bins is None:
            raise KeyError("Audio config must define mel_bins or num_mel_bins")
        layers = config.get("layers_hidden", config.get("encoder_layers"))
        if layers is None:
            raise KeyError("Audio config must define layers_hidden or encoder_layers")
        self.conv1, self.conv2 = log_mel_convolutions(mel_bins, width)
        self.embed_positions = nn.Embedding(config["max_source_positions"], width)
        self.layers = nn.ModuleList(
            _AudioLayer(config, self.activation_factory(config["activation_function"]))
            for _ in range(layers)
        )
        self.layer_norm = nn.LayerNorm(width)

    def forward(self, input_features):
        return self.layer_norm(self.encode_frames(input_features))

    def encode_frames(self, features, valid_frames=None):
        x = log_mel_embeddings(features.to(self.conv1.weight), self.conv1, self.conv2, self.embed_positions)
        mask = None
        if valid_frames is not None:
            mask = (torch.arange(x.size(1), device=x.device)[None, :] < valid_frames[:, None])[:, None, None, :]
        return self.encode_hidden(x, mask)

    def encode_hidden(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return x
