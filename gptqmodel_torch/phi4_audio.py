# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cascaded Conformer for Phi-4's prepared mel features."""

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .attention import split_heads
from .model_config import _positive_int


_ENCODER_BLOCK = 500


def audio_config(config, legacy):
    defaults = {
        "hidden_size": 1024, "intermediate_size": 1536, "num_attention_heads": 16,
        "num_blocks": 24, "input_size": 80, "nemo_conv_channels": 1024, "time_reduction": 8,
        "kernel_size": 3, "depthwise_multiplier": 1, "chunk_size": -1, "left_chunk": 18,
        "activation": "swish", "nemo_activation": "relu", "conv_activation": "swish",
        "conv_glu_type": "swish", "bias_max_distance": 500 if legacy else 1000,
        "bias_symmetric": False,
    }
    processor = config.get("audio_processor")
    if legacy and processor is not None:
        if not isinstance(processor, dict) or processor.get("name") != "cascades":
            raise ValueError("Phi-4 requires the cascades audio encoder")
        raw = processor["config"]
        keys = {
            "attention_dim": "hidden_size",
            "linear_units": "intermediate_size",
            "attention_heads": "num_attention_heads",
            "depthwise_seperable_out_channel": "depthwise_separable_out_channel",
        }
        defaults.update((keys.get(key, key), value) for key, value in raw.items())
        defaults["bias_max_distance"] = raw.get("relative_attention_bias_args", {}).get("t5_bias_max_distance", 500)
        defaults["nemo_conv_channels"] = raw.get("nemo_conv_settings", {}).get("conv_channels", 1024)
    defaults.update(config.get("audio_config") or {})
    defaults["masked_softmax"] = legacy
    width = defaults["hidden_size"]
    for key in ("ext_pw_out_channel", "depthwise_separable_out_channel"):
        if defaults.get(key, width) != width:
            raise ValueError("Phi-4 audio convolution channels must match its hidden size")
    if defaults.get("downsample_rate", 1) != 1:
        raise ValueError("Phi-4 audio projection requires one input per Conformer frame")
    for key in (
        "hidden_size", "intermediate_size", "num_attention_heads", "num_blocks", "input_size",
        "nemo_conv_channels", "time_reduction", "kernel_size", "depthwise_multiplier", "bias_max_distance",
    ):
        _positive_int(defaults[key], key)
    if width % defaults["num_attention_heads"]:
        raise ValueError("Phi-4 audio width must be divisible by its attention head count")
    reduction = defaults["time_reduction"]
    if reduction < 2 or reduction & (reduction - 1):
        raise ValueError("Phi-4 audio reduction must be a power of two of at least two")
    defaults.setdefault("audio_token_id", config.get("audio_token_id", 200011))
    return defaults


class _MeanVariance(nn.Module):
    def __init__(self, bins):
        super().__init__()
        self.register_buffer("global_mean", torch.zeros(bins))
        self.register_buffer("global_invstd", torch.ones(bins))

    def forward(self, mel):
        return (mel - self.global_mean) * self.global_invstd


class _MelSubsampling(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.reduction = config["time_reduction"]
        channels = config["nemo_conv_channels"]
        activate = ACT2FN[config["nemo_activation"]]
        stages = [nn.Conv2d(1, channels, 3, 2, 1), activate]
        for _ in range(self.reduction.bit_length() - 2):
            stages.extend((
                nn.Conv2d(channels, channels, 3, 2, 1, groups=channels),
                nn.Conv2d(channels, channels, 1),
                activate,
            ))
        self.conv = nn.Sequential(*stages)
        bins = (config["input_size"] + self.reduction - 1) // self.reduction
        self.out = nn.Linear(channels * bins, config["hidden_size"])

    def forward(self, mel):
        return self.out(self.conv(mel[:, None]).transpose(1, 2).flatten(2))


class _AudioMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, intermediate = config["hidden_size"], config["intermediate_size"]
        gate = nn.Module()
        gate.linear = nn.Linear(width, 2 * intermediate)
        self.net = nn.ModuleList([gate, ACT2FN[config["activation"]], nn.Linear(intermediate, width)])
        self.layer_norm = nn.LayerNorm(width)

    def forward(self, hidden):
        value, gate = self.net[0].linear(self.layer_norm(hidden)).chunk(2, dim=-1)
        return self.net[2](value * self.net[1](gate))


class _AudioAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.head_dim = width // config["num_attention_heads"]
        self.masked_softmax = config["masked_softmax"]
        self.linear_q = nn.Linear(width, width)
        self.linear_k = nn.Linear(width, width)
        self.linear_v = nn.Linear(width, width)
        self.linear_out = nn.Linear(width, width)

    def forward(self, hidden, bias, allowed):
        q, k, v = (
            split_heads(proj(hidden), self.head_dim).transpose(1, 2)
            for proj in (self.linear_q, self.linear_k, self.linear_v)
        )
        if self.masked_softmax:
            scores = (q * self.head_dim**-0.5) @ k.transpose(-1, -2) + bias
            weights = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1).masked_fill(~allowed, 0)
        else:
            scores = (q @ k.transpose(-1, -2)) * self.head_dim**-0.5 + (bias + allowed)
            weights = scores.softmax(dim=-1, dtype=torch.float32).to(v.dtype)
        return self.linear_out((weights @ v).transpose(1, 2).reshape_as(hidden))


class _AudioConv(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, kernel = config["hidden_size"], config["kernel_size"]
        self.layer_norm = nn.LayerNorm(width)
        self.glu = nn.Module()
        self.glu.ext_pw_conv_1d = nn.Conv1d(width, 2 * width, 1)
        self.glu.b1 = nn.Parameter(torch.zeros(1, width, 1))
        self.glu.b2 = nn.Parameter(torch.zeros(1, width, 1))
        self.gate = ACT2FN[config["conv_glu_type"]]
        channels = width * config["depthwise_multiplier"]
        self.dw_sep_conv_1d = nn.Module()
        self.dw_sep_conv_1d.dw_conv = nn.Conv1d(width, channels, kernel, padding=kernel - 1, groups=width)
        self.dw_sep_conv_1d.pw_conv = nn.Conv1d(channels, width, 1)
        self.activation = ACT2FN[config["conv_activation"]]
        self.ext_pw_conv_1d = nn.Conv1d(width, width, 1)

    def forward(self, hidden):
        value, gate = self.glu.ext_pw_conv_1d(self.layer_norm(hidden).transpose(1, 2)).chunk(2, dim=1)
        gated = (value + self.glu.b1) * self.gate(gate + self.glu.b2)
        mixed = self.dw_sep_conv_1d.pw_conv(self.dw_sep_conv_1d.dw_conv(gated))[..., :hidden.size(1)]
        return self.ext_pw_conv_1d(self.activation(mixed)).transpose(1, 2)


class _ConformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.feed_forward_in = _AudioMLP(config)
        self.self_attn = _AudioAttention(config)
        self.conv = _AudioConv(config)
        self.feed_forward_out = _AudioMLP(config)
        self.layer_norm_att = nn.LayerNorm(config["hidden_size"])
        self.layer_norm = nn.LayerNorm(config["hidden_size"])

    def forward(self, hidden, bias, allowed):
        hidden = hidden + 0.5 * self.feed_forward_in(hidden)
        hidden = hidden + self.self_attn(self.layer_norm_att(hidden), bias, allowed)
        hidden = hidden + self.conv(hidden)
        return self.layer_norm(hidden + 0.5 * self.feed_forward_out(hidden))


class _CascadesEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bins = config["input_size"]
        self.encoder_embedding = _MeanVariance(self.bins)
        self.embed = _MelSubsampling(config)
        self.encoders = nn.ModuleList(_ConformerBlock(config) for _ in range(config["num_blocks"]))
        self.chunk_size = config["chunk_size"]
        self.left_chunk = config["left_chunk"]
        self.max_distance = config["bias_max_distance"]
        self.symmetric = config["bias_symmetric"]
        self.relative_attention_bias_layer = nn.Module()
        self.relative_attention_bias_layer.bias_values = nn.Embedding(
            self.max_distance * (1 if self.symmetric else 2), config["num_attention_heads"],
        )

    def attention_inputs(self, hidden, valid):
        positions = torch.arange(hidden.size(1), device=hidden.device)
        distances = positions[None, :] - positions[:, None]
        table = self.relative_attention_bias_layer.bias_values
        bucket = distances.abs() if self.symmetric else distances + self.max_distance
        bias = table(bucket.clamp(0, table.num_embeddings - 1)).permute(2, 0, 1)[None]
        allowed = valid[:, None, None, :]
        if self.chunk_size > 0:
            chunks = positions // self.chunk_size
            delta = chunks[:, None] - chunks[None, :]
            allowed = allowed & ((delta >= 0) & (delta <= self.left_chunk))
        return bias, allowed

    def forward(self, mel, mask):
        if (
            not isinstance(mel, torch.Tensor) or not mel.is_floating_point() or mel.ndim != 3
            or mel.size(-1) != self.bins or not all(mel.shape[:2])
        ):
            raise ValueError(f"Phi-4 expects [clips, frames, {self.bins}] prepared audio features")
        if mask is not None and (not isinstance(mask, torch.Tensor) or mask.shape != mel.shape[:2]):
            raise ValueError("audio_attention_mask must match the mel frame grid")
        hidden = self.embed(self.encoder_embedding(mel.to(self.embed.conv[0].weight)))
        batch, length, width = hidden.shape
        reduction = self.embed.reduction
        lengths = (
            (mask.to(device=hidden.device, dtype=torch.bool).sum(-1) + reduction - 1) // reduction if mask is not None
            else torch.full((batch,), length, device=hidden.device, dtype=torch.long)
        )
        valid = torch.arange(length, device=hidden.device) < lengths[:, None]
        if length > _ENCODER_BLOCK:
            pad = (-length) % _ENCODER_BLOCK
            hidden = F.pad(hidden, (0, 0, 0, pad)).reshape(-1, _ENCODER_BLOCK, width)
            valid = F.pad(valid, (0, pad), value=mask is None).reshape(-1, _ENCODER_BLOCK)
        bias, allowed = self.attention_inputs(hidden, valid)
        for block in self.encoders:
            hidden = block(hidden, bias, allowed)
        return hidden.reshape(batch, -1, width)[:, :length], lengths


class Phi4AudioEmbedding(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.encoder = _CascadesEncoder(config)
        self.audio_projection = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(config["hidden_size"], width), nn.GELU(), nn.Linear(width, width))
            for name in ("speech", "vision")
        })

    def forward(self, mel, sizes, mask, *, with_vision):
        hidden, lengths = self.encoder(mel, mask)
        counts = torch.as_tensor(sizes, device=hidden.device) if sizes is not None else lengths
        if (
            counts.shape != lengths.shape or counts.dtype not in (torch.int32, torch.int64)
            or ((counts < 1) | (counts > lengths)).any()
        ):
            raise ValueError("audio_embed_sizes must give a valid projected length for each clip")
        projection = self.audio_projection["vision" if with_vision else "speech"]
        frames = projection(hidden)
        return frames[torch.arange(frames.size(1), device=hidden.device) < counts[:, None]], counts.tolist()
