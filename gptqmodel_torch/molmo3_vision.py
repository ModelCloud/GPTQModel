# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Molmo3 patch encoding and spatial pooling for prepared images and video."""

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .attention import split_heads
from .llava import _VisionAttention, _VisionLayer
from .model_config import _positive_float, _positive_int


def angular_positions(indices, width, theta):
    inverse_frequency = theta ** (-torch.arange(0, width, 2, device=indices.device).float() / width)
    return indices.float().unsqueeze(-1) * inverse_frequency


class PatchPositions(nn.Module):
    def __init__(self, config, feature_width):
        super().__init__()
        self.width, self.theta = config.patch_position_embedding_size, config.patch_rope_theta
        self.proj = nn.Linear(3 * self.width, feature_width)

    def forward(self, indices):
        phase = angular_positions(indices.clamp_min(0), self.width, self.theta)
        features = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-3)
        return self.proj(features.to(self.proj.weight.dtype))


def vision_blocks(types):
    previous = F.pad(types[:, :-1], (1, 0))
    begins = (types != 0) & ((previous == 0) | ((types == 2) & (previous != 2)))
    return begins.long().cumsum(-1).masked_fill(types == 0, -1)


class _MolmoVisionAttention(_VisionAttention):
    output_projection_name = "out"


class _MolmoVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        intermediate = config["intermediate_size"]
        self.up = nn.Linear(width, intermediate)
        self.down = nn.Linear(intermediate, width)
        self.activation = ACT2FN[config["hidden_act"]]

    def forward(self, x):
        return self.down(self.activation(self.up(x)))


class _MolmoVisionLayer(_VisionLayer):
    attention_class = _MolmoVisionAttention

    def __init__(self, config):
        super().__init__(config)
        self.mlp = _MolmoVisionMLP(config)


class MolmoVision(nn.Module):
    def __init__(self, config, feature_layers):
        super().__init__()
        self.patch_width = config["channels"] * config["patch_size"] ** 2
        self.patch_count = config["position_embeddings"]
        width = config["hidden_size"]
        depth = config["layers_hidden"]
        self.patch_embedding = nn.Linear(self.patch_width, width)
        self.positional_embedding = nn.Parameter(torch.empty(self.patch_count, width))
        self.layers = nn.ModuleList(_MolmoVisionLayer(config) for _ in range(depth))
        if not feature_layers or any(type(i) is not int or not -depth - 1 <= i < depth for i in feature_layers):
            raise ValueError("Molmo3 vision feature layers must index the vision encoder states")
        self.feature_states = tuple((i + 1 if i >= 0 else i) % (depth + 1) for i in feature_layers)

    def forward(self, pixels):
        hidden = self.patch_embedding(pixels.to(self.patch_embedding.weight)) + self.positional_embedding
        states = {0: hidden}
        selected = set(self.feature_states)
        for depth, block in enumerate(self.layers[:max(selected)], 1):
            hidden = block(hidden)
            if depth in selected:
                states[depth] = hidden
        return torch.cat([states[i] for i in self.feature_states], dim=-1)


class _PoolingAttention(nn.Module):
    def __init__(self, width, heads, head_dim, bias):
        super().__init__()
        self.head_dim = head_dim
        self.q = nn.Linear(width, heads * head_dim, bias=bias)
        self.k = nn.Linear(width, heads * head_dim, bias=bias)
        self.v = nn.Linear(width, heads * head_dim, bias=bias)

    def forward(self, summary, patches, valid):
        q, k, v = (split_heads(x, self.head_dim).transpose(1, 2) for x in (
            self.q(summary), self.k(patches), self.v(patches),
        ))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None]).flatten(1)


class _PoolingProjector(nn.Module):
    def __init__(self, source_width, intermediate, text_width, activation, bias):
        super().__init__()
        self.gate = nn.Linear(source_width, intermediate, bias=bias)
        self.up = nn.Linear(source_width, intermediate, bias=bias)
        self.down = nn.Linear(intermediate, text_width, bias=bias)
        self.activation = ACT2FN[activation]

    def forward(self, hidden):
        return self.down(self.activation(self.gate(hidden)) * self.up(hidden))


class MolmoMediaProjector(nn.Module):
    def __init__(self, config, patch_width, text_width):
        super().__init__()
        heads, head_dim = config["attention_heads"], config["head_dim"]
        self.num_pooling_positions = config["pooling_positions"]
        self.positional_embeddings = nn.Module()
        self.positional_embeddings.bias = nn.Parameter(torch.empty(self.num_pooling_positions, patch_width))
        self.image_pooling_2d = _PoolingAttention(patch_width, heads, head_dim, config["attention_bias"])
        self.image_projector = _PoolingProjector(
            heads * head_dim, config["intermediate_size"], text_width, config["hidden_act"], config["mlp_bias"],
        )

    def forward(self, patches, groups):
        valid = groups >= 0
        windows = patches.flatten(0, 1)[groups.clamp_min(0)].masked_fill(~valid.unsqueeze(-1), 0)
        windows = windows + self.positional_embeddings.bias[:groups.size(1)]
        summary = windows.sum(dim=1, keepdim=True) / valid.sum(-1)[:, None, None]
        return self.image_projector(self.image_pooling_2d(summary, windows, valid))


def vision_settings(options):
    config = {
        "model_type": "molmo3_vision", "hidden_size": 1152, "intermediate_size": 4304, "layers_hidden": 25,
        "attention_heads": 16, "hidden_act": "gelu_pytorch_tanh", "image_size": [378, 378],
        "channels": 3, "patch_size": 14, "layer_norm_eps": 1e-6, "attention_bias": True, **options,
    }
    for name in ("hidden_size", "intermediate_size", "layers_hidden", "attention_heads", "channels", "patch_size"):
        _positive_int(config[name], "vision_config." + name)
    _positive_float(config["layer_norm_eps"], "vision_config.layer_norm_eps")
    size = config["image_size"]
    patch = config["patch_size"]
    if not isinstance(size, (list, tuple)) or len(size) != 2 or any(type(n) is not int or n < patch or n % patch for n in size):
        raise ValueError("Molmo3 vision crops must contain a whole number of patches on each axis")
    positions = size[0] // patch * (size[1] // patch)
    if config.get("position_embeddings") is None:
        config["position_embeddings"] = positions
    width, heads = config["hidden_size"], config["attention_heads"]
    if (
        config["model_type"] != "molmo3_vision" or width % heads
        or config.get("head_dim", width // heads) != width // heads
        or config.get("key_value_heads", heads) != heads or config["attention_bias"] is not True
        or config["position_embeddings"] != positions or config["hidden_act"] not in ACT2FN
    ):
        raise ValueError("Unsupported Molmo3 vision tower configuration")
    return config


def projector_settings(options, text_width):
    config = {
        "model_type": "molmo3_adapter", "text_hidden_size": text_width, "intermediate_size": 9728,
        "attention_heads": 16, "head_dim": 72, "hidden_act": "silu", "pooling_positions": 9,
        "attention_bias": True, "mlp_bias": False, "vision_feature_layer": [24, 18], **options,
    }
    for name in ("intermediate_size", "attention_heads", "head_dim", "pooling_positions"):
        _positive_int(config[name], "adapter_config." + name)
    heads = config["attention_heads"]
    if (
        config["model_type"] != "molmo3_adapter" or config["text_hidden_size"] != text_width
        or config.get("key_value_heads", heads) != heads or config["hidden_act"] not in ACT2FN
        or any(type(config[name]) is not bool for name in ("attention_bias", "mlp_bias"))
    ):
        raise ValueError("Unsupported Molmo3 media adapter configuration")
    return config
