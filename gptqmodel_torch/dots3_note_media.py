# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dots 3 Note towers for prepared patches and log-mel chunks."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import eager_gqa
from .llama import _MLP, _Layer, _positive_float, _positive_int, _RMSNorm, _rotary
from .llama_layers import FusedSwiGLU
from .mixtral import apply_experts
from .mla import deepseek_v3_topk
from .nn import apply_rotary, apply_rotary_prefix
from .qwen2_vl import _Attention as _VisionAttention
from .qwen2_vl import _Block as _VisionBlock
from .qwen2_vl import _vision_grid, _vision_rotary


def _vision_config(config, text_width):
    settings = {
        "hidden_size": 1536, "intermediate_size": 4224, "moe_intermediate_size": 2112, "num_attention_heads": 24,
        "num_hidden_layers": 42, "num_channels": 3, "patch_size": 14, "spatial_merge_size": 2,
        "rms_norm_eps": 1e-5, "adapter_out_dim": 5120, "num_local_experts": 64,
        **config,
    }
    settings["hidden_size"] = config.get("embed_dim", settings["hidden_size"])
    heads = config.get("num_heads", settings["num_attention_heads"])
    settings["num_attention_heads"] = _positive_int(heads, "vision num_attention_heads")
    width = _positive_int(settings["hidden_size"], "vision hidden_size")
    count = _positive_int(settings["num_hidden_layers"], "vision num_hidden_layers")
    merge = _positive_int(settings["spatial_merge_size"], "vision spatial_merge_size")
    if (
        width % (4 * heads)
        or settings["adapter_out_dim"] != text_width
        or settings.get("adapter_in_dim", width) != width
        or settings.get("adapter_merge_size", merge) != merge
        or settings.get("temporal_patch_size", 1) != 1
        or settings.get("use_qk_norm", True) is not True
        or settings.get("hidden_act", "silu") != "silu"
        or settings.get("is_causal", False)
        or settings.get("router_scoring_func", "sigmoid") != "sigmoid"
    ):
        raise ValueError("Dots 3 Note vision requires bidirectional axial attention and sigmoid-routed SwiGLU blocks")
    pyramid = settings.get("pyramid_num_routed")
    if pyramid is None:
        modes = settings.get("mlp_layer_types")
        if modes is None:
            pyramid = ([-1] * 25 + list(range(4, 65, 4)) + [64])[:count]
        else:
            overrides = settings.get("per_layer_config") or {}
            pyramid = [
                overrides.get(i, overrides.get(str(i), {})).get("num_local_experts", settings["num_local_experts"])
                if mode == "sparse" else -1 for i, mode in enumerate(modes)
            ]
    if len(pyramid) != count or any(type(value) is not int or (value != -1 and value < 1) for value in pyramid):
        raise ValueError("Dots 3 Note vision requires an expert count for each block")
    settings["pyramid_num_routed"] = tuple(pyramid)
    settings["topk"] = _positive_int(
        settings.get("num_experts_per_tok") or settings.get("capacity_factor", 2), "vision num_experts_per_tok",
    )
    settings["router_scale"] = _positive_float(
        settings.get("router_scaling_factor") or settings.get("router_scale", 1.0), "vision router_scaling_factor",
    )
    settings["attention_bias"] = bool(settings.get("attention_bias", settings.get("use_bias", False)))
    return settings


class _Dots3VisionAttention(_VisionAttention):
    def forward(self, x, tables, lengths):
        q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, self.head_dim)).unbind(1)
        cos, sin = tables
        q, k = (apply_rotary(norm(tensor), cos, sin) for norm, tensor in ((self.q_norm, q), (self.k_norm, k)))
        groups = [item.transpose(0, 1)[None].split(lengths, dim=-2) for item in (q, k, v)]
        context = [
            eager_gqa(q, k, v, None, self.head_dim**-0.5, 1, 0.0, False)[0]
            for q, k, v in zip(*groups, strict=True)
        ]
        return self.proj(torch.cat(context, dim=1).reshape_as(x))


class _Dots3VisionMoE(nn.Module):
    def __init__(self, config, count):
        super().__init__()
        self.gate = nn.Linear(config["hidden_size"], count, bias=False)
        self.register_buffer("e_score_correction_bias", torch.zeros(count))
        self.top_k = min(config["topk"], count)
        self.scale = config["router_scale"]
        expert = dict(config, intermediate_size=config["moe_intermediate_size"])
        self.experts = nn.ModuleList(_MLP(expert, None) for _ in range(count))

    def forward(self, x):
        logits = F.linear(x.float(), self.gate.weight.float())
        weights, selected = deepseek_v3_topk(
            logits, self.e_score_correction_bias, 1, 1, self.top_k, True, self.scale, stable=True,
        )
        return apply_experts(x, self.experts, selected, weights)


class _Dots3VisionBlock(_VisionBlock):
    def __init__(self, config, experts):
        nn.Module.__init__(self)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.norm1, self.norm2 = _RMSNorm(width, eps), _RMSNorm(width, eps)
        self.attn = _Dots3VisionAttention(width, config["num_attention_heads"], qk_norm_eps=eps, bias=config["attention_bias"])
        self.mlp = _MLP(config, None) if experts < 0 else _Dots3VisionMoE(config, experts)


class _Dots3VisionTower(nn.Module):
    def __init__(self, config, text_width):
        super().__init__()
        config = _vision_config(config, text_width)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.merge = config["spatial_merge_size"]
        self.head_dim = width // config["num_attention_heads"]
        self.theta = _positive_float((config.get("rope_parameters") or {}).get("rope_theta", 10000.0), "vision rope_theta")
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(config["num_channels"], width, config["patch_size"], stride=config["patch_size"])
        self.patch_embed.norm = _RMSNorm(width, eps)
        self.blocks = nn.ModuleList(_Dots3VisionBlock(config, n) for n in config["pyramid_num_routed"])
        self.norm = _RMSNorm(width, eps)
        merged = width * self.merge**2
        self.merger = nn.Module()
        self.merger.ln_q = nn.LayerNorm(width, eps=1e-6)
        self.merger.mlp = nn.Sequential(nn.Linear(merged, merged), nn.GELU(), nn.Linear(merged, text_width))

    def forward(self, pixels, grid):
        proj = self.patch_embed.proj
        shape = (proj.in_channels, *proj.kernel_size)
        if (
            not isinstance(pixels, torch.Tensor) or pixels.ndim not in (2, 4) or not pixels.size(0)
            or not pixels.is_floating_point()
            or (pixels.ndim == 2 and pixels.size(1) != shape[0] * shape[1] * shape[2])
            or (pixels.ndim == 4 and pixels.shape[1:] != shape)
        ):
            raise ValueError("Dots 3 Note vision expects flattened patches or NCHW patch tensors")
        sizes = tuple(_vision_grid(grid, self.merge, pixels.device, patch_count=pixels.size(0)))
        x = self.patch_embed.norm(proj(pixels.reshape(-1, *shape).to(proj.weight.dtype)).flatten(1))
        coords = torch.cat([positions.repeat(t, 1) for t, _, _, positions in sizes])
        rotary = tuple(table.to(x.dtype) for table in _vision_rotary(coords, self.head_dim, self.theta))
        lengths = tuple(h * w for t, h, w, _ in sizes for _ in range(t))
        for block in self.blocks:
            x = block(x, rotary, lengths)
        x = self.merger.ln_q(self.norm(x))
        return self.merger.mlp(x.reshape(-1, self.merger.mlp[0].in_features))


def _audio_config(config, text_width):
    settings = {
        "hidden_size": 1280, "intermediate_size": 5120, "num_hidden_layers": 32, "num_attention_heads": 20,
        "feature_size": 128, "downsample_hidden_size": 480, "hop_length": 160, "attention_bias": True,
        "adapter_out_dim": 5120, **config,
    }
    legacy = settings.get("whisper_config") or {}
    for old, key in (
        ("d_model", "hidden_size"), ("encoder_ffn_dim", "intermediate_size"), ("encoder_layers", "num_hidden_layers"),
        ("encoder_attention_heads", "num_attention_heads"), ("num_mel_bins", "feature_size"),
    ):
        settings[key] = _positive_int(legacy.get(old, settings[key]), "audio " + key)
    width = settings["hidden_size"]
    if (
        width % settings["num_attention_heads"]
        or settings.get("adapter_input_size", settings.get("whisper_adapter_in_dim", width)) != width
        or settings.get("whisper_adapter_out_dim", settings["adapter_out_dim"]) != text_width
        or any(settings.get(key, True) is not True for key in ("use_conv2d_stem", "use_rope", "use_rms_norm"))
        or settings.get("use_causal", False)
        or settings.get("hidden_act", "silu") != "silu"
    ):
        raise ValueError("Dots 3 Note audio requires its noncausal log-mel encoder and text adapter")
    return settings


class _Dots3AudioAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, heads, bias = config["hidden_size"], config["num_attention_heads"], config["attention_bias"]
        self.head_dim = width // heads
        self.q_proj = nn.Linear(width, width, bias=bias)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=bias)
        self.o_proj = nn.Linear(width, width, bias=bias)

    def forward(self, x, rotary, mask, cache):
        q, k, v = (
            projection(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
            for projection in (self.q_proj, self.k_proj, self.v_proj)
        )
        q, k = apply_rotary_prefix(q, *rotary), apply_rotary_prefix(k, *rotary)
        context, _ = eager_gqa(q, k, v, mask, self.head_dim**-0.5, 1, 0.0, False)
        return self.o_proj(context.flatten(2))


class _Dots3AudioLayer(_Layer):
    def __init__(self, config):
        nn.Module.__init__(self)
        width = config["hidden_size"]
        self.input_layernorm = _RMSNorm(width, 1e-6)
        self.self_attn = _Dots3AudioAttention(config)
        self.post_attention_layernorm = _RMSNorm(width, 1e-6)
        self.mlp = FusedSwiGLU(width, config["intermediate_size"], bias=True, linear=nn.Linear)


class _Dots3AudioTower(nn.Module):
    def __init__(self, config, text_width):
        super().__init__()
        config = _audio_config(config, text_width)
        width = config["hidden_size"]
        self.mel_bins = config["feature_size"]
        self.samples_per_token = 8 * _positive_int(config["hop_length"], "audio hop_length")
        self.conv_stem = nn.Module()
        channels = _positive_int(config["downsample_hidden_size"], "audio downsample_hidden_size")
        self.conv_stem.convs = nn.ModuleList(nn.Conv2d(inp, channels, 3, 2, 1) for inp in (1, channels, channels))
        self.conv_stem.conv_out = nn.Linear(channels * ((self.mel_bins + 7) // 8), width, bias=False)
        self.layers = nn.ModuleList(_Dots3AudioLayer(config) for _ in range(config["num_hidden_layers"]))
        self.layer_norm = _RMSNorm(width, 1e-6)
        self.adapter = nn.Module()
        self.adapter.norm = nn.LayerNorm(width)
        self.adapter.fc1 = nn.Linear(width, text_width)
        self.adapter.fc2 = nn.Linear(text_width, text_width)
        rotary = config.get("rope_parameters") or {}
        self.rope = {"type": "default", "theta": _positive_float(rotary.get("rope_theta", 10000.0), "audio rope_theta")}
        head_dim = width // config["num_attention_heads"]
        self.rotary_width = int(head_dim * rotary.get("partial_rotary_factor", 0.5))
        if not 0 < self.rotary_width <= head_dim or self.rotary_width % 2:
            raise ValueError("Dots 3 Note audio rotary width must contain complete pairs")

    def forward(self, features, sample_lengths):
        if (
            not isinstance(features, torch.Tensor) or features.ndim != 3 or not features.is_floating_point()
            or not features.size(0) or features.size(1) != self.mel_bins or not features.size(-1)
        ):
            raise ValueError("Dots 3 Note audio expects [chunks, mel bins, frames]")
        if (
            not isinstance(sample_lengths, torch.Tensor) or sample_lengths.shape != (features.size(0),)
            or sample_lengths.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Supply a sample length for each Dots 3 Note audio chunk")
        x = features[:, None].to(self.conv_stem.convs[0].weight.dtype)
        for convolution in self.conv_stem.convs:
            x = F.gelu(convolution(x))
        x = self.conv_stem.conv_out(x.permute(0, 3, 1, 2).flatten(2))
        tokens = (sample_lengths.to(x.device) + self.samples_per_token - 1) // self.samples_per_token
        if torch.any((tokens < 1) | (tokens > x.size(1))):
            raise ValueError("Dots 3 Note audio sample lengths must fit the prepared mel chunks")
        positions = torch.arange(x.size(1), device=x.device)
        visible = positions[None] < tokens[:, None]
        rotary = _rotary(positions[None], self.rotary_width, self.rope, x.dtype)
        for layer in self.layers:
            x = layer(x, rotary, visible[:, None, None, :], None)
        features = self.adapter.norm(self.layer_norm(x)[visible])
        return self.adapter.fc2(F.gelu(self.adapter.fc1(features)))
