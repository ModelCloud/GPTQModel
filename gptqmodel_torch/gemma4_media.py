# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 media tower layers shared by the integrated and standalone models."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .gemma import _gemma_attention
from .gemma4 import _Norm
from .nn import rotate_half


def _vision_attention(module, q, k, v, mask, scaling, dropout=0.0, **kwargs):
    out = _gemma_attention(q, k, v, mask, scaling, causal=module.is_causal, dropout=dropout)
    return out.transpose(1, 2).contiguous(), None


class Gemma4UnifiedMultimodalEmbedder(nn.Module):
    def __init__(self, width, text_width, eps):
        super().__init__()
        self.embedding_projection = nn.Linear(width, text_width, bias=False)
        self.embedding_pre_projection_norm = _Norm(width, eps, False)

    def forward(self, inputs_embeds):
        inputs_embeds = inputs_embeds.to(dtype=self.embedding_projection.weight.dtype)
        return self.embedding_projection(self.embedding_pre_projection_norm(inputs_embeds))


class Gemma4UnifiedVisionEmbedder(nn.Module):
    def __init__(self, patch_embedding, patch_size, pooling_kernel_size, text_width, eps):
        super().__init__()
        width = patch_embedding.embedding_dim
        self.pos_embedding = nn.Parameter(torch.empty(patch_embedding.positions, 2, width))
        patch_width = 3 * (patch_size * pooling_kernel_size) ** 2
        self.patch_ln1 = nn.LayerNorm(patch_width)
        self.patch_dense = nn.Linear(patch_width, width)
        self.patch_ln2 = nn.LayerNorm(width)
        self.pos_norm = nn.LayerNorm(width)
        self.multimodal_embedder = Gemma4UnifiedMultimodalEmbedder(width, text_width, eps)

    def forward(self, pixel_values, position_ids):
        if position_ids is None or pixel_values.ndim != 3 or position_ids.shape != (*pixel_values.shape[:2], 2):
            raise ValueError("Vision patches require matching two-axis position IDs")
        pixel_values = pixel_values.to(dtype=self.patch_dense.weight.dtype)
        features = self.patch_ln2(self.patch_dense(self.patch_ln1(pixel_values)))
        valid_axes = position_ids != -1
        axes = torch.arange(2, device=position_ids.device)
        pos = self.pos_embedding[position_ids.clamp_min(0).long(), axes]
        # Advanced indexing owns its result. Mask it without a second position buffer.
        pos = pos.mul_(valid_axes.unsqueeze(-1)).sum(-2)
        features = self.pos_norm(features + pos)
        del pos
        # Complete projection and padding removal before the placement hook returns.
        projected = self.multimodal_embedder(features)
        return features, projected[valid_axes.all(-1)]


class Gemma4ClippableLinear(nn.Module):
    def __init__(self, config, input_size, output_size):
        super().__init__()
        self.use_clipped_linears = config.use_clipped_linears
        if self.use_clipped_linears:
            for name in ("input_min", "input_max", "output_min", "output_max"):
                self.register_buffer(name, torch.tensor(-math.inf if name.endswith("min") else math.inf))
        self.linear = nn.Linear(input_size, output_size, bias=False)

    def forward(self, x):
        if self.use_clipped_linears:
            x = x.clamp(self.input_min, self.input_max)
        y = self.linear(x)
        return y.clamp(self.output_min, self.output_max) if self.use_clipped_linears else y


class Gemma4AudioSubSampleConvProjectionLayer(nn.Module):
    def __init__(self, config, inputs, outputs):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False)
        self.norm = nn.LayerNorm(outputs, eps=config.rms_norm_eps, bias=False)
        self.act = nn.ReLU()

    def forward(self, x, mask):
        if mask is not None:
            x = x * mask[:, None, :, None]
        x = self.conv(x).permute(0, 2, 3, 1)
        x = self.act(self.norm(x).permute(0, 3, 1, 2))
        return x, None if mask is None else mask[:, ::2]


class Gemma4AudioSubSampleConvProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        first, last = config.subsampling_conv_channels
        self.layer0 = Gemma4AudioSubSampleConvProjectionLayer(config, 1, first)
        self.layer1 = Gemma4AudioSubSampleConvProjectionLayer(config, first, last)
        self.input_proj_linear = nn.Linear(first // 4 * last, config.hidden_size, bias=False)

    def forward(self, input_features, attention_mask):
        x, mask = self.layer0(input_features.unsqueeze(1), attention_mask)
        x, mask = self.layer1(x, mask)
        return self.input_proj_linear(x.permute(0, 2, 3, 1).reshape(*x.shape[0:1], x.shape[2], -1)), mask


class Gemma4AudioRelPositionalEncoding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        window = config.attention_window
        self.context_size = window.chunk_size + window.context_left - 1 + window.context_right
        self.register_buffer("inv_timescales", self.timescales(), persistent=False)

    def rebuild_non_persistent_buffers(self):
        return {"inv_timescales": self.timescales(device="cpu")}

    def timescales(self, device=None):
        half = self.hidden_size // 2
        return (torch.arange(half, device=device) * (-math.log(10000) / max(1, half - 1))).exp().view(1, 1, -1)

    def forward(self, x):
        positions = torch.arange(self.context_size // 2, -1, -1, device=x.device)
        positions = positions[..., None]
        scaled = positions * self.inv_timescales.to(device=x.device)
        return torch.cat((scaled.sin(), scaled.cos()), dim=-1).to(x.dtype)


class Gemma4AudioAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.heads = config.attention_heads
        size = config.hidden_size
        self.head_dim = size // self.heads
        self.q_scale = self.head_dim**-0.5 / math.log(2)
        self.k_scale = math.log(1 + math.e) / math.log(2)
        window = config.attention_window
        self.chunk = window.chunk_size
        self.left = window.context_left - 1
        self.right = window.context_right
        self.cap = config.attention_logit_cap
        self.invalid = config.attention_invalid_logits_value
        self.per_dim_scale = nn.Parameter(torch.zeros(self.head_dim))
        self.register_buffer("softcap", torch.tensor(self.cap, device="cpu"), persistent=False)
        for name in ("q", "k", "v", "post"):
            setattr(self, name, Gemma4ClippableLinear(config, size, size))
        self.relative_k_proj = nn.Linear(size, size, bias=False)

    def rebuild_non_persistent_buffers(self):
        return {"softcap": torch.tensor(self.cap, device="cpu")}

    def windows(self, x):
        padded = F.pad(x, (0, 0, 0, 0, self.left, self.right + self.chunk - 1))
        return padded.unfold(1, self.left + self.right + self.chunk, self.chunk).movedim(-1, 2)

    def forward(self, hidden_states, position_embeddings, attention_mask):
        batch, time, size = hidden_states.shape

        def heads(proj):
            return proj(hidden_states).float().unflatten(-1, (self.heads, self.head_dim))

        q = heads(self.q) * self.q_scale * F.softplus(self.per_dim_scale)
        k = self.windows(heads(self.k) * self.k_scale)
        v = self.windows(heads(self.v))
        q = F.pad(q, (0, 0, 0, 0, 0, -time % self.chunk)).unflatten(1, (-1, self.chunk)).permute(0, 3, 1, 2, 4)
        content = q @ k.permute(0, 3, 1, 4, 2)
        rel = self.relative_k_proj(position_embeddings).reshape(-1, self.heads, self.head_dim).to(q.dtype)
        relative = (q.flatten(2, 3) @ rel.permute(1, 2, 0)).unflatten(2, q.shape[2:4])
        shifted = F.pad(relative, (0, self.chunk)).flatten(-2)[..., : self.chunk * k.shape[2]].reshape_as(content)
        scores = ((content + shifted) / self.softcap).tanh() * self.softcap
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask, self.invalid)
        probs = scores.softmax(dim=-1, dtype=torch.float32).to(v.dtype)
        context = (probs @ v.permute(0, 3, 1, 2, 4)).permute(0, 2, 3, 1, 4).reshape(batch, -1, size)[:, :time]
        return self.post(context.to(hidden_states.dtype)), probs


def _clip_audio(x, limit):
    # The configured training bound can exceed the representable FP16 range.
    limit = min(limit, torch.finfo(x.dtype).max)
    return x.clamp(-limit, limit)


class Gemma4AudioFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        size = config.hidden_size
        self.clip = config.gradient_clipping
        self.scale = config.residual_weight
        self.ffw_layer_1 = Gemma4ClippableLinear(config, size, 4 * size)
        self.ffw_layer_2 = Gemma4ClippableLinear(config, 4 * size, size)
        self.pre_layer_norm = _Norm(size, config.rms_norm_eps)
        self.post_layer_norm = _Norm(size, config.rms_norm_eps)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        branch = self.pre_layer_norm(_clip_audio(x, self.clip))
        branch = self.ffw_layer_2(self.act_fn(self.ffw_layer_1(branch)))
        return x + self.post_layer_norm(_clip_audio(branch, self.clip)) * self.scale


class Gemma4AudioLightConv1d(nn.Module):
    def __init__(self, config):
        super().__init__()
        size = config.hidden_size
        self.linear_start = Gemma4ClippableLinear(config, size, 2 * size)
        self.linear_end = Gemma4ClippableLinear(config, size, size)
        self.depthwise_conv1d = nn.Conv1d(size, size, config.conv_kernel_size, groups=size, bias=False)
        self.pre_layer_norm = _Norm(size, config.rms_norm_eps)
        self.conv_norm = _Norm(size, config.rms_norm_eps)
        self.act_fn = ACT2FN[config.hidden_act]
        self.clip = config.gradient_clipping

    def forward(self, x):
        branch = F.glu(self.linear_start(self.pre_layer_norm(x)), dim=-1).transpose(1, 2)
        branch = self.depthwise_conv1d(F.pad(branch, (self.depthwise_conv1d.kernel_size[0] - 1, 0))).transpose(1, 2)
        return x + self.linear_end(self.act_fn(self.conv_norm(_clip_audio(branch, self.clip))))


class Gemma4AudioLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.feed_forward1 = Gemma4AudioFeedForward(config)
        self.feed_forward2 = Gemma4AudioFeedForward(config)
        self.self_attn = Gemma4AudioAttention(config, layer_idx)
        self.lconv1d = Gemma4AudioLightConv1d(config)
        for name in ("norm_pre_attn", "norm_post_attn", "norm_out"):
            setattr(self, name, _Norm(config.hidden_size, config.rms_norm_eps))
        self.clip = config.gradient_clipping

    def forward(self, hidden_states, attention_mask, position_embeddings):
        x = self.feed_forward1(hidden_states)
        y, _ = self.self_attn(self.norm_pre_attn(_clip_audio(x, self.clip)), position_embeddings, attention_mask)
        x = x + self.norm_post_attn(_clip_audio(y, self.clip))
        return self.norm_out(_clip_audio(self.feed_forward2(self.lconv1d(x)), self.clip))


class AudioTowerLayers:
    def build_audio(self, config):
        self.subsample_conv_projection = Gemma4AudioSubSampleConvProjection(config)
        self.rel_pos_enc = Gemma4AudioRelPositionalEncoding(config)
        self.layers = nn.ModuleList(Gemma4AudioLayer(config, i) for i in range(config.layers_hidden))
        self.output_proj = nn.Linear(config.hidden_size, config.output_proj_dims)

    def encode_audio(self, input_features, attention_mask=None, **kwargs):
        x, mask = self.subsample_conv_projection(input_features, attention_mask)
        batch, time, _ = x.shape
        window = self.config.attention_window
        chunk = window.chunk_size
        left = window.context_left - 1
        right = window.context_right
        steps = torch.arange(math.ceil(time / chunk) * chunk, device=x.device).reshape(-1, chunk)
        keys = steps[:, :1] + torch.arange(-left, chunk + right, device=x.device)
        distance = steps[:, :, None] - keys[:, None, :]
        valid = ((distance >= 0) & (distance < left)) | ((distance < 0) & (-distance < right))
        valid = valid & (keys[:, None, :] >= 0) & (keys[:, None, :] < time) & (steps[:, :, None] < time)
        valid = valid[None, None, :, :, :]
        if mask is not None:
            valid = valid & mask[:, keys.clamp(0, time - 1)][:, None, :, None, :].bool()
        pos = self.rel_pos_enc(x)
        for layer in self.layers:
            x = layer(x, attention_mask=valid, position_embeddings=pos)
        return self.output_proj(x), mask


class Gemma4VisionPatchEmbedder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.position_embedding_table = nn.Parameter(
            torch.empty(2, config.patches.positions, config.hidden_size)
        )
        self.input_proj = nn.Linear(3 * config.patches.edge**2, config.hidden_size, bias=False)

    def forward(self, pixel_values, position_ids, padding):
        centered = (pixel_values - 0.5) * 2
        content = self.input_proj(centered.to(self.input_proj.weight.dtype))
        x, y = position_ids.clamp_min(0).unbind(-1)
        positions = F.embedding(x, self.position_embedding_table[0]) + F.embedding(y, self.position_embedding_table[1])
        return content + positions.masked_fill(padding.unsqueeze(-1), 0)


class Gemma4VisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer("inv_freq", self.frequencies(), persistent=False)
        self.register_buffer("original_inv_freq", self.inv_freq.clone(), persistent=False)

    def rebuild_non_persistent_buffers(self):
        freq = self.frequencies(torch.device("cpu"))
        return {"inv_freq": freq, "original_inv_freq": freq.clone()}

    def frequencies(self, device=None):
        half = self.config.head_dim // 2
        power = torch.arange(0, half, 2, device=device).float() / half
        return (self.config.rope_parameters["rope_theta"] ** power).reciprocal()

    def reset_frequencies(self):
        freq = self.frequencies(self.inv_freq.device)
        self.inv_freq.copy_(freq)
        self.original_inv_freq.copy_(freq)

    def forward(self, x, position_ids):
        angles = position_ids.unsqueeze(-1).float() * self.inv_freq

        def both_axes(t):
            horizontal, vertical = t.unbind(2)
            return torch.cat((horizontal, horizontal, vertical, vertical), -1).to(x.dtype)

        return both_axes(angles.cos()), both_axes(angles.sin())


class Gemma4VisionAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.is_causal = False
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.attention_dropout = config.attention_dropout
        size = config.hidden_size
        query = config.attention_heads * config.head_dim
        kv = config.key_value_heads * config.head_dim
        self.q = Gemma4ClippableLinear(config, size, query)
        self.k = Gemma4ClippableLinear(config, size, kv)
        self.v = Gemma4ClippableLinear(config, size, kv)
        self.out = Gemma4ClippableLinear(config, query, size)
        self.q_norm = _Norm(self.head_dim, config.rms_norm_eps)
        self.k_norm = _Norm(self.head_dim, config.rms_norm_eps)
        self.v_norm = _Norm(self.head_dim, config.rms_norm_eps, False)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        cos, sin = (p.unsqueeze(2) for p in position_embeddings)

        def project(linear, norm, rotary):
            x = norm(linear(hidden_states).unflatten(-1, (-1, self.head_dim)))
            if rotary:
                rotated = torch.cat([rotate_half(axis) for axis in x.chunk(2, -1)], -1)
                x = x * cos + rotated * sin
            return x.transpose(1, 2)

        q = project(self.q, self.q_norm, True)
        k = project(self.k, self.k_norm, True)
        v = project(self.v, self.v_norm, False)
        attend = kwargs.pop("vision_attention", _vision_attention)
        out, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=1.0,
            dropout=self.attention_dropout if self.training else 0,
            **kwargs,
        )
        return self.out(out.flatten(2)), weights


class Gemma4VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        size, width = config.hidden_size, config.intermediate_size
        self.gate = Gemma4ClippableLinear(config, size, width)
        self.up = Gemma4ClippableLinear(config, size, width)
        self.down = Gemma4ClippableLinear(config, width, size)
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, x):
        return self.down(self.act_fn(self.gate(x)) * self.up(x))


class Gemma4VisionEncoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Gemma4VisionAttention(config, layer_idx)
        self.mlp = Gemma4VisionMLP(config)
        for name in (
            "input_layernorm",
            "post_attn_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            setattr(self, name, _Norm(config.hidden_size, config.rms_norm_eps))

    def forward(self, x, position_embeddings, attention_mask=None, **kwargs):
        y, _ = self.self_attn(self.input_layernorm(x), position_embeddings, attention_mask, **kwargs)
        x = x + self.post_attn_layernorm(y)
        return x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))


class Gemma4VisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rotary_emb = Gemma4VisionRotaryEmbedding(config)
        self.layers = nn.ModuleList(Gemma4VisionEncoderLayer(config, i) for i in range(config.layers_hidden))

    def forward(self, x, position_ids, valid, **kwargs):
        mask_factory = kwargs.pop("vision_mask_factory", None)
        mask = valid[:, None, None, :] if mask_factory is None else mask_factory(self.config, x, valid)
        rotary = self.rotary_emb(x, position_ids)
        for layer in self.layers:
            x = layer(x, rotary, mask, **kwargs)
        return x


class Gemma4VisionPooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.size = config.patches.pooling_kernel
        self.root_hidden_size = math.sqrt(config.hidden_size)

    def forward(self, x, position_ids, padding):
        size = self.size
        pos = position_ids.clamp_min(0)
        width = pos[..., 0].amax(-1, keepdim=True) + 1
        cell = pos // size
        ids = cell[..., 0] + (width // size) * cell[..., 1]
        num_cells = x.shape[1] // (size * size)
        weights = F.one_hot(ids, num_classes=num_cells).float() / (size * size)
        pooled = weights.transpose(1, 2) @ x.masked_fill(padding.unsqueeze(-1), 0).float()
        # Round the pooled average once, then widen before scaling beyond the FP16 range.
        scaled = pooled.to(x.dtype).float() * self.root_hidden_size
        return scaled, weights.ne(0).any(1)


class VisionTowerLayers:
    def build_vision(self, config):
        self.patch_embedder = Gemma4VisionPatchEmbedder(config)
        self.encoder = Gemma4VisionEncoder(config)
        self.pooler = Gemma4VisionPooler(config)
        if config.standardize:
            self.register_buffer("std_bias", torch.zeros(config.hidden_size))
            self.register_buffer("std_scale", torch.ones(config.hidden_size))

    def encode_vision(self, pixel_values, pixel_position_ids, **kwargs):
        padding = (pixel_position_ids == -1).all(-1)
        features = self.patch_embedder(pixel_values, pixel_position_ids, padding)
        x = self.encoder(features, pixel_position_ids, ~padding, **kwargs)
        pooled, valid = self.pooler(x, pixel_position_ids, padding)
        result = pooled[valid]
        if self.config.standardize:
            result = (result - self.std_bias.float()) * self.std_scale.float()
        return result.to(features.dtype)
