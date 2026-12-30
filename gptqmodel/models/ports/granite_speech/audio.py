# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Blockwise Conformer and windowed acoustic projector."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN


class SpeechFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_dim
        expanded = dim * config.feedforward_mult
        self.norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, expanded)
        self.down = nn.Linear(expanded, dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden):
        return self.dropout(self.down(self.dropout(F.silu(self.up(self.norm(hidden))))))


class BlockAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_dim
        self.head_dim = config.dim_head
        self.attn_heads = config.heads
        self.block_size = config.context_size
        self.relative_limit = config.max_pos_emb
        self.scale = self.head_dim ** -0.5
        projected = self.head_dim * self.attn_heads
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, projected, bias=False)
        self.kv = nn.Linear(dim, projected * 2, bias=False)
        self.out = nn.Linear(projected, dim)
        self.relative_embedding = nn.Embedding(2 * self.relative_limit + 1, self.head_dim)
        self.dropout = nn.Dropout(config.dropout)
        if self.block_size <= 0 or self.block_size > self.relative_limit:
            raise ValueError("Context size is either less than 0 or exceeds the max_pos_emb")

    def forward(self, hidden):
        batch, length, dim = hidden.shape
        block = self.block_size
        blocks = (length + block - 1) // block
        remainder = length % block
        padded = F.pad(self.norm(hidden), (0, 0, 0, blocks * block - length))
        padded = padded.reshape(batch, blocks, block, dim)

        flat_blocks = batch * blocks
        q = self.q(padded).reshape(flat_blocks, block, self.attn_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(padded).chunk(2, dim=-1)
        k = k.reshape(flat_blocks, block, self.attn_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(flat_blocks, block, self.attn_heads, self.head_dim).transpose(1, 2)
        indices = torch.arange(block, device=hidden.device)
        offsets = indices[:, None] - indices
        distances = offsets.clamp(-self.block_size, self.block_size) + self.relative_limit
        relative = self.relative_embedding(distances)
        bias = torch.einsum("bhcd,csd->bhcs", q, relative) * self.scale
        if remainder:
            mask = torch.ones(block, block, dtype=torch.bool, device=hidden.device)
            mask[:remainder, :remainder] = False
            mask_value = -torch.finfo(bias.dtype).max
            bias[blocks - 1 :: blocks].masked_fill_(mask, mask_value)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=self.scale)
        values = attended.transpose(1, 2).reshape(batch, blocks * block, -1)[:, :length]
        return self.dropout(self.out(values))


class SpeechConvolution(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_dim
        expanded = dim * config.conv_expansion_factor
        kernel = config.conv_kernel_size
        self.norm = nn.LayerNorm(dim)
        self.up_conv = nn.Conv1d(dim, expanded * 2, 1)
        self.depth_conv = nn.Conv1d(expanded, expanded, kernel, padding="same", groups=expanded, bias=False)
        self.batch_norm = nn.BatchNorm1d(expanded)
        self.down_conv = nn.Conv1d(expanded, dim, 1)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden):
        values = F.glu(self.up_conv(self.norm(hidden).transpose(1, 2)), dim=1)
        values = F.silu(self.batch_norm(self.depth_conv(values)))
        return self.dropout(self.down_conv(values).transpose(1, 2))


class ConformerLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mlp_before = SpeechFeedForward(config)
        self.self_attn = BlockAttn(config)
        self.conv = SpeechConvolution(config)
        self.mlp = SpeechFeedForward(config)
        self.post_norm = nn.LayerNorm(config.hidden_dim)

    def forward(self, hidden):
        hidden = hidden + 0.5 * self.mlp_before(hidden)
        hidden = hidden + self.self_attn(hidden)
        hidden = hidden + self.conv(hidden)
        return self.post_norm(hidden + 0.5 * self.mlp(hidden))


class GraniteSpeechEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_linear = nn.Linear(config.input_dim, config.hidden_dim)
        self.layers = nn.ModuleList(ConformerLayer(config) for _ in range(config.layers))
        self.ctc = nn.Linear(config.hidden_dim, config.output_dim)
        self.ctc_feedback = nn.Linear(config.output_dim, config.hidden_dim)

    def _encode(self, features, tapped_layers):
        if features.ndim != 3 or features.shape[1] == 0:
            raise ValueError("Granite Speech features must have a nonempty [batch, frames, channels] shape")
        hidden = self.input_linear(features.to(self.input_linear.weight))
        intermediate = []
        midpoint = len(self.layers) // 2
        for index, layer in enumerate(self.layers):
            if index in tapped_layers:
                intermediate.append(hidden)
            hidden = layer(hidden)
            if index + 1 == midpoint:
                hidden = hidden + self.ctc_feedback(self.ctc(hidden).softmax(-1))
        return hidden, intermediate

    def forward(self, features):
        hidden, _ = self._encode(features, ())
        return hidden


class ProjectorAttn(nn.Module):
    def __init__(self, config, source_width):
        super().__init__()
        width = config.hidden_size
        self.attn_heads = config.attn_heads
        self.head_dim = width // self.attn_heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(source_width, width)
        self.v = nn.Linear(source_width, width)
        self.out = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.attention_dropout = config.attention_probs_dropout_prob
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden, source):
        def heads(values):
            return values.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            heads(self.q(hidden)), heads(self.k(source)), heads(self.v(source)),
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        return self.norm(hidden + self.dropout(self.out(attended.transpose(1, 2).flatten(2))))


class ProjectorFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.up = nn.Linear(width, config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, width)
        self.norm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.activation = ACT2FN[config.hidden_act]
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden):
        return self.norm(hidden + self.dropout(self.down(self.activation(self.up(hidden)))))


class ProjectorLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.self_attn = ProjectorAttn(config, config.hidden_size)
        self.cross_attn = (
            ProjectorAttn(config, config.encoder_hidden_size)
            if index % config.cross_attention_frequency == 0 else None
        )
        self.mlp = ProjectorFeedForward(config)

    def forward(self, query, acoustic):
        query = self.self_attn(query, query)
        if self.cross_attn is not None:
            query = self.cross_attn(query, acoustic)
        return self.mlp(query)


class GraniteSpeechProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        settings = config.projector_config
        self.window = config.window_size
        queries = self.window // config.downsample_rate
        self.query = nn.Parameter(torch.zeros(1, queries, settings.hidden_size))
        self.query_norm = nn.LayerNorm(settings.hidden_size, eps=settings.layer_norm_eps)
        self.dropout = nn.Dropout(settings.hidden_dropout_prob)
        self.layers = nn.ModuleList(ProjectorLayer(settings, i) for i in range(settings.layers_hidden))
        self.linear = nn.Linear(settings.hidden_size, config.text_config.hidden_size)

    def forward(self, hidden):
        hidden = hidden.to(self.query)
        batch, length, width = hidden.shape
        padded = F.pad(hidden, (0, 0, 0, (-length) % self.window))
        windows = padded.reshape(-1, self.window, width)
        query = self.dropout(self.query_norm(self.query))
        for layer in self.layers:
            query = layer(query, windows)
        return self.linear(query.reshape(batch, -1, query.shape[-1]))
