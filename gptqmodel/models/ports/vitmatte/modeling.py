# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple
from .checkpoint import normalize_checkpoint_state
from .configuration import VitMatteConfig


class PatchGrid(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.projection = nn.Conv2d(4, d, 16, 16)
        self.position_embeddings = nn.Parameter(torch.zeros(1, 197, d))

    def forward(self, x):
        x = self.projection(x)
        grid = self.position_embeddings[:, 1:].transpose(1, 2).unflatten(-1, (14, 14))
        return (x + F.interpolate(grid, size=x.shape[-2:], mode="bicubic", align_corners=False)).movedim(1, -1)


def _relative(table, n):
    if table.shape[0] != 2 * n - 1:
        table = F.interpolate(table.T[None], size=2 * n - 1, mode="linear", align_corners=False)[0].T
    axis = torch.arange(n, device=table.device)
    return table[axis[:, None] - axis + n - 1]


class SpatialAttn(nn.Module):
    def __init__(self, d, heads, side, *, attn_implementation="eager", dropout=0.0, fp32_softmax=False):
        super().__init__()
        self.attn_heads = heads
        self.attn_implementation = attn_implementation
        self.dropout = dropout
        self.fp32_softmax = fp32_softmax
        self.fused_qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.rel_pos_h = nn.Parameter(torch.zeros(2 * side - 1, d // heads))
        self.rel_pos_w = nn.Parameter(torch.zeros_like(self.rel_pos_h))

    def set_attn_implementation(self, implementation):
        if implementation not in ("eager", "sdpa"):
            raise ValueError(f"ViTMatte/SAM attention does not support {implementation!r}")
        self.attn_implementation = implementation

    def forward(self, x):
        b, h, w, d = x.shape
        q, k, v = (
            self.fused_qkv(x.flatten(1, 2))
            .reshape(b, h * w, 3, self.attn_heads, -1)
            .permute(2, 0, 3, 1, 4)
            .flatten(1, 2)
            .unbind()
        )
        grid = q.unflatten(1, (h, w))
        rows = torch.einsum("bijc,ikc->bijk", grid, _relative(self.rel_pos_h, h))
        cols = torch.einsum("bijc,jkc->bijk", grid, _relative(self.rel_pos_w, w))
        if self.attn_implementation == "sdpa":
            bias = (rows.unsqueeze(-1) + cols.unsqueeze(-2)).reshape(q.shape[0], h * w, h * w)
            bias = bias.reshape(b, self.attn_heads, h * w, h * w)
            result = F.scaled_dot_product_attention(
                q.reshape(b, self.attn_heads, h * w, -1),
                k.reshape(b, self.attn_heads, h * w, -1),
                v.reshape(b, self.attn_heads, h * w, -1),
                attn_mask=bias,
            ).reshape(q.shape)
        else:
            logits = (q * q.shape[-1] ** -0.5) @ k.transpose(-1, -2)
            scores = logits.reshape(-1, h, w, h, w) + rows.unsqueeze(-1) + cols.unsqueeze(-2)
            scores = scores.reshape_as(logits)
            if self.fp32_softmax:
                weights = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
            else:
                weights = scores.softmax(-1)
            weights = F.dropout(weights, p=self.dropout, training=self.training)
            result = weights @ v
        tokens = result.unflatten(0, (b, self.attn_heads)).transpose(1, 2).flatten(2)
        return self.out(tokens).reshape_as(x)


class DetailResidual(nn.Module):
    def __init__(self, d):
        super().__init__()
        mid = d // 2
        self.conv1 = nn.Conv2d(d, mid, 1, bias=False)
        self.conv2 = nn.Conv2d(mid, mid, 3, padding=1, bias=False)
        self.conv3 = nn.Conv2d(mid, d, 1, bias=False)
        self.norm1 = nn.LayerNorm(mid, eps=1e-6)
        self.norm2 = nn.LayerNorm(mid, eps=1e-6)
        self.norm3 = nn.LayerNorm(d, eps=1e-6)

    def forward(self, x):
        y = F.gelu(self.norm1(self.conv1(x.movedim(-1, 1)).movedim(1, -1)))
        y = F.gelu(self.norm2(self.conv2(y.movedim(-1, 1)).movedim(1, -1)))
        return x + self.norm3(self.conv3(y.movedim(-1, 1)).movedim(1, -1))


class MatteLayer(nn.Module):
    def __init__(self, d, spec, index, *, grid_shape=None):
        super().__init__()
        self.window = spec["window_size"] if index in spec["window_block_indices"] else 0
        self.input_layernorm = nn.LayerNorm(d, eps=1e-6)
        height, width = grid_shape or (spec["image_size"] // 16,) * 2
        self.self_attn = SpatialAttn(
            d,
            spec["num_attention_heads"],
            self.window or height,
            attn_implementation=spec.get("_attn_implementation", "eager"),
            dropout=spec.get("attention_dropout", 0.0),
            fp32_softmax=spec.get("_fp32_softmax", False),
        )
        if not self.window and width != height:
            self.self_attn.rel_pos_w = nn.Parameter(torch.zeros(2 * width - 1, d // self.self_attn.attn_heads))
        self.post_attn_layernorm = nn.LayerNorm(d, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.up = nn.Linear(d, 4 * d)
        self.mlp.down = nn.Linear(4 * d, d)
        self.residual = DetailResidual(d) if index in spec["residual_block_indices"] else nn.Identity()

    def set_attn_implementation(self, implementation):
        self.self_attn.set_attn_implementation(implementation)

    def _attend(self, x):
        s = self.window
        if not s:
            return self.self_attn(x)
        b, h, w, d = x.shape
        padded = F.pad(x, (0, 0, 0, -w % s, 0, -h % s))
        tiles = padded.reshape(b, padded.shape[1] // s, s, -1, s, d).transpose(2, 3)
        out = self.self_attn(tiles.reshape(-1, s, s, d))
        return out.reshape_as(tiles).transpose(2, 3).reshape_as(padded)[:, :h, :w]

    def forward(self, hidden_states, **kwargs):
        x = hidden_states + self._attend(self.input_layernorm(hidden_states))
        y = self.mlp.up(self.post_attn_layernorm(x).flatten(1, 2))
        return self.residual(x + self.mlp.down(F.gelu(y)).reshape_as(x))


class DetailConv(nn.Module):
    def __init__(self, source, target, stride):
        super().__init__()
        self.conv = nn.Conv2d(source, target, 3, stride, 1, bias=False)
        self.batch_norm = nn.BatchNorm2d(target)

    def forward(self, x):
        return F.relu(self.batch_norm(self.conv(x)))


class MatteDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        skips = [4, *config.convstream_hidden_sizes]
        widths = [config.hidden_size, *config.fusion_hidden_sizes]
        self.convstream = nn.ModuleList(DetailConv(a, b, 2) for a, b in zip(skips, skips[1:]))
        self.fusion_blocks = nn.ModuleList(
            DetailConv(a + c, b, 1) for a, b, c in zip(widths, widths[1:], reversed(skips))
        )
        self.matting_head = nn.Sequential(
            nn.Conv2d(widths[-1], 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.Conv2d(16, 1, 1)
        )

    def forward(self, pixels, x):
        skips = [pixels]
        for conv in self.convstream:
            skips.append(conv(skips[-1]))
        for block, skip in zip(self.fusion_blocks, reversed(skips), strict=True):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = block(torch.cat((skip, x), 1))
        return self.matting_head(x).sigmoid()


@dataclass
class MatteOutput(ModelOutput):
    alphas: torch.Tensor | None = None
    hidden_states: tuple | None = None


class VitMatteForImageMatting(TypedModelBase):
    config_class = VitMatteConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = PatchGrid(config.hidden_size)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            MatteLayer(config.hidden_size, config.backbone_config, i) for i in range(12)
        )
        self.decoder = MatteDecoder(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.projection

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("ViTMatte supports inference only")
        if (
            pixel_values.ndim != 4
            or pixel_values.shape[1] != 4
            or any(n <= 0 or n % 16 for n in pixel_values.shape[-2:])
        ):
            raise ValueError("ViTMatte requires RGB and trimap channels with dimensions divisible by 16")
        x = self.embeddings(pixel_values)
        states = [x.movedim(-1, 1)] if output_hidden_states else []
        for layer in self.encoder.layers:
            x = layer(x)
            if output_hidden_states:
                states.append(x.movedim(-1, 1))
        return MatteOutput(alphas=self.decoder(pixel_values, x.movedim(-1, 1)), hidden_states=tuple(states) or None)
