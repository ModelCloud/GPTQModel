# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Clean-room implementation from cleanroom/paddleocr_vl/SPEC.md; see NOTICE.
"""PaddleOCR-VL conditional generation model on the package runtime ABI."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import tiled_eager_grouped_attention
from gptqmodel_torch.llama_layers import GatedMLP, TwoProjectionMLP
from gptqmodel_torch.model_nodes import describe_multimodal_model, inherit_module_node

from ..model_entry import TypedModelBase
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPast,
    Cache,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    ModelOutput,
    can_return_tuple,
    slice_logits_to_keep,
)
from .checkpoint import register_mapping
from .configuration_paddleocr_vl import PaddleOCRVLConfig


register_mapping()


PACKING_POSITION_ROWS = 32768


def _split_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


class PaddleOCRVLRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        source_dtype = hidden_states.dtype
        values = hidden_states.float()
        variance = values.pow(2).mean(-1, keepdim=True)
        values = values * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * values.to(source_dtype)


class PaddleOCRVLMLP(GatedMLP):
    def __init__(self, config: PaddleOCRVLConfig):
        super().__init__(
            config.hidden_size,
            config.intermediate_size,
            bias=config.use_bias,
            linear=nn.Linear,
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states, self.act_fn)


class PaddleOCRVLAttention(nn.Module):
    def __init__(self, config: PaddleOCRVLConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.attention_heads
        self.num_key_value_heads = config.key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.is_causal = True
        self.attention_dropout = 0.0
        self.scaling = self.head_dim**-0.5
        self.q = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.use_bias)
        self.k = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.use_bias)
        self.v = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.use_bias)
        self.out = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.use_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: Cache | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, length, _ = hidden_states.shape
        query = self.q(hidden_states).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value = self.v(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        cos = cos.unsqueeze(1).to(dtype=query.dtype)
        sin = sin.unsqueeze(1).to(dtype=query.dtype)
        query = _split_half_rope(query, cos, sin)
        key = _split_half_rope(key, cos, sin)

        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, tiled_eager_grouped_attention
        )
        kwargs.setdefault("is_causal", self.is_causal)
        context, weights = attention_interface(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            output_attentions=output_attentions,
            **kwargs,
        )
        output = self.out(context.reshape(batch, length, -1).contiguous())
        return output, weights if output_attentions else None


class PaddleOCRVLDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: PaddleOCRVLConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.input_layernorm = PaddleOCRVLRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = PaddleOCRVLAttention(config, layer_idx)
        self.post_attention_layernorm = PaddleOCRVLRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = PaddleOCRVLMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = hidden_states
        normalized = self.input_layernorm(hidden_states)
        update, weights = self.self_attn(
            normalized,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            cache=cache,
            output_attentions=output_attentions,
            **kwargs,
        )
        hidden_states = residual + update
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)
        return hidden_states, weights


class PaddleOCRVLTextModel(nn.Module):
    def __init__(self, config: PaddleOCRVLConfig):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            PaddleOCRVLDecoderLayer(config, layer_idx) for layer_idx in range(config.layers_hidden)
        )
        self.norm = PaddleOCRVLRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: Cache | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
    ) -> BaseModelOutputWithPast:
        hidden_states = inputs_embeds
        hidden_layers = [hidden_states] if output_hidden_states else None
        attention_layers = [] if output_attentions else None
        last_index = len(self.layers) - 1

        for index, layer in enumerate(self.layers):
            hidden_states, weights = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                cache=cache,
                use_cache=use_cache,
                output_attentions=output_attentions,
            )
            if attention_layers is not None and weights is not None:
                attention_layers.append(weights)
            if hidden_layers is not None and index < last_index:
                hidden_layers.append(hidden_states)

        hidden_states = self.norm(hidden_states)
        if hidden_layers is not None:
            hidden_layers.append(hidden_states)
            hidden_layers = tuple(hidden_layers)
        if attention_layers is not None:
            attention_layers = tuple(attention_layers)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
            hidden_states=hidden_layers,
            attentions=attention_layers,
        )


def _interpolate_position_embedding(
    table: torch.Tensor,
    base_side: int,
    height: int,
    width: int,
) -> torch.Tensor:
    channels = table.shape[-1]
    grid = table.view(base_side, base_side, channels)
    ys = (torch.arange(height, dtype=torch.float64, device=table.device) + 0.5) * base_side / height - 0.5
    xs = (torch.arange(width, dtype=torch.float64, device=table.device) + 0.5) * base_side / width - 0.5
    ys = ys.clamp(0, base_side - 1)
    xs = xs.clamp(0, base_side - 1)
    y0 = torch.floor(ys).long()
    x0 = torch.floor(xs).long()
    y1 = torch.clamp(y0 + 1, max=base_side - 1)
    x1 = torch.clamp(x0 + 1, max=base_side - 1)
    wy = (ys - y0).to(dtype=table.dtype)
    wx = (xs - x0).to(dtype=table.dtype)

    top_left = grid[y0[:, None], x0[None, :]]
    top_right = grid[y0[:, None], x1[None, :]]
    bottom_left = grid[y1[:, None], x0[None, :]]
    bottom_right = grid[y1[:, None], x1[None, :]]
    top = top_left * (1 - wx)[None, :, None] + top_right * wx[None, :, None]
    bottom = bottom_left * (1 - wx)[None, :, None] + bottom_right * wx[None, :, None]
    interpolated = top * (1 - wy)[:, None, None] + bottom * wy[:, None, None]
    return interpolated.reshape(height * width, channels)


def _vision_rope_angles(height: int, width: int, head_dim: int, device: torch.device) -> torch.Tensor:
    spatial_dim = head_dim // 2
    exponents = torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=device) / spatial_dim
    inverse = 1.0 / (10000.0 ** exponents)
    rows = torch.arange(height, dtype=torch.float32, device=device).repeat_interleave(width)
    cols = torch.arange(width, dtype=torch.float32, device=device).repeat(height)
    return torch.cat((rows[:, None] * inverse[None, :], cols[:, None] * inverse[None, :]), dim=-1)


class PaddleOCRVisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_heads = config.attention_heads
        self.head_dim = config.hidden_size // config.attention_heads
        self.num_key_value_groups = 1
        self.is_causal = False
        self.attention_dropout = config.attention_dropout
        self.scaling = self.head_dim**-0.5
        self.q = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.k = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.v = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, height: int, width: int) -> torch.Tensor:
        length = hidden_states.shape[0]
        query = self.q(hidden_states).view(length, self.num_heads, self.head_dim)
        key = self.k(hidden_states).view(length, self.num_heads, self.head_dim)
        value = self.v(hidden_states).view(length, self.num_heads, self.head_dim)

        angles = _vision_rope_angles(height, width, self.head_dim, hidden_states.device)
        cos = angles.cos().unsqueeze(1)
        sin = angles.sin().unsqueeze(1)
        query_dtype, key_dtype = query.dtype, key.dtype
        query = _split_half_rope(query.float(), cos, sin).to(dtype=query_dtype)
        key = _split_half_rope(key.float(), cos, sin).to(dtype=key_dtype)

        query = query.transpose(0, 1).unsqueeze(0)
        key = key.transpose(0, 1).unsqueeze(0)
        value = value.transpose(0, 1).unsqueeze(0)
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, tiled_eager_grouped_attention
        )
        context, _ = attention_interface(
            self,
            query,
            key,
            value,
            None,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            is_causal=False,
        )
        context = context.reshape(length, -1).contiguous()
        return self.out(context)


class PaddleOCRVisionMLP(TwoProjectionMLP):
    def __init__(self, config):
        super().__init__(
            config.hidden_size,
            config.intermediate_size,
            bias=True,
            linear=nn.Linear,
        )
        self.act_fn = ACT2FN[config.hidden_act]


class PaddleOCRVisionEncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = PaddleOCRVisionAttention(config)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = PaddleOCRVisionMLP(config)

    def forward(self, hidden_states: torch.Tensor, height: int, width: int) -> torch.Tensor:
        residual = hidden_states
        normalized = self.input_layernorm(hidden_states)
        hidden_states = residual + self.self_attn(normalized, height, width)
        residual = hidden_states
        normalized = self.post_attention_layernorm(hidden_states)
        return residual + self.mlp(normalized)


class PaddleOCRVisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(
            PaddleOCRVisionEncoderLayer(config) for _ in range(config.layers_hidden)
        )


class PaddleOCRVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_embedding = nn.Conv2d(
            config.num_channels,
            config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=True,
        )
        self.position_embedding = nn.Embedding(config.num_positions, config.hidden_size)
        self.packing_position_embedding = nn.Embedding(PACKING_POSITION_ROWS, config.hidden_size)


class PaddleOCRVisionHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fused_qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=True)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=True)


class PaddleOCRVisionHeadMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)


class PaddleOCRVisionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.probe = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = PaddleOCRVisionHeadAttention(config)
        self.mlp = PaddleOCRVisionHeadMLP(config)


def _normalize_grids(image_grid_thw) -> list[tuple[int, int, int]]:
    if image_grid_thw is None:
        raise ValueError("image_grid_thw is required with pixel_values")
    if isinstance(image_grid_thw, torch.Tensor):
        values = image_grid_thw.detach().to("cpu").to(dtype=torch.long).tolist()
    else:
        values = [[int(part) for part in row] for row in image_grid_thw]
    grids = []
    for row in values:
        if len(row) != 3:
            raise ValueError(f"image_grid_thw rows must have three entries, got {row!r}")
        frame, height, width = (int(row[0]), int(row[1]), int(row[2]))
        if frame != 1:
            raise ValueError(f"PaddleOCR-VL supports single-frame images, got temporal grid {frame}")
        if height < 1 or width < 1:
            raise ValueError(f"image_grid_thw dimensions must be positive, got {(height, width)!r}")
        grids.append((frame, height, width))
    return grids


class PaddleOCRVisionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embeddings = PaddleOCRVisionEmbeddings(config)
        self.encoder = PaddleOCRVisionEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.head = PaddleOCRVisionHead(config)

    def forward(self, pixel_values: torch.Tensor, image_grid_thw) -> torch.Tensor:
        grids = _normalize_grids(image_grid_thw)
        patch_size = self.config.patch_size
        if pixel_values.ndim != 4 or tuple(pixel_values.shape[-2:]) != (patch_size, patch_size):
            raise ValueError(
                f"pixel_values must be [N, C, {patch_size}, {patch_size}], got {tuple(pixel_values.shape)}"
            )
        patch_count = sum(frame * height * width for frame, height, width in grids)
        if pixel_values.shape[0] != patch_count:
            raise ValueError(
                f"pixel_values has {pixel_values.shape[0]} patches but image_grid_thw requires {patch_count}"
            )
        merge_size = self.config.spatial_merge_size
        for _, height, width in grids:
            if height % merge_size or width % merge_size:
                raise ValueError(
                    f"image_grid_thw spatial dimensions {height}x{width} must be divisible by {merge_size}"
                )

        embedding_weight = self.embeddings.patch_embedding.weight
        pixel_values = pixel_values.to(device=embedding_weight.device, dtype=embedding_weight.dtype)
        hidden_states = self.embeddings.patch_embedding(pixel_values).flatten(1)

        base_side = self.config.position_grid_side
        table = self.embeddings.position_embedding.weight
        if table.shape[0] != base_side * base_side:
            raise ValueError(
                f"position_embedding has {table.shape[0]} rows, expected {base_side * base_side}"
            )

        image_features = []
        offset = 0
        for frame, height, width in grids:
            count = frame * height * width
            features = hidden_states[offset : offset + count]
            offset += count
            positions = _interpolate_position_embedding(table, base_side, height, width)
            image_features.append(features + positions.to(dtype=features.dtype))

        for layer in self.encoder.layers:
            image_features = [
                layer(features, height, width)
                for features, (_, height, width) in zip(image_features, grids)
            ]

        if image_features:
            hidden_states = torch.cat(image_features, dim=0)
        else:
            hidden_states = hidden_states[:0]
        return self.final_layernorm(hidden_states)


class PaddleOCRVisionTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.vision_model = PaddleOCRVisionModel(config.vision_config)

    def forward(self, pixel_values: torch.Tensor, image_grid_thw) -> torch.Tensor:
        return self.vision_model(pixel_values, image_grid_thw)


class PaddleOCRProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        vision = config.vision_config
        merged_width = vision.hidden_size * vision.spatial_merge_size * vision.spatial_merge_size
        self.pre_norm = nn.LayerNorm(vision.hidden_size, eps=1e-5)
        self.linear_1 = nn.Linear(merged_width, merged_width, bias=True)
        self.linear_2 = nn.Linear(merged_width, config.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, image_grid_thw, merge_size: int) -> torch.Tensor:
        hidden_states = self.pre_norm(hidden_states)
        grids = _normalize_grids(image_grid_thw)
        merged = []
        offset = 0
        for _, height, width in grids:
            count = height * width
            grid = hidden_states[offset : offset + count].view(height, width, -1)
            offset += count
            for row in range(0, height, merge_size):
                for column in range(0, width, merge_size):
                    tile = grid[row : row + merge_size, column : column + merge_size]
                    merged.append(tile.reshape(1, -1))
        if merged:
            hidden_states = torch.cat(merged, dim=0)
        else:
            hidden_states = hidden_states[:0]
        hidden_states = self.linear_1(hidden_states)
        hidden_states = F.gelu(hidden_states, approximate="none")
        return self.linear_2(hidden_states)


def _text_rope(positions: torch.Tensor, config: PaddleOCRVLConfig) -> tuple[torch.Tensor, torch.Tensor]:
    device = positions.device
    head_dim = config.head_dim
    pairs = head_dim // 2
    theta = float(config.rope_parameters["rope_theta"])
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim
    inverse = 1.0 / (theta ** exponents)
    sections = config.rope_parameters["mrope_section"]
    axes = []
    for axis, count in enumerate(sections):
        axes.extend([axis] * int(count))
    axis_index = torch.tensor(axes, dtype=torch.long, device=device)
    if axis_index.numel() != pairs:
        raise ValueError("mrope_section must sum to head_dim / 2")
    selected = positions.to(dtype=torch.float32)[axis_index]
    angles = (selected * inverse[:, None, None]).permute(1, 2, 0)
    return angles.cos(), angles.sin()


def _validity_mask(attention_mask: torch.Tensor | None, batch: int, length: int, device) -> torch.Tensor:
    if attention_mask is None:
        return torch.ones((batch, length), dtype=torch.bool, device=device)
    if attention_mask.ndim != 2 or attention_mask.shape[0] != batch or attention_mask.shape[1] != length:
        raise ValueError(
            f"2D attention_mask must have shape {(batch, length)}, got {tuple(attention_mask.shape)}"
        )
    return attention_mask.to(device=device) != 0


def _prepare_attention_mask(
    attention_mask: torch.Tensor | None,
    batch: int,
    query_length: int,
    past_length: int,
    cache: Cache | None,
    device,
) -> torch.Tensor | None:
    prefix_length = past_length + query_length
    key_length, key_offset = cache.get_mask_sizes(query_length, 0) if cache is not None else (prefix_length, 0)
    if attention_mask is not None and attention_mask.ndim == 4:
        if attention_mask.shape[0] != batch:
            raise ValueError("4D attention_mask batch size does not match the model input")
        if attention_mask.shape[-1] != key_length:
            raise ValueError(
                f"4D attention_mask key length must be {key_length}, got {attention_mask.shape[-1]}"
            )
        if attention_mask.shape[-2] not in (query_length, prefix_length):
            raise ValueError(
                f"4D attention_mask query length must be {query_length} or {prefix_length}, "
                f"got {attention_mask.shape[-2]}"
            )
        mask = attention_mask.to(device=device)
        if mask.shape[-2] != query_length:
            mask = mask[..., -query_length:, :]
        return mask

    if attention_mask is not None and attention_mask.ndim == 2:
        if attention_mask.shape[0] != batch or attention_mask.shape[-1] != prefix_length:
            raise ValueError(
                f"2D attention_mask must have shape {(batch, prefix_length)}, got {tuple(attention_mask.shape)}"
            )
        if (
            past_length == 0
            and key_length == query_length
            and key_offset == 0
            and not torch.compiler.is_compiling()
            and bool((attention_mask.to(device=device) != 0).all())
        ):
            return None
        valid_keys = attention_mask.to(device=device) != 0
        end = key_offset + key_length
        valid_keys = F.pad(valid_keys, (0, max(0, end - prefix_length)))[:, key_offset:end]
    else:
        if (
            attention_mask is None
            and past_length == 0
            and key_length == query_length
            and key_offset == 0
        ):
            return None
        valid_keys = torch.ones((batch, key_length), dtype=torch.bool, device=device)

    query_positions = torch.arange(past_length, prefix_length, device=device)
    key_positions = torch.arange(key_length, device=device) + key_offset
    causal = key_positions[None, :] <= query_positions[:, None]
    allowed = valid_keys[:, None, None, :] & causal[None, None, :, :]
    return allowed


def _compute_positions(
    input_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    image_grid_thw,
    batch: int,
    length: int,
    image_token_id: int,
    merge_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    grids = _normalize_grids(image_grid_thw) if image_grid_thw is not None else []
    valid = attention_mask if attention_mask is not None and attention_mask.ndim == 2 else None
    valid = _validity_mask(valid, batch, length, device)

    if not grids:
        positions = (valid.long().cumsum(-1) - 1).masked_fill(~valid, 1)
        delta = valid.sum(dim=-1) - length
        return positions.unsqueeze(0).expand(3, -1, -1), delta

    if input_ids is None:
        raise ValueError("image_grid_thw requires input_ids")
    positions = torch.ones((3, batch, length), dtype=torch.long, device=device)
    end_positions = []
    image_index = 0
    for row in range(batch):
        next_position = 0
        column = 0
        while column < length:
            token = int(input_ids[row, column].item())
            if token == image_token_id:
                end = column + 1
                while end < length and int(input_ids[row, end].item()) == image_token_id:
                    end += 1
                run_length = end - column
                if image_index >= len(grids):
                    raise ValueError("image token span has no matching image_grid_thw row")
                frame, height, width = grids[image_index]
                image_index += 1
                merged_height = height // merge_size
                merged_width = width // merge_size
                expected = frame * merged_height * merged_width
                if run_length != expected:
                    raise ValueError(
                        f"image placeholder count {run_length} does not match merged grid token count {expected}"
                    )
                base = next_position
                for offset in range(run_length):
                    grid_row = offset // merged_width
                    grid_column = offset % merged_width
                    positions[0, row, column + offset] = base
                    positions[1, row, column + offset] = base + grid_row
                    positions[2, row, column + offset] = base + grid_column
                next_position = base + max(merged_height, merged_width)
                column = end
                continue
            if bool(valid[row, column]):
                positions[:, row, column] = next_position
                next_position += 1
            else:
                positions[:, row, column] = 1
            column += 1
        end_positions.append(next_position)
    if image_index != len(grids):
        raise ValueError(
            f"image_grid_thw has {len(grids)} images but input_ids contains {image_index} image spans"
        )
    delta = torch.tensor(end_positions, dtype=torch.long, device=device) - length
    return positions, delta


def _replace_image_tokens(
    embeddings: torch.Tensor,
    input_ids: torch.Tensor,
    image_token_id: int,
    projected: torch.Tensor,
) -> torch.Tensor:
    mask = input_ids == image_token_id
    count = int(mask.sum().item())
    if count != projected.shape[0]:
        raise ValueError(
            f"image placeholder count {count} does not match projected visual token count {projected.shape[0]}"
        )
    if count == 0:
        return embeddings
    flat = embeddings.view(-1, embeddings.shape[-1]).clone()
    indices = mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    flat[indices] = projected.to(device=flat.device, dtype=flat.dtype)
    return flat.view_as(embeddings)


class PaddleOCRVLModelBase(TypedModelBase):
    config_class = PaddleOCRVLConfig
    config: PaddleOCRVLConfig
    base_model_prefix = ""
    main_input_name = "input_ids"
    supports_gradient_checkpointing = True
    _no_split_modules = ["PaddleOCRVLDecoderLayer"]
    _skip_keys_device_placement = "cache"
    _supports_sdpa = True
    _supports_flash_attn = False
    _supports_flex_attn = False
    _supports_attention_backend = True


class PaddleOCRVLForConditionalGeneration(PaddleOCRVLModelBase, GenerationMixin):
    _tied_weights_keys = {}

    def __init__(self, config: PaddleOCRVLConfig):
        super().__init__(config)
        self.model = PaddleOCRVLTextModel(config)
        self.visual = PaddleOCRVisionTower(config)
        self.modality_projector = PaddleOCRProjector(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
        describe_multimodal_model(
            self,
            tower_paths={
                "model": "text",
                "visual.vision_model.encoder": "vision",
                "visual.vision_model": "vision",
            },
        )

    def save(self, *args, save_original_format=False, **kwargs):
        return super().save(*args, save_original_format=save_original_format, **kwargs)

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = inherit_module_node(self.model.token_embedding, value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = inherit_module_node(self.lm_head, new_embeddings)

    def get_decoder(self):
        return self.model

    def set_decoder(self, decoder):
        self.model = inherit_module_node(self.model, decoder)

    def get_image_features(self, pixel_values: torch.Tensor, image_grid_thw) -> torch.Tensor:
        patches = self.visual(pixel_values, image_grid_thw)
        return self.modality_projector(patches, image_grid_thw, self.config.vision_config.spatial_merge_size)

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        # Forward computes the three-axis image positions and the cached continuation offset.
        return None

    def _expand_inputs_for_generation(
        self, expand_size=1, is_encoder_decoder=False, input_ids=None, **model_kwargs,
    ):
        if expand_size == 1 or model_kwargs.get("pixel_values") is None:
            return super()._expand_inputs_for_generation(
                expand_size=expand_size, is_encoder_decoder=is_encoder_decoder,
                input_ids=input_ids, **model_kwargs,
            )

        pixels = model_kwargs.pop("pixel_values")
        grids = _normalize_grids(model_kwargs.pop("image_grid_thw", None))
        patch_counts = [height * width for _, height, width in grids]
        merge_area = self.config.vision_config.spatial_merge_size ** 2
        token_counts = (input_ids == self.config.image_token_id).sum(dim=-1).tolist()

        # The packed image tensors have no batch dimension. Expand whole prompt
        # segments in the same order as the generation mixin expands input_ids.
        row_grids = []
        row_patch_counts = []
        image_index = 0
        for count in token_counts:
            start = image_index
            while count > 0 and image_index < len(grids):
                count -= patch_counts[image_index] // merge_area
                image_index += 1
            if count != 0:
                raise ValueError("Each prompt must contain complete image placeholder spans")
            row_grids.extend(grids[start:image_index] * expand_size)
            row_patch_counts.append(sum(patch_counts[start:image_index]))
        if image_index != len(grids) or sum(row_patch_counts) != pixels.shape[0]:
            raise ValueError("Packed images do not match the prompt batch")

        input_ids, model_kwargs = super()._expand_inputs_for_generation(
            expand_size=expand_size, is_encoder_decoder=is_encoder_decoder,
            input_ids=input_ids, **model_kwargs,
        )
        chunks = pixels.split(row_patch_counts)
        model_kwargs["pixel_values"] = torch.cat([chunk for chunk in chunks for _ in range(expand_size)])
        model_kwargs["image_grid_thw"] = torch.tensor(row_grids, dtype=torch.long, device=pixels.device).reshape(-1, 3)
        return input_ids, model_kwargs

    def prepare_inputs_for_generation(
        self,
        input_ids,
        next_sequence_length=None,
        cache=None,
        attention_mask=None,
        inputs_embeds=None,
        is_first_iteration=False,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            next_sequence_length=next_sequence_length,
            cache=cache,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )
        active_cache = model_inputs.get("cache")
        if active_cache is not None and active_cache.get_seq_length() > 0:
            for key in (
                "pixel_values",
                "image_grid_thw",
                "pixel_values_videos",
                "video_grid_thw",
            ):
                model_inputs.pop(key, None)
        return model_inputs

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        output_hidden_states: bool | None = None,
        output_attentions: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw=None,
        **kwargs,
    ) -> PaddleOCRVLOutput:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if use_cache is None:
            use_cache = bool(self.config.use_cache)
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states
        if output_attentions is None:
            output_attentions = self.config.output_attentions

        if input_ids is not None:
            batch, length = input_ids.shape
            device = input_ids.device
        else:
            batch, length = inputs_embeds.shape[:2]
            device = inputs_embeds.device

        if cache is not None and not isinstance(cache, Cache):
            raise ValueError(f"PaddleOCR-VL expects a Cache instance, got {type(cache).__name__}")
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        past_length = int(cache.get_seq_length()) if cache is not None else 0

        projected = None
        if pixel_values is not None:
            if image_grid_thw is None:
                raise ValueError("image_grid_thw is required with pixel_values")
            projected = self.get_image_features(pixel_values, image_grid_thw)

        if inputs_embeds is None:
            if pixel_values is None and bool((input_ids == self.config.image_token_id).any()):
                raise ValueError("image placeholder tokens require pixel_values")
            inputs_embeds = self.model.token_embedding(input_ids)
            if projected is not None:
                inputs_embeds = _replace_image_tokens(
                    inputs_embeds, input_ids, self.config.image_token_id, projected
                )
        elif projected is not None:
            raise ValueError("pixel_values cannot be combined with inputs_embeds")

        if past_length > 0:
            stored_delta = getattr(cache, "_paddleocr_vl_delta", None)
            if stored_delta is None:
                delta = torch.zeros((batch,), dtype=torch.long, device=device)
            else:
                delta = stored_delta.to(device=device, dtype=torch.long).reshape(-1)
                if delta.numel() == 1 and batch > 1:
                    delta = delta.expand(batch)
            offsets = torch.arange(length, device=device, dtype=torch.long)
            base_positions = past_length + delta[:, None] + offsets[None, :]
            positions = base_positions.unsqueeze(0).expand(3, batch, length).clone()
        else:
            positions, delta = _compute_positions(
                input_ids,
                attention_mask,
                image_grid_thw,
                batch,
                length,
                self.config.image_token_id,
                self.config.vision_config.spatial_merge_size,
                device,
            )

        if position_ids is not None:
            if position_ids.ndim == 2:
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
            if tuple(position_ids.shape) != (3, batch, length):
                raise ValueError(
                    f"position_ids must be [3, {batch}, {length}], got {tuple(position_ids.shape)}"
                )
            positions = position_ids.to(device=device, dtype=torch.long)
            delta = positions.amax(dim=(0, 2)) + 1 - (past_length + length)
        if cache is not None and (past_length == 0 or position_ids is not None):
            cache._paddleocr_vl_delta = delta

        attention_mask_4d = _prepare_attention_mask(
            attention_mask, batch, length, past_length, cache, device
        )
        cos, sin = _text_rope(positions, self.config)
        position_embeddings = (cos, sin)

        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask_4d,
            position_embeddings=position_embeddings,
            cache=cache,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
        )
        hidden_states = outputs.last_hidden_state
        if labels is None:
            hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            if labels.shape[:2] != logits.shape[:2]:
                raise ValueError(
                    f"labels shape {tuple(labels.shape)} does not match logits {tuple(logits.shape[:2])}"
                )
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1).to(shift_logits.device),
                ignore_index=-100,
            )

            logits = slice_logits_to_keep(logits, logits_to_keep)

        return PaddleOCRVLOutput(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            positions=positions,
            delta=delta.unsqueeze(-1),
        )


@dataclass
class PaddleOCRVLOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    cache: object | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None
    positions: torch.Tensor | None = None
    delta: torch.Tensor | None = None
