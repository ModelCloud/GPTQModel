# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned Kimi-VL A3B-Instruct modeling, cache and multimodal wrapper."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.weight_loader import safe_open
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.nn import rotate_pairs
from gptqmodel_torch.vision_patches import patch_windows

from ..model_entry import TypedPreTrainedModel
from ..runtime import CausalLMOutputWithPast, DynamicCache, GenerationMixin
from ..runtime.base import PreTrainedModel
from .checkpoint import checkpoint_key_for_load, checkpoint_key_for_save, is_derived_rope_key
from .configuration_kimi_vl import KimiVLConfig


_VISION_NORM_EPS = 1e-5
_KV_A_NORM_EPS = 1e-6


def _rotate_adjacent_real_imag(
    tensor: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Rotate adjacent pairs and store real channels before imaginary channels."""
    even = tensor[..., ::2]
    odd = tensor[..., 1::2]
    real = even * cos - odd * sin
    imag = even * sin + odd * cos
    return torch.cat((real, imag), dim=-1)


def _rope_angles(
    position_ids: torch.Tensor,
    theta: float,
    rope_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    pairs = rope_dim // 2
    indices = torch.arange(pairs, device=position_ids.device, dtype=torch.float32)
    inv_freq = float(theta) ** (-2.0 * indices / rope_dim)
    angles = position_ids.float().unsqueeze(-1) * inv_freq
    return angles.cos(), angles.sin()


def _sequence_positions(
    attention_mask, position_ids, batch, length, offset, device
):
    if position_ids is not None:
        if position_ids.ndim != 2 or position_ids.shape != (batch, length):
            raise ValueError("position_ids must match the input sequence and batch")
        return position_ids.to(device)
    if attention_mask is not None and attention_mask.ndim == 2:
        mask = attention_mask.to(device)
        if mask.size(0) not in (1, batch):
            raise ValueError("attention_mask batch must match input_ids")
        if mask.size(0) == 1 and batch > 1:
            mask = mask.expand(batch, -1)
        total = offset + length
        if mask.size(-1) == total:
            counts = mask.long().cumsum(-1) - 1
            positions = counts[:, -length:].masked_fill(mask[:, -length:] == 0, 1)
            return positions
        if mask.size(-1) == length:
            counts = mask.long().cumsum(-1) - 1 + offset
            return counts.masked_fill(mask == 0, 1)
        raise ValueError("attention_mask must cover the current and cached tokens")
    return torch.arange(length, device=device).unsqueeze(0) + offset


def _causal_visibility(attention_mask, offset, length, batch, device):
    total = offset + length
    queries = torch.arange(length, device=device) + offset
    keys = torch.arange(total, device=device)
    causal = (keys.unsqueeze(0) <= queries.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
    if attention_mask is None:
        return causal
    if attention_mask.ndim == 4:
        if attention_mask.size(-2) not in (1, length) or attention_mask.size(-1) != total:
            raise ValueError("4-D attention_mask must cover the current and cached tokens")
        return attention_mask.to(device=device, dtype=torch.bool)
    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must be a 2-D padding mask or a 4-D mask")
    mask = attention_mask.to(device)
    if mask.size(0) not in (1, batch):
        raise ValueError("attention_mask batch must match input_ids")
    if mask.size(0) == 1 and batch > 1:
        mask = mask.expand(batch, -1)
    if mask.size(-1) == total:
        padding = mask.bool()
    elif mask.size(-1) == length:
        if offset:
            prefix = torch.ones(batch, offset, device=device, dtype=torch.bool)
            padding = torch.cat((prefix, mask.bool()), dim=-1)
        else:
            padding = mask.bool()
    else:
        raise ValueError("attention_mask must cover the current and cached tokens")
    return causal & padding[:, None, None, :]


class _TextAttention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.heads = config.attention_heads
        self.nope_dim = config.qk_nope_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.value_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.scale = 1.0 / math.sqrt(self.nope_dim + self.rope_dim)
        hidden = config.hidden_size

        self.q = nn.Linear(hidden, self.heads * (self.nope_dim + self.rope_dim), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            hidden, self.kv_lora_rank + self.rope_dim, bias=False
        )
        self.kv_a_layernorm = LlamaRMSNorm(self.kv_lora_rank, _KV_A_NORM_EPS)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.heads * (self.nope_dim + self.value_dim),
            bias=False,
        )
        self.out = nn.Linear(self.heads * self.value_dim, hidden, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cache,
    ) -> torch.Tensor:
        batch, length, _ = hidden.shape
        cos = cos.to(device=hidden.device, dtype=hidden.dtype)
        sin = sin.to(device=hidden.device, dtype=hidden.dtype)
        query = self.q(hidden).reshape(
            batch, length, self.heads, self.nope_dim + self.rope_dim
        )
        query_nope, query_rope = query.split((self.nope_dim, self.rope_dim), dim=-1)
        query_nope = query_nope.transpose(1, 2)
        query_rope = query_rope.transpose(1, 2)
        query_rope = _rotate_adjacent_real_imag(
            query_rope,
            cos.unsqueeze(1),
            sin.unsqueeze(1),
        )

        compressed = self.kv_a_proj_with_mqa(hidden)
        latent, rope_key = compressed.split((self.kv_lora_rank, self.rope_dim), dim=-1)
        latent = self.kv_a_layernorm(latent)
        key_value = self.kv_b_proj(latent).reshape(
            batch, length, self.heads, self.nope_dim + self.value_dim
        )
        key_nope, value = key_value.split((self.nope_dim, self.value_dim), dim=-1)
        key_nope = key_nope.transpose(1, 2)
        value = value.transpose(1, 2)
        rope_key = _rotate_adjacent_real_imag(
            rope_key.unsqueeze(1),
            cos.unsqueeze(1),
            sin.unsqueeze(1),
        ).squeeze(1)
        rope_key = rope_key.unsqueeze(1).expand(batch, self.heads, length, self.rope_dim)

        key = torch.cat((key_nope, rope_key), dim=-1)
        query = torch.cat((query_nope, query_rope), dim=-1)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)

        context = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            scale=self.scale,
        )
        context = context.transpose(1, 2).reshape(batch, length, self.heads * self.value_dim)
        return self.out(context)


class _DenseMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(hidden)) * self.up(hidden))


class _Router(nn.Module):
    def __init__(self, hidden: int, experts: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(experts, hidden))
        self.register_buffer("e_score_correction_bias", torch.zeros(experts))


class _MoEMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        experts = config.n_routed_experts
        expert_width = config.moe_intermediate_size
        self.top_k = config.num_experts_per_tok
        self.normalize_topk = config.norm_topk_prob
        self.scale = config.routed_scaling_factor
        self.router = _Router(hidden, experts)
        self.experts = nn.ModuleList(
            _DenseMLP(hidden, expert_width) for _ in range(experts)
        )
        shared_width = config.n_shared_experts * expert_width
        self.shared_experts = _DenseMLP(hidden, shared_width) if shared_width > 0 else None

    def router_logits(self, tokens: torch.Tensor) -> torch.Tensor:
        flat = tokens.reshape(-1, tokens.size(-1))
        return F.linear(flat.float(), self.router.weight.float())

    def route(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probabilities = torch.sigmoid(logits.float())
        corrected = probabilities + self.router.e_score_correction_bias.to(probabilities)
        selected = corrected.argsort(dim=-1, descending=True, stable=True)[..., : self.top_k]
        weights = probabilities.gather(-1, selected)
        if self.normalize_topk:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        weights = weights * self.scale
        return weights, selected

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        tokens = hidden.reshape(-1, hidden.size(-1))
        logits = self.router_logits(tokens)
        weights, selected = self.route(logits)
        result = torch.zeros_like(tokens)
        for expert_index, expert in enumerate(self.experts):
            mask = selected == expert_index
            rows = mask.any(dim=-1).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            expert_values = expert(tokens.index_select(0, rows))
            positions = (
                mask.index_select(0, rows).to(torch.long).argmax(dim=-1, keepdim=True)
            )
            expert_weights = (
                weights.index_select(0, rows).gather(1, positions).to(expert_values)
            )
            result.index_add_(0, rows, expert_values * expert_weights)
        if self.shared_experts is not None:
            result = result + self.shared_experts(tokens)
        return result.reshape_as(hidden)


class _TextLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = _TextAttention(config, layer_idx)
        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        is_moe = (
            layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        )
        if is_moe:
            self.mlp = _MoEMLP(config)
        else:
            self.mlp = _DenseMLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        hidden,
        attention_mask=None,
        position_ids=None,
        cache=None,
        cos=None,
        sin=None,
        cache_offset=None,
        **kwargs,
    ):
        batch, length, _ = hidden.shape
        offset = (
            cache_offset
            if cache_offset is not None
            else (cache.get_seq_length() if cache is not None else 0)
        )
        if cos is None or sin is None:
            positions = _sequence_positions(
                attention_mask, position_ids, batch, length, offset, hidden.device
            )
            theta = float(self.config.rope_parameters.get("rope_theta", 800000.0))
            cos, sin = _rope_angles(positions, theta, self.config.qk_rope_head_dim)
        if attention_mask is not None and attention_mask.ndim == 4:
            visible = attention_mask.to(device=hidden.device, dtype=torch.bool)
        else:
            visible = _causal_visibility(
                attention_mask, offset, length, batch, hidden.device
            )
        hidden = hidden + self.self_attn(
            self.input_layernorm(hidden),
            cos,
            sin,
            visible,
            cache,
        )
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class _TextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size)
        self.layers = nn.ModuleList(
            _TextLayer(config, index) for index in range(config.layers_hidden)
        )
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden, attention_mask=None, position_ids=None, cache=None):
        batch, length, _ = hidden.shape
        offset = cache.get_seq_length() if cache is not None else 0
        positions = _sequence_positions(
            attention_mask, position_ids, batch, length, offset, hidden.device
        )
        theta = float(self.config.rope_parameters.get("rope_theta", 800000.0))
        cos, sin = _rope_angles(positions, theta, self.config.qk_rope_head_dim)
        visible = _causal_visibility(
            attention_mask, offset, length, batch, hidden.device
        )
        for layer in self.layers:
            hidden = layer(
                hidden,
                attention_mask=visible,
                cache=cache,
                cos=cos,
                sin=sin,
                cache_offset=offset,
            )
        return self.norm(hidden)


class _LanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = _TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)


class _PositionEmbedding(nn.Module):
    def __init__(self, height: int, width: int, hidden: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(height, width, hidden))


class _VisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        self.heads = config.attention_heads
        self.head_dim = hidden // self.heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.fused_qkv = nn.Linear(hidden, 3 * hidden, bias=True)
        self.out = nn.Linear(hidden, hidden, bias=True)

    def forward(self, tokens, cos, sin):
        length = tokens.size(0)
        qkv = self.fused_qkv(tokens).reshape(length, 3, self.heads, self.head_dim)
        query, key, value = qkv.unbind(dim=1)
        query = query.transpose(0, 1)
        key = key.transpose(0, 1)
        value = value.transpose(0, 1)
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        query = rotate_pairs(query, sin, cos)
        key = rotate_pairs(key, sin, cos)
        scores = torch.matmul(query, key.transpose(-1, -2)) * self.scale
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(weights, value)
        context = context.transpose(0, 1).reshape(length, self.heads * self.head_dim)
        return self.out(context)


class _VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        intermediate = config.intermediate_size
        self.up = nn.Linear(hidden, intermediate, bias=True)
        self.down = nn.Linear(intermediate, hidden, bias=True)

    def forward(self, hidden):
        return self.down(F.gelu(self.up(hidden), approximate="tanh"))


class _VisionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        self.input_layernorm = nn.LayerNorm(hidden, eps=_VISION_NORM_EPS)
        self.self_attn = _VisionAttention(config)
        self.post_attention_layernorm = nn.LayerNorm(hidden, eps=_VISION_NORM_EPS)
        self.mlp = _VisionMLP(config)

    def forward(self, hidden, cos, sin):
        residual = hidden
        hidden = self.input_layernorm(hidden)
        hidden = residual + self.self_attn(hidden, cos, sin)
        residual = hidden
        hidden = self.post_attention_layernorm(hidden)
        return residual + self.mlp(hidden)


class _PatchEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        patch = config.patch_size
        self.proj = nn.Conv2d(3, config.hidden_size, patch, stride=patch, bias=True)


class _VisionTower(nn.Module):
    """MoonViT vision tower with per-image bidirectional attention and 2-D RoPE."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_embedding = _PatchEmbedding(config)
        self.position_embedding = _PositionEmbedding(
            config.init_pos_emb_height,
            config.init_pos_emb_width,
            config.hidden_size,
        )
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            _VisionLayer(config) for _ in range(config.layers_hidden)
        )
        self.encoder.final_layernorm = nn.LayerNorm(
            config.hidden_size, eps=_VISION_NORM_EPS
        )

    def _position_tokens(self, grid, dtype):
        height, width = grid
        position = self.position_embedding.weight
        if tuple(position.shape[:2]) != (height, width):
            table = position.permute(2, 0, 1).unsqueeze(0).float()
            table = F.interpolate(
                table, size=(height, width), mode="bicubic", align_corners=False
            )
            position = table.squeeze(0).permute(1, 2, 0)
        return position.reshape(height * width, -1).to(dtype)

    def _rotary(self, grid, device, dtype):
        height, width = grid
        rows = torch.arange(height, device=device)
        columns = torch.arange(width, device=device)
        grid_rows, grid_columns = torch.meshgrid(rows, columns, indexing="ij")
        coords = torch.stack((grid_rows, grid_columns), dim=-1).reshape(-1, 2)
        head_dim = self.config.hidden_size // self.config.attention_heads
        frequencies = head_dim // 4
        inverse = 10000.0 ** (
            -4.0 * torch.arange(frequencies, device=device, dtype=torch.float32) / head_dim
        )
        phase = (
            coords.flip(-1).float().unsqueeze(1) * inverse[:, None]
        ).flatten(1)
        return phase.cos().to(dtype), phase.sin().to(dtype)

    def forward(self, pixels, grids):
        patch = self.patch_embedding.proj
        patch_size = patch.kernel_size[0]
        if (
            pixels.ndim != 4
            or pixels.size(1) != 3
            or tuple(pixels.shape[-2:]) != (patch_size, patch_size)
        ):
            raise ValueError(
                f"pixel_values must have shape [patches, 3, {patch_size}, {patch_size}]"
            )
        projected = patch(pixels.to(patch.weight)).flatten(1)
        total = sum(height * width for height, width in grids)
        if projected.size(0) != total:
            raise ValueError("The pixel patch count does not match image_grid_hws")
        outputs = []
        start = 0
        for grid in grids:
            height, width = grid
            count = height * width
            tokens = projected[start : start + count]
            start += count
            tokens = tokens + self._position_tokens(grid, tokens.dtype)
            cos, sin = self._rotary(grid, tokens.device, tokens.dtype)
            for layer in self.encoder.layers:
                tokens = layer(tokens, cos, sin)
            tokens = self.encoder.final_layernorm(tokens)
            outputs.append((tokens, grid))
        return outputs


class _Projector(nn.Module):
    """Layer-normalized 2x2 patch merger and two-layer multimodal projector."""

    def __init__(self, vision_config, hidden_size: int):
        super().__init__()
        width = vision_config.hidden_size
        self.kernel = tuple(vision_config.merge_kernel_size)
        merged = width * math.prod(self.kernel)
        self.pre_norm = nn.LayerNorm(width, eps=_VISION_NORM_EPS)
        self.linear_1 = nn.Linear(merged, merged, bias=True)
        self.linear_2 = nn.Linear(merged, hidden_size, bias=True)

    def forward(self, tokens, grid):
        normalized = self.pre_norm(tokens)
        merged = patch_windows(normalized, grid, self.kernel).flatten(-2)
        return self.linear_2(F.gelu(self.linear_1(merged)))


class KimiVLForConditionalGeneration(TypedPreTrainedModel, GenerationMixin):
    """Kimi-VL A3B-Instruct multimodal causal language model."""

    config_class = KimiVLConfig
    _supports_sdpa = True
    _keys_to_ignore_on_load_unexpected = [r"rotary_emb\.inv_freq"]

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = _VisionTower(config.vision_config)
        self.multi_modal_projector = _Projector(
            config.vision_config, config.text_config.hidden_size
        )
        self.language_model = _LanguageModel(config.text_config)
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, _Router):
            if module.weight is not None:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.e_score_correction_bias is not None:
                nn.init.zeros_(module.e_score_correction_bias)
            return
        if isinstance(module, _PositionEmbedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            return
        super()._init_weights(module)

    def get_input_embeddings(self):
        return self.language_model.model.token_embedding

    def set_input_embeddings(self, value):
        self.language_model.model.token_embedding = value

    def get_output_embeddings(self):
        return self.language_model.lm_head

    def _validate_grids(self, pixel_values, image_grid_hws):
        if not torch.is_tensor(pixel_values) or pixel_values.ndim != 4:
            raise ValueError("pixel_values must have shape [patches, channels, height, width]")
        patch = self.vision_tower.patch_embedding.proj.kernel_size[0]
        if pixel_values.size(1) != 3 or tuple(pixel_values.shape[-2:]) != (patch, patch):
            raise ValueError(
                f"pixel_values must have shape [patches, 3, {patch}, {patch}]"
            )
        if (
            not torch.is_tensor(image_grid_hws)
            or image_grid_hws.ndim != 2
            or image_grid_hws.size(1) != 2
            or image_grid_hws.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("image_grid_hws must be an integer [images, 2] tensor")
        grids = [(int(height), int(width)) for height, width in image_grid_hws.tolist()]
        merge_height, merge_width = self.multi_modal_projector.kernel
        if any(
            height < 1
            or width < 1
            or height % merge_height
            or width % merge_width
            for height, width in grids
        ):
            raise ValueError("Image grids must contain complete merge blocks")
        if sum(height * width for height, width in grids) != pixel_values.size(0):
            raise ValueError("The pixel patch count does not match image_grid_hws")
        return grids

    def get_image_features(self, pixel_values, image_grid_hws):
        grids = self._validate_grids(pixel_values, image_grid_hws)
        outputs = self.vision_tower(pixel_values, grids)
        features = [
            self.multi_modal_projector(tokens, grid) for tokens, grid in outputs
        ]
        return torch.cat(features, dim=0)

    def _loss(self, logits, labels, attention_mask):
        shifted_logits = logits[:, :-1]
        shifted_labels = labels[:, 1:]
        ignore_index = self.config.ignore_index
        if attention_mask is None:
            return F.cross_entropy(
                shifted_logits.reshape(-1, shifted_logits.size(-1)),
                shifted_labels.reshape(-1),
                ignore_index=ignore_index,
            )
        mask = attention_mask[:, 1:].bool() & shifted_labels.ne(ignore_index)
        if not mask.any():
            return logits.new_zeros(())
        return F.cross_entropy(shifted_logits[mask], shifted_labels[mask])

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        pixel_values=None,
        image_grid_hws=None,
        cache=None,
        use_cache=None,
        logits_to_keep=0,
        labels=None,
        return_dict=None,
        **kwargs,
    ):
        if kwargs:
            raise TypeError(f"Unsupported keyword arguments: {sorted(kwargs)}")
        if input_ids is None and inputs_embeds is None:
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if pixel_values is not None:
            if input_ids is None:
                raise ValueError("pixel_values requires input_ids for media replacement")
            features = self.get_image_features(pixel_values, image_grid_hws)
            embeds = self.get_input_embeddings()(input_ids)
            slots = input_ids == self.config.media_placeholder_token_id
            if int(slots.sum()) != features.size(0):
                raise ValueError(
                    "The number of media placeholder tokens must match the projected image features"
                )
            embeds = embeds.masked_scatter(slots.unsqueeze(-1), features.to(embeds))
        elif inputs_embeds is not None:
            embeds = inputs_embeds
        else:
            embeds = self.get_input_embeddings()(input_ids)

        if use_cache is None:
            use_cache = self.config.text_config.use_cache
        if use_cache:
            if cache is None:
                cache = DynamicCache()
        else:
            cache = None

        hidden = self.language_model.model(
            embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
        )
        full_logits = self.language_model.lm_head(hidden)
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            logits = full_logits[:, -logits_to_keep:, :]
        else:
            logits = full_logits
        loss = None if labels is None else self._loss(full_logits, labels, attention_mask)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=cache)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        prepared = super().prepare_inputs_for_generation(input_ids, **kwargs)
        cache = prepared.get("cache")
        if cache is not None and cache.get_seq_length() > 0:
            prepared.pop("pixel_values", None)
            prepared.pop("image_grid_hws", None)
        return prepared

    @staticmethod
    def _load_pretrained_model(
        model,
        state_dict,
        checkpoint_files,
        load_config,
        expected_keys=None,
    ):
        checkpoint_keys = set()
        if state_dict is not None:
            checkpoint_keys.update(state_dict.keys())
        else:
            for path in checkpoint_files or ():
                if str(path).endswith(".safetensors"):
                    with safe_open(path, framework="pt") as handle:
                        checkpoint_keys.update(handle.keys())
                elif str(path).endswith(".bin"):
                    state = torch.load(path, map_location="meta", weights_only=True)
                    checkpoint_keys.update(state.keys())
        quantized = any(
            key.endswith((".qweight", ".qzeros", ".scales", ".g_idx"))
            for key in checkpoint_keys
        )
        if (
            checkpoint_keys
            and not quantized
            and load_config.hf_quantizer is None
        ):
            runtime_keys = set(model.state_dict().keys())
            mapped = {}
            for key in sorted(checkpoint_keys):
                if is_derived_rope_key(key):
                    continue
                runtime = checkpoint_key_for_load(key)
                if runtime not in runtime_keys:
                    raise ValueError(f"Unexpected checkpoint tensor {key!r} for Kimi-VL")
                if runtime in mapped:
                    raise ValueError(
                        f"Duplicate checkpoint tensors {mapped[runtime]!r} and {key!r}"
                    )
                mapped[runtime] = key
            missing = runtime_keys - set(mapped)
            if missing:
                raise ValueError(
                    f"Missing Kimi-VL checkpoint tensors: {sorted(missing)}"
                )
        return PreTrainedModel._load_pretrained_model(
            model, state_dict, checkpoint_files, load_config, expected_keys
        )

    def save_pretrained(self, *args, save_original_format=False, **kwargs):
        if save_original_format:
            state_dict = kwargs.pop("state_dict", None)
            if state_dict is None:
                state_dict = self.state_dict()
            kwargs["state_dict"] = {
                checkpoint_key_for_save(name): value
                for name, value in state_dict.items()
            }
        return super().save_pretrained(
            *args, save_original_format=False, **kwargs
        )


__all__ = ["KimiVLForConditionalGeneration"]
