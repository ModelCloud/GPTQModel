# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned Kimi-VL A3B-Instruct modeling, cache and multimodal wrapper."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel.weight_loader import safe_open
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.mla import deepseek_v3_topk
from gptqmodel_torch.model_nodes import describe_multimodal_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary_prefix, rotate_pairs
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.vision_patches import patch_windows

from ..model_entry import TypedModelBase
from ..rotary import RotaryEmbedding, VisionRotaryEmbedding, default_rotary_frequencies
from ..runtime import CausalLMOutputWithPast, DynamicCache, GenerationMixin
from ..runtime import initialization as init
from ..runtime.base import ModelBase
from .checkpoint import checkpoint_key_for_load, checkpoint_key_for_save, is_derived_rope_key
from .configuration_kimi_vl import KimiVLConfig


_VISION_NORM_EPS = 1e-5
_KV_A_NORM_EPS = 1e-6


class _TextRotaryEmbedding(RotaryEmbedding):
    output_dtype = torch.float32

    def compute_frequencies(self, device=None):
        return default_rotary_frequencies(
            self.config.latent_projection.rotary_dim,
            self.config.rope_parameters["rope_theta"],
            device=device,
        )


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
    if attention_mask is not None and attention_mask.ndim == 4:
        if attention_mask.size(-2) not in (1, length) or attention_mask.size(-1) != total:
            raise ValueError("4-D attention_mask must cover the current and cached tokens")
        if not attention_mask.is_floating_point():
            attention_mask = attention_mask.bool()
        return attention_mask.to(device)
    queries = torch.arange(length, device=device) + offset
    keys = torch.arange(total, device=device)
    causal = (keys.unsqueeze(0) <= queries.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
    if attention_mask is None:
        return causal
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


class _TextAttn(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_heads = config.attn_heads
        latent = config.latent_projection
        self.content_dim = latent.content_dim
        self.rotary_dim = latent.rotary_dim
        self.value_head_dim = latent.value_dim
        self.key_value_rank = latent.key_value_rank
        self.scale = 1.0 / math.sqrt(self.content_dim + self.rotary_dim)
        hidden = config.hidden_size

        self.q = nn.Linear(hidden, self.attn_heads * (self.content_dim + self.rotary_dim), bias=False)
        self.wkv_a = nn.Linear(
            hidden, self.key_value_rank + self.rotary_dim, bias=False
        )
        self.kv_a_layernorm = LlamaRMSNorm(self.key_value_rank, _KV_A_NORM_EPS)
        self.wkv_b = nn.Linear(
            self.key_value_rank,
            self.attn_heads * (self.content_dim + self.value_head_dim),
            bias=False,
        )
        self.out = nn.Linear(self.attn_heads * self.value_head_dim, hidden, bias=False)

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
        q = self.q(hidden).reshape(
            batch, length, self.attn_heads, self.content_dim + self.rotary_dim
        ).transpose(1, 2)
        q_content, q_rotary = q.split((self.content_dim, self.rotary_dim), dim=-1)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q_rotary = apply_rotary_prefix(q_rotary, cos, sin, input_interleaved=True)

        compressed = self.wkv_a(hidden)
        latent, k_rotary = compressed.split((self.key_value_rank, self.rotary_dim), dim=-1)
        latent = self.kv_a_layernorm(latent)
        kv = self.wkv_b(latent).reshape(
            batch, length, self.attn_heads, self.content_dim + self.value_head_dim
        ).transpose(1, 2)
        k_content, v = kv.split((self.content_dim, self.value_head_dim), dim=-1)
        k_rotary = apply_rotary_prefix(k_rotary.unsqueeze(1), cos, sin, input_interleaved=True)
        k_rotary = k_rotary.expand(batch, self.attn_heads, length, self.rotary_dim)

        k = torch.cat((k_content, k_rotary), dim=-1)
        q = torch.cat((q_content, q_rotary), dim=-1)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)

        if attention_mask is not None and attention_mask.is_floating_point():
            attention_mask = attention_mask.to(q)
        context = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            scale=self.scale,
        )
        context = context.transpose(1, 2).reshape(batch, length, self.attn_heads * self.value_head_dim)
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
        logits = logits.float()
        return deepseek_v3_topk(
            logits, self.router.e_score_correction_bias.to(logits),
            groups=1, keep=1, top_k=self.top_k,
            normalize=self.top_k > 1 and self.normalize_topk,
            scale=self.scale, stable=True,
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        tokens = hidden.reshape(-1, hidden.size(-1))
        logits = self.router_logits(tokens)
        weights, selected = self.route(logits)
        result = weights.new_zeros(tokens.shape)
        for expert_index, expert in enumerate(self.experts):
            mask = selected == expert_index
            rows = mask.any(dim=-1).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            expert_values = expert(tokens.index_select(0, rows))
            positions = (
                mask.index_select(0, rows).to(torch.long).argmax(dim=-1, keepdim=True)
            )
            expert_weights = weights.index_select(0, rows).gather(1, positions)
            result.index_add_(0, rows, expert_values.to(expert_weights) * expert_weights)
        result = result.to(tokens.dtype)
        if self.shared_experts is not None:
            result = result + self.shared_experts(tokens)
        return result.reshape_as(hidden)


class _TextLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = _TextAttn(config, layer_idx)
        self.post_attn_layernorm = LlamaRMSNorm(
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

    def forward(self, hidden, cos, sin, attention_mask=None, cache=None, **kwargs):
        visible = attention_mask.to(hidden.device) if attention_mask is not None else None
        hidden = hidden + self.self_attn(
            self.input_layernorm(hidden),
            cos,
            sin,
            visible,
            cache,
        )
        return hidden + self.mlp(self.post_attn_layernorm(hidden))


class _TextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size)
        self.rotary_embeddings = _TextRotaryEmbedding(config)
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
        cos, sin = self.rotary_embeddings(hidden, positions)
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


class _VisionAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        self.attn_heads = config.attn_heads
        self.head_dim = hidden // self.attn_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.fused_qkv = nn.Linear(hidden, 3 * hidden, bias=True)
        self.out = nn.Linear(hidden, hidden, bias=True)

    def forward(self, tokens, cos, sin):
        length = tokens.size(0)
        qkv = self.fused_qkv(tokens).reshape(length, 3, self.attn_heads, self.head_dim)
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
        context = context.transpose(0, 1).reshape(length, self.attn_heads * self.head_dim)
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
        self.self_attn = _VisionAttn(config)
        self.post_attn_layernorm = nn.LayerNorm(hidden, eps=_VISION_NORM_EPS)
        self.mlp = _VisionMLP(config)

    def forward(self, hidden, cos, sin):
        residual = hidden
        hidden = self.input_layernorm(hidden)
        hidden = residual + self.self_attn(hidden, cos, sin)
        residual = hidden
        hidden = self.post_attn_layernorm(hidden)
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
        head_dim = config.hidden_size // config.attn_heads
        self.rotary_embeddings = VisionRotaryEmbedding(head_dim // 2)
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

    def _rotary(self, grid, dtype):
        height, width = grid
        phases = self.rotary_embeddings(max(grid))
        column = phases[:width].unsqueeze(0).expand(height, -1, -1)
        row = phases[:height].unsqueeze(1).expand(-1, width, -1)
        phase = torch.stack((column, row), dim=-1).flatten(2).flatten(0, 1)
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
            cos, sin = self._rotary(grid, tokens.dtype)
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


class KimiVLForConditionalGeneration(TypedModelBase, GenerationMixin):
    """Kimi-VL A3B-Instruct multimodal causal language model."""
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_hws",))

    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    text_traits = PAGED_TEXT

    config_class = KimiVLConfig
    attn_features = SDPA
    _keys_to_ignore_on_load_unexpected = [r"rotary_emb\.inv_freq"]

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = _VisionTower(config.vision_config)
        self.modality_projector = _Projector(
            config.vision_config, config.text_config.hidden_size
        )
        self.language_model = _LanguageModel(config.text_config)
        self.post_init()
        describe_multimodal_model(
            self, tower_paths={"language_model.model": "text", "vision_tower.encoder": "vision"}
        )

    def _init_weights(self, module):
        if isinstance(module, _TextRotaryEmbedding):
            module.reset_frequencies()
            return
        if isinstance(module, _Router):
            if module.weight is not None:
                init.normal_(module.weight, mean=0.0, std=0.02)
            if module.e_score_correction_bias is not None:
                init.zeros_(module.e_score_correction_bias)
            return
        if isinstance(module, _PositionEmbedding):
            init.normal_(module.weight, mean=0.0, std=0.02)
            return
        super()._init_weights(module)

    def get_input_embeddings(self):
        return self.language_model.model.token_embedding

    def set_input_embeddings(self, value):
        text = self.language_model.model
        text.token_embedding = inherit_module_node(text.token_embedding, value)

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
        merge_height, merge_width = self.modality_projector.kernel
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
            self.modality_projector(tokens, grid) for tokens, grid in outputs
        ]
        return torch.cat(features, dim=0)

    def _loss(self, logits, labels, attention_mask):
        shifted_logits = logits[:, :-1]
        shifted_labels = labels[:, 1:]
        ignore_index = self.config.ignore_index
        # A 4-D mask controls attention edges. Only a 2-D padding mask
        # supplies token validity in addition to the labels' ignore index.
        valid = shifted_labels.ne(ignore_index)
        if attention_mask is not None and attention_mask.ndim == 2:
            padding = attention_mask[:, -labels.size(1):].to(device=labels.device, dtype=torch.bool)
            valid = valid & padding[:, 1:]
        if not valid.any():
            return shifted_logits[valid].sum()
        return F.cross_entropy(shifted_logits[valid], shifted_labels[valid], ignore_index=ignore_index)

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
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        lm_head = self.language_model.lm_head
        if labels is None:
            logits = lm_head(hidden[:, indices, :])
            loss = None
        else:
            full_logits = lm_head(hidden)
            logits = full_logits[:, indices, :]
            loss = self._loss(full_logits, labels, attention_mask)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=cache)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        prepared = super().prepare_inputs_for_generation(input_ids, **kwargs)
        cache = prepared.get("cache")
        if cache is not None and cache.get_seq_length() > 0:
            prepared.pop("pixel_values", None)
            prepared.pop("image_grid_hws", None)
        return prepared

    def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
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
            runtime_keys = set(self.state_dict().keys())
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
        return ModelBase._load_checkpoint_weights(
            self, state_dict, checkpoint_files, load_config
        )

    def save(self, *args, save_original_format=False, **kwargs):
        if save_original_format:
            state_dict = kwargs.pop("state_dict", None)
            if state_dict is None:
                state_dict = self.state_dict()
            kwargs["state_dict"] = {
                checkpoint_key_for_save(name): value
                for name, value in state_dict.items()
            }
        return super().save(
            *args, save_original_format=False, **kwargs
        )


__all__ = ["KimiVLForConditionalGeneration"]
