# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned dots.ocr vision tower and causal language model."""

from __future__ import annotations

from bisect import bisect_left
from itertools import accumulate

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE, FLASH, SDPA
from gptqmodel_torch.attention import eager_attn
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.auto import NativeModelBase
from ..native.qwen2.modeling_qwen2 import (
    Qwen2Model,
    Qwen2ModelBase,
    Qwen2RMSNorm,
    rotate_half,
)
from ..rotary import VisionRotaryEmbedding
from ..runtime import (
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    GenerationMixin,
    GradientCheckpointingLayer,
    can_return_tuple,
    get_vision_position_ids,
    slice_logits_to_keep,
)
from ..runtime import (
    initialization as init,
)
from .configuration import DotsOCRConfig, DotsVisionConfig


class DotsVisionPatchEmbedding(nn.Module):
    def __init__(self, config: DotsVisionConfig):
        super().__init__()
        self.config = config
        self.proj = nn.Conv2d(
            config.channels,
            config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=True,
        )
        self.norm = Qwen2RMSNorm(config.embed_dim, config.rms_norm_eps)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        config = self.config
        patches = pixel_values.to(dtype=self.proj.weight.dtype)
        if patches.ndim == 2:
            patches = patches.reshape(
                patches.shape[0], config.channels, config.patch_size, config.patch_size
            )
        elif patches.ndim != 4:
            raise ValueError("pixel_values must be flattened patches or channel-first patch tensors")
        hidden = self.proj(patches).flatten(1)
        return self.norm(hidden)


class DotsVisionAttn(nn.Module):
    def __init__(self, config: DotsVisionConfig):
        super().__init__()
        self.config = config
        self.attn_heads = config.attn_heads
        self.head_dim = config.embed_dim // self.attn_heads
        self.is_causal = False
        self.scaling = self.head_dim**-0.5
        self.fused_qkv = nn.Linear(
            config.embed_dim, config.embed_dim * 3, bias=config.use_bias
        )
        self.out = nn.Linear(config.embed_dim, config.embed_dim, bias=config.use_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lengths: list[int],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        total = hidden_states.shape[0]
        qkv = self.fused_qkv(hidden_states).reshape(
            total, 3, self.attn_heads, self.head_dim
        )
        q, k, v = qkv.unbind(dim=1)
        cos = cos.float().unsqueeze(-2)
        sin = sin.float().unsqueeze(-2)
        q = (q.float() * cos + rotate_half(q.float()) * sin).to(v.dtype)
        k = (k.float() * cos + rotate_half(k.float()) * sin).to(v.dtype)

        attend = self.config.attention_plan.kernel or eager_attn
        contexts = []
        for q_image, k_image, v_image in zip(q.split(lengths), k.split(lengths), v.split(lengths), strict=True):
            context, _ = attend(
                self,
                q_image.transpose(0, 1).unsqueeze(0),
                k_image.transpose(0, 1).unsqueeze(0),
                v_image.transpose(0, 1).unsqueeze(0),
                attention_mask=None,
                scaling=self.scaling,
            )
            contexts.append(context.squeeze(0))
        context = torch.cat(contexts, dim=0).reshape(total, -1)
        return self.out(context)


class DotsVisionMLP(nn.Module):
    def __init__(self, config: DotsVisionConfig):
        super().__init__()
        self.gate = nn.Linear(config.embed_dim, config.intermediate_size, bias=config.use_bias)
        self.up = nn.Linear(config.embed_dim, config.intermediate_size, bias=config.use_bias)
        self.down = nn.Linear(config.intermediate_size, config.embed_dim, bias=config.use_bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(hidden_states)) * self.up(hidden_states))


class DotsVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config: DotsVisionConfig):
        super().__init__()
        self.input_layernorm = Qwen2RMSNorm(config.embed_dim, config.rms_norm_eps)
        self.self_attn = DotsVisionAttn(config)
        self.post_attn_layernorm = Qwen2RMSNorm(config.embed_dim, config.rms_norm_eps)
        self.mlp = DotsVisionMLP(config)

    def forward(self, hidden_states, lengths, cos, sin):
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), lengths, cos, sin
        )
        return hidden_states + self.mlp(self.post_attn_layernorm(hidden_states))


class DotsVisionMerger(nn.Module):
    def __init__(self, config: DotsVisionConfig):
        super().__init__()
        merged_width = config.embed_dim * config.spatial_merge_size**2
        self.ln_q = nn.LayerNorm(config.embed_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(merged_width, merged_width, bias=True),
            nn.GELU(approximate="none"),
            nn.Linear(merged_width, config.hidden_size, bias=True),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = self.ln_q(hidden_states)
        merged = normalized.reshape(-1, self.mlp[0].in_features)
        return self.mlp(merged)


class DotsVisionTower(NativeModelBase):
    config_class = DotsVisionConfig
    base_model_prefix = "vision_tower"
    attn_features = SDPA
    no_split_modules = ["DotsVisionBlock"]
    _can_record_outputs = {}

    def __init__(self, config: DotsVisionConfig):
        super().__init__(config)
        self.patch_embedding = DotsVisionPatchEmbedding(config)
        self.layers = nn.ModuleList(
            DotsVisionBlock(config) for _ in range(config.layers_hidden)
        )
        self.final_layernorm = Qwen2RMSNorm(config.embed_dim, config.rms_norm_eps)
        self.merger = DotsVisionMerger(config)
        self.rotary_emb = VisionRotaryEmbedding(
            config.embed_dim // config.attn_heads // 2, theta=10000.0
        )
        self.spatial_merge_size = config.spatial_merge_size
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            std = self.config.initializer_range
            if module is self.merger.mlp[0] or module is self.merger.mlp[2]:
                std = self.config.init_merger_std
            init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm, Qwen2RMSNorm)):
            init.ones_(module.weight)
            if isinstance(module, nn.LayerNorm):
                init.zeros_(module.bias)

    def get_dtype(self):
        return self.patch_embedding.proj.weight.dtype

    def get_device(self):
        return self.patch_embedding.proj.weight.device

    def _validate_and_reshape(self, pixel_values, grid_thw):
        if grid_thw is None:
            raise ValueError("image_grid_thw is required when pixel_values are provided")
        pixel_values = torch.as_tensor(pixel_values)
        grid_thw = torch.as_tensor(grid_thw, device=pixel_values.device)
        if grid_thw.ndim != 2 or grid_thw.shape[-1] != 3 or grid_thw.shape[0] == 0:
            raise ValueError("image_grid_thw must be a nonempty [images, 3] tensor")
        if grid_thw.dtype == torch.bool or grid_thw.is_floating_point() or grid_thw.is_complex():
            raise ValueError("image_grid_thw must contain integers")
        grid_thw = grid_thw.to(dtype=torch.long)
        if bool((grid_thw <= 0).any()):
            raise ValueError("image_grid_thw entries must be positive")
        if bool((grid_thw[:, 0] != 1).any()):
            raise ValueError("dots_ocr supports still images only (T must be 1)")
        merge = self.config.spatial_merge_size
        if bool((grid_thw[:, 1] % merge != 0).any()) or bool((grid_thw[:, 2] % merge != 0).any()):
            raise ValueError("image grid height and width must be divisible by spatial_merge_size")
        if pixel_values.ndim not in (2, 4):
            raise ValueError("pixel_values must have 2 or 4 dimensions")
        expected = self.config.channels * self.config.patch_size**2
        if pixel_values.ndim == 2 and pixel_values.shape[-1] != expected:
            raise ValueError("flattened pixel_values width does not match the vision patch size")
        if pixel_values.ndim == 4 and tuple(pixel_values.shape[1:]) != (
            self.config.channels,
            self.config.patch_size,
            self.config.patch_size,
        ):
            raise ValueError("pixel_values patch shape does not match the vision config")
        patch_count = int((grid_thw[:, 1] * grid_thw[:, 2]).sum().item())
        if pixel_values.shape[0] != patch_count:
            raise ValueError("pixel_values patch count does not match image_grid_thw")
        return pixel_values, grid_thw

    def forward(
        self,
        pixel_values=None,
        image_grid_thw=None,
        *,
        hidden_states=None,
        grid_thw=None,
        **kwargs,
    ):
        pixels = pixel_values if pixel_values is not None else hidden_states
        grid = image_grid_thw if image_grid_thw is not None else grid_thw
        if pixels is None or grid is None:
            raise ValueError("dots_ocr vision requires pixel_values and image_grid_thw")
        pixels, grid = self._validate_and_reshape(pixels, grid)

        hidden = self.patch_embedding(pixels)
        positions = get_vision_position_ids(grid, self.config.spatial_merge_size)
        positions = positions.to(device=hidden.device)
        max_grid = int(
            torch.maximum(grid[:, 1], grid[:, 2]).max().item()
        )
        table = self.rotary_emb(max_grid).to(device=hidden.device, dtype=torch.float32)
        row_emb = table[positions[:, 0]]
        col_emb = table[positions[:, 1]]
        phase = torch.cat((row_emb, col_emb), dim=-1)
        phase = torch.cat((phase, phase), dim=-1)
        cos, sin = phase.cos(), phase.sin()

        lengths = (grid[:, 1] * grid[:, 2]).tolist()
        for block in self.layers:
            hidden = block(hidden, lengths, cos, sin)

        if self.config.post_norm:
            hidden = self.final_layernorm(hidden)
        merged = self.merger(hidden)
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden,
            pooler_output=merged,
        )


class DotsOCRTextModel(Qwen2Model):
    config_class = DotsOCRConfig


class DotsOCRForCausalLM(Qwen2ModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))

    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = DotsOCRConfig
    base_model_prefix = "model"
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    attn_features = Qwen2ModelBase.attn_features - FLASH - {FEATURE.ATTN_FLEX}
    no_split_modules = ["Qwen2DecoderLayer", "DotsVisionBlock"]
    _can_record_outputs = {}

    def __init__(self, config: DotsOCRConfig):
        super().__init__(config)
        self.model = DotsOCRTextModel(config)
        self.vision_tower = DotsVisionTower(config.vision_config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        from gptqmodel_torch.model_nodes import describe_multimodal_model

        describe_multimodal_model(
            self, tower_paths={"model": "text", "vision_tower": "vision"}
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def save(self, *args, **kwargs):
        kwargs.setdefault("save_original_format", False)
        return super().save(*args, **kwargs)

    def _expand_inputs_for_generation(self, expand_size=1, is_encoder_decoder=False, input_ids=None, **kwargs):
        if kwargs.get("pixel_values") is not None and input_ids is not None:
            # Generated image tokens are text during uncached replay.
            kwargs["image_slot_mask"] = input_ids.eq(self.config.image_token_id)
        if expand_size == 1 or kwargs.get("pixel_values") is None:
            return super()._expand_inputs_for_generation(expand_size, is_encoder_decoder, input_ids, **kwargs)

        pixel_values = kwargs.pop("pixel_values")
        grid = kwargs.pop("image_grid_thw", None)
        if kwargs.get("inputs_embeds") is not None:
            return super()._expand_inputs_for_generation(expand_size, is_encoder_decoder, input_ids, **kwargs)
        if input_ids is None or grid is None:
            raise ValueError("Image generation requires input_ids and image_grid_thw")
        pixel_values, grid = self.vision_tower._validate_and_reshape(pixel_values, grid)
        patch_offsets = list(accumulate(grid.prod(dim=-1).tolist(), initial=0))
        merge_area = self.config.vision_config.spatial_merge_size**2
        slots = kwargs["image_slot_mask"]
        slots_per_row = slots.sum(dim=-1).tolist()
        feature_count = patch_offsets[-1] // merge_area
        if sum(slots_per_row) > feature_count:
            # Select filled slots before repeating rows so surplus placeholders
            # cannot consume the next beam's features.
            ranks = slots.flatten().cumsum(0).view_as(slots)
            kwargs["image_slot_mask"] = slots & (ranks <= feature_count)

        # The processor packs whole images in text-row order. Repeat each row's
        # image group in the same order as the text rows are expanded.
        patch_start = image_start = 0
        expanded_pixels, expanded_grids = [], []
        for slot_count in slots_per_row:
            patch_end = min(patch_start + slot_count * merge_area, patch_offsets[-1])
            image_end = bisect_left(patch_offsets, patch_end, lo=image_start)
            if patch_offsets[image_end] != patch_end:
                raise ValueError("Each image must fit within its input row's image placeholders")
            expanded_pixels.extend([pixel_values[patch_start:patch_end]] * expand_size)
            expanded_grids.extend([grid[image_start:image_end]] * expand_size)
            patch_start, image_start = patch_end, image_end
        if patch_start != patch_offsets[-1]:
            raise ValueError("Image feature count exceeds image placeholder count")

        input_ids, kwargs = super()._expand_inputs_for_generation(expand_size, is_encoder_decoder, input_ids, **kwargs)
        kwargs["pixel_values"] = torch.cat(expanded_pixels)
        kwargs["image_grid_thw"] = torch.cat(expanded_grids)
        return input_ids, kwargs

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        pixels, grid = self.vision_tower._validate_and_reshape(
            pixel_values, image_grid_thw
        )
        output = self.vision_tower(
            pixel_values=pixels,
            image_grid_thw=grid,
            **kwargs,
        )
        sizes = (
            grid.prod(dim=-1)
            // self.config.vision_config.spatial_merge_size**2
        ).tolist()
        return output.pooler_output.split(sizes)

    def prepare_inputs_embeds(
        self,
        input_ids=None,
        inputs_embeds=None,
        pixel_values=None,
        image_grid_thw=None,
        image_slot_mask=None,
    ):
        if inputs_embeds is not None:
            return inputs_embeds
        if input_ids is None:
            raise ValueError("Supply input_ids or inputs_embeds")
        embeds = self.model.token_embedding(input_ids)
        if pixel_values is None:
            return embeds
        if image_grid_thw is None:
            raise ValueError("image_grid_thw is required when pixel_values are provided")
        if input_ids.numel() == 0:
            raise ValueError("empty input batch cannot accept image features")
        features = self.vision_tower(pixel_values=pixel_values, image_grid_thw=image_grid_thw).pooler_output
        features = features.to(device=embeds.device, dtype=embeds.dtype)
        mask = input_ids.eq(self.config.image_token_id)
        if image_slot_mask is not None:
            # Uncached decode appends tokens beyond the original prompt.
            mask = mask & F.pad(image_slot_mask, (0, input_ids.shape[1] - image_slot_mask.shape[1]))
        slot_count = int(mask.sum().item())
        if slot_count < features.shape[0]:
            raise ValueError(
                f"image feature count {features.shape[0]} exceeds image placeholder count {slot_count}"
            )
        flat_embeds = embeds.reshape(-1, embeds.shape[-1])
        positions = mask.reshape(-1).nonzero(as_tuple=False).flatten()[: features.shape[0]]
        flat_embeds[positions] = features
        return flat_embeds.reshape_as(embeds)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        pixel_values=None,
        image_grid_thw=None,
        logits_to_keep=0,
        image_slot_mask=None,
        **kwargs,
    ):
        embeds = self.prepare_inputs_embeds(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            image_slot_mask=image_slot_mask,
        )
        output = self.model(
            inputs_embeds=embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs)
            if labels is not None
            else None
        )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )


__all__ = [
    "DotsOCRForCausalLM",
    "DotsOCRTextModel",
    "DotsVisionAttn",
    "DotsVisionBlock",
    "DotsVisionMLP",
    "DotsVisionMerger",
    "DotsVisionPatchEmbedding",
    "DotsVisionTower",
]
