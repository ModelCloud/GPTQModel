# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Step3-VL-10B / Step Robotics vision, projector and multimodal decoder."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.llava import _ImageTokenDecoder
from gptqmodel_torch.model_nodes import describe_multimodal_model, inherit_module_node
from gptqmodel_torch.nn import rotate_adjacent_pairs
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.auto import NativeModelBase
from ..native.auto.checkpoint import canonical_checkpoint_load_config
from ..native.qwen3.modeling_qwen3 import Qwen3Model
from ..runtime import (
    CausalLMOutputWithPast,
    GenerationMixin,
    GradientCheckpointingLayer,
    can_return_tuple,
    load_checkpoint_weights,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .checkpoint import (
    checkpoint_mapping,
)
from .configuration_step_robotics import (
    StepRoboticsConfig,
    StepRoboticsVisionConfig,
)


def _vision_2d_rope(tensor: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    """Adjacent-pair 2D rotary: first half for columns, second half for rows."""

    head_dim = tensor.shape[-1]
    axis_dim = head_dim // 2
    if axis_dim % 2:
        raise ValueError("vision head dimension must be divisible by four")
    inv_freq = 1.0 / (
        10000.0
        ** (
            torch.arange(0, axis_dim, 2, device=tensor.device, dtype=torch.float32)
            / axis_dim
        )
    )
    rows = torch.arange(grid_h, device=tensor.device, dtype=torch.float32)
    columns = torch.arange(grid_w, device=tensor.device, dtype=torch.float32)
    rows = rows.view(-1, 1).expand(-1, grid_w).reshape(-1)
    columns = columns.view(1, -1).expand(grid_h, -1).reshape(-1)
    width_phase = (columns[:, None] * inv_freq[None, :]).repeat_interleave(2, dim=-1)
    height_phase = (rows[:, None] * inv_freq[None, :]).repeat_interleave(2, dim=-1)
    angles = torch.cat((width_phase, height_phase), dim=-1)
    cos = angles.cos().unsqueeze(0).unsqueeze(0)
    sin = angles.sin().unsqueeze(0).unsqueeze(0)
    values = tensor.float()
    return (values * cos + rotate_adjacent_pairs(values) * sin).to(tensor.dtype)


class StepRoboticsLayerScale(nn.Module):
    def __init__(self, width: int, init_value: float):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((width,), float(init_value)))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * self.gamma


class StepRoboticsVisionAttn(nn.Module):
    def __init__(self, config: StepRoboticsVisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.attn_heads = config.attn_heads
        self.head_dim = self.hidden_size // self.attn_heads
        self.scaling = self.head_dim**-0.5
        self.fused_qkv = nn.Linear(self.hidden_size, 3 * self.hidden_size, bias=True)
        self.out = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> torch.Tensor:
        batch, length, _ = hidden_states.shape
        q, k, v = self.fused_qkv(hidden_states).chunk(3, dim=-1)
        shape = (batch, length, self.attn_heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        q = _vision_2d_rope(q, grid_h, grid_w)
        k = _vision_2d_rope(k, grid_h, grid_w)
        outputs = []
        chunk = 128
        for start in range(0, length, chunk):
            end = min(start + chunk, length)
            scores = torch.matmul(q[:, :, start:end], k.transpose(-2, -1)) * self.scaling
            probabilities = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
            outputs.append(torch.matmul(probabilities, v))
        context = torch.cat(outputs, dim=2)
        context = context.transpose(1, 2).reshape(batch, length, self.hidden_size)
        return self.out(context)


class StepRoboticsVisionMLP(nn.Module):
    def __init__(self, config: StepRoboticsVisionConfig):
        super().__init__()
        hidden = int(config.hidden_size * config.mlp_ratio)
        self.up = nn.Linear(config.hidden_size, hidden, bias=True)
        self.down = nn.Linear(hidden, config.hidden_size, bias=True)

    @staticmethod
    def _quick_gelu(values: torch.Tensor) -> torch.Tensor:
        return values * torch.sigmoid(1.702 * values)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down(self._quick_gelu(self.up(hidden_states)))


class StepRoboticsVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config: StepRoboticsVisionConfig):
        super().__init__()
        self.config = config
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=1e-5)
        self.self_attn = StepRoboticsVisionAttn(config)
        self.layer_scale_1 = StepRoboticsLayerScale(
            config.hidden_size, config.ls_init_value
        )
        self.post_attn_layernorm = nn.LayerNorm(
            config.hidden_size, eps=1e-5
        )
        self.mlp = StepRoboticsVisionMLP(config)
        self.layer_scale_2 = StepRoboticsLayerScale(
            config.hidden_size, config.ls_init_value
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> torch.Tensor:
        attn = self.self_attn(
            self.input_layernorm(hidden_states), grid_h, grid_w
        )
        hidden_states = hidden_states + self.layer_scale_1(attn)
        return hidden_states + self.layer_scale_2(
            self.mlp(self.post_attn_layernorm(hidden_states))
        )


class StepRoboticsVisionModel(NativeModelBase):
    config_class = StepRoboticsVisionConfig
    no_split_modules = ["StepRoboticsVisionBlock"]

    def __init__(self, config: StepRoboticsVisionConfig):
        super().__init__(config)
        if config.hidden_act != "quick_gelu":
            raise ValueError(
                f"Unsupported Step3-VL vision activation {config.hidden_act!r}"
            )
        self.hidden_size = config.hidden_size
        self.num_channels = config.num_channels
        self.patch_size = config.patch_size
        self.position_embedding_grid_size = config.image_size // config.patch_size
        self.patch_embedding = nn.Conv2d(
            config.num_channels,
            config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        self.position_embedding = nn.Parameter(
            torch.empty(
                self.position_embedding_grid_size**2,
                config.hidden_size,
            )
        )
        self.patch_layernorm = nn.LayerNorm(config.hidden_size, eps=1e-5)
        self.layers = nn.ModuleList(
            StepRoboticsVisionBlock(config) for _ in range(config.layers_hidden)
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(
                config.hidden_size,
                config.hidden_size * 2,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=True,
            ),
            nn.Conv2d(
                config.hidden_size * 2,
                config.hidden_size * 4,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=True,
            ),
        )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, StepRoboticsVisionModel):
            init.normal_(module.position_embedding, std=module.hidden_size**-0.5)
        elif isinstance(module, StepRoboticsLayerScale):
            init.constant_(module.gamma, self.config.ls_init_value)
        else:
            super()._init_weights(module)

    def _sample_position_embedding(
        self, grid_h: int, grid_w: int
    ) -> torch.Tensor:
        base = self.position_embedding_grid_size
        if grid_h == base and grid_w == base:
            return self.position_embedding.reshape(1, -1, self.hidden_size)
        positions = self.position_embedding.reshape(
            1, base, base, self.hidden_size
        ).permute(0, 3, 1, 2)
        positions = F.interpolate(
            positions.float(),
            size=(grid_h, grid_w),
            mode="bilinear",
            align_corners=False,
        ).to(self.position_embedding.dtype)
        return positions.permute(0, 2, 3, 1).reshape(
            1, grid_h * grid_w, self.hidden_size
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.ndim != 4:
            raise ValueError(
                "Step3-VL vision input must have shape [batch, 3, height, width]"
            )
        batch, channels, height, width = pixel_values.shape
        if channels != self.num_channels:
            raise ValueError(
                "Step3-VL vision expects "
                f"{self.num_channels} input channels, got {channels}"
            )
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                "Step3-VL image height and width must be divisible by patch_size"
            )
        grid_h = height // self.patch_size
        grid_w = width // self.patch_size
        hidden_states = self.patch_embedding(pixel_values)
        hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(
            batch, grid_h * grid_w, self.hidden_size
        )
        positions = self._sample_position_embedding(grid_h, grid_w)
        hidden_states = hidden_states + positions.to(
            device=hidden_states.device, dtype=hidden_states.dtype
        )
        hidden_states = self.patch_layernorm(hidden_states)
        for layer in self.layers:
            hidden_states = layer(hidden_states, grid_h, grid_w)
        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch, self.hidden_size, grid_h, grid_w
        )
        hidden_states = self.downsample(hidden_states)
        return hidden_states.flatten(2).transpose(1, 2)


class Step3VLModel(nn.Module):
    """Composite multimodal backbone: text decoder, vision tower, projector."""

    def __init__(self, config: StepRoboticsConfig):
        super().__init__()
        self.language_model = Qwen3Model(config.text_config)
        self.vision_model = StepRoboticsVisionModel(config.vision_config)
        self.modality_projector = nn.Linear(
            config.vision_config.hidden_size * 4,
            config.text_config.hidden_size,
            bias=config.projector_bias,
        )


class _StepRoboticsCheckpointLoad:
    def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
        selected = replace(
            load_config,
            weight_mapping=[
                *checkpoint_mapping(),
                *(load_config.weight_mapping or ()),
            ],
        )
        selected = canonical_checkpoint_load_config(
            self, state_dict, checkpoint_files, selected
        )
        return load_checkpoint_weights(
            self,
            state_dict,
            checkpoint_files,
            selected,
        )


class Step3VL10BForCausalLM(
    _StepRoboticsCheckpointLoad, NativeModelBase, GenerationMixin
):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = StepRoboticsConfig
    _tied_weights_keys = {}
    no_split_modules = ["Qwen3DecoderLayer", "StepRoboticsVisionBlock"]

    def __init__(self, config: StepRoboticsConfig):
        super().__init__(config)
        self.model = Step3VLModel(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab,
            bias=False,
        )
        describe_multimodal_model(
            self,
            tower_paths={
                "model.language_model": "text",
                "model.vision_model": "vision",
            },
        )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            init.normal_(
                module.weight, std=self.config.text_config.initializer_range
            )
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            init.normal_(
                module.weight, std=self.config.text_config.initializer_range
            )
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def get_input_embeddings(self):
        return self.model.language_model.token_embedding

    def set_input_embeddings(self, value):
        self.model.language_model.token_embedding = inherit_module_node(
            self.model.language_model.token_embedding, value
        )

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = inherit_module_node(self.lm_head, value)

    def save(self, *args, **kwargs):
        kwargs["save_original_format"] = False
        return super().save(*args, **kwargs)

    def _visual_features(
        self,
        pixel_values: torch.Tensor | None,
        patch_pixel_values: torch.Tensor | None,
        num_patches: torch.Tensor | None,
        slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vision_dtype = self.model.vision_model.patch_embedding.weight.dtype

        def project(values: torch.Tensor) -> torch.Tensor:
            features = self.model.vision_model(values.to(dtype=vision_dtype))
            return self.model.modality_projector(features)

        global_features = None
        crop_features = None
        if pixel_values is not None:
            global_features = project(pixel_values)
        if patch_pixel_values is not None:
            crop_features = project(patch_pixel_values)

        image_count = (
            global_features.shape[0]
            if global_features is not None
            else (
                int(num_patches.shape[0])
                if num_patches is not None
                else 0
            )
        )
        if num_patches is None:
            if crop_features is not None:
                raise ValueError(
                    "num_patches is required when patch_pixel_values are supplied"
                )
            patch_counts = [0] * image_count
        else:
            patch_counts = [int(value) for value in num_patches.reshape(-1).tolist()]
            if len(patch_counts) != image_count:
                raise ValueError(
                    "num_patches must contain one entry per global image: "
                    f"{len(patch_counts)} != {image_count}"
                )
            if any(count < 0 for count in patch_counts):
                raise ValueError("num_patches entries must be non-negative")

        total_crops = sum(patch_counts)
        if crop_features is None:
            if total_crops:
                raise ValueError(
                    "num_patches requests crop features but patch_pixel_values "
                    "was not supplied"
                )
            crop_features = None
        elif crop_features.shape[0] != total_crops:
            raise ValueError(
                "patch_pixel_values batch does not match num_patches: "
                f"{crop_features.shape[0]} != {total_crops}"
            )

        if slots is not None and slots.size(0) > 1:
            overview = global_features.size(1) if global_features is not None else 0
            crop = crop_features.size(1) if crop_features is not None else 0
            _ImageTokenDecoder.validate_media_groups(
                slots, (overview + count * crop for count in patch_counts),
                "Each prompt must contain complete image groups including crops",
            )
        parts: list[torch.Tensor] = []
        offset = 0
        for index, count in enumerate(patch_counts):
            if crop_features is not None and count:
                parts.append(crop_features[offset : offset + count].reshape(-1, crop_features.shape[-1]))
                offset += count
            if global_features is not None:
                parts.append(global_features[index])
        if not parts:
            raise ValueError("No visual features were produced")
        return torch.cat(parts, dim=0)

    def _expand_inputs_for_generation(
        self, expand_size=1, is_encoder_decoder=False, input_ids=None, **model_kwargs
    ):
        if expand_size == 1 or (
            model_kwargs.get("pixel_values") is None
            and model_kwargs.get("patch_pixel_values") is None
        ):
            return super()._expand_inputs_for_generation(
                expand_size, is_encoder_decoder, input_ids, **model_kwargs
            )
        if input_ids.shape[0] != 1:
            raise ValueError("Step3-VL can expand only a single multimodal prompt during generation")

        # The first axis indexes images or crops. Repeat the complete media
        # sequence for each copy of the prompt, keeping crop groups together.
        media = {
            name: model_kwargs.pop(name)
            for name in ("pixel_values", "patch_pixel_values", "num_patches", "patch_newline_mask")
            if model_kwargs.get(name) is not None
        }
        input_ids, model_kwargs = super()._expand_inputs_for_generation(
            expand_size, is_encoder_decoder, input_ids, **model_kwargs
        )
        for name, values in media.items():
            model_kwargs[name] = torch.cat([values] * expand_size, dim=0)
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
        result = super().prepare_inputs_for_generation(
            input_ids,
            next_sequence_length=next_sequence_length,
            cache=cache,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )
        result.pop("patch_newline_mask", None)
        cache = result.get("cache")
        if cache is not None and cache.get_seq_length():
            for key in ("pixel_values", "patch_pixel_values", "num_patches"):
                result.pop(key, None)
        return result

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
        patch_pixel_values=None,
        num_patches=None,
        patch_newline_mask=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError(
                "Supply exactly one of input_ids and inputs_embeds."
            )
        embeddings = (
            self.model.language_model.token_embedding(input_ids)
            if inputs_embeds is None
            else inputs_embeds
        )
        if (
            inputs_embeds is None
            and (pixel_values is not None or patch_pixel_values is not None)
        ):
            slots = input_ids.eq(self.config.image_token_id)
            features = self._visual_features(pixel_values, patch_pixel_values, num_patches, slots)
            feature_count = int(features.shape[0])
            slot_count = int(slots.sum().item())
            if slot_count != feature_count:
                raise ValueError(
                    "image token count does not match projected visual "
                    f"features: {slot_count} != {feature_count}"
                )
            embeddings = embeddings.masked_scatter(
                slots.unsqueeze(-1),
                features.to(device=embeddings.device, dtype=embeddings.dtype),
            )
        output = self.model.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=embeddings,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(
            slice_logits_to_keep(output.last_hidden_state, logits_to_keep)
        )
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab,
                **kwargs,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )


StepVLForConditionalGeneration = Step3VL10BForCausalLM


__all__ = [
    "Step3VL10BForCausalLM",
    "Step3VLModel",
    "StepRoboticsLayerScale",
    "StepRoboticsVisionAttn",
    "StepRoboticsVisionBlock",
    "StepRoboticsVisionMLP",
    "StepRoboticsVisionModel",
    "StepVLForConditionalGeneration",
]
