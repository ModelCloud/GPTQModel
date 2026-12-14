# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""HunYuan-VL image transformer, patch merger and four-axis text decoder."""

from dataclasses import dataclass
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN

from ...runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPooling,
    GradientCheckpointingLayer,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    capture_outputs,
    merge_with_config_defaults,
)
from .._qwen2_multimodal import CompositeModel, ConditionalGeneration, MultimodalTextModel
from ..hunyuan_v1_dense import modeling_hunyuan_v1_dense as core
from ..qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
from .configuration_hunyuan_vl import HunYuanVLConfig, HunYuanVLTextConfig, HunYuanVLVisionConfig


@dataclass
class HunYuanVLModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


@dataclass
class HynYuanVLCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class HunYuanVLPreTrainedModel(core.HunYuanDenseV1PreTrainedModel):
    config_class = HunYuanVLConfig


class HunYuanVLRotaryEmbedding(Qwen2RotaryEmbedding):
    def forward(self, x, position_ids):
        cos, sin = super().forward(x, position_ids)
        sections = [2 * section for section in self.config.rope_parameters["mrope_section"]]

        def select(v):
            return torch.cat([part[i % 4] for i, part in enumerate(v.split(sections, -1))], -1)

        return select(cos), select(sin)


class HunYuanVLRMSNorm(core.HunYuanDenseV1RMSNorm):
    pass


class HunYuanVLMLP(core.HunYuanDenseV1MLP):
    pass


class HunYuanVLDenseV1Attention(core.HunYuanDenseV1Attention):
    norm_class = HunYuanVLRMSNorm


class HunYuanVLDenseV1DecoderLayer(core.HunYuanDenseV1DecoderLayer):
    attention_class = HunYuanVLDenseV1Attention
    mlp_class = HunYuanVLMLP
    norm_class = HunYuanVLRMSNorm

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.self_attn.layer_type = "full_attention"


class HunYuanVLTextModel(MultimodalTextModel, HunYuanVLPreTrainedModel):
    config_class = HunYuanVLTextConfig
    layer_class = HunYuanVLDenseV1DecoderLayer
    rotary_class = HunYuanVLRotaryEmbedding
    norm_class = HunYuanVLRMSNorm
    rotary_axes = 4
    _can_record_outputs = {"hidden_states": HunYuanVLDenseV1DecoderLayer, "attentions": core.HunYuanDenseV1Attention}


class HunYuanVLVisionPatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        p = config.patch_grid.patch_edge
        self.patch_embedding = nn.Conv2d(config.channels, config.hidden_size, p, stride=p)
        # The position table covers the largest image the tower accepts, not the
        # (possibly larger) patch budget: 2048 / 16 -> 128 x 128 + 1. Checkpoints
        # ship this geometry even when max_vit_seq_len is 65536.
        num_positions = (config.max_image_size // p) ** 2 + 1
        self.position_embedding = nn.Embedding(num_positions, config.hidden_size)

    def forward(self, pixel_values, grid_thw):
        layer = self.patch_embedding
        x = layer(pixel_values.reshape(-1, layer.in_channels, *layer.kernel_size).to(layer.weight.dtype)).flatten(1)
        side = isqrt(self.position_embedding.num_embeddings - 1)
        table = self.position_embedding.weight[1:].T.reshape(1, -1, side, side)
        pos = []
        for frames, h, w in grid_thw.tolist():
            resized = F.interpolate(table.float(), (h, w), mode=self.config.interpolate_mode, align_corners=False)
            pos.append(resized.flatten(2)[0].T.repeat(frames, 1))
        return (x + torch.cat(pos).to(x)).unsqueeze(0)


class HunYuanVLVisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.hidden_size // config.attention_heads
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = False
        width = config.hidden_size
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, self.head_dim * config.key_value_heads)
        self.v = nn.Linear(width, self.head_dim * config.key_value_heads)
        self.out = nn.Linear(width, width)

    def forward(self, hidden_states, cu_seqlens, **kwargs):
        b, n, _ = hidden_states.shape
        q, k, v = [
            layer(hidden_states).reshape(b, n, -1, self.head_dim).transpose(1, 2)
            for layer in (self.q, self.k, self.v)
        ]
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, core.eager_attention_forward
        )
        sizes = cu_seqlens.diff().tolist()
        outputs = [
            attention(self, *group, None, scaling=self.scaling, is_causal=False)[0]
            for group in zip(*(t.split(sizes, dim=2) for t in (q, k, v)))
        ]
        return self.out(torch.cat(outputs, 1).reshape_as(hidden_states)), None


class HunYuanVLVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation_fn = ACT2FN[config.hidden_act]
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x):
        return self.down(self.activation_fn(self.up(x)))


class HunYuanVLVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = HunYuanVLVisionAttention(config)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = HunYuanVLVisionMLP(config)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        attn, _ = self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        x = hidden_states + attn
        return x + self.mlp(self.post_attention_layernorm(x))


class HunYuanVLVisionPatchMerger(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        out = config.text_hidden_size
        merge = config.patch_grid.merge_edge
        self.proj_conv = nn.Conv2d(d, 2 * d, merge, stride=merge)
        self.proj_act = ACT2FN[config.hidden_act]
        self.proj_out = nn.Conv2d(2 * d, 4 * d, 1)
        self.mlp = nn.Linear(4 * d, out)
        self.before_rms = HunYuanVLRMSNorm(d, config.rms_norm_eps)
        self.after_rms = HunYuanVLRMSNorm(out, config.rms_norm_eps)
        self.image_newline = nn.Parameter(torch.randn(4 * d) * 0.02)
        self.image_begin = nn.Parameter(torch.randn(out) * 0.02)
        self.image_end = nn.Parameter(torch.randn(out) * 0.02)
        self.image_sep = nn.Parameter(torch.randn(out) * 0.02)

    def forward(self, hidden_states, size):
        x = self.before_rms(hidden_states).transpose(1, 2).reshape(1, -1, *size)
        x = self.proj_out(self.proj_act(self.proj_conv(x))).permute(0, 2, 3, 1)
        x = torch.cat((x, self.image_newline.expand(1, x.size(1), 1, -1)), dim=2).flatten(1, 2)
        x = torch.cat((self.image_begin.view(1, 1, -1), self.mlp(x), self.image_end.view(1, 1, -1)), dim=1)
        return self.after_rms(x)


class HunYuanVLVisionTransformer(HunYuanVLPreTrainedModel):
    config_class = HunYuanVLVisionConfig
    _can_record_outputs = {"hidden_states": HunYuanVLVisionBlock, "attentions": HunYuanVLVisionAttention}

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = HunYuanVLVisionPatchEmbed(config)
        self.layers = nn.ModuleList(HunYuanVLVisionBlock(config) for _ in range(config.layers_hidden))
        self.patch_merger = HunYuanVLVisionPatchMerger(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, pixel_values, grid_thw, **kwargs):
        x = self.embeddings(pixel_values, grid_thw)
        sizes = (grid_thw[:, 1] * grid_thw[:, 2]).repeat_interleave(grid_thw[:, 0])
        cu = F.pad(sizes.cumsum(0, dtype=torch.int32), (1, 0))
        for layer in self.layers:
            x = layer(x, cu_seqlens=cu, **kwargs)
        grids = grid_thw[:, 1:].repeat_interleave(grid_thw[:, 0], dim=0).tolist()
        images = [self.patch_merger(part, size=size) for part, size in zip(x.split(sizes.tolist(), 1), grids)]
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=torch.cat(images, 1))


class HunYuanVLModel(CompositeModel, HunYuanVLPreTrainedModel):
    config_class = HunYuanVLConfig
    output_class = HunYuanVLModelOutputWithPast

    def __init__(self, config):
        HunYuanVLPreTrainedModel.__init__(self, config)
        self.language_model = HunYuanVLTextModel._from_config(config.text_config)
        self.vision_tower = HunYuanVLVisionTransformer._from_config(config.vision_config)
        self.rope_deltas = None
        self.post_init()

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features=None, **kwargs):
        mask = (
            input_ids == self.config.image_token_id
            if input_ids is not None
            else (inputs_embeds == self.get_input_embeddings().weight[self.config.image_token_id]).all(-1)
        )
        return mask.unsqueeze(-1), None

    def _features(self, pixels, grid, **kwargs):
        output = self.vision_tower(pixels, grid, return_dict=True)
        merge = self.config.vision_config.patch_grid.merge_edge
        t, h, w = grid.unbind(-1)
        sizes = t * ((h // merge) * (w // merge + 1) + 2)
        output.pooler_output = output.pooler_output[0].split(sizes.tolist())
        return output

    def get_rope_index(
        self,
        input_ids,
        mm_token_type_ids,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        *args,
        **kwargs,
    ):
        positions = torch.arange(input_ids.size(1), device=input_ids.device).expand(4, *input_ids.shape).clone()
        grids = enumerate([] if image_grid_thw is None else image_grid_thw.tolist())
        merge = self.config.vision_config.patch_grid.merge_edge
        for batch, types in enumerate(mm_token_type_ids):
            indices = types.bool().nonzero().flatten()
            while indices.numel():
                image_index, (frames, h, w) = next(grids)
                h, w = h // merge, w // merge
                span = frames * (h * (w + 1) + 2)
                for start in range(0, span, h * (w + 1) + 2):
                    interior = indices[start + 1 : start + 1 + h * (w + 1)]
                    coord = torch.arange(interior.numel(), device=input_ids.device)
                    positions[1, batch, interior] = coord % (w + 1)
                    positions[2, batch, interior] = coord // (w + 1)
                    positions[3, batch, interior] = image_index
                indices = indices[span:]
        return positions, input_ids.new_zeros((input_ids.size(0), 1))

    def compute_3d_position_ids(
        self, input_ids, inputs_embeds, image_grid_thw, video_grid_thw, attention_mask, cache, mm_token_type_ids, *args
    ):
        if image_grid_thw is not None and mm_token_type_ids is not None:
            pos, self.rope_deltas = self.get_rope_index(
                input_ids, mm_token_type_ids, image_grid_thw, attention_mask=attention_mask
            )
            return pos
        return None


class HunYuanVLForConditionalGeneration(ConditionalGeneration, HunYuanVLPreTrainedModel):
    config_class = HunYuanVLConfig
    composite_class = HunYuanVLModel
    output_class = HynYuanVLCausalLMOutputWithPast

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        if model_kwargs.get("image_grid_thw") is not None and model_kwargs.get("mm_token_type_ids") is not None:
            return self.model.get_rope_index(
                inputs_tensor,
                model_kwargs["mm_token_type_ids"],
                model_kwargs["image_grid_thw"],
                attention_mask=model_kwargs.get("attention_mask"),
            )[0]
        return super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)


__all__ = [
    "HunYuanVLPreTrainedModel",
    "HunYuanVLModel",
    "HunYuanVLTextModel",
    "HunYuanVLVisionTransformer",
    "HunYuanVLForConditionalGeneration",
]
