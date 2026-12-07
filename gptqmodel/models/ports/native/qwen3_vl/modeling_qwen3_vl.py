# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL interleaved rotary decoder and multi-depth vision encoder."""

from dataclasses import dataclass
from math import isqrt

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs
from transformers.vision_utils import (
    get_vision_attention_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from .._qwen2_multimodal import CompositeModel, ConditionalGeneration, MultimodalTextModel
from .._qwen2_vision import AxialRotaryEmbedding, VisionAttention, VisionBlock, apply_rotary_pos_emb_vision
from ..qwen2.modeling_qwen2 import Qwen2PreTrainedModel, Qwen2RotaryEmbedding
from ..qwen3.modeling_qwen3 import Qwen3Attention, Qwen3DecoderLayer, Qwen3MLP, Qwen3RMSNorm
from .configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig


@dataclass
class BaseModelOutputWithDeepstackFeatures(BaseModelOutputWithPooling):
    deepstack_features: list[torch.Tensor] | None = None


class Qwen3VLPreTrainedModel(Qwen2PreTrainedModel):
    config_class = Qwen3VLConfig


class Qwen3VLTextRotaryEmbedding(Qwen2RotaryEmbedding):
    def forward(self, x, position_ids):
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        cos, sin = super().forward(x, position_ids)
        sections = self.config.rope_parameters.get("mrope_section", [24, 20, 20])
        width = self.inv_freq.numel()
        freq = torch.arange(width, device=position_ids.device)
        axis = torch.zeros_like(freq)
        for i in (1, 2):
            axis[i : 3 * sections[i] : 3] = i
        channel = torch.arange(width * 2, device=position_ids.device)
        return tuple(tensor.permute(1, 2, 0, 3)[..., axis.repeat(2), channel] for tensor in (cos, sin))


class Qwen3VLTextAttention(Qwen3Attention):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.scaling = self.head_dim**-0.5
        self.layer_type = "full_attention"
        self.sliding_window = None
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        query_width = self.head_dim * config.num_attention_heads
        key_width = self.head_dim * config.num_key_value_heads
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, key_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, key_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, config.rms_norm_eps)


class Qwen3VLTextDecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3VLTextAttention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps)


class Qwen3VLTextModel(MultimodalTextModel, Qwen3VLPreTrainedModel):
    config_class = Qwen3VLTextConfig
    layer_class = Qwen3VLTextDecoderLayer
    rotary_class = Qwen3VLTextRotaryEmbedding
    _can_record_outputs = {"hidden_states": Qwen3VLTextDecoderLayer, "attentions": Qwen3VLTextAttention}


class Qwen3VLVisionAttention(VisionAttention):
    def __init__(self, config):
        super().__init__(config, config.hidden_size)


class Qwen3VLVisionRotaryEmbedding(AxialRotaryEmbedding):
    pass


class Qwen3VLVisionPatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        kernel = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.in_channels, config.hidden_size, kernel_size=kernel, stride=kernel)

    def forward(self, hidden_states):
        shape = (-1, self.proj.in_channels, *self.proj.kernel_size)
        return self.proj(hidden_states.reshape(shape).to(self.proj.weight.dtype)).flatten(1)


class Qwen3VLVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class Qwen3VLVisionBlock(VisionBlock):
    attention_class = Qwen3VLVisionAttention
    mlp_class = Qwen3VLVisionMLP

    def __init__(self, config, attn_implementation="sdpa"):
        nn.Module.__init__(self)
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = self.attention_class(config)
        self.mlp = self.mlp_class(config)


class Qwen3VLVisionPatchMerger(nn.Module):
    def __init__(self, config, use_postshuffle_norm=False):
        super().__init__()
        merged = config.hidden_size * config.spatial_merge_size**2
        self.norm = nn.LayerNorm(merged if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(merged, merged)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(merged, config.out_hidden_size)

    def forward(self, x):
        x = self.norm(x.reshape(-1, self.norm.normalized_shape[0]))
        return self.linear_fc2(self.act_fn(self.linear_fc1(x.reshape(-1, self.linear_fc1.in_features))))


class Qwen3VLVisionModel(Qwen3VLPreTrainedModel):
    vision_output_class = BaseModelOutputWithDeepstackFeatures
    patch_class = Qwen3VLVisionPatchEmbed
    rotary_class = Qwen3VLVisionRotaryEmbedding
    merger_class = Qwen3VLVisionPatchMerger
    has_deepstack = True
    deepstack_name = "deepstack_merger_list"
    block_class = Qwen3VLVisionBlock
    config_class = Qwen3VLVisionConfig
    input_modalities = ("image", "video")
    _can_record_outputs = {"hidden_states": Qwen3VLVisionBlock, "attentions": Qwen3VLVisionAttention}

    def __init__(self, config):
        super().__init__(config)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = self.patch_class(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.rotary_emb = self.rotary_class(config)
        self.blocks = nn.ModuleList(self.block_class(config) for _ in range(config.depth))
        self.merger = self.merger_class(config)
        self.deepstack_visual_indexes = getattr(config, "deepstack_visual_indexes", ())
        if self.has_deepstack:
            mergers = nn.ModuleList(self.merger_class(config, True) for _ in self.deepstack_visual_indexes)
            self.add_module(self.deepstack_name, mergers)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, hidden_states, grid_thw, **kwargs):
        x = self.patch_embed(hidden_states)
        indices, weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            isqrt(self.pos_embed.num_embeddings),
            align_corners=True,
            spatial_merge_size=self.spatial_merge_size,
            kwargs=kwargs,
        )
        x = x + (self.pos_embed(indices) * weights.unsqueeze(-1)).sum(1).to(x.dtype)
        positions = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        rotary = self.rotary_emb(x, positions)
        lengths, maximum = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)
        deepstack = []
        for index, block in enumerate(self.blocks):
            x = block(x, cu_seqlens=lengths, position_embeddings=rotary, max_seqlen=maximum, **kwargs)
            if index in self.deepstack_visual_indexes:
                merge = self.get_submodule(self.deepstack_name)[self.deepstack_visual_indexes.index(index)]
                deepstack.append(merge(x))
        features = (
            {"deepstack_features": deepstack}
            if self.vision_output_class is BaseModelOutputWithDeepstackFeatures
            else {}
        )
        return self.vision_output_class(last_hidden_state=x, pooler_output=self.merger(x), **features)


class Qwen3VLModel(CompositeModel, Qwen3VLPreTrainedModel):
    config_class = Qwen3VLConfig
    vision_class = Qwen3VLVisionModel
    text_class = Qwen3VLTextModel

    def get_rope_index(
        self,
        input_ids,
        mm_token_type_ids,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        second_per_grid_ts=None,
        **kwargs,
    ):
        # Each video frame follows its own timestamp in the text sequence.
        if video_grid_thw is not None:
            video_grid_thw = video_grid_thw.repeat_interleave(video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        return super().get_rope_index(input_ids, mm_token_type_ids, image_grid_thw, video_grid_thw, attention_mask)


class Qwen3VLForConditionalGeneration(ConditionalGeneration, Qwen3VLPreTrainedModel):
    config_class = Qwen3VLConfig
    composite_class = Qwen3VLModel


__all__ = [
    "Qwen3VLModel",
    "Qwen3VLForConditionalGeneration",
    "Qwen3VLPreTrainedModel",
    "Qwen3VLVisionModel",
    "Qwen3VLTextModel",
]
