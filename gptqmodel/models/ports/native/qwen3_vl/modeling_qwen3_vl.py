# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL interleaved rotary decoder and multi-depth vision encoder."""

from dataclasses import dataclass
from math import isqrt

import torch
from torch import nn
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs
from transformers.vision_utils import (
    get_vision_attention_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from gptqmodel_torch.qwen3_vl_ops import (
    Qwen3VLVisionMLP,
    Qwen3VLVisionPatchEmbed,
    Qwen3VLVisionPatchMerger,
    interleaved_multimodal_rotary,
    timestamped_video_grids,
)

from ...runtime import BaseModelOutputWithPooling
from .._qwen2_multimodal import CompositeModel, ConditionalGeneration, MultimodalTextModel
from .._qwen2_vision import AxialRotaryEmbedding, VisionAttention, VisionBlock
from ..decoder_rotary import default_rotary_frequencies
from ..qwen2.modeling_qwen2 import Qwen2PreTrainedModel, Qwen2RotaryEmbedding
from ..qwen3.modeling_qwen3 import Qwen3Attention, Qwen3DecoderLayer, Qwen3MLP, Qwen3RMSNorm
from .configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig


@dataclass
class BaseModelOutputWithDeepstackFeatures(BaseModelOutputWithPooling):
    deepstack_features: list[torch.Tensor] | None = None


class Qwen3VLPreTrainedModel(Qwen2PreTrainedModel):
    config_class = Qwen3VLConfig


class Qwen3VLTextRotaryEmbedding(Qwen2RotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config, **kwargs):
        return default_rotary_frequencies(config.attention_head_dim, config.rope_parameters["rope_theta"], kwargs.get("device"))

    def forward(self, x, position_ids):
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        cos, sin = super().forward(x, position_ids)
        sections = self.config.rope_parameters.get("mrope_section", [24, 20, 20])
        return tuple(interleaved_multimodal_rotary(table, sections) for table in (cos, sin))


class Qwen3VLTextAttention(Qwen3Attention):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.attention_head_dim
        self.scaling = self.head_dim**-0.5
        self.layer_type = "full_attention"
        self.sliding_window = None
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        query_width = self.head_dim * config.attention_heads
        key_width = self.head_dim * config.key_value_heads
        self.q = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k = nn.Linear(config.hidden_size, key_width, bias=config.attention_bias)
        self.v = nn.Linear(config.hidden_size, key_width, bias=config.attention_bias)
        self.out = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, config.rms_norm_eps)


class Qwen3VLTextDecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3VLTextAttention(config, layer_idx)
        self.mlp = type(self).build_mlp(config, layer_idx)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps)

    @classmethod
    def build_mlp(cls, config, layer_idx):
        return Qwen3MLP(config)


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


class Qwen3VLVisionBlock(VisionBlock):
    attention_class = Qwen3VLVisionAttention
    mlp_class = Qwen3VLVisionMLP

    def __init__(self, config, attn_implementation="sdpa"):
        nn.Module.__init__(self)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.self_attn = self.attention_class(config)
        self.mlp = self.mlp_class(config)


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
        self.pos_embed = nn.Embedding(config.position_embeddings, config.hidden_size)
        self.rotary_emb = self.rotary_class(config)
        self.blocks = nn.ModuleList(self.block_class(config) for _ in range(config.layers_hidden))
        self.merger = self.merger_class(config)
        if self.has_deepstack:
            self.deepstack_visual_indexes = config.deepstack_visual_indexes
            mergers = nn.ModuleList(self.merger_class(config, True) for _ in self.deepstack_visual_indexes)
            self.add_module(self.deepstack_name, mergers)
        else:
            self.deepstack_visual_indexes = ()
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
        video_grid_thw = timestamped_video_grids(video_grid_thw)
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
