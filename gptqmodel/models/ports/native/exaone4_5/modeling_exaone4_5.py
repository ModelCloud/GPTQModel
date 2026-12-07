# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""EXAONE 4.5 text/vision decoder with grouped-query attention over packed patches."""

import torch
from torch import nn
from transformers.generation import GenerationMixin
from gptqmodel_torch.activations import ACT2FN
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import is_flash_attention_requested
from .._qwen2_multimodal import CompositeModel, ConditionalGeneration
from .._qwen2_vision import AxialRotaryEmbedding, PackedVisionModel, VisionBlock, apply_rotary_pos_emb_vision
from ..exaone4.modeling_exaone4 import (
    Exaone4Model,
    Exaone4PreTrainedModel,
    Exaone4Attention,
    Exaone4DecoderLayer,
    Exaone4RMSNorm,
    apply_rotary_pos_emb,
    rotate_half,
    repeat_kv,
    eager_attention_forward,
)
from .configuration_exaone4_5 import Exaone4_5_Config, Exaone4_5_VisionConfig


class Exaone4_5_PatchEmbed(nn.Module):
    def __init__(self, patch_size=14, temporal_patch_size=2, in_channels=3, embed_dim=1152):
        super().__init__()
        size = (temporal_patch_size, patch_size, patch_size)
        self.proj = nn.Conv3d(in_channels, embed_dim, size, stride=size, bias=False)

    def forward(self, hidden_states):
        patches = hidden_states.reshape(-1, self.proj.in_channels, *self.proj.kernel_size)
        return self.proj(patches.to(self.proj.weight.dtype)).flatten(1)


class Exaone4_5_VisionRotaryEmbedding(AxialRotaryEmbedding):
    pass


class Exaone4_5_RMSNorm(Exaone4RMSNorm):
    pass


class Exaone4_5_PatchMerger(nn.Module):
    def __init__(self, dim, context_dim, spatial_merge_size=2):
        super().__init__()
        width = context_dim * spatial_merge_size**2
        self.ln_q = Exaone4_5_RMSNorm(context_dim, 1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, dim))

    def forward(self, x):
        return self.mlp(self.ln_q(x).reshape(-1, self.mlp[0].in_features))


class Exaone4_5_VisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = False
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.qkv = nn.Linear(config.hidden_size, self.head_dim * (self.num_heads + 2 * self.num_key_value_heads))

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
        qkv = self.qkv(hidden_states).reshape(len(hidden_states), -1, self.head_dim)
        q, k, v = qkv.split((self.num_heads, self.num_key_value_heads, self.num_key_value_heads), dim=1)
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        q, k, v = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        options = dict(scaling=self.scaling, is_causal=False, **kwargs)
        if is_flash_attention_requested(self.config):
            out, _ = attend(
                self,
                q,
                k,
                v,
                None,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                **options,
            )
        else:
            lengths = cu_seqlens.diff().tolist()
            out = torch.cat(
                [attend(self, *parts, None, **options)[0] for parts in zip(*(x.split(lengths, 2) for x in (q, k, v)))],
                dim=1,
            )
        return self.proj(out.reshape(len(hidden_states), -1))


class Exaone4_5_MLP(nn.Module):
    def __init__(self, config, bias=False):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Exaone4_5_VisionBlock(VisionBlock):
    def __init__(self, config, attn_implementation="sdpa"):
        nn.Module.__init__(self)
        self.norm1 = Exaone4_5_RMSNorm(config.hidden_size, 1e-6)
        self.norm2 = Exaone4_5_RMSNorm(config.hidden_size, 1e-6)
        self.attn = Exaone4_5_VisionAttention(config)
        self.mlp = Exaone4_5_MLP(config, bias=True)


class Exaone4_5_Attention(Exaone4Attention):
    pass


class Exaone4_5_DecoderLayer(Exaone4DecoderLayer):
    pass


class Exaone4_5_PreTrainedModel(Exaone4PreTrainedModel):
    config_class = Exaone4_5_Config
    input_modalities = ("image", "video", "text")
    _no_split_modules = ["Exaone4_5_VisionBlock", "Exaone4DecoderLayer"]


class Exaone4_5_VisionModel(PackedVisionModel, Exaone4_5_PreTrainedModel):
    config_class = Exaone4_5_VisionConfig
    _can_record_outputs = {"hidden_states": Exaone4_5_VisionBlock, "attentions": Exaone4_5_VisionAttention}

    def __init__(self, config, *inputs, **kwargs):
        Exaone4_5_PreTrainedModel.__init__(self, config, *inputs, **kwargs)
        self.windowed = True
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = Exaone4_5_PatchEmbed(
            config.patch_size, config.temporal_patch_size, config.in_channels, config.hidden_size
        )
        self.rotary_emb = Exaone4_5_VisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList(Exaone4_5_VisionBlock(config) for _ in range(config.depth))
        self.merger = Exaone4_5_PatchMerger(config.out_hidden_size, config.hidden_size, config.spatial_merge_size)
        self.post_init()


class Exaone4_5_Model(CompositeModel, Exaone4_5_PreTrainedModel):
    config_class = Exaone4_5_Config
    vision_class = Exaone4_5_VisionModel
    text_class = Exaone4Model

    def compute_3d_position_ids(
        self, input_ids, inputs_embeds, image_grid_thw, video_grid_thw, attention_mask, cache, *args
    ):
        start = cache.get_seq_length() if cache is not None else 0
        return (torch.arange(inputs_embeds.size(1), device=inputs_embeds.device) + start)[None, :]


class Exaone4_5_ForConditionalGeneration(ConditionalGeneration, Exaone4_5_PreTrainedModel):
    config_class = Exaone4_5_Config
    composite_class = Exaone4_5_Model
    _prepare_position_ids_for_generation = GenerationMixin._prepare_position_ids_for_generation


__all__ = [
    "Exaone4_5_ForConditionalGeneration",
    "Exaone4_5_Model",
    "Exaone4_5_PreTrainedModel",
    "Exaone4_5_VisionModel",
]
