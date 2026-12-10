# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed spatiotemporal patch encoders for Qwen2-VL and Qwen2.5-VL."""

import torch
from torch import nn
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import is_flash_attention_requested, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs
from transformers.vision_utils import get_vision_attention_seqlens, get_vision_position_ids, get_vision_window_index

from gptqmodel_torch.activations import ACT2FN

from .qwen2.modeling_qwen2 import Qwen2PreTrainedModel, Qwen2RMSNorm, eager_attention_forward, rotate_half


class PatchEmbedding(nn.Module):
    def __init__(self, config, width, bias=False):
        super().__init__()
        kernel = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.in_channels, width, kernel, stride=kernel, bias=bias)

    def forward(self, pixels):
        shape = (-1, self.proj.in_channels, *self.proj.kernel_size)
        return self.proj(pixels.reshape(shape).to(self.proj.weight.dtype)).flatten(1)


class AxialRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rope_type = "axial"
        inverse, _ = self.compute_axial_rope_parameters(config)
        self.register_buffer("inv_freq", inverse, persistent=False)
        self.register_buffer("original_inv_freq", inverse.clone(), persistent=False)

    @staticmethod
    def rotary_hidden_size(config):
        return config.hidden_size

    @classmethod
    def compute_axial_rope_parameters(cls, config, **kwargs):
        hidden = cls.rotary_hidden_size(config)
        width = hidden // config.num_heads // 2
        exponents = torch.arange(0, width, 2, dtype=torch.float32) / width
        return 1 / config.rope_parameters["rope_theta"] ** exponents, 1.0

    def forward(self, x, position_ids):
        phase = (position_ids.float().unsqueeze(-1) * self.inv_freq.float()).flatten(1)
        phase = torch.cat((phase, phase), dim=-1)
        return phase.cos(), phase.sin()


def apply_rotary_pos_emb_vision(q, k, cos, sin):
    cos, sin = cos.float().unsqueeze(-2), sin.float().unsqueeze(-2)

    def rotate(x):
        return (x.float() * cos + rotate_half(x.float()) * sin).to(x.dtype)

    return rotate(q), rotate(k)


class VisionAttention(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.num_key_value_groups = 1
        self.is_causal = False
        self.scaling = (width // self.num_heads) ** -0.5
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)

    def project(self, hidden_states):
        return self.qkv(hidden_states).reshape(hidden_states.size(0), 3, self.num_heads, -1).unbind(1)

    def forward(self, hidden_states, cu_seqlens, position_embeddings, max_seqlen=None, **kwargs):
        n = hidden_states.shape[0]
        q, k, v = self.project(hidden_states)
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        q, k, v = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
        options = dict(scaling=self.scaling, is_causal=False, **kwargs)
        if is_flash_attention_requested(self.config):
            values, _ = attention(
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
            groups = zip(*(x.split(lengths, dim=2) for x in (q, k, v)))
            values = torch.cat([attention(self, *group, None, **options)[0] for group in groups], dim=1)
        return self.proj(values.reshape(n, -1))


class VisionMLP(nn.Module):
    def __init__(self, config, width, gated):
        super().__init__()
        self.gated = gated
        if gated:
            self.gate_proj = nn.Linear(width, config.intermediate_size)
            self.up_proj = nn.Linear(width, config.intermediate_size)
            self.down_proj = nn.Linear(config.intermediate_size, width)
        else:
            self.fc1 = nn.Linear(width, int(config.mlp_ratio * width))
            self.fc2 = nn.Linear(self.fc1.out_features, width)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        if self.gated:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return self.fc2(self.act_fn(self.fc1(x)))


class VisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, width, gated):
        super().__init__()
        norm = Qwen2RMSNorm if gated else nn.LayerNorm
        self.norm1 = norm(width, eps=1e-6)
        self.norm2 = norm(width, eps=1e-6)
        self.attn = VisionAttention(config, width)
        self.mlp = VisionMLP(config, width, gated)

    def forward(self, hidden_states, **kwargs):
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), **kwargs)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class SpatialMerger(nn.Module):
    def __init__(self, config, width, gated):
        super().__init__()
        norm = Qwen2RMSNorm if gated else nn.LayerNorm
        self.ln_q = norm(width, eps=1e-6)
        merged = width * config.spatial_merge_size**2
        output = config.out_hidden_size if gated else config.hidden_size
        self.mlp = nn.Sequential(nn.Linear(merged, merged), nn.GELU(), nn.Linear(merged, output))

    def forward(self, x):
        return self.mlp(self.ln_q(x).reshape(-1, self.mlp[0].in_features))


class PackedVisionModel(Qwen2PreTrainedModel):
    input_modalities = ("image", "video")
    windowed = True
    rotary_class = AxialRotaryEmbedding
    _can_record_outputs = {"hidden_states": VisionBlock, "attentions": VisionAttention}
    _no_split_modules = ["VisionBlock"]

    def __init__(self, config):
        super().__init__(config)
        width = config.hidden_size if self.windowed else config.embed_dim
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = PatchEmbedding(config, width)
        self.rotary_emb = self.rotary_class(config)
        self.blocks = nn.ModuleList(VisionBlock(config, width, self.windowed) for _ in range(config.depth))
        self.merger = SpatialMerger(config, width, self.windowed)
        self.post_init()

    def get_dtype(self):
        return self.patch_embed.proj.weight.dtype

    def get_device(self):
        return self.patch_embed.proj.weight.device

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, hidden_states, grid_thw, **kwargs):
        x = self.patch_embed(hidden_states)
        positions = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        rotary = self.rotary_emb(x, positions)
        lengths, maximum = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)
        if self.windowed:
            order, windows = get_vision_window_index(
                grid_thw, self.spatial_merge_size, self.config.window_size, self.config.patch_size, kwargs=kwargs
            )
            group = self.spatial_merge_size**2

            def permute(tensor):
                return tensor.reshape(-1, group, tensor.size(-1))[order].flatten(0, 1)

            x = permute(x)
            rotary = tuple(permute(part) for part in rotary)
        for index, block in enumerate(self.blocks):
            window = self.windowed and index not in self.config.fullatt_block_indexes
            x = block(
                x,
                cu_seqlens=windows if window else lengths,
                position_embeddings=rotary,
                max_seqlen=windows.diff().max().item() if window else maximum,
                **kwargs,
            )
        pooled = self.merger(x)
        if self.windowed:
            pooled = pooled[order.argsort()]
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=pooled)
