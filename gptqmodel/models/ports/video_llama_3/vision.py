# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Per-frame vision attention over packed, block-major image patches."""

from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..native._qwen2_vision import apply_rotary_pos_emb_vision
from ..native.clip.modeling_clip import CLIPMLP
from ..native.qwen2.modeling_qwen2 import eager_attention_forward
from ..rotary import SPLIT_HALF, RotaryEmbedding, default_rotary_frequencies
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPooling,
    GradientCheckpointingLayer,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    get_vision_position_ids,
    merge_with_config_defaults,
)
from .checkpoint import normalized_state, vision_checkpoint_key
from .configuration import VideoLlama3VisionConfig


class VideoLlama3VisionRotaryEmbedding(RotaryEmbedding):
    layout = SPLIT_HALF
    output_dtype = torch.float32

    @staticmethod
    def compute_axial_rope_parameters(config, device=None):
        axis_width = config.hidden_size // config.attention_heads // 2
        return default_rotary_frequencies(axis_width, config.rope_parameters["rope_theta"], device)

    def compute_frequencies(self, device=None):
        return self.compute_axial_rope_parameters(self.config, device)

    def forward(self, hidden, positions):
        # The base class duplicates each axis' phase for its split-half pairs.
        # Interleave the two axes by half so they rotate in one complete head.
        angles = super().forward(hidden, positions)
        return tuple(table.unflatten(-1, (2, -1)).transpose(-3, -2).flatten(1) for table in angles)


class VideoLlama3VisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.heads = config.attention_heads
        self.num_key_value_groups = 1
        self.is_causal = False
        self.scaling = (config.hidden_size // self.heads) ** -0.5
        self.dropout = config.attention_dropout
        self.q = nn.Linear(config.hidden_size, config.hidden_size)
        self.k = nn.Linear(config.hidden_size, config.hidden_size)
        self.v = nn.Linear(config.hidden_size, config.hidden_size)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden, frame_lengths, position_embeddings, output_attentions=True):
        q, k, v = (projection(hidden).unflatten(-1, (self.heads, -1)) for projection in (self.q, self.k, self.v))
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        frames = zip(*(state.transpose(0, 1).unsqueeze(0).split(frame_lengths, dim=2) for state in (q, k, v)))
        outputs, weights = [], []
        for frame in frames:
            context, probabilities = attention(
                self, *frame, None, dropout=self.dropout if self.training else 0.0, scaling=self.scaling, is_causal=False,
            )
            outputs.append(context)
            if output_attentions:
                weights.append(probabilities)
            # Release the previous frame before computing the next score matrix.
            del probabilities
        return self.out(torch.cat(outputs, dim=1).reshape_as(hidden)), tuple(weights) if output_attentions else None


class VideoLlama3VisionLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = VideoLlama3VisionAttention(config)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = CLIPMLP(config)

    def forward(self, hidden, frame_lengths, position_embeddings, output_attentions=False):
        delta, _ = self.self_attn(self.input_layernorm(hidden), frame_lengths, position_embeddings, output_attentions)
        hidden = hidden + delta
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


def patch_geometry(grid_thw, merge_sizes):
    if grid_thw is None or merge_sizes is None:
        raise ValueError("Supply a patch grid and merge size with the pixel values")
    if grid_thw.ndim != 2 or grid_thw.shape[1] != 3 or merge_sizes.shape != (len(grid_thw),):
        raise ValueError("Patch grids must be [assets, 3] with one merge size per asset")
    geometry = [(t, h, w, merge) for (t, h, w), merge in zip(grid_thw.tolist(), merge_sizes.tolist())]
    if not geometry or any(min(t, h, w, merge) < 1 or h % merge or w % merge for t, h, w, merge in geometry):
        raise ValueError("Patch-grid dimensions must be positive and divisible by the spatial merge size")
    return geometry


class VideoLlama3VisionModel(TypedModelBase):
    config_class = VideoLlama3VisionConfig
    main_input_name = "pixel_values"
    input_modalities = ("image", "video")
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _can_record_outputs = {
        "hidden_states": VideoLlama3VisionLayer,
        "attentions": OutputRecorder(VideoLlama3VisionAttention, index=1),
    }

    def __init__(self, config):
        super().__init__(config)
        self.patch_embedding = nn.Conv2d(
            config.num_channels, config.hidden_size, config.patch_size, stride=config.patch_size,
        )
        self.rotary_embeddings = VideoLlama3VisionRotaryEmbedding(config)
        self.layers = nn.ModuleList(VideoLlama3VisionLayer(config) for _ in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    @classmethod
    def _normalize_checkpoint_state_dict(cls, state_dict):
        return normalized_state(state_dict, vision_checkpoint_key)

    def get_input_embeddings(self):
        return self.patch_embedding

    @can_return_tuple
    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, grid_thw, merge_sizes, **kwargs):
        geometry = patch_geometry(grid_thw, merge_sizes)
        frame_lengths = tuple(h * w for t, h, w, _ in geometry for _ in range(t))
        patch = self.config.patch_size
        channels = self.config.num_channels
        if pixel_values.shape != (sum(frame_lengths), channels * patch * patch):
            raise ValueError("Pixel values do not match the packed patch grid")
        boundaries = kwargs.get("cu_seqlens")
        if boundaries is not None:
            if boundaries.ndim != 1 or boundaries.dtype not in (torch.int32, torch.int64):
                raise ValueError("cu_seqlens must be an integer vector of patch boundaries")
            offsets = boundaries.tolist()
            frame_lengths = tuple(end - start for start, end in pairwise(offsets))
            if not frame_lengths or offsets[0] != 0 or offsets[-1] != len(pixel_values) or min(frame_lengths) < 1:
                raise ValueError("cu_seqlens must partition all packed patches into nonempty sequences")
        positions = get_vision_position_ids(grid_thw, merge_sizes, kwargs=kwargs)
        if positions.shape != (len(pixel_values), 2):
            raise ValueError("Vision position_ids must supply two coordinates per patch")
        patches = pixel_values.reshape(-1, channels, patch, patch).to(self.patch_embedding.weight)
        hidden = self.patch_embedding(patches).flatten(1)
        angles = self.rotary_embeddings(hidden, positions.to(hidden.device))
        output_attentions = kwargs.get("output_attentions", self.config.output_attentions)
        for layer in self.layers:
            hidden = layer(hidden, frame_lengths, angles, output_attentions)
        hidden = self.final_layernorm(hidden)

        pooled = []
        for block, (frames, height, width, merge) in zip(
            hidden.split([t * h * w for t, h, w, _ in geometry]), geometry,
        ):
            if merge == 1:
                pooled.append(block)
                continue
            rows, cols = height // merge, width // merge
            raster = block.reshape(frames, rows, cols, merge, merge, -1).transpose(2, 3)
            raster = raster.reshape(frames, height, width, -1).movedim(-1, 1)
            reduced = F.interpolate(raster, size=(rows, cols), mode="bilinear", align_corners=False)
            pooled.append(reduced.movedim(1, -1).reshape(-1, hidden.size(-1)))
        return BaseModelOutputWithPooling(last_hidden_state=torch.cat(pooled))
