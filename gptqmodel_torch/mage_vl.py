# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mage-VL decoding from prepared image and video patches."""

import torch
from torch import nn

from .checkpoint import rename_checkpoint_keys
from .llama import StandaloneQwen3
from .llava import _ImageTokenDecoder, _VisionAttention, _VisionLayer
from .model_config import _positive_float, _positive_int
from .nn import rotate_adjacent_pairs
from .qwen2_vl import _segmented_vision_attention, _vision_grid_sizes, _VisionPatchMerger


class _MageAttention(_VisionAttention):
    output_projection_name = "proj"

    def __init__(self, config):
        super().__init__(config, fused_qkv=True)

    def forward(self, tokens, attention_mask=None):
        cos, sin, lengths = attention_mask
        q, k, v = (item.reshape(tokens.size(0), self.heads, -1) for item in self.project_qkv(tokens))
        q, k = ((value * cos + rotate_adjacent_pairs(value) * sin).to(v.dtype) for value in (q.float(), k.float()))
        return self.proj(_segmented_vision_attention(q, k, v, lengths).reshape_as(tokens))


class _MageVisionLayer(_VisionLayer):
    attention_class = _MageAttention


class _MageVision(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = _positive_int(config["hidden_size"], "vision hidden_size")
        heads = _positive_int(config["attention_heads"], "vision num_attention_heads")
        depth = _positive_int(config["layers_hidden"], "vision num_hidden_layers")
        if width % (32 * heads):
            raise ValueError("Mage-VL vision head width must divide into 4:6:6 rotary sections")
        self.head_dim = width // heads
        self.channels = _positive_int(config["channels"], "vision num_channels")
        self.patch_size = _positive_int(config["patch_size"], "vision patch_size")
        self.merge = _positive_int(config["spatial_merge_size"], "vision spatial_merge_size")
        self.theta = _positive_float(config["rope_theta"], "vision rope_theta")
        self.window = config["frame_windows_size"]
        if type(self.window) is not int or self.window < 0:
            raise ValueError("Mage-VL frame_windows_size must be a nonnegative integer")
        eps = _positive_float(config["layer_norm_eps"], "vision layer_norm_eps")
        self.embeddings = nn.Module()
        self.embeddings.patch_embedding = nn.Conv2d(
            self.channels, width, self.patch_size, stride=self.patch_size, bias=False,
        )
        self.layernorm_pre = nn.LayerNorm(width, eps=eps)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(_MageVisionLayer(config) for _ in range(depth))
        self.merger = _VisionPatchMerger(nn.LayerNorm(width, eps=eps), width * self.merge**2, config["out_hidden_size"])

    def rotary_tables(self, positions):
        sections = [part * (self.head_dim // 32) for part in (4, 6, 6)]
        phase = torch.cat([
            axis.float().unsqueeze(-1) * (self.theta ** (
                -torch.arange(count, device=positions.device, dtype=torch.float32) / count
            ))
            for axis, count in zip(positions.unbind(-1), sections, strict=True)
        ], dim=-1)
        # The release duplicates the half-table and rotates adjacent channels.
        phase = phase.repeat(1, 2).unsqueeze(1)
        return phase.cos(), phase.sin()

    def forward(self, pixels, grid, positions):
        patch_shape = (self.channels, self.patch_size, self.patch_size)
        if pixels.ndim == 2 and pixels.size(-1) == self.channels * self.patch_size**2:
            pixels = pixels.reshape(-1, *patch_shape)
        if pixels.ndim != 4 or pixels.shape[1:] != patch_shape or not pixels.is_floating_point():
            raise ValueError("Mage-VL expects floating point processor patches of the configured size")
        if grid is None or grid.dtype not in (torch.int32, torch.int64):
            raise ValueError("Mage-VL media require an integer patch grid")
        sizes = _vision_grid_sizes(grid, self.merge, patch_count=pixels.size(0))
        if positions is None:
            # This is the model's grid-only fallback. The processor supplies positions in patch order.
            positions = torch.cat([
                torch.cartesian_prod(*(torch.arange(n, device=pixels.device) for n in size)) for size in sizes
            ])
        if positions.shape != (pixels.size(0), 3):
            raise ValueError("Mage-VL patch_positions must provide a temporal, row and column coordinate per patch")
        lengths = [
            min(self.window or frames, frames - start) * h * w
            for frames, h, w in sizes for start in range(0, frames, self.window or frames)
        ]
        patcher = self.embeddings.patch_embedding
        tokens = self.layernorm_pre(patcher(pixels.to(patcher.weight)).flatten(1))
        tables = self.rotary_tables(positions.to(device=tokens.device))
        for layer in self.encoder.layers:
            tokens = layer(tokens, (*tables, lengths))
        return self.merger(tokens), [t * h * w // self.merge**2 for t, h, w in sizes]


class StandaloneMageVL(_ImageTokenDecoder):
    family = "mage_vl"
    auxiliary_files = ("streammind_gate.safetensors",)
    vision_options = frozenset({
        "image_grid_thw", "patch_positions", "pixel_values_videos", "video_grid_thw", "second_per_grid_ts",
    })

    def normalize_checkpoint_index(self, index):
        # Canonical vision towers spell the patch-merger MLP ``up``/``down``;
        # the shared CLIP runtime keeps the released ``fc1``/``fc2`` names.
        def rename(name):
            if name.startswith("model.visual.") and ".mlp." in name:
                return name.replace(".mlp.up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")
            return name

        return rename_checkpoint_keys(index, rename, self.family)

    def __init__(self, config):
        super().__init__()
        if config.get("architectures") and config["architectures"] != ["MageVLForConditionalGeneration"]:
            raise ValueError("Standalone Mage-VL requires a MageVLForConditionalGeneration checkpoint")
        text = dict(config["text_config"])
        if text.get("model_type", "qwen3") != "qwen3":
            raise ValueError("Standalone Mage-VL requires the Qwen3 text backbone")
        vision = {
            "hidden_size": 1024, "attention_heads": 16, "layers_hidden": 24, "channels": 3,
            "patch_size": 16, "spatial_merge_size": 2, "frame_windows_size": 4, "rope_theta": 10000.,
            "hidden_act": "gelu", "intermediate_size": 4096, "layer_norm_eps": 1e-6,
            "out_hidden_size": text["hidden_size"], **config["vision_config"],
        }
        if (vision.get("use_head") or vision.get("use_patch_position_encoding")
                or vision.get("layer_norm_type", "layer_norm") != "layer_norm"
                or vision.get("temporal_patch_size", 1) != 1 or vision["out_hidden_size"] != text["hidden_size"]):
            raise ValueError("Standalone Mage-VL requires the released vision tower and patch merger layout")
        self.config = dict(config)
        self.image_token_id = config.get("image_token_id", 151655)
        self.video_token_id = config.get("video_token_id", 151656)
        ids = (self.image_token_id, self.video_token_id)
        if any(type(token) is not int or not 0 <= token < text["vocab"] for token in ids) or len(set(ids)) != 2:
            raise ValueError("Mage-VL requires distinct image and video tokens in the text vocabulary")
        self.model = nn.Module()
        self.model.visual = _MageVision(vision)
        self.tied_weights = config.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
        text.update(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
                    quantization_config=config.get("quantization_config"), tie_word_embeddings=self.tied_weights)
        self._attach_decoder(text, StandaloneQwen3)

    def forward(self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, **media):
        if position_ids is None and attention_mask is not None and attention_mask.ndim == 2:
            position_ids = self.prefill_class.position_ids(attention_mask, input_ids.size(1))
        return super().forward(input_ids, position_ids, attention_mask, cache, use_cache, **media)

    def media_embeddings(
        self, input_ids, pixel_values, *, image_grid_thw=None, patch_positions=None,
        pixel_values_videos=None, video_grid_thw=None, second_per_grid_ts=None,
    ):
        items = ((pixel_values, image_grid_thw, self.image_token_id, "image"),
                 (pixel_values_videos, video_grid_thw, self.video_token_id, "video"))
        if any(pixels is None and grid is not None for pixels, grid, _, _ in items):
            raise ValueError("Mage-VL patch grids require matching media pixels")
        media = [item for item in items if item[0] is not None]
        if not media:
            if patch_positions is not None:
                raise ValueError("Mage-VL patch_positions require media pixels")
            return None
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if patch_positions is not None and patch_positions.ndim == 3 and patch_positions.size(0) == 1:
            patch_positions = patch_positions.squeeze(0)
        positions = (patch_positions,) * len(media)
        if len(media) == 2 and patch_positions is not None:
            # Accept the documented concatenated coordinates as well as a shared table.
            counts = [pixels.size(0) for pixels, _, _, _ in media]
            if patch_positions.size(0) == sum(counts):
                positions = patch_positions.split(counts)
        embeds = self.get_input_embeddings()(input_ids)
        for (pixels, grid, token, kind), coords in zip(media, positions, strict=True):
            features, sizes = self.model.visual(pixels, grid, coords)
            slots = input_ids == token
            self.validate_media_groups(slots, sizes, f"Mage-VL {kind} patches must align with prompt rows")
            embeds = self.merge_features(embeds, slots, features, modality=kind)
        return embeds
