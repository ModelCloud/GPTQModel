# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LLaVA-OneVision-1.5 generation from prepared image and video patches."""

from itertools import accumulate
from types import SimpleNamespace

import torch
from torch import nn

from .checkpoint import rename_checkpoint_keys
from .llama import StandaloneQwen3
from .llava import _ImageTokenDecoder
from .model_config import _positive_float, _positive_int
from .qwen2_vl import _Block, _vision_grid, _vision_rotary
from .qwen3_vl_ops import Qwen3VLVisionPatchMerger


class _OneVisionTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        heads = config["num_heads"]
        channels = config["in_channels"]
        patch = config["patch_size"]
        self.merge = config["spatial_merge_size"]
        self.head_dim = width // heads
        if width % heads or self.head_dim % 4:
            raise ValueError("OneVision requires whole attention heads with two rotary axes")
        rope = config.get("rope_parameters") or {}
        if not isinstance(rope, dict) or rope.get("rope_type", "axial") != "axial":
            raise ValueError("OneVision requires axial vision rotary embeddings")
        self.theta = _positive_float(rope.get("rope_theta", 10000.0), "vision_config.rope_theta")
        eps = config["layer_norm_eps"]
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(channels, width, patch, stride=patch, bias=False)
        self.cls_embeddings = nn.Module()
        self.cls_embeddings.class_embedding = nn.Parameter(torch.empty(width))
        self.cls_embeddings.class_pos_emb = nn.Parameter(torch.empty(1, self.head_dim // 2))
        self.pre_layernorm = nn.LayerNorm(width, eps=eps)
        self.blocks = nn.ModuleList(_Block(config, width, False, norm_eps=eps) for _ in range(config["depth"]))
        self.merger = Qwen3VLVisionPatchMerger(SimpleNamespace(**config))
        self.merger.norm.eps = eps

    def forward(self, pixels, grid):
        project = self.patch_embed.proj
        patch_shape = (project.in_channels, *project.kernel_size)
        if (
            not isinstance(pixels, torch.Tensor) or not pixels.is_floating_point()
            or pixels.ndim != 2 or pixels.size(-1) != project.weight[0].numel()
        ):
            raise ValueError("OneVision expects flattened floating-point patches")
        if not isinstance(grid, torch.Tensor) or grid.dtype not in (torch.int32, torch.int64):
            raise ValueError("OneVision expects an integer vision grid")
        lengths, coords = [], []
        groups = _vision_grid(grid, self.merge, project.weight.device, patch_count=pixels.size(0))
        for frames, height, width, ij in groups:
            lengths.extend([height * width] * frames)
            coords.append(ij.repeat(frames, 1))
        tokens = project(pixels.reshape(-1, *patch_shape).to(project.weight)).flatten(1)
        cos, sin = _vision_rotary(torch.cat(coords), self.head_dim, self.theta)
        cls = self.cls_embeddings.class_embedding.unsqueeze(0)
        angle = self.cls_embeddings.class_pos_emb.float().repeat(1, 2).unsqueeze(1)

        def prepend(values, prefix):
            return torch.cat([torch.cat((prefix, frame)) for frame in values.split(lengths)])

        hidden = self.pre_layernorm(prepend(tokens, cls))
        tables = prepend(cos, angle.cos()), prepend(sin, angle.sin())
        segments = [length + 1 for length in lengths]
        for block in self.blocks:
            hidden = block(hidden, tables, segments)
        return self.merger(torch.cat([frame[1:] for frame in hidden.split(segments)]))


def _released_name(name):
    if name.startswith("visual."):
        field = name.removeprefix("visual.")
        if field in ("class_embedding", "class_pos_emb"):
            field = "cls_embeddings." + field
        else:
            field = (
                field.replace("merger.ln_q.", "merger.norm.")
                .replace("merger.mlp.0.", "merger.linear_fc1.")
                .replace("merger.mlp.2.", "merger.linear_fc2.")
            )
        return "model.visual." + field
    if name.startswith(("model.layers.", "model.embed_tokens.", "model.norm.")):
        return "model.language_model." + name.removeprefix("model.")
    return name


def _vision_settings(vision, text_width):
    options = {
        "depth": 24, "hidden_size": 1024, "intermediate_size": 4096, "num_heads": 16, "in_channels": 3,
        "patch_size": 14, "spatial_merge_size": 2, "hidden_act": "gelu", "layer_norm_eps": 1e-5,
        "out_hidden_size": text_width, **vision,
    }
    for key in ("depth", "hidden_size", "intermediate_size", "num_heads", "in_channels", "patch_size", "spatial_merge_size"):
        _positive_int(options[key], f"vision_config.{key}")
    _positive_float(options["layer_norm_eps"], "vision_config.layer_norm_eps")
    if options.get("embed_dim", options["hidden_size"]) != options["hidden_size"]:
        raise ValueError("OneVision requires matching visual embedding dimensions")
    if options["out_hidden_size"] != text_width or options.get("temporal_patch_size", 1) != 1:
        raise ValueError("OneVision requires frame-wise patches and a merger that matches the text width")
    return options


class StandaloneLlavaOnevision15(_ImageTokenDecoder):
    vision_options = frozenset({
        "image_grid_thw", "pixel_values_videos", "video_grid_thw", "mm_token_type_ids", "second_per_grid_ts",
    })

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "llava_onevision1_5" or config.get("architectures") not in (
            None, [], ["LlavaOnevision15ForConditionalGeneration"], ["LlavaOnevision1_5ForConditionalGeneration"],
        ):
            raise ValueError("Expected a LLaVA-OneVision-1.5 checkpoint")
        text, vision = config.get("text_config"), config.get("vision_config")
        if (
            not isinstance(text, dict) or text.get("model_type", "qwen3") != "qwen3" or not isinstance(vision, dict)
            or vision.get("model_type") not in (None, "rice_vit", "llava_onevision1_5_vision")
        ):
            raise ValueError("OneVision requires nested Qwen3 text and RiceViT vision settings")
        self.config = dict(config)
        self.tied_weights = config.get("tie_word_embeddings", False)
        self.image_token_id = config.get("image_token_id", 151655)
        self.video_token_id = config.get("video_token_id", 151656)
        vocab_size = _positive_int(text.get("vocab_size"), "text_config.vocab_size")
        media_tokens = (self.image_token_id, self.video_token_id)
        if any(type(token) is not int or not 0 <= token < vocab_size for token in media_tokens) or (
            self.image_token_id == self.video_token_id
        ):
            raise ValueError("OneVision requires distinct image and video IDs in the text vocabulary")
        self.model = nn.Module()
        self.model.visual = _OneVisionTower(_vision_settings(vision, text["hidden_size"]))
        settings = {
            **text, "model_type": "qwen3", "tie_word_embeddings": self.tied_weights,
            "quantization_config": config.get("quantization_config"),
        }
        self._attach_decoder(settings, StandaloneQwen3)

    def normalize_checkpoint_index(self, index):
        return rename_checkpoint_keys(index, _released_name, "LLaVA-OneVision-1.5")

    def get_image_features(self, pixel_values, image_grid_thw):
        return self.model.visual(pixel_values, image_grid_thw)

    def get_video_features(self, pixel_values_videos, video_grid_thw):
        return self.model.visual(pixel_values_videos, video_grid_thw)

    def media_embeddings(
        self, input_ids, pixel_values, *, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
        mm_token_type_ids=None, second_per_grid_ts=None,
    ):
        # Processor metadata is accepted for Qwen2.5-VL processor compatibility.
        # The Qwen3 decoder uses one-dimensional token positions for all modalities.
        if mm_token_type_ids is not None and (
            not isinstance(mm_token_type_ids, torch.Tensor) or mm_token_type_ids.shape != input_ids.shape
        ):
            raise ValueError("OneVision mm_token_type_ids must match input_ids")
        embeds = None
        for kind, patches, grid, token in (
            ("image", pixel_values, image_grid_thw, self.image_token_id),
            ("video", pixel_values_videos, video_grid_thw, self.video_token_id),
        ):
            if patches is None and grid is None:
                continue
            if patches is None or grid is None or input_ids.ndim != 2:
                raise ValueError(f"OneVision requires both patches and a grid for {kind} inputs")
            features = self.model.visual(patches, grid)
            slots = input_ids == token
            sizes = grid.prod(-1).tolist()
            boundaries = {0, *accumulate(size // self.model.visual.merge**2 for size in sizes)}
            if not boundaries.issuperset(slots.sum(-1).cumsum(0).tolist()):
                raise ValueError(f"OneVision {kind} feature groups cannot cross prompt rows")
            if embeds is None:
                embeds = self.get_input_embeddings()(input_ids)
            embeds = self.merge_features(embeds, slots, features, modality=kind)
        return embeds
