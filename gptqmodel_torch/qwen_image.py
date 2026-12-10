# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare Qwen-VL image patches and expand an already rendered image prompt."""

import math

import torch

from . import load_tokenizer
from .checkpoint_metadata import checkpoint_config, source_file
from .clip_image import _RESAMPLE_MODES, _normalize_rgb, _resize_rgb, _rgb_normalization, _rgb_tensor
from .model_config import _positive_int
from .vision_patches import aligned_image_size, frame_patch_rows


_MODELS = {"qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "sensenova_loop"}
_IMAGE_MARKER = "<|image_pad|>"


def _load_qwen_marker_tokenizer(directory, marker, token_id):
    asset = source_file(directory, "tokenizer.json")
    if asset.is_file():
        tokenizer = load_tokenizer(asset)
        if tokenizer.encode(marker, add_special_tokens=False) == [token_id]:
            return tokenizer
    # Original Qwen2-VL exports declare media tokens in a separate tokenizer config.
    tokenizer = load_tokenizer(
        source_file(directory, "vocab.json"), asset_format="qwen_bpe",
        merges_file=source_file(directory, "merges.txt"),
        tokenizer_config_file=source_file(directory, "tokenizer_config.json"),
    )
    if tokenizer.encode(marker, add_special_tokens=False) != [token_id]:
        raise ValueError(f"Qwen-VL tokenizer and checkpoint disagree on {marker}")
    return tokenizer


class QwenVLImageProcessor:
    """Process Pillow images or uint8 RGB CHW tensors into standalone Qwen-VL inputs."""

    @classmethod
    def from_checkpoint(cls, directory):
        model = checkpoint_config(directory)
        if model.get("model_type") not in _MODELS or not isinstance(model.get("vision_config"), dict):
            raise ValueError("Expected a supported Qwen-VL or SenseNova Loop vision-language checkpoint")
        config = checkpoint_config(directory, "processor_config.json", optional=True) or {}
        image = config.get("image_processor")
        if image is None:
            image = checkpoint_config(directory, "preprocessor_config.json")
        image_token_id = model["image_token_id"]
        tokenizer = _load_qwen_marker_tokenizer(directory, _IMAGE_MARKER, image_token_id)
        return cls(tokenizer, image_token_id, model["vision_config"], image)

    def __init__(self, tokenizer, image_token_id, vision_config, image_config):
        self.tokenizer = tokenizer
        self.image_token_id = image_token_id
        if not isinstance(image_config, dict):
            raise ValueError("Expected a Qwen-VL image processor configuration")
        if tokenizer.encode(_IMAGE_MARKER, add_special_tokens=False) != [image_token_id]:
            raise ValueError("Qwen-VL tokenizer and image_token_id disagree")
        self.patch = _positive_int(vision_config.get("patch_size", 14), "patch_size")
        self.merge = _positive_int(vision_config.get("spatial_merge_size", 2), "spatial_merge_size")
        self.temporal = _positive_int(vision_config.get("temporal_patch_size", 2), "temporal_patch_size")
        for name, expected in (
            ("patch_size", self.patch), ("merge_size", self.merge), ("temporal_patch_size", self.temporal),
        ):
            if image_config.get(name, expected) != expected:
                raise ValueError(f"Qwen-VL processor {name} must match the vision encoder")
        if vision_config.get("in_channels", vision_config.get("in_chans", 3)) != 3:
            raise ValueError("Qwen-VL image preprocessing requires an RGB vision encoder")
        if image_config.get("do_center_crop") or image_config.get("do_pad"):
            raise ValueError("Qwen-VL image preprocessing uses aligned resizing")
        self.resize = image_config.get("do_resize", True)
        self.convert = image_config.get("do_convert_rgb", True)
        size = image_config.get("size") or {}
        self.mode = _RESAMPLE_MODES.get(image_config.get("resample", 3))
        if not isinstance(size, dict) or (self.resize and self.mode is None):
            raise ValueError("Invalid Qwen-VL resize settings")
        self.min_pixels = _positive_int(image_config.get("min_pixels", size.get("shortest_edge", 3136)), "min_pixels")
        self.max_pixels = _positive_int(image_config.get("max_pixels", size.get("longest_edge", 1003520)), "max_pixels")
        if self.min_pixels > self.max_pixels or self.max_pixels < (self.patch * self.merge)**2:
            raise ValueError("Qwen-VL resize limits must cover a complete spatial merge block")
        self.normalization = _rgb_normalization(image_config)

    def _patches(self, image):
        frame = _rgb_tensor(image, self.convert).cpu().unsqueeze(0)
        height, width = frame.shape[-2:]
        block = self.patch * self.merge
        size = aligned_image_size(height, width, block, self.min_pixels, self.max_pixels) if self.resize else None
        frame = _normalize_rgb(_resize_rgb(frame, size, self.mode), *self.normalization)
        return frame_patch_rows(frame, self.patch, self.merge, temporal_repeat=self.temporal)

    def __call__(self, text, *, images=None, add_special_tokens=True):
        """Return model arguments for a single rendered prompt with ordered image markers."""
        if not isinstance(text, str):
            raise TypeError("Expected one rendered Qwen-VL prompt string")
        if isinstance(images, torch.Tensor) and images.ndim == 4:
            images = images.unbind()
        images = images if isinstance(images, (list, tuple)) else (() if images is None else (images,))
        segments = text.split(_IMAGE_MARKER)
        if len(images) != len(segments) - 1:
            raise ValueError("Supply one image per Qwen-VL image marker, in prompt order")
        result = {}
        expected = 0
        if images:
            patches, grids = zip(*(self._patches(image) for image in images), strict=True)
            result["pixel_values"] = patches[0] if len(patches) == 1 else torch.cat(patches)
            result["image_grid_thw"] = torch.tensor(grids, dtype=torch.long)
            sizes = [math.prod(grid) // self.merge**2 for grid in grids]
            expected = sum(sizes)
            text = "".join(part + _IMAGE_MARKER * count for part, count in zip(segments[:-1], sizes, strict=True)) + segments[-1]
        tokens = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        if tokens.count(self.image_token_id) != expected:
            raise ValueError("The tokenizer must encode each expanded Qwen-VL image marker as one token")
        ids = torch.tensor([tokens], dtype=torch.long)
        return {**result, "input_ids": ids, "attention_mask": torch.ones_like(ids),
                "mm_token_type_ids": (ids == self.image_token_id).long()}
