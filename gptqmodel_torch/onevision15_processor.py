# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare rendered OneVision prompts, RGB images and decoded video frames."""

import math

import torch

from . import load_tokenizer
from .dimensions import model_dimensions
from .checkpoint_metadata import checkpoint_config, source_file
from .clip_image import _RESAMPLE_MODES, _normalize_rgb, _resize_rgb, _rgb_normalization, _rgb_tensor
from .llava_onevision15 import _media_token_ids, _vision_settings
from .model_config import _positive_int


def _resolution(height, width, block, min_pixels, max_pixels):
    if max(height, width) > 200 * min(height, width):
        raise ValueError("OneVision expects a spatial aspect ratio of at most 200")
    dims = height, width
    aligned = tuple(round(dim / block) * block for dim in dims)
    area = math.prod(aligned)
    if area < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        return tuple(math.ceil(dim * scale / block) * block for dim in dims)
    if area > max_pixels:
        scale = math.sqrt(max_pixels / (height * width))
        return tuple(max(1, math.floor(dim * scale / block)) * block for dim in dims)
    return aligned


class _FramePatches:
    def __init__(self, config, vision):
        self.patch = vision["patch_size"]
        self.merge = vision["spatial_merge_size"]
        if (
            not isinstance(config, dict)
            or config.get("patch_size", self.patch) != self.patch
            or config.get("merge_size", self.merge) != self.merge
            or config.get("temporal_patch_size", 1) != 1 or vision["in_channels"] != 3
            or config.get("do_center_crop") or config.get("do_pad")
        ):
            raise ValueError("OneVision processor geometry must match the frame-wise RGB vision tower")
        self.resize = config.get("do_resize", True)
        self.convert = config.get("do_convert_rgb", True)
        self.mode = _RESAMPLE_MODES.get(config.get("resample", 3))
        self.normalization = _rgb_normalization(config)
        size = config.get("size") or {}
        if not isinstance(size, dict) or (self.resize and self.mode is None):
            raise ValueError("Invalid OneVision resize settings")
        self.min_pixels = _positive_int(config.get("min_pixels", size.get("shortest_edge", 3136)), "min_pixels")
        self.max_pixels = _positive_int(config.get("max_pixels", size.get("longest_edge", 2560000)), "max_pixels")
        if self.min_pixels > self.max_pixels or self.max_pixels < (self.patch * self.merge)**2:
            raise ValueError("OneVision resize limits must cover a complete spatial merge block")

    def __call__(self, frames):
        height, width = frames.shape[-2:]
        block = self.patch * self.merge
        target = _resolution(height, width, block, self.min_pixels, self.max_pixels) if self.resize else (height, width)
        if any(dim % block for dim in target):
            raise ValueError("OneVision frames must contain complete spatial merge blocks")
        frames = _normalize_rgb(_resize_rgb(frames, target, self.mode), *self.normalization).float()
        rows, columns = (dim // self.patch for dim in target)
        # Visit merge blocks in raster order and each block's patches in raster order.
        tiles = frames.unfold(2, self.patch, self.patch).unfold(3, self.patch, self.patch)
        tiles = tiles.unflatten(2, (-1, self.merge)).unflatten(4, (-1, self.merge))
        patches = tiles.permute(0, 2, 4, 3, 5, 1, 6, 7).reshape(-1, 3 * self.patch**2)
        return patches, (frames.size(0), rows, columns)


class OneVision15Processor:
    """Process one rendered prompt, including ordered images and decoded uint8 video frames."""

    @classmethod
    def from_checkpoint(cls, directory):
        config = model_dimensions(checkpoint_config(directory))
        text, vision = config.get("text_config"), config.get("vision_config")
        if config.get("model_type") != "llava_onevision1_5" or not isinstance(text, dict) or not isinstance(vision, dict):
            raise ValueError("Expected a OneVision checkpoint with text and vision settings")
        metadata = checkpoint_config(directory, "processor_config.json", optional=True) or {}
        image = metadata.get("image_processor")
        if image is None:
            image = checkpoint_config(directory, "preprocessor_config.json")
        video = metadata.get("video_processor")
        if video is None:
            video = checkpoint_config(directory, "video_preprocessor_config.json", optional=True) or image
        tokenizer = load_tokenizer(source_file(directory, "tokenizer.json"))
        settings = _vision_settings(vision, _positive_int(text.get("hidden_size"), "text_config.hidden_size"))
        return cls(tokenizer, _media_token_ids(config), _FramePatches(image, settings), _FramePatches(video, settings))

    def __init__(self, tokenizer, marker_ids, image, video):
        self.tokenizer = tokenizer
        self.image = image
        self.video = video
        self.marker_ids = marker_ids
        for marker, token in zip(("<|image_pad|>", "<|video_pad|>"), self.marker_ids, strict=True):
            if tokenizer.encode(marker, add_special_tokens=False) != [token]:
                raise ValueError(f"OneVision tokenizer and checkpoint disagree on {marker}")

    def __call__(self, text, *, images=None, videos=None, add_special_tokens=True):
        """Return the token IDs, patch tensors and grids accepted by inference and calibration."""
        if not isinstance(text, str):
            raise TypeError("Expected one rendered OneVision prompt string")
        if isinstance(images, torch.Tensor) and images.ndim == 4:
            images = images.unbind()
        result, expected = {}, []
        for kind, inputs, prep, pixel_key in (
            ("image", images, self.image, "pixel_values"),
            ("video", videos, self.video, "pixel_values_videos"),
        ):
            marker = f"<|{kind}_pad|>"
            items = inputs if isinstance(inputs, (list, tuple)) else (() if inputs is None else (inputs,))
            pieces = text.split(marker)
            if len(items) != len(pieces) - 1:
                raise ValueError(f"Supply one {kind} per {marker} placeholder, in prompt order")
            sizes = []
            if items:
                tiles, grids = zip(*(prep(_media_frames(item, kind, prep.convert)) for item in items), strict=True)
                result[pixel_key] = torch.cat(tiles)
                result[f"{kind}_grid_thw"] = torch.tensor(grids, dtype=torch.long)
                sizes = [math.prod(grid) // prep.merge**2 for grid in grids]
                text = "".join(a + marker * count for a, count in zip(pieces[:-1], sizes, strict=True)) + pieces[-1]
            expected.append(sum(sizes))
        tokens = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        if [tokens.count(token) for token in self.marker_ids] != expected:
            raise ValueError("The tokenizer must encode each expanded OneVision placeholder as one token")
        result["input_ids"] = torch.tensor([tokens], dtype=torch.long)
        result["attention_mask"] = torch.ones_like(result["input_ids"])
        return result


def _media_frames(item, kind, convert):
    if kind == "image":
        return _rgb_tensor(item, convert).cpu().unsqueeze(0)
    if (
        not isinstance(item, torch.Tensor) or item.ndim != 4 or item.shape[1] != 3
        or not item.numel() or item.dtype != torch.uint8
    ):
        raise ValueError("OneVision video must contain decoded uint8 RGB frames with shape [frames, 3, height, width]")
    return item.cpu()
