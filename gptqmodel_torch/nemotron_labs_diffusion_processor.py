# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare raw images and rendered prompts for Nemotron-Labs Diffusion VLM."""

import math

import torch
from torch.nn import functional as F

from . import load_tokenizer
from .checkpoint_metadata import checkpoint_config, source_file
from .clip_image import _RGB_MEAN, _RGB_STD, _normalize_rgb, _rgb_tensor
from .model_config import _positive_int


_IMAGE_START = "<|image_start|>"
_IMAGE_PAD = "<|image_pad|>"
_IMAGE_BREAK = "<|image_break|>"
_IMAGE_END = "<|image_end|>"


class NemotronLabsDiffusionVLMProcessor:
    """Prepare one prompt with Pillow images or RGB uint8 CHW tensors."""

    @classmethod
    def from_checkpoint(cls, directory, *, max_image_size=1400):
        config = checkpoint_config(directory)
        vision = config.get("vision_config")
        if config.get("model_type") != "nemotron_labs_diffusion_vlm" or not isinstance(vision, dict):
            raise ValueError("Expected a Nemotron-Labs Diffusion VLM checkpoint with a vision configuration")
        tokenizer = load_tokenizer(source_file(directory, "tokenizer.json"))
        asset = source_file(directory, "chat_template.jinja")
        template = None
        if asset.is_file():
            from tokenicer_serialized import load_chat_template

            template = load_chat_template(asset)
        return cls(
            tokenizer, patch_size=vision["patch_size"], spatial_merge_size=config.get("spatial_merge_size", 2),
            image_token_id=config.get("image_token_id", 19), max_image_size=max_image_size, chat_template=template,
        )

    def __init__(self, tokenizer, *, patch_size=14, spatial_merge_size=2, image_token_id=19, max_image_size=1400,
                 chat_template=None):
        self.tokenizer = tokenizer
        self.chat_template = chat_template
        self.image_token_id = image_token_id
        self.tile_size = _positive_int(patch_size, "patch_size") * _positive_int(spatial_merge_size, "spatial_merge_size")
        self.max_image_size = _positive_int(max_image_size, "max_image_size")
        markers = [
            tokenizer.encode(marker, add_special_tokens=False) for marker in (
                _IMAGE_START, _IMAGE_PAD, _IMAGE_BREAK, _IMAGE_END,
            )
        ]
        if any(len(ids) != 1 for ids in markers) or len({ids[0] for ids in markers}) != 4 or markers[1] != [image_token_id]:
            raise ValueError("The tokenizer must encode the four distinct Nemotron image markers")

    def _image(self, image):
        rgb = _rgb_tensor(image, convert_rgb=True).to(device="cpu", dtype=torch.float32)
        height, width = rgb.shape[-2:]
        scale = min(1, self.max_image_size / max(height, width))
        rows, columns = (math.ceil(max(1, round(dim * scale)) / self.tile_size) for dim in (height, width))
        size = rows * self.tile_size, columns * self.tile_size
        if size != (height, width):
            rgb = F.interpolate(rgb[None], size=size, mode="bicubic", align_corners=False)[0]
        pixels = _normalize_rgb(rgb, 1 / 255, True, _RGB_MEAN, _RGB_STD)
        row = _IMAGE_PAD * columns
        markers = _IMAGE_START + _IMAGE_BREAK.join([row] * rows) + _IMAGE_END
        return pixels, size, markers, rows * columns

    def __call__(self, text, *, images=None, add_special_tokens=True):
        if not isinstance(text, str):
            raise TypeError("Expected one rendered Nemotron-Labs Diffusion VLM prompt string")
        if isinstance(images, torch.Tensor) and images.ndim == 4:
            images = images.unbind()
        items = images if isinstance(images, (list, tuple)) else (() if images is None else (images,))
        parts = text.split(_IMAGE_START)
        if len(parts) != len(items) + 1:
            raise ValueError("Supply one image per <|image_start|> marker in prompt order")
        samples = [self._image(image) for image in items]
        result = {}
        expected = 0
        if samples:
            pixels, sizes, expansions, counts = zip(*samples, strict=True)
            text = parts[0] + "".join(expansion + tail for expansion, tail in zip(expansions, parts[1:], strict=True))
            height, width = map(max, zip(*sizes, strict=True))
            result["pixel_values"] = torch.stack([
                F.pad(image, (0, width - w, 0, height - h)) for image, (h, w) in zip(pixels, sizes, strict=True)
            ])
            result["image_sizes"] = torch.tensor(sizes, dtype=torch.long)
            expected = sum(counts)
        tokens = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        if tokens.count(self.image_token_id) != expected:
            raise ValueError("The tokenizer must encode each expanded image placeholder as one token")
        result["input_ids"] = torch.tensor([tokens], dtype=torch.long)
        return result

    def process_messages(self, messages, *, images=None, add_generation_prompt=False, enable_thinking=True):
        """Render the published chat template and prepare the ordered images."""
        if self.chat_template is None:
            raise ValueError("Message processing requires a local chat_template.jinja")
        prompt = self.chat_template.render(
            messages, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking,
        )
        return self(prompt, images=images)
