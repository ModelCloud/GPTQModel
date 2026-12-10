# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare Gemma 4 still images and expand their markers in a rendered prompt."""

import math

import torch
from torch.nn import functional as F

from . import load_tokenizer
from .checkpoint_metadata import checkpoint_config, source_file
from .clip_image import _RESAMPLE_MODES, _normalize_rgb, _resize_rgb, _rgb_normalization, _rgb_tensor
from .gemma4_patch_config import VisionPatchConfig
from .model_config import _positive_int


_SOFT_TOKEN_BUDGETS = (70, 140, 280, 560, 1120)
_IMAGE_TOKENS = (("boi_token", "<|image>"), ("image_token", "<|image|>"), ("eoi_token", "<image|>"))


def _check_budget(value):
    if type(value) is not int or value not in _SOFT_TOKEN_BUDGETS:
        raise ValueError(f"Gemma 4 max_soft_tokens must be one of {_SOFT_TOKEN_BUDGETS}")
    return value


class Gemma4ImageProcessor:
    """Convert Pillow images or uint8 RGB CHW tensors to standalone Gemma 4 inputs."""

    @classmethod
    def from_checkpoint(cls, directory):
        model = checkpoint_config(directory)
        if model.get("model_type") == "jev":
            model = model.get("text_config")
        if not isinstance(model, dict) or model.get("model_type") != "gemma4":
            raise ValueError("Expected a Gemma 4 checkpoint with a patch vision tower")
        processor = checkpoint_config(directory, "processor_config.json", optional=True) or {}
        image = processor.get("image_processor")
        if image is None:
            image = checkpoint_config(directory, "preprocessor_config.json")
        declarations = checkpoint_config(directory, "tokenizer_config.json", optional=True) or {}
        tokenizer = load_tokenizer(source_file(directory, "tokenizer.json"))
        return cls(tokenizer, model, image, declarations)

    def __init__(self, tokenizer, model_config, image_config, token_config=None):
        if (
            not isinstance(model_config, dict) or not isinstance(model_config.get("vision_config"), dict)
            or not isinstance(image_config, dict)
        ):
            raise ValueError("Expected Gemma 4 vision and image processor configurations")
        if image_config.get("image_processor_type", "Gemma4ImageProcessor") != "Gemma4ImageProcessor":
            raise ValueError("Expected the Gemma 4 patch image processor")
        patches = VisionPatchConfig.from_config(model_config["vision_config"], "patches")
        self.patch = _positive_int(patches.edge, "patch_size")
        self.pool = _positive_int(patches.pooling_kernel, "pooling_kernel_size")
        self.position_limit = _positive_int(patches.positions, "position_embedding_size")
        for name, expected in (("patch_size", self.patch), ("pooling_kernel_size", self.pool)):
            if image_config.get(name, expected) != expected:
                raise ValueError(f"Gemma 4 image {name} must match the vision tower")
        self.block = self.patch * self.pool
        self.max_soft_tokens = _check_budget(image_config.get("max_soft_tokens", 280))
        self.resize = image_config.get("do_resize", True)
        self.convert = image_config.get("do_convert_rgb", True)
        self.mode = _RESAMPLE_MODES.get(image_config.get("resample", 3))
        if self.resize and self.mode is None:
            raise ValueError("Unsupported Gemma 4 image interpolation")
        self.normalization = _rgb_normalization({
            "do_normalize": False, "image_mean": (0.0,), "image_std": (1.0,), **image_config,
        })
        self.tokenizer = tokenizer
        self.boi_token, self.image_token, self.eoi_token = (
            (token_config or {}).get(name, default) for name, default in _IMAGE_TOKENS
        )
        self.image_token_id = model_config.get("image_token_id", 258880)
        for token, key, expected in (
            (self.boi_token, "boi_token_id", 255999),
            (self.image_token, "image_token_id", self.image_token_id),
            (self.eoi_token, "eoi_token_id", 258882),
        ):
            if not isinstance(token, str) or not token or tokenizer.encode(token, add_special_tokens=False) != [
                model_config.get(key, expected)
            ]:
                raise ValueError(f"Gemma 4 tokenizer and checkpoint disagree on {key}")

    def _target_size(self, height, width, budget):
        scale = math.sqrt(budget * self.block**2 / (height * width))
        rows, columns = (int(length * scale / self.block) for length in (height, width))
        if not rows:
            rows, columns = 1, min(budget, width // height)
        elif not columns:
            rows, columns = min(budget, height // width), 1
        return rows * self.block, columns * self.block

    def _patches(self, image, budget):
        pixels = _rgb_tensor(image, self.convert).cpu()
        height, width = pixels.shape[-2:]
        if self.resize:
            pixels = _resize_rgb(pixels[None], self._target_size(height, width, budget), self.mode)[0]
            height, width = pixels.shape[-2:]
        limit = budget * self.pool**2
        rows, columns = height // self.patch, width // self.patch
        count = rows * columns
        if height % self.block or width % self.block or count > limit:
            raise ValueError("Gemma 4 image must fit the patch budget in complete pooling blocks")
        if max(rows, columns) > self.position_limit:
            raise ValueError("Gemma 4 image patch grid exceeds the vision position table")
        pixels = _normalize_rgb(pixels, *self.normalization)
        tiles = pixels.unfold(1, self.patch, self.patch).unfold(2, self.patch, self.patch)
        patches = tiles.permute(1, 2, 3, 4, 0).reshape(count, -1)
        index = torch.arange(count)
        positions = torch.stack((index % columns, index // columns), dim=-1)
        padding = (0, 0, 0, limit - count)
        return F.pad(patches, padding), F.pad(positions, padding, value=-1), count // self.pool**2

    def __call__(self, text, *, images=None, max_soft_tokens=None, add_special_tokens=True):
        """Return model arguments for one rendered prompt with ordered image markers."""
        if not isinstance(text, str):
            raise TypeError("Expected one rendered Gemma 4 prompt string")
        if isinstance(images, torch.Tensor) and images.ndim == 4:
            images = images.unbind()
        images = images if isinstance(images, (list, tuple)) else (() if images is None else (images,))
        segments = text.split(self.image_token)
        if len(images) != len(segments) - 1:
            raise ValueError("Supply one image per Gemma 4 image marker, in prompt order")
        budget = self.max_soft_tokens if max_soft_tokens is None else _check_budget(max_soft_tokens)
        result = {}
        expected = 0
        if images:
            patches, positions, sizes = zip(*(self._patches(image, budget) for image in images), strict=True)
            result["pixel_values"] = torch.stack(patches)
            result["image_position_ids"] = torch.stack(positions)
            blocks = [self.boi_token + self.image_token * size + self.eoi_token for size in sizes]
            text = "".join(part + block for part, block in zip(segments[:-1], blocks, strict=True)) + segments[-1]
            expected = sum(sizes)
        tokens = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        if tokens.count(self.image_token_id) != expected:
            raise ValueError("The tokenizer must encode each expanded Gemma 4 image marker as one token")
        ids = torch.tensor([tokens], dtype=torch.long)
        return {**result, "input_ids": ids, "attention_mask": torch.ones_like(ids),
                "mm_token_type_ids": (ids == self.image_token_id).long()}
