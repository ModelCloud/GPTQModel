# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kimi-VL image preprocessing: square-budget resize, padding and patch extraction."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _decode_data_uri(value: str) -> Image.Image:
    header, _, payload = value.partition(",")
    if not header.startswith("data:image/") or ";base64" not in header or not payload:
        raise ValueError("image_url data URI must be a base64-encoded image")
    try:
        data = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image data URI") from exc
    return Image.open(io.BytesIO(data))


def load_image(value) -> Image.Image:
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, str):
        if value.startswith("data:"):
            return _decode_data_uri(value)
        if Path(value).is_file():
            return Image.open(value)
        raise ValueError(f"Unsupported image reference: {value!r}")
    if isinstance(value, np.ndarray):
        return Image.fromarray(value)
    if isinstance(value, dict):
        url = value.get("url") or value.get("image_url")
        if isinstance(url, dict):
            url = url.get("url")
        if isinstance(url, str):
            return load_image(url)
    raise ValueError(f"Unsupported image input type: {type(value).__name__}")


class KimiVLImageProcessor:
    """Prepare Kimi-VL square patch inputs and integer image grids."""

    def __init__(
        self,
        patch_size: int = 14,
        merge_kernel_size: tuple[int, int] = (2, 2),
        max_patches: int = 4096,
        **kwargs,
    ):
        if not isinstance(patch_size, int) or patch_size < 1:
            raise ValueError("patch_size must be a positive integer")
        if len(merge_kernel_size) != 2 or any(
            not isinstance(size, int) or size < 1 for size in merge_kernel_size
        ):
            raise ValueError("merge_kernel_size must contain two positive integers")
        self.patch_size = patch_size
        self.merge_kernel_size = tuple(merge_kernel_size)
        self.max_patches = int(max_patches)

    @classmethod
    def from_config(cls, config):
        vision = config.vision_config
        return cls(
            patch_size=vision.patch_size,
            merge_kernel_size=tuple(vision.merge_kernel_size),
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        from .configuration_kimi_vl import KimiVLConfig

        root = Path(pretrained_model_name_or_path)
        data = {}
        if root.is_dir():
            for filename in ("preprocessor_config.json", "processor_config.json"):
                path = root / filename
                if path.is_file():
                    loaded = json.loads(path.read_text())
                    data.update(
                        {key: value for key, value in loaded.items() if key in (
                            "patch_size", "merge_kernel_size", "max_patches"
                        )}
                    )
        if "patch_size" not in data:
            config = KimiVLConfig.from_pretrained(
                pretrained_model_name_or_path, **kwargs
            )
            return cls.from_config(config)
        return cls(
            patch_size=data.get("patch_size", 14),
            merge_kernel_size=tuple(data.get("merge_kernel_size", (2, 2))),
            max_patches=data.get("max_patches", 4096),
        )

    def save_pretrained(self, save_directory):
        root = Path(save_directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "image_processor_type": "KimiVLImageProcessor",
                    "patch_size": self.patch_size,
                    "merge_kernel_size": list(self.merge_kernel_size),
                    "max_patches": self.max_patches,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )

    def _prepare(self, value, padding: bool):
        image = load_image(value)
        if image.mode != "RGB":
            image = image.convert("RGB")
        width, height = image.size
        patch = self.patch_size
        patches = (height // patch) * (width // patch)
        if patches < 1:
            raise ValueError("Image is smaller than one patch")
        if patches > self.max_patches:
            scale = math.sqrt(self.max_patches / patches)
            image = image.resize(
                (max(1, int(width * scale)), max(1, int(height * scale))),
                Image.Resampling.BICUBIC,
            )
        if padding:
            merge_height, merge_width = self.merge_kernel_size
            block_height, block_width = patch * merge_height, patch * merge_width
            target_width = ((image.width + block_width - 1) // block_width) * block_width
            target_height = ((image.height + block_height - 1) // block_height) * block_height
            if (target_width, target_height) != image.size:
                canvas = Image.new("RGB", (target_width, target_height), (0, 0, 0))
                canvas.paste(image, (0, 0))
                image = canvas
        else:
            crop_width = (image.width // patch) * patch
            crop_height = (image.height // patch) * patch
            if crop_width < patch or crop_height < patch:
                raise ValueError("Image is smaller than one patch")
            left = (image.width - crop_width) // 2
            top = (image.height - crop_height) // 2
            image = image.crop((left, top, left + crop_width, top + crop_height))

        width, height = image.size
        grid_width = width // patch
        grid_height = height // patch
        if grid_width >= 512 or grid_height >= 512:
            raise ValueError(
                "Kimi-VL rejects an image patch dimension at or above 512"
            )

        array = np.asarray(image, dtype=np.float32)
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        tensor = 2.0 * (tensor / 255.0) - 1.0
        patches_tensor = (
            tensor.reshape(3, grid_height, patch, grid_width, patch)
            .permute(1, 3, 0, 2, 4)
            .reshape(-1, 3, patch, patch)
        )
        return patches_tensor, (grid_height, grid_width)

    def __call__(
        self,
        images=None,
        padding: bool = True,
        return_tensors: str | None = None,
        **kwargs,
    ):
        if images is None:
            raise ValueError("images are required")
        if isinstance(images, (Image.Image, np.ndarray, str, dict)):
            images = [images]
        elif isinstance(images, (list, tuple)):
            images = list(images)
        else:
            raise ValueError("images must be an image or a list of images")
        if not images:
            raise ValueError("At least one image is required")
        prepared = [self._prepare(image, bool(padding)) for image in images]
        pixel_values = torch.cat([item[0] for item in prepared], dim=0)
        image_grid_hws = torch.tensor(
            [item[1] for item in prepared], dtype=torch.int64
        )
        if return_tensors == "pt":
            return {
                "pixel_values": pixel_values,
                "image_grid_hws": image_grid_hws,
            }
        if return_tensors is None:
            return {
                "pixel_values": [item[0] for item in prepared],
                "image_grid_hws": [item[1] for item in prepared],
            }
        raise ValueError(f"Unsupported return_tensors={return_tensors!r}")


__all__ = ["KimiVLImageProcessor", "load_image"]
