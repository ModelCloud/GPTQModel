# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare RGB images for checkpoints using the Torch-backed CLIP image processor."""

import math
import platform

import torch
from torch.nn import functional as F

from .checkpoint_metadata import checkpoint_config


_RGB_MEAN = (0.48145466, 0.4578275, 0.40821073)
_RGB_STD = (0.26862954, 0.26130258, 0.27577711)
_RESAMPLE_MODES = {0: "nearest-exact", 2: "bilinear", 3: "bicubic"}


def center_crop(image, height, width):
    """Take a centered crop on the final two axes, padding missing pixels with zeros."""
    if height is None or width is None:
        raise ValueError("Center crop requires a height and width")
    h, w = image.shape[-2:]
    dh, dw = max(height - h, 0), max(width - w, 0)
    if dh or dw:
        image = F.pad(image, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))
    top = (image.shape[-2] - height) // 2
    left = (image.shape[-1] - width) // 2
    return image[..., top : top + height, left : left + width]


def _size(value, shortest):
    if isinstance(value, int):
        value = {"shortest_edge": value} if shortest else {"height": value, "width": value}
    if not isinstance(value, dict) or not all(type(n) is int and n > 0 for n in value.values()):
        raise ValueError(f"Expected positive integer image dimensions, got {value}")
    if set(value) == {"height", "width"}:
        return value["height"], value["width"]
    if shortest and set(value) == {"shortest_edge"}:
        return value["shortest_edge"]
    raise ValueError(f"Unsupported CLIP image size {value}")


def _rgb_tensor(image, convert_rgb):
    if isinstance(image, torch.Tensor):
        if image.ndim != 3 or image.shape[0] != 3 or image.dtype != torch.uint8:
            raise ValueError("Expected a uint8 RGB tensor in CHW format")
        if min(image.shape[-2:]) == 0:
            raise ValueError("Expected nonempty image dimensions")
        return image
    from PIL import Image

    if not isinstance(image, Image.Image):
        raise TypeError("Expected a Pillow image or uint8 RGB tensor")
    if image.mode != "RGB" or image.info.get("transparency") is not None:
        if not convert_rgb and image.mode != "RGB":
            raise ValueError("Expected an RGB image when do_convert_rgb is disabled")
        if convert_rgb:
            if "A" in image.getbands() or image.info.get("transparency") is not None:
                background = Image.new("RGBA", image.size, "white")
                image = Image.alpha_composite(background, image.convert("RGBA"))
            image = image.convert("RGB")
    return (
        torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        .reshape(image.height, image.width, 3)
        .permute(2, 0, 1)
    )


def _resize_rgb(batch, size, mode):
    if size is None or batch.shape[-2:] == size:
        return batch
    # ATen provides native byte bicubic on CPU and optimized byte bilinear on SIMD CPUs.
    native = mode == "nearest-exact" or batch.device.type == "cpu" and (
        mode == "bicubic" or platform.machine() in ("arm64", "aarch64")
        or torch.backends.cpu.get_cpu_capability() in ("AVX2", "AVX512")
    )
    options = {} if mode == "nearest-exact" else {"antialias": True, "align_corners": False}
    values = F.interpolate(batch if native else batch.float(), size=size, mode=mode, **options)
    return values if native else values.clamp_(0, 255).round_().to(torch.uint8)


def _rgb_normalization(config):
    scale = config.get("rescale_factor", 1 / 255) if config.get("do_rescale", True) else None
    normalize = config.get("do_normalize", True)
    mean = config.get("image_mean", _RGB_MEAN)
    std = config.get("image_std", _RGB_STD)
    if normalize:
        for values, name in ((mean, "image_mean"), (std, "image_std")):
            channels = [values] if isinstance(values, (int, float)) else values
            if (
                not isinstance(channels, (tuple, list)) or len(channels) not in (1, 3)
                or not all(
                    isinstance(v, (float, int)) and math.isfinite(v) and (name != "image_std" or v != 0)
                    for v in channels
                )
            ):
                raise ValueError(f"Invalid RGB normalization parameter {name}")
    if scale is not None and (not math.isfinite(scale) or scale == 0):
        raise ValueError("Expected a finite nonzero RGB rescale_factor")
    return scale, normalize, mean, std


def _normalize_rgb(batch, scale, normalize, mean, std):
    if normalize:
        mean = torch.as_tensor(mean, dtype=torch.float32, device=batch.device).reshape(-1, 1, 1)
        std = torch.as_tensor(std, dtype=torch.float32, device=batch.device).reshape(-1, 1, 1)
        if scale is not None:
            mean, std = mean * (1 / scale), std * (1 / scale)
        return (batch.float() - mean) / std
    return batch if scale is None else batch * scale


class ClipImagePreprocessor:
    """Return batched NCHW pixel_values from Pillow images or uint8 RGB CHW/NCHW tensors."""

    @classmethod
    def from_checkpoint(cls, directory):
        """Load the local processor_config.json image section or legacy preprocessor_config.json."""
        processor = checkpoint_config(directory, "processor_config.json", optional=True) or {}
        return cls._from_processor_config(directory, processor)

    @classmethod
    def _from_processor_config(cls, directory, processor):
        image = processor.get("image_processor")
        if image is None:
            image = checkpoint_config(directory, "preprocessor_config.json")
        return cls(image)

    def __init__(self, config):
        if not isinstance(config, dict) or config.get(
            "image_processor_type", config.get("feature_extractor_type")
        ) not in ("CLIPImageProcessor", "CLIPImageProcessorFast", "CLIPFeatureExtractor"):
            raise ValueError("Expected a CLIP image processor configuration")
        if config.get("do_pad") or config.get("data_format", "channels_first") != "channels_first":
            raise ValueError("Standalone CLIP supports unpadded channels_first output")
        size = 224 if config.get("use_square_size") else config.get("size", 224)
        self.size = _size(size, not config.get("use_square_size")) if config.get("do_resize", True) else None
        self.crop = _size(config.get("crop_size", 224), False) if config.get("do_center_crop", True) else None
        self.mode = _RESAMPLE_MODES.get(config.get("resample", 3))
        if self.size and self.mode is None:
            raise ValueError("Standalone CLIP supports nearest, bilinear, and bicubic resizing")
        self.convert_rgb = config.get("do_convert_rgb", True)
        self.scale, self.normalize, self.mean, self.std = _rgb_normalization(config)

    def _resize(self, image):
        h, w = image.shape[-2:]
        target = self.size
        if isinstance(target, int):
            target = (target, target * w // h) if h <= w else (target * h // w, target)
        return _resize_rgb(image.unsqueeze(0), target, self.mode)[0]

    def __call__(self, images):
        if isinstance(images, torch.Tensor) and images.ndim == 4:
            images = images.unbind()
        elif not isinstance(images, (list, tuple)):
            images = [images]
        if not images:
            raise ValueError("Expected at least one image")
        pixels = []
        for image in images:
            image = self._resize(_rgb_tensor(image, self.convert_rgb))
            if self.crop:
                image = center_crop(image, *self.crop)
            if pixels and image.shape != pixels[0].shape:
                raise ValueError("Images must have matching processed dimensions to form a batch")
            pixels.append(image)
        return _normalize_rgb(torch.stack(pixels), self.scale, self.normalize, self.mean, self.std)
