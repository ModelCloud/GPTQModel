# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Clean-room implementation from cleanroom/paddleocr_vl/SPEC.md; see NOTICE.
"""Dynamic-resolution bicubic patch image processor for PaddleOCR-VL."""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image

from ..runtime import BaseImageProcessor, BatchFeature


DEFAULT_MIN_PIXELS = 28 * 28 * 144
DEFAULT_MAX_PIXELS = 28 * 28 * 1280


def _round_multiple(value: float, factor: int) -> int:
    # Python's round resolves exact halves toward the even quotient, matching
    # the published ties-to-even rounding rule.
    return int(round(value / factor)) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[int, int]:
    if height < 1 or width < 1:
        raise ValueError(f"Image dimensions must be positive, got {height}x{width}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"Image aspect ratio must not exceed 200, got {height}x{width}")

    if height < factor:
        width = int(round(width * factor / height))
        height = factor
    if width < factor:
        height = int(round(height * factor / width))
        width = factor
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"Image aspect ratio must not exceed 200, got {height}x{width}")

    rounded_height = _round_multiple(height, factor)
    rounded_width = _round_multiple(width, factor)
    area = rounded_height * rounded_width
    if area > max_pixels:
        beta = math.sqrt(max_pixels / (height * width))
        rounded_height = max(factor, math.floor(height * beta / factor) * factor)
        rounded_width = max(factor, math.floor(width * beta / factor) * factor)
    elif area < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        rounded_height = max(factor, math.ceil(height * beta / factor) * factor)
        rounded_width = max(factor, math.ceil(width * beta / factor) * factor)
    return rounded_height, rounded_width


def _to_pil_rgb(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu()
        if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
            image = image.permute(1, 2, 0)
        array = image.numpy()
    elif isinstance(image, np.ndarray):
        array = image
    else:
        raise TypeError(
            "PaddleOCRVLImageProcessor expects PIL images, NumPy HWC arrays, or Torch tensors; "
            f"got {type(image).__name__}"
        )
    if array.ndim == 3 and array.shape[0] == 3 and array.shape[-1] != 3:
        array = np.transpose(array, (1, 2, 0))
    if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Image array must be HWC RGB(A), got shape {tuple(array.shape)}")
    if array.dtype != np.uint8:
        values = array.astype(np.float32)
        if np.nanmax(values) <= 1.0 and np.nanmin(values) >= 0.0:
            values = values * 255.0
        array = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    return Image.fromarray(array[..., :3], mode="RGB")


class PaddleOCRVLImageProcessor(BaseImageProcessor):
    model_type = "paddleocr_vl"
    model_input_names = ["pixel_values", "image_grid_thw"]

    def __init__(
        self,
        patch_size: int = 14,
        merge_size: int | None = None,
        spatial_merge_size: int = 2,
        temporal_patch_size: int = 2,
        tokens_per_second: int = 2,
        image_size: int = 384,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        size=None,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        do_resize: bool = True,
        do_rescale: bool = True,
        do_normalize: bool = True,
        rescale_factor: float = 1.0 / 255.0,
        resample: int = 3,
        **kwargs,
    ):
        if merge_size is not None:
            spatial_merge_size = merge_size
        if not isinstance(patch_size, int) or patch_size < 1:
            raise ValueError(f"patch_size must be a positive integer, got {patch_size!r}")
        if not isinstance(spatial_merge_size, int) or spatial_merge_size < 1:
            raise ValueError(f"merge_size must be a positive integer, got {spatial_merge_size!r}")
        if size is not None:
            if isinstance(size, dict):
                min_pixels = min_pixels if min_pixels is not None else size.get("shortest_edge")
                max_pixels = max_pixels if max_pixels is not None else size.get("longest_edge")
            elif isinstance(size, (list, tuple)) and len(size) == 2:
                # (height, width) is not an area bound; retain explicit bounds.
                pass
        min_pixels = DEFAULT_MIN_PIXELS if min_pixels is None else int(min_pixels)
        max_pixels = DEFAULT_MAX_PIXELS if max_pixels is None else int(max_pixels)
        if min_pixels <= 0 or max_pixels < min_pixels:
            raise ValueError(f"Invalid pixel bounds: min_pixels={min_pixels}, max_pixels={max_pixels}")
        if len(image_mean) != 3 or len(image_std) != 3:
            raise ValueError("image_mean and image_std must have three channel entries")
        if any(float(value) == 0.0 for value in image_std):
            raise ValueError("image_std entries must be non-zero")

        self.patch_size = int(patch_size)
        self.merge_size = int(spatial_merge_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.tokens_per_second = int(tokens_per_second)
        self.image_size = int(image_size)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.image_mean = [float(value) for value in image_mean]
        self.image_std = [float(value) for value in image_std]
        self.do_resize = bool(do_resize)
        self.do_rescale = bool(do_rescale)
        self.do_normalize = bool(do_normalize)
        self.rescale_factor = float(rescale_factor)
        self.resample = int(resample)
        super().__init__(**kwargs)

    def to_dict(self):
        return {
            "image_processor_type": type(self).__name__,
            "model_type": self.model_type,
            "patch_size": self.patch_size,
            "merge_size": self.merge_size,
            "spatial_merge_size": self.spatial_merge_size,
            "temporal_patch_size": self.temporal_patch_size,
            "tokens_per_second": self.tokens_per_second,
            "image_size": self.image_size,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
            "image_mean": list(self.image_mean),
            "image_std": list(self.image_std),
            "do_resize": self.do_resize,
            "do_rescale": self.do_rescale,
            "do_normalize": self.do_normalize,
            "rescale_factor": self.rescale_factor,
            "resample": self.resample,
        }

    def _prepare_images(self, images) -> list:
        if isinstance(images, (Image.Image, np.ndarray, torch.Tensor)):
            return [images]
        if not isinstance(images, (list, tuple)):
            raise ValueError("images must be a PIL image, array, tensor, or a list of them")
        if not images:
            raise ValueError("images must not be empty")
        prepared = []
        for item in images:
            if isinstance(item, (list, tuple)):
                raise ValueError("Nested image lists are not supported")
            prepared.append(item)
        return prepared

    def preprocess(self, images, return_tensors=None, **kwargs):
        patch_size = int(kwargs.get("patch_size", self.patch_size))
        merge_size = int(kwargs.get("merge_size", kwargs.get("spatial_merge_size", self.merge_size)))
        min_pixels = int(kwargs.get("min_pixels", self.min_pixels))
        max_pixels = int(kwargs.get("max_pixels", self.max_pixels))
        do_resize = bool(kwargs.get("do_resize", self.do_resize))
        do_rescale = bool(kwargs.get("do_rescale", self.do_rescale))
        do_normalize = bool(kwargs.get("do_normalize", self.do_normalize))
        rescale_factor = float(kwargs.get("rescale_factor", self.rescale_factor))
        image_mean = [float(value) for value in kwargs.get("image_mean", self.image_mean)]
        image_std = [float(value) for value in kwargs.get("image_std", self.image_std)]
        resample = kwargs.get("resample", Image.Resampling.BICUBIC)
        if isinstance(resample, int) and not isinstance(resample, Image.Resampling):
            try:
                resample = Image.Resampling(resample)
            except ValueError:
                resample = Image.Resampling.BICUBIC
        factor = patch_size * merge_size

        pixel_values = []
        grids = []
        for raw_image in self._prepare_images(images):
            image = _to_pil_rgb(raw_image)
            original_height, original_width = image.height, image.width
            if do_resize:
                target_height, target_width = smart_resize(
                    original_height,
                    original_width,
                    factor=factor,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                )
                image = image.resize((target_width, target_height), resample=resample)
            else:
                target_width, target_height = image.size

            if target_height % patch_size or target_width % patch_size:
                raise ValueError(
                    f"Image size {target_height}x{target_width} is not divisible by patch_size {patch_size}"
                )
            grid_height = target_height // patch_size
            grid_width = target_width // patch_size
            if grid_height % merge_size or grid_width % merge_size:
                raise ValueError(
                    f"Patch grid {grid_height}x{grid_width} must be divisible by merge_size {merge_size}"
                )

            array = np.asarray(image, dtype=np.float32)
            if do_rescale:
                array = array * rescale_factor
            if do_normalize:
                mean = np.asarray(image_mean, dtype=np.float32)
                std = np.asarray(image_std, dtype=np.float32)
                array = (array - mean) / std
            tensor = torch.from_numpy(array).permute(2, 0, 1)
            patches = (
                tensor.view(3, grid_height, patch_size, grid_width, patch_size)
                .permute(1, 3, 0, 2, 4)
                .reshape(grid_height * grid_width, 3, patch_size, patch_size)
            )
            pixel_values.append(patches)
            grids.append([1, grid_height, grid_width])

        data = {
            "pixel_values": torch.cat(pixel_values, dim=0),
            "image_grid_thw": np.asarray(grids, dtype=np.int64),
        }
        return BatchFeature(data=data, tensor_type=return_tensors)

    def __call__(self, images, return_tensors=None, **kwargs):
        return self.preprocess(images, return_tensors=return_tensors, **kwargs)


__all__ = ["DEFAULT_MAX_PIXELS", "DEFAULT_MIN_PIXELS", "PaddleOCRVLImageProcessor", "smart_resize"]
