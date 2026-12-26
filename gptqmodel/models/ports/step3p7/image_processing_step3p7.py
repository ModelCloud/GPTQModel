# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Step-3.7-Flash image preprocessing with deterministic bilinear resampling."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image

from ..runtime import BaseImageProcessor, BatchFeature
from ..runtime.image_utils import load_image


_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_FIXED_BITS = 26
_FIXED_ONE = 1 << _FIXED_BITS
_FIXED_HALF = 1 << (_FIXED_BITS - 1)


def _snap_dimension(length: int, window: int, threshold: float = 0.2) -> int:
    count = length // window
    remainder = length - count * window
    if remainder > threshold * window:
        count += 1
    return max(1, count) * window


def plan_image_resize(
    width: int,
    height: int,
    *,
    min_short_side: int = 32,
    max_long_side: int = 3024,
    high_aspect: float = 4.0,
    local_aspect: float = 1.5,
    global_window: int = 504,
    snap_threshold: float = 0.2,
) -> dict[str, int | None]:
    """Return the global/local crop geometry for a source image."""

    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")

    padded_width, padded_height = width, height
    short = min(padded_width, padded_height)
    long = max(padded_width, padded_height)
    if short < min_short_side and long / short > high_aspect:
        padded_width = padded_height = long

    width, height = padded_width, padded_height
    long = max(width, height)
    if long > max_long_side:
        scale = max_long_side / long
        width = int(width * scale)
        height = int(height * scale)

    short = min(width, height)
    long = max(width, height)
    aspect = long / short
    if long <= 728:
        window = short if aspect > local_aspect else None
    else:
        window = global_window
        if aspect > high_aspect:
            window = min(window, short)

    if window is None:
        snapped_width, snapped_height = width, height
        columns = rows = 0
    else:
        snapped_width = _snap_dimension(width, window, snap_threshold)
        snapped_height = _snap_dimension(height, window, snap_threshold)
        columns = snapped_width // window
        rows = snapped_height // window

    return {
        "padded_width": padded_width,
        "padded_height": padded_height,
        "width": width,
        "height": height,
        "window": window,
        "columns": columns,
        "rows": rows,
        "snapped_width": snapped_width,
        "snapped_height": snapped_height,
    }


def _resample_axis(values: np.ndarray, axis: int, out_size: int) -> np.ndarray:
    in_size = values.shape[axis]
    scale = in_size / out_size
    filterscale = max(1.0, scale)
    support = filterscale
    centers = (np.arange(out_size, dtype=np.float64) + 0.5) * scale
    xmin = np.floor(centers - support + 0.5).astype(np.int64)
    xmax = np.floor(centers + support + 0.5).astype(np.int64)
    xmin = np.clip(xmin, 0, in_size)
    xmax = np.clip(xmax, 0, in_size)

    out_shape = list(values.shape)
    out_shape[axis] = out_size
    result = np.empty(out_shape, dtype=np.int64)
    source = values.astype(np.int64, copy=False)

    for index in range(out_size):
        lo, hi = int(xmin[index]), int(xmax[index])
        positions = np.arange(lo, hi, dtype=np.float64) + 0.5
        weights = np.clip(
            1.0 - np.abs(positions - centers[index]) / filterscale,
            0.0,
            None,
        )
        total = weights.sum()
        if total == 0.0:
            weights = np.zeros_like(weights)
            weights[max(0, lo - lo)] = 1.0
        else:
            weights = weights / total
        fixed = np.floor(weights * _FIXED_ONE + 0.5).astype(np.int64)

        if axis == 0:
            part = np.tensordot(fixed, source[lo:hi], axes=([0], [0]))
        else:
            selection = [slice(None)] * source.ndim
            selection[axis] = slice(lo, hi)
            part = np.tensordot(
                source[tuple(selection)], fixed, axes=([axis], [0])
            )
        part = (part + _FIXED_HALF) >> _FIXED_BITS
        if axis == 0:
            result[index] = part
        else:
            result[(slice(None),) * axis + (index,)] = part

    return np.clip(result, 0, 255)


def _resize_bilinear_26(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Separable two-pass 26-bit triangle resampling, horizontal then vertical."""

    source_height, source_width = image.shape[:2]
    if source_height == height and source_width == width:
        return np.asarray(image, dtype=np.uint8)
    intermediate = _resample_axis(image, 1, width) if source_width != width else image
    result = _resample_axis(intermediate, 0, height) if source_height != height else intermediate
    return np.clip(result, 0, 255).astype(np.uint8)


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (0, 0, 0))
        background.paste(image, mask=image.getchannel("A"))
        return background
    return image.convert("RGB")


def _normalize_chw(array: np.ndarray, mean, std) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).float()
    tensor = tensor / 255.0
    mean_tensor = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_tensor) / std_tensor


class Step3p7ImageProcessor(BaseImageProcessor):
    """Global 728 view plus row-major 504 local crops."""

    model_type = "step3p7"
    model_input_names = [
        "pixel_values",
        "pixel_values_local",
        "num_local_patches",
        "patch_newline_masks",
    ]

    def __init__(
        self,
        image_size: int = 728,
        local_size: int = 504,
        patch_size: int = 14,
        patch_token_len: int = 1,
        image_mean: Sequence[float] = _CLIP_MEAN,
        image_std: Sequence[float] = _CLIP_STD,
        min_short_side: int = 32,
        max_long_side: int = 3024,
        high_aspect: float = 4.0,
        local_aspect: float = 1.5,
        snap_threshold: float = 0.2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.image_size = int(image_size)
        self.local_size = int(local_size)
        self.patch_size = int(patch_size)
        self.patch_token_len = int(patch_token_len)
        self.image_mean = [float(value) for value in image_mean]
        self.image_std = [float(value) for value in image_std]
        self.min_short_side = int(min_short_side)
        self.max_long_side = int(max_long_side)
        self.high_aspect = float(high_aspect)
        self.local_aspect = float(local_aspect)
        self.snap_threshold = float(snap_threshold)

    def to_dict(self):
        data = super().to_dict()
        data.pop("_valid_kwargs_names", None)
        data["image_processor_type"] = type(self).__name__
        return data

    @staticmethod
    def _as_images(images) -> list[Image.Image]:
        if isinstance(images, Image.Image):
            return [images]
        if isinstance(images, str):
            return [load_image(images)]
        if isinstance(images, (list, tuple)):
            result = []
            for image in images:
                result.extend(Step3p7ImageProcessor._as_images(image))
            return result
        raise TypeError(
            "Step3p7ImageProcessor expects PIL images or image sources"
        )

    @staticmethod
    def _patch_rows(token_len: int) -> int:
        if token_len <= 0:
            return 0
        side = int(math.isqrt(token_len))
        return side if side * side == token_len else 1

    def preprocess(self, images, return_tensors=None, **kwargs):
        image_list = self._as_images(images)
        if not image_list:
            raise ValueError("Step3p7ImageProcessor requires at least one image")

        image_size = int(kwargs.pop("image_size", self.image_size))
        local_size = int(kwargs.pop("local_size", self.local_size))
        patch_token_len = int(kwargs.pop("patch_token_len", self.patch_token_len))
        mean = kwargs.pop("image_mean", self.image_mean)
        std = kwargs.pop("image_std", self.image_std)
        kwargs.pop("return_tensors", None)
        if kwargs:
            raise TypeError(f"Unexpected image processor kwargs: {sorted(kwargs)}")

        global_views = []
        local_views = []
        counts = []
        for image in image_list:
            image = _to_rgb(image)
            width, height = image.size
            plan = plan_image_resize(
                width,
                height,
                min_short_side=self.min_short_side,
                max_long_side=self.max_long_side,
                high_aspect=self.high_aspect,
                local_aspect=self.local_aspect,
                global_window=local_size,
                snap_threshold=self.snap_threshold,
            )

            padded_width = int(plan["padded_width"])
            padded_height = int(plan["padded_height"])
            if (padded_width, padded_height) != (width, height):
                padded = Image.new("RGB", (padded_width, padded_height), (0, 0, 0))
                padded.paste(image, (0, 0))
                image = padded

            source = np.asarray(image, dtype=np.uint8)
            global_array = _resize_bilinear_26(source, image_size, image_size)
            global_views.append(_normalize_chw(global_array, mean, std))

            window = plan["window"]
            columns = int(plan["columns"])
            rows = int(plan["rows"])
            if window is None or rows == 0 or columns == 0:
                counts.append(0)
                continue

            snapped_width = int(plan["snapped_width"])
            snapped_height = int(plan["snapped_height"])
            resized = _resize_bilinear_26(source, snapped_height, snapped_width)
            crop_count = 0
            for row in range(rows):
                top = row * window
                for column in range(columns):
                    left = column * window
                    crop = resized[top : top + window, left : left + window]
                    local = _resize_bilinear_26(crop, local_size, local_size)
                    local_views.append(_normalize_chw(local, mean, std))
                    crop_count += 1
            counts.append(crop_count)

        max_local = max(counts, default=0)
        newline_enabled = (
            patch_token_len > 1
            and self._patch_rows(patch_token_len) > 1
        )
        masks = torch.zeros((len(image_list), max_local), dtype=torch.bool)
        if newline_enabled:
            for index, count in enumerate(counts):
                if count:
                    masks[index, :count] = True

        data = {
            "pixel_values": torch.stack(global_views, dim=0),
            "pixel_values_local": (
                torch.stack(local_views, dim=0)
                if local_views
                else torch.empty(
                    (0, 3, local_size, local_size), dtype=torch.float32
                )
            ),
            "num_local_patches": torch.tensor(counts, dtype=torch.int64),
            "patch_newline_masks": masks,
        }
        return BatchFeature(data=data, tensor_type=return_tensors)

    def __call__(self, images, return_tensors=None, **kwargs):
        return self.preprocess(images, return_tensors=return_tensors, **kwargs)


__all__ = ["Step3p7ImageProcessor", "plan_image_resize"]
