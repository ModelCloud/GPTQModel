# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Image preprocessing for the Step3-VL-10B / Step Robotics processor."""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from os import PathLike
from typing import Any, TypedDict

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from ..runtime import BatchFeature, ImageProcessingMixin


IMAGE_SIZE = 728
PATCH_SIZE = 504
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
MIN_SHORT_EDGE = 32
MAX_LONG_EDGE = 3024
PAD_ASPECT_THRESHOLD = 4.0
NO_CROP_ASPECT_THRESHOLD = 1.5


class Step3VLImageProcessorKwargs(TypedDict, total=False):
    image_size: int
    patch_size: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    do_convert_rgb: bool


def _to_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, np.ndarray):
        return Image.fromarray(value)
    if isinstance(value, bytes):
        value = BytesIO(value)
    if isinstance(value, (str, PathLike, BytesIO)):
        with Image.open(value) as opened:
            return opened.copy()
    raise TypeError(f"Unsupported image input type: {type(value)!r}")


def _pad_short_edge(image: Image.Image) -> Image.Image:
    width, height = image.size
    long_edge, short_edge = max(width, height), min(width, height)
    if short_edge < MIN_SHORT_EDGE and long_edge / short_edge > PAD_ASPECT_THRESHOLD:
        side = long_edge
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(image, (0, 0))
        return canvas
    return image


def _limit_long_edge(image: Image.Image) -> Image.Image:
    width, height = image.size
    if max(width, height) <= MAX_LONG_EDGE:
        return image
    if width >= height:
        new_width = MAX_LONG_EDGE
        new_height = max(1, int(height * MAX_LONG_EDGE / width))
    else:
        new_height = MAX_LONG_EDGE
        new_width = max(1, int(width * MAX_LONG_EDGE / height))
    return image.resize((new_width, new_height), Image.Resampling.BILINEAR)


def _tile_count(length: int, tile: int) -> int:
    whole = length // tile
    remainder = length - whole * tile
    if remainder * 5 > tile:
        whole += 1
    return max(whole, 1)


def crop_layout(width: int, height: int) -> tuple[int | None, int, int]:
    """Return ``(tile, columns, rows)`` for the crop grid.

    ``tile`` is ``None`` when the image must be used as a single global image
    without crop tiles.
    """

    long_edge, short_edge = max(width, height), min(width, height)
    aspect = long_edge / short_edge
    if long_edge <= IMAGE_SIZE:
        if aspect <= NO_CROP_ASPECT_THRESHOLD:
            return None, 0, 0
        tile = short_edge
    else:
        tile = min(PATCH_SIZE, short_edge) if aspect > PAD_ASPECT_THRESHOLD else PATCH_SIZE
    columns = _tile_count(width, tile)
    rows = _tile_count(height, tile)
    return tile, columns, rows


def _to_tensor(image: Image.Image, mean, std, side: int) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    if tensor.shape[-2:] != (side, side):
        tensor = F.interpolate(
            tensor,
            size=(side, side),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
    return tensor


class Step3VLImageProcessor(ImageProcessingMixin):
    valid_kwargs = Step3VLImageProcessorKwargs

    def __init__(
        self,
        image_size: int = IMAGE_SIZE,
        patch_size: int = PATCH_SIZE,
        image_mean: Sequence[float] = IMAGE_MEAN,
        image_std: Sequence[float] = IMAGE_STD,
        do_convert_rgb: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.image_mean = tuple(float(value) for value in image_mean)
        self.image_std = tuple(float(value) for value in image_std)
        self.do_convert_rgb = bool(do_convert_rgb)

    def _prepare_one(self, image: Any) -> dict[str, Any]:
        image = _to_image(image)
        if self.do_convert_rgb:
            image = image.convert("RGB")
        elif image.mode != "RGB":
            raise ValueError("Step3-VL requires RGB images when do_convert_rgb=False")
        global_image = _limit_long_edge(_pad_short_edge(image))
        width, height = global_image.size
        pixel = _to_tensor(
            global_image, self.image_mean, self.image_std, self.image_size
        )

        tile, columns, rows = crop_layout(width, height)
        crops: list[torch.Tensor] = []
        newline_mask: list[bool] = []
        if tile is not None:
            resized_width = columns * tile
            resized_height = rows * tile
            if (resized_width, resized_height) != (width, height):
                crop_source = global_image.resize(
                    (resized_width, resized_height),
                    Image.Resampling.BILINEAR,
                )
            else:
                crop_source = global_image
            total = columns * rows
            for row in range(rows):
                for column in range(columns):
                    box = (
                        column * tile,
                        row * tile,
                        (column + 1) * tile,
                        (row + 1) * tile,
                    )
                    tile_image = crop_source.crop(box)
                    crops.append(
                        _to_tensor(
                            tile_image,
                            self.image_mean,
                            self.image_std,
                            self.patch_size,
                        )
                    )
                    index = row * columns + column
                    newline_mask.append(
                        column == columns - 1 and index != total - 1
                    )
        return {
            "pixel": pixel,
            "crops": crops,
            "num_patches": len(crops),
            "newline_mask": newline_mask,
        }

    def __call__(self, images, **kwargs) -> BatchFeature:
        if images is None:
            return BatchFeature()
        if isinstance(images, (list, tuple)):
            flat: list[Any] = []
            for item in images:
                if isinstance(item, (list, tuple)):
                    flat.extend(item)
                else:
                    flat.append(item)
        else:
            flat = [images]
        if not flat:
            return BatchFeature()
        prepared = [self._prepare_one(image) for image in flat]
        pixel_values = torch.cat([item["pixel"] for item in prepared], dim=0)
        num_patches = torch.tensor(
            [item["num_patches"] for item in prepared], dtype=torch.long
        )
        data: dict[str, Any] = {
            "pixel_values": pixel_values,
            "num_patches": num_patches,
        }
        crops = [
            tensor
            for item in prepared
            for tensor in item["crops"]
        ]
        if crops:
            data["patch_pixel_values"] = torch.cat(crops, dim=0)
            data["patch_newline_mask"] = torch.tensor(
                [
                    flag
                    for item in prepared
                    for flag in item["newline_mask"]
                ],
                dtype=torch.bool,
            )
        return BatchFeature(data)

    def preprocess(self, images, **kwargs) -> BatchFeature:
        return self(images, **kwargs)


__all__ = ["Step3VLImageProcessor", "Step3VLImageProcessorKwargs"]
