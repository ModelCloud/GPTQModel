# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Image and video processor bases and size helpers shared by the ports.

The image/video processor bases stay framework-owned: ports subclass them
directly, and framework mixins check ``isinstance(size, SizeDict)`` (see
``ImageProcessingMixin._standardize_kwargs``) and type-check processor
instances. A package copy of ``SizeDict`` would make framework-produced sizes
foreign to the port processors, so ``SizeDict`` is re-exported from
``runtime.image_utils`` and only the pure size helpers are package-owned.
The feature-extraction bases live in ``runtime.feature_extraction`` and are
package-owned.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from transformers.image_processing_backends import PilBackend, TorchvisionBackend
from transformers.image_processing_base import ImageProcessingMixin
from transformers.image_processing_utils import BaseImageProcessor
from transformers.video_processing_utils import BaseVideoProcessor

from . import logging
from .feature_extraction import FeatureExtractionMixin, SequenceFeatureExtractor
from .image_utils import SizeDict, get_image_size


logger = logging.get_logger(__name__)

VALID_SIZE_DICT_KEYS = (
    {"height", "width"},
    {"shortest_edge"},
    {"shortest_edge", "longest_edge"},
    {"longest_edge"},
    {"max_height", "max_width"},
    {"min_pixels", "max_pixels"},
)


def is_valid_size_dict(size_dict) -> bool:
    if not isinstance(size_dict, dict):
        return False
    size_dict_keys = set(size_dict.keys())
    return any(size_dict_keys == allowed_keys for allowed_keys in VALID_SIZE_DICT_KEYS)


def convert_to_size_dict(
    size: int | Iterable[int] | None = None,
    max_size: int | None = None,
    default_to_square: bool = True,
    height_width_order: bool = True,
) -> dict[str, int]:
    if isinstance(size, int) and default_to_square:
        if max_size is not None:
            raise ValueError("Cannot specify both size as an int, with default_to_square=True and max_size")
        return {"height": size, "width": size}
    if isinstance(size, int) and not default_to_square:
        size_dict = {"shortest_edge": size}
        if max_size is not None:
            size_dict["longest_edge"] = max_size
        return size_dict
    if isinstance(size, (tuple, list)) and height_width_order:
        return {"height": size[0], "width": size[1]}
    if isinstance(size, (tuple, list)) and not height_width_order:
        return {"height": size[1], "width": size[0]}
    if size is None and max_size is not None:
        if default_to_square:
            raise ValueError("Cannot specify both default_to_square=True and max_size")
        return {"longest_edge": max_size}
    raise ValueError(f"Could not convert size input to size dict: {size}")


def get_size_dict(
    size: int | Iterable[int] | dict[str, int] | SizeDict | None = None,
    max_size: int | None = None,
    height_width_order: bool = True,
    default_to_square: bool = True,
    param_name: str = "size",
) -> dict:
    """Convert a legacy ``size`` argument into the canonical size dictionary."""
    if not isinstance(size, dict | SizeDict):
        size_dict = convert_to_size_dict(size, max_size, default_to_square, height_width_order)
        logger.info(
            f"{param_name} should be a dictionary with one of the following sets of keys: {VALID_SIZE_DICT_KEYS}, got {size}."
            f" Converted to {size_dict}.",
        )
    elif isinstance(size, SizeDict):
        size_dict = dict(size)
    else:
        size_dict = size

    if not is_valid_size_dict(size_dict):
        raise ValueError(
            f"{param_name} must have one of the following set of keys: {VALID_SIZE_DICT_KEYS}, got {size_dict.keys()}"
        )
    return size_dict


def select_best_resolution(original_size: tuple, possible_resolutions: list) -> tuple:
    """Pick the resolution that maximizes effective area and minimizes wasted area."""
    original_height, original_width = original_size
    best_fit = None
    max_effective_resolution = 0
    min_wasted_resolution = float("inf")

    for height, width in possible_resolutions:
        scale = min(width / original_width, height / original_height)
        downscaled_width, downscaled_height = int(original_width * scale), int(original_height * scale)
        effective_resolution = min(downscaled_width * downscaled_height, original_width * original_height)
        wasted_resolution = (width * height) - effective_resolution

        if effective_resolution > max_effective_resolution or (
            effective_resolution == max_effective_resolution and wasted_resolution < min_wasted_resolution
        ):
            max_effective_resolution = effective_resolution
            min_wasted_resolution = wasted_resolution
            best_fit = (height, width)

    return best_fit


def get_patch_output_size(image, target_resolution, input_data_format):
    """Output size of ``image`` after resizing to ``target_resolution``."""
    original_height, original_width = get_image_size(image, channel_dim=input_data_format)
    target_height, target_width = target_resolution

    scale_w = target_width / original_width
    scale_h = target_height / original_height

    if scale_w < scale_h:
        new_width = target_width
        new_height = min(math.ceil(original_height * scale_w), target_height)
    else:
        new_height = target_height
        new_width = min(math.ceil(original_width * scale_h), target_width)

    return new_height, new_width


__all__ = [
    "BaseImageProcessor",
    "BaseVideoProcessor",
    "FeatureExtractionMixin",
    "ImageProcessingMixin",
    "PilBackend",
    "SequenceFeatureExtractor",
    "TorchvisionBackend",
    "VALID_SIZE_DICT_KEYS",
    "convert_to_size_dict",
    "get_patch_output_size",
    "get_size_dict",
    "is_valid_size_dict",
    "select_best_resolution",
]
