# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Image type checks and channel-dimension inference shared by the ports."""

from __future__ import annotations

import numpy as np

from . import logging
from .generic import ExplicitEnum, is_numpy_array, is_torch_tensor
from .import_utils import is_vision_available


if is_vision_available():
    import PIL.Image


logger = logging.get_logger(__name__)


class ChannelDimension(ExplicitEnum):
    FIRST = "channels_first"
    LAST = "channels_last"


def is_pil_image(img) -> bool:
    return is_vision_available() and isinstance(img, PIL.Image.Image)


def is_valid_image(img) -> bool:
    return is_pil_image(img) or is_numpy_array(img) or is_torch_tensor(img)


def is_valid_list_of_images(images: list) -> bool:
    return bool(images) and all(is_valid_image(image) for image in images)


def infer_channel_dimension_format(
    image: np.ndarray, num_channels: int | tuple[int, ...] | None = None
) -> ChannelDimension:
    """Infer whether an image or video array is channels-first or channels-last."""

    num_channels = (1, 3) if num_channels is None else num_channels
    num_channels = (num_channels,) if isinstance(num_channels, int) else num_channels

    if image.ndim == 3:
        first_dim, last_dim = 0, 2
    elif image.ndim == 4:
        first_dim, last_dim = 1, 3
    elif image.ndim == 5:
        first_dim, last_dim = 2, 4
    else:
        raise ValueError(f"Unsupported number of image dimensions: {image.ndim}")

    if image.shape[first_dim] in num_channels and image.shape[last_dim] in num_channels:
        logger.warning(
            f"The channel dimension is ambiguous. Got image shape {image.shape}. Assuming channels are the first dimension."
        )
        return ChannelDimension.FIRST
    if image.shape[first_dim] in num_channels:
        return ChannelDimension.FIRST
    if image.shape[last_dim] in num_channels:
        return ChannelDimension.LAST
    raise ValueError("Unable to infer channel dimension format")


__all__ = [
    "ChannelDimension",
    "infer_channel_dimension_format",
    "is_pil_image",
    "is_valid_image",
    "is_valid_list_of_images",
]
