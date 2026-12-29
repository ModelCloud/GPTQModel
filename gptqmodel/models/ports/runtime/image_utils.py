# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Image type checks, batching helpers, and channel-dimension inference shared by the ports."""

from __future__ import annotations

import base64
import enum
import os
from collections.abc import Iterable
from dataclasses import astuple, dataclass, fields
from functools import partial
from io import BytesIO
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from . import logging
from .generic import ExplicitEnum, is_numpy_array, is_torch_tensor
from .import_utils import (
    is_torchcodec_greater_or_equal,
    is_torchcodec_usable,
    is_torchvision_available,
    is_torchvision_greater_or_equal,
    is_vision_available,
    requires,
    requires_backends,
)


if is_vision_available():
    import PIL.Image
    import PIL.ImageOps

    PILImageResampling = PIL.Image.Resampling
else:

    class PILImageResampling(enum.IntEnum):
        """Pillow's `Image.Resampling` filters, for a core install without Pillow.

        Processor classes name a filter as a class default, so the name must
        resolve for the module to import. The values match Pillow's, so a saved
        `resample` round-trips. Image work still needs Pillow and fails at the
        image boundary with an install hint.
        """

        NEAREST = 0
        LANCZOS = 1
        BILINEAR = 2
        BICUBIC = 3
        BOX = 4
        HAMMING = 5
        MKS2013 = 6
        MKS2021 = 7

if is_torchvision_available():
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import pil_to_tensor

    pil_torch_interpolation_mapping = {
        PILImageResampling.NEAREST: InterpolationMode.NEAREST_EXACT,
        PILImageResampling.BOX: InterpolationMode.BOX,
        PILImageResampling.BILINEAR: InterpolationMode.BILINEAR,
        PILImageResampling.HAMMING: InterpolationMode.HAMMING,
        PILImageResampling.BICUBIC: InterpolationMode.BICUBIC,
        PILImageResampling.LANCZOS: InterpolationMode.LANCZOS,
    }
    torch_pil_interpolation_mapping = {v: k for k, v in pil_torch_interpolation_mapping.items()}
else:
    pil_torch_interpolation_mapping = {}
    torch_pil_interpolation_mapping = {}

if TYPE_CHECKING:
    import torch


logger = logging.get_logger(__name__)

ImageInput = Union[
    "PIL.Image.Image", np.ndarray, "torch.Tensor", list["PIL.Image.Image"], list[np.ndarray], list["torch.Tensor"]
]


class ChannelDimension(ExplicitEnum):
    FIRST = "channels_first"
    LAST = "channels_last"


class ImageType(ExplicitEnum):
    PIL = "pillow"
    TORCH = "torch"
    NUMPY = "numpy"


def is_pil_image(img) -> bool:
    return is_vision_available() and isinstance(img, PIL.Image.Image)


def get_image_type(image) -> ImageType:
    if is_pil_image(image):
        return ImageType.PIL
    if is_torch_tensor(image):
        return ImageType.TORCH
    if is_numpy_array(image):
        return ImageType.NUMPY
    raise ValueError(f"Unrecognized image type {type(image)}")


def is_valid_image(img) -> bool:
    return is_pil_image(img) or is_numpy_array(img) or is_torch_tensor(img)


def is_valid_list_of_images(images: list) -> bool:
    return bool(images) and all(is_valid_image(image) for image in images)


def concatenate_list(input_list):
    if isinstance(input_list[0], list):
        return [item for sublist in input_list for item in sublist]
    if isinstance(input_list[0], np.ndarray):
        return np.concatenate(input_list, axis=0)
    return np.concatenate([item.detach().cpu().numpy() for item in input_list], axis=0)


def valid_images(imgs) -> bool:
    if isinstance(imgs, (list, tuple)):
        for img in imgs:
            if not valid_images(img):
                return False
    elif not is_valid_image(imgs):
        return False
    return True


def is_batched(img) -> bool:
    if isinstance(img, (list, tuple)):
        return is_valid_image(img[0])
    return False


def is_scaled_image(image: np.ndarray) -> bool:
    if image.dtype == np.uint8:
        return False
    return np.min(image) >= 0 and np.max(image) <= 1


def make_list_of_images(images, expected_ndims: int = 3) -> list[ImageInput]:
    if is_batched(images):
        return images
    if is_pil_image(images):
        return [images]
    if is_valid_image(images):
        if images.ndim == expected_ndims + 1:
            images = list(images)
        elif images.ndim == expected_ndims:
            images = [images]
        else:
            raise ValueError(
                f"Invalid image shape. Expected either {expected_ndims + 1} or {expected_ndims} dimensions, but got"
                f" {images.ndim} dimensions."
            )
        return images
    raise ValueError(
        f"Invalid image type. Expected either PIL.Image.Image, numpy.ndarray, or torch.Tensor, but got {type(images)}."
    )


def make_flat_list_of_images(images, expected_ndims: int = 3) -> ImageInput:
    if (
        isinstance(images, (list, tuple))
        and all(isinstance(images_i, (list, tuple)) for images_i in images)
        and all(is_valid_list_of_images(images_i) or not images_i for images_i in images)
    ):
        return [img for img_list in images for img in img_list]

    if isinstance(images, (list, tuple)) and is_valid_list_of_images(images):
        if is_pil_image(images[0]) or images[0].ndim == expected_ndims:
            return images
        if images[0].ndim == expected_ndims + 1:
            return [img for img_list in images for img in img_list]

    if is_valid_image(images):
        if is_pil_image(images) or images.ndim == expected_ndims:
            return [images]
        if images.ndim == expected_ndims + 1:
            return list(images)

    raise ValueError(f"Could not make a flat list of images from {images}")


def make_nested_list_of_images(images, expected_ndims: int = 3) -> list[ImageInput]:
    if (
        isinstance(images, (list, tuple))
        and all(isinstance(images_i, (list, tuple)) for images_i in images)
        and all(is_valid_list_of_images(images_i) or not images_i for images_i in images)
    ):
        return images

    if isinstance(images, (list, tuple)) and is_valid_list_of_images(images):
        if is_pil_image(images[0]) or images[0].ndim == expected_ndims:
            return [images]
        if images[0].ndim == expected_ndims + 1:
            return [list(image) for image in images]

    if is_valid_image(images):
        if is_pil_image(images) or images.ndim == expected_ndims:
            return [[images]]
        if images.ndim == expected_ndims + 1:
            return [list(images)]

    raise ValueError("Invalid input type. Must be a single image, a list of images, or a list of batches of images.")


def to_numpy_array(img) -> np.ndarray:
    if not is_valid_image(img):
        raise ValueError(f"Invalid image type: {type(img)}")
    if is_pil_image(img):
        return np.array(img)
    if is_torch_tensor(img):
        return img.detach().cpu().numpy()
    return np.asarray(img)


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


def get_channel_dimension_axis(image: np.ndarray, input_data_format: ChannelDimension | str | None = None) -> int:
    if input_data_format is None:
        input_data_format = infer_channel_dimension_format(image)
    if input_data_format == ChannelDimension.FIRST:
        return image.ndim - 3
    if input_data_format == ChannelDimension.LAST:
        return image.ndim - 1
    raise ValueError(f"Unsupported data format: {input_data_format}")


def get_image_size(
    image: Union[np.ndarray, "PIL.Image.Image"], channel_dim: ChannelDimension | None = None
) -> tuple[int, int]:
    if isinstance(image, PIL.Image.Image):
        return (image.height, image.width)
    if channel_dim is None:
        channel_dim = infer_channel_dimension_format(image)
    if channel_dim == ChannelDimension.FIRST:
        return image.shape[-2], image.shape[-1]
    if channel_dim == ChannelDimension.LAST:
        return image.shape[-3], image.shape[-2]
    raise ValueError(f"Unsupported data format: {channel_dim}")


def get_image_size_for_max_height_width(
    image_size: tuple[int, int],
    max_height: int,
    max_width: int,
) -> tuple[int, int]:
    """Return the aspect-preserving size that fits ``max_height`` x ``max_width``."""
    height, width = image_size
    height_scale = max_height / height
    width_scale = max_width / width
    min_scale = min(height_scale, width_scale)
    new_height = int(height * min_scale)
    new_width = int(width * min_scale)
    return new_height, new_width


def max_across_indices(values: Iterable[Any]) -> list[Any]:
    """Return the maximum value across all indices of an iterable of values."""
    return [max(values_i) for values_i in zip(*values)]


def get_max_height_width(
    images: list[Union["torch.Tensor", np.ndarray]],
    input_data_format: str | ChannelDimension = ChannelDimension.FIRST,
) -> list[int]:
    """Get the maximum height and width across all images in a batch."""
    if input_data_format == ChannelDimension.FIRST:
        _, max_height, max_width = max_across_indices([img.shape for img in images])
    elif input_data_format == ChannelDimension.LAST:
        max_height, max_width, _ = max_across_indices([img.shape for img in images])
    else:
        raise ValueError(f"Invalid channel dimension format: {input_data_format}")
    return (max_height, max_width)


def load_image(image: Union[str, "PIL.Image.Image"], timeout: float | None = None):
    """Load an image from a URL, local path, base64 string, or PIL image as an RGB PIL image."""
    from huggingface_hub.utils import httpx

    requires_backends(load_image, ["vision"])
    if isinstance(image, str):
        if image.startswith("http://") or image.startswith("https://"):
            image = PIL.Image.open(BytesIO(httpx.get(image, timeout=timeout, follow_redirects=True).content))
        elif os.path.isfile(image):
            image = PIL.Image.open(image)
        else:
            if image.startswith("data:image/"):
                image = image.split(",")[1]
            try:
                decoded = base64.decodebytes(image.encode())
                image = PIL.Image.open(BytesIO(decoded))
            except Exception as error:
                raise ValueError(
                    "Incorrect image source. Must be a valid URL starting with `http://` or `https://`, "
                    f"a valid path to an image file, or a base64 encoded string. Got {image}. Failed with {error}"
                ) from error
    elif not isinstance(image, PIL.Image.Image):
        raise TypeError(
            "Incorrect format used for image. Should be an url linking to an image, a base64 string, a local path, or a PIL image."
        )
    image = PIL.ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    return image


@requires(backends=("torchvision",))
def load_image_as_tensor(
    image: Union[str, "PIL.Image.Image"],
    timeout: float | None = None,
) -> "torch.Tensor":
    """Load an image directly to a ``[C, H, W]`` RGB uint8 tensor."""
    import torch
    from huggingface_hub.utils import httpx

    if is_torchcodec_greater_or_equal("0.16.0") and is_torchcodec_usable(decode="image"):
        from torchcodec.decoders import ImageReadMode, decode_image
    else:
        from torchvision.io import ImageReadMode, decode_image

        decode_image = partial(decode_image, apply_exif_orientation=True)

        if is_torchvision_greater_or_equal("0.29.0"):
            logger.warning_once(
                "Image decoding with `torchvision` is deprecated and will be removed in future versions. "
                "Please install `torchcodec>=0.16.0` instead."
            )

    if isinstance(image, str):
        if image.startswith("http://") or image.startswith("https://"):
            raw = httpx.get(image, timeout=timeout, follow_redirects=True).content
            buffer = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            return decode_image(buffer, mode=ImageReadMode.RGB)
        elif os.path.isfile(image):
            return decode_image(image, mode=ImageReadMode.RGB)
        else:
            if image.startswith("data:image/"):
                image = image.split(",")[1]
            try:
                raw = base64.decodebytes(image.encode())
            except Exception as error:
                raise ValueError(
                    "Incorrect image source. Must be a valid URL starting with `http://` or `https://`, "
                    f"a valid path to an image file, or a base64 encoded string. Got {image}. Failed with {error}"
                ) from error
            buffer = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            return decode_image(buffer, mode=ImageReadMode.RGB)
    elif isinstance(image, PIL.Image.Image):
        image = PIL.ImageOps.exif_transpose(image)
        return pil_to_tensor(image.convert("RGB"))
    else:
        raise TypeError(
            "Incorrect format used for image. Should be a URL, a local path, a base64 string, or a PIL image."
        )


def load_images(
    images: Union[list, tuple, str, "PIL.Image.Image"], timeout: float | None = None
) -> Union["PIL.Image.Image", list["PIL.Image.Image"], list[list["PIL.Image.Image"]]]:
    """Load images, handling a single image, a list, or a list of lists."""
    if isinstance(images, (list, tuple)):
        if len(images) and isinstance(images[0], (list, tuple)):
            return [[load_image(image, timeout=timeout) for image in image_group] for image_group in images]
        return [load_image(image, timeout=timeout) for image in images]
    return load_image(images, timeout=timeout)


def validate_preprocess_arguments(
    do_rescale: bool | None = None,
    rescale_factor: float | None = None,
    do_normalize: bool | None = None,
    image_mean: float | list[float] | None = None,
    image_std: float | list[float] | None = None,
    do_pad: bool | None = None,
    pad_size: dict[str, int] | int | None = None,
    do_center_crop: bool | None = None,
    crop_size: dict[str, int] | None = None,
    do_resize: bool | None = None,
    size: dict[str, int] | None = None,
    resample=None,
):
    if do_rescale and rescale_factor is None:
        raise ValueError("`rescale_factor` must be specified if `do_rescale` is `True`.")
    if do_pad and pad_size is None:
        raise ValueError(
            "Depending on the model, `size_divisor` or `pad_size` or `size` must be specified if `do_pad` is `True`."
        )
    if do_normalize and (image_mean is None or image_std is None):
        raise ValueError("`image_mean` and `image_std` must both be specified if `do_normalize` is `True`.")
    if do_center_crop and crop_size is None:
        raise ValueError("`crop_size` must be specified if `do_center_crop` is `True`.")
    if do_resize and not (size is not None and resample is not None):
        raise ValueError("`size` and `resample` must be specified if `do_resize` is `True`.")


def validate_kwargs(valid_processor_keys: list[str], captured_kwargs: list[str]):
    unused_keys = set(captured_kwargs).difference(set(valid_processor_keys))
    if unused_keys:
        unused_key_str = ", ".join(unused_keys)
        logger.warning(f"Unused or unrecognized kwargs: {unused_key_str}.")


@dataclass()
class SizeDict:
    """Hashable dictionary-like holder for image size information."""

    height: int | None = None
    width: int | None = None
    longest_edge: int | None = None
    shortest_edge: int | None = None
    max_height: int | None = None
    max_width: int | None = None
    min_pixels: int | None = None
    max_pixels: int | None = None

    def __getitem__(self, key):
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(f"Key {key} not found in SizeDict.")

    def get(self, key, default=None):
        if hasattr(self, key) and getattr(self, key) is not None:
            return getattr(self, key)
        return default

    def __iter__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None:
                yield field.name, value

    def __hash__(self):
        return hash(astuple(self))

    def __contains__(self, key):
        return hasattr(self, key) and getattr(self, key) is not None

    def __setitem__(self, key, value):
        if not hasattr(self, key):
            raise KeyError(f"Key {key} is not a valid field of SizeDict.")
        object.__setattr__(self, key, value)

    def __eq__(self, other):
        if isinstance(other, dict):
            return dict(self) == other
        if isinstance(other, SizeDict):
            return tuple(getattr(self, field.name) for field in fields(self)) == tuple(
                getattr(other, field.name) for field in fields(self)
            )
        return NotImplemented

    def __or__(self, other) -> "SizeDict":
        if isinstance(other, dict | SizeDict):
            merged = dict(self)
            merged.update(dict(other))
            return SizeDict(**merged)
        return NotImplemented

    def __ror__(self, other) -> dict:
        if isinstance(other, dict):
            merged = dict(other)
            merged.update(dict(self))
            return merged
        return NotImplemented


__all__ = [
    "ChannelDimension",
    "ImageInput",
    "ImageType",
    "PILImageResampling",
    "SizeDict",
    "concatenate_list",
    "get_channel_dimension_axis",
    "get_image_size",
    "get_image_size_for_max_height_width",
    "get_image_type",
    "get_max_height_width",
    "infer_channel_dimension_format",
    "is_batched",
    "is_pil_image",
    "is_scaled_image",
    "is_valid_image",
    "is_valid_list_of_images",
    "load_image",
    "load_image_as_tensor",
    "load_images",
    "make_flat_list_of_images",
    "make_list_of_images",
    "make_nested_list_of_images",
    "max_across_indices",
    "pil_torch_interpolation_mapping",
    "to_numpy_array",
    "torch_pil_interpolation_mapping",
    "valid_images",
    "validate_kwargs",
    "validate_preprocess_arguments",
]
