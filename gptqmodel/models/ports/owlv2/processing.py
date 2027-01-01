# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Rescale before padding so black margins remain part of the detection canvas."""

from math import ceil

import torch
from torch.nn import functional as F

from ..owlvit.processing import OwlViTImageProcessor, OwlViTProcessor, OwlViTVisionProcessor
from ..runtime import BatchFeature
from ..runtime.image_utils import PILImageResampling
from .configuration import Owlv2Config


def _resize_square(image, side):
    extent = image.shape[-1]
    if extent > side:
        from torchvision.transforms.v2.functional import gaussian_blur

        sigma = 0.5 * (extent / side - 1)
        image = gaussian_blur(image, kernel_size=2 * ceil(3 * sigma) + 1, sigma=sigma)
    return F.interpolate(image[None], size=side, mode="bilinear", align_corners=False)[0]


class Owlv2ImageProcessor(OwlViTImageProcessor):
    do_pad = True
    resample = PILImageResampling.BILINEAR
    size = {"height": 960, "width": 960}

    def _preprocess(
        self, images, *, size, do_resize, do_pad, do_rescale, rescale_factor,
        do_normalize, image_mean, image_std, return_tensors, **kwargs,
    ):
        if not do_pad or not size.height or size.height != size.width or size.height < 2:
            raise ValueError("OWLv2 requires square padding and a square target of at least two pixels")
        pixels = []
        for image in images:
            height, width = image.shape[-2:]
            if not image.numel():
                raise ValueError("OWLv2 requires nonempty images")
            side = max(height, width)
            image = image.float()
            if do_rescale:
                image = image * rescale_factor
            image = F.pad(image, (0, side - width, 0, side - height))
            if do_resize:
                image = _resize_square(image, size.height)
            if do_normalize:
                image = self.normalize(image, image_mean, image_std)
            pixels.append(image)
        return BatchFeature({"pixel_values": torch.stack(pixels)}, tensor_type=return_tensors)

    @staticmethod
    def _scale_sizes(sizes):
        return sizes.amax(-1, keepdim=True).expand_as(sizes)


class Owlv2Processor(OwlViTProcessor):
    image_processor_class = Owlv2ImageProcessor
    config_class = Owlv2Config


class Owlv2VisionProcessor(OwlViTVisionProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(Owlv2ImageProcessor.load(src, **kwargs))
