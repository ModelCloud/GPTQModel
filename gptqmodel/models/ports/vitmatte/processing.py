# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F

from ..dinov2.processing import Dinov2Processor
from ..runtime import BatchFeature, TorchvisionBackend


class VitMatteImageProcessor(TorchvisionBackend):
    do_rescale = True
    do_normalize = True
    do_pad = True
    do_resize = False
    size_divisor = 32
    image_mean = [0.5] * 3
    image_std = [0.5] * 3

    def __init__(self, **kwargs):
        if "size_divisibility" in kwargs:
            kwargs.setdefault("size_divisor", kwargs.pop("size_divisibility"))
        super().__init__(**kwargs)

    def preprocess(self, images, trimaps, *, return_tensors="pt", **kwargs):
        do_pad = kwargs.pop("do_pad", self.do_pad)
        divisor = kwargs.pop("size_divisor", self.size_divisor)
        rgb = super().preprocess(images, do_pad=False, return_tensors="pt", **kwargs).pixel_values
        # Trimaps share the rescale factor but must retain their single channel and class values.
        mask_options = {**kwargs, "do_normalize": False, "do_convert_rgb": False}
        masks = super().preprocess(trimaps, do_pad=False, return_tensors="pt", **mask_options).pixel_values
        if masks.shape[1] != 1:
            raise ValueError("Expected a single-channel trimap")
        x = torch.cat((rgb, masks), 1)
        if do_pad:
            if divisor < 1:
                raise ValueError("VitMatte size_divisor must be positive")
            x = F.pad(x, (0, -x.shape[-1] % divisor, 0, -x.shape[-2] % divisor))
        return BatchFeature({"pixel_values": x}, tensor_type=return_tensors)

    def _prepare_images_structure(self, images, expected_ndims=3):
        # A grayscale trimap may omit the channel axis. The backend adds it in process_image.
        first = images[0] if isinstance(images, (list, tuple)) and images else images
        if getattr(first, "ndim", None) == 2:
            expected_ndims = 2
        return super()._prepare_images_structure(images, expected_ndims=expected_ndims)


class VitMatteProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(VitMatteImageProcessor.load(src, **kwargs))
