# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F

from ..dinov2.processing import Dinov2Processor
from ..runtime import BatchFeature, TorchvisionBackend


class VitMatteImageProcessor(TorchvisionBackend):
    do_resize = False
    size_divisibility = 32
    image_mean = [0.5] * 3
    image_std = [0.5] * 3

    def preprocess(self, images, trimaps, *, return_tensors="pt", **kwargs):
        rgb = (
            super()
            .preprocess(images, do_pad=False, do_rescale=True, do_normalize=True, return_tensors="pt")
            .pixel_values
        )
        masks = (
            super()
            .preprocess(trimaps, do_pad=False, do_rescale=True, do_normalize=False, return_tensors="pt")
            .pixel_values
        )
        if masks.shape[1] != 1:
            raise ValueError("Expected a single-channel trimap")
        s = self.size_divisibility
        x = torch.cat((rgb, masks), 1)
        return BatchFeature(
            {"pixel_values": F.pad(x, (0, -x.shape[-1] % s, 0, -x.shape[-2] % s))}, tensor_type=return_tensors
        )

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
