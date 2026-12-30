# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from ..dinov2.processing import Dinov2Processor
from ..runtime import BatchFeature, TorchvisionBackend
from ..runtime.processing import ImagesKwargs


class Swin2SRImageKwargs(ImagesKwargs, total=False):
    size_divisor: int


class Swin2SRImageProcessor(TorchvisionBackend):
    valid_kwargs = Swin2SRImageKwargs
    do_rescale = True
    do_pad = True
    size_divisor = 8

    def __init__(self, **kwargs):
        if "pad_size" in kwargs and isinstance(kwargs["pad_size"], int):
            kwargs.setdefault("size_divisor", kwargs.pop("pad_size"))
        super().__init__(**kwargs)

    def _preprocess(self, images, *, size_divisor, do_pad, do_rescale, rescale_factor, return_tensors, **kwargs):
        if size_divisor < 1:
            raise ValueError("Swin2SR size_divisor must be positive")
        output = []
        for image in images:
            if do_rescale:
                image = self.rescale(image, rescale_factor)
            if do_pad:
                # Symmetric padding repeats the edge and advances even a complete window.
                for axis in (-2, -1):
                    length = image.shape[axis]
                    stop = length + size_divisor - length % size_divisor
                    index = torch.arange(stop, device=image.device) % (2 * length)
                    image = image.index_select(axis, torch.minimum(index, 2 * length - 1 - index))
            output.append(image)
        return BatchFeature({"pixel_values": output}, tensor_type=return_tensors)


class Swin2SRProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(Swin2SRImageProcessor.load(src, **kwargs))
