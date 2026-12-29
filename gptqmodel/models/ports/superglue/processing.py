# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torchvision.transforms.functional import rgb_to_grayscale

from ..dinov2.processing import Dinov2Processor
from ..runtime import TorchvisionBackend
from ..runtime.image_utils import PILImageResampling


class SuperGlueImageProcessor(TorchvisionBackend):
    size = {"height": 480, "width": 640}
    do_resize = True
    do_rescale = True
    do_normalize = False
    do_convert_rgb = True
    resample = PILImageResampling.BILINEAR

    def __call__(self, images, *, return_tensors="pt", **kwargs):
        if not isinstance(images, (tuple, list)) or not images:
            raise ValueError("Supply an image pair or batch of pairs")
        pairs = images if isinstance(images[0], (tuple, list)) else [images]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError("Each pair requires two images")
        result = super().__call__([image for pair in pairs for image in pair], return_tensors=return_tensors, **kwargs)
        result["pixel_values"] = rgb_to_grayscale(result.pixel_values, num_output_channels=3).unflatten(0, (-1, 2))
        return result


class SuperGlueProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(SuperGlueImageProcessor.load(src, **kwargs))
