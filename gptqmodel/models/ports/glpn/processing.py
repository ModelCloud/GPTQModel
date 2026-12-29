# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..depth_anything.processing import DepthAnythingImageProcessor, DepthAnythingProcessor
from ..runtime.image_utils import PILImageResampling, SizeDict


class GLPNImageProcessor(DepthAnythingImageProcessor):
    resample = PILImageResampling.BILINEAR
    do_normalize = False
    size_divisor = 32

    def _preprocess(self, images, *, size_divisor, ensure_multiple_of, **kwargs):
        return super()._preprocess(images, size_divisor=size_divisor, ensure_multiple_of=size_divisor, **kwargs)

    def _resize_target(self, shape, size, keep_aspect_ratio, multiple):
        if not multiple or multiple < 1 or min(shape) < multiple:
            raise ValueError("GLPN requires each image dimension to cover at least one positive size_divisor")
        height, width = (dim - dim % multiple for dim in shape)
        return SizeDict(height=height, width=width)


class GLPNProcessor(DepthAnythingProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(GLPNImageProcessor.load(src, **kwargs))
