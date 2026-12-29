# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..dinov2.processing import Dinov2ImageProcessor, Dinov2Processor
from ..runtime.image_utils import PILImageResampling


class MobileViTImageProcessor(Dinov2ImageProcessor):
    model_input_names = ["pixel_values"]
    resample = PILImageResampling.BILINEAR
    size = {"shortest_edge": 288}
    crop_size = {"height": 256, "width": 256}
    do_normalize = False
    do_flip_channels = True

    def _preprocess(self, images, **kwargs):
        if self.do_flip_channels:
            images = [image.flip(0) for image in images]
        return super()._preprocess(images, **kwargs)


class MobileViTProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(MobileViTImageProcessor.load(src, **kwargs))
