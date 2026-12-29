# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..dinov2.processing import Dinov2ImageProcessor, Dinov2Processor
from ..runtime.image_utils import PILImageResampling


class DINOv3ViTImageProcessor(Dinov2ImageProcessor):
    size = {"height": 224, "width": 224}
    default_to_square = True
    resample = PILImageResampling.BILINEAR
    do_center_crop = False

    def _preprocess(self, images, *, do_rescale, rescale_factor, **kwargs):
        # DINOv3 resizes floating-point pixels before channel normalization.
        if do_rescale:
            images = [self.rescale(image, rescale_factor) for image in images]
        return super()._preprocess(images, do_rescale=False, rescale_factor=rescale_factor, **kwargs)


class DINOv3ViTProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(DINOv3ViTImageProcessor.load(src, **kwargs))
