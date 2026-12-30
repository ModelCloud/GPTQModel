# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..conditional_detr.processing import ConditionalDetrImageProcessor
from ..detr.processing import DetrProcessor


class RfDetrImageProcessor(ConditionalDetrImageProcessor):
    size = {"height": 384, "width": 384}
    detection_limit = None

    def _preprocess(self, images, *, do_rescale, rescale_factor, **kwargs):
        # Rescaling after interpolation can change the ranking of proposal queries.
        if do_rescale:
            images = [image.float() * rescale_factor for image in images]
        return super()._preprocess(images, do_rescale=False, rescale_factor=rescale_factor, **kwargs)

    def resize(self, image, size, resample=None, **kwargs):
        # Preserve sub-pixel values when shrinking the original image to the fixed grid.
        return super().resize(image.float(), size, resample=resample, antialias=False)


class RfDetrProcessor(DetrProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(RfDetrImageProcessor.load(src, **kwargs))
