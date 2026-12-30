# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..conditional_detr.processing import ConditionalDetrImageProcessor
from ..detr.processing import DetrProcessor


class RfDetrImageProcessor(ConditionalDetrImageProcessor):
    size = {"height": 384, "width": 384}
    detection_limit = None

    def resize(self, image, size, resample=None, **kwargs):
        # Preserve sub-pixel values when shrinking the original image to the fixed grid.
        return super().resize(image.float(), size, resample=resample, antialias=False)


class RfDetrProcessor(DetrProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(RfDetrImageProcessor.load(src, **kwargs))
