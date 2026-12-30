# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..dinov2.processing import Dinov2ImageProcessor, Dinov2Processor
from ..runtime import BatchFeature
from ..runtime.image_utils import PILImageResampling


class SegGptImageProcessor(Dinov2ImageProcessor):
    size = {"height": 448, "width": 448}
    do_center_crop = False

    def preprocess(self, images, prompt_images, prompt_masks, *, return_tensors="pt", **kwargs):
        rgb = super().preprocess
        masks = rgb(prompt_masks, resample=PILImageResampling.NEAREST, return_tensors="pt").pixel_values
        return BatchFeature(
            {
                "pixel_values": rgb(images, return_tensors="pt").pixel_values,
                "prompt_pixel_values": rgb(prompt_images, return_tensors="pt").pixel_values,
                "prompt_masks": masks,
            },
            tensor_type=return_tensors,
        )


class SegGptProcessor(Dinov2Processor):
    model_input_names = ["pixel_values", "prompt_pixel_values", "prompt_masks"]

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(SegGptImageProcessor.load(src, **kwargs))
