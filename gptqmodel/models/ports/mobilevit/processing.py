# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..dinov2.processing import Dinov2ImageProcessor, Dinov2Processor
from ..runtime.image_utils import PILImageResampling
from ..segformer.processing import SegformerImageProcessor


class MobileViTImageProcessor(Dinov2ImageProcessor):
    model_input_names = ["pixel_values"]
    resample = PILImageResampling.BILINEAR
    size = {"shortest_edge": 288}
    crop_size = {"height": 256, "width": 256}
    do_normalize = False
    do_flip_channels = True
    post_process_semantic_segmentation = staticmethod(SegformerImageProcessor.post_process_semantic_segmentation)

    def _preprocess(self, images, **kwargs):
        if self.do_flip_channels:
            images = [image.flip(0) for image in images]
        return super()._preprocess(images, **kwargs)


class MobileViTProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(MobileViTImageProcessor.load(src, **kwargs))

    def post_process_semantic_segmentation(self, outputs, target_sizes=None):
        return self.image_processor.post_process_semantic_segmentation(outputs, target_sizes)
