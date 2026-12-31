# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..dinov2.processing import Dinov2ImageProcessor, Dinov2Processor
from ..runtime.image_utils import PILImageResampling
from ..runtime.processing import ImagesKwargs
from ..segformer.processing import SegformerImageProcessor


class MobileViTImageKwargs(ImagesKwargs, total=False):
    do_flip_channel_order: bool


class MobileViTImageProcessor(Dinov2ImageProcessor):
    valid_kwargs = MobileViTImageKwargs
    model_input_names = ["pixel_values"]
    resample = PILImageResampling.BILINEAR
    size = {"shortest_edge": 288}
    crop_size = {"height": 256, "width": 256}
    do_normalize = False
    do_flip_channel_order = True
    post_process_semantic_segmentation = staticmethod(SegformerImageProcessor.post_process_semantic_segmentation)

    def __init__(self, **kwargs):
        # Older Apple checkpoints use do_flip_channels.
        if "do_flip_channels" in kwargs:
            kwargs.setdefault("do_flip_channel_order", kwargs.pop("do_flip_channels"))
        super().__init__(**kwargs)

    def _preprocess(self, images, *, do_flip_channel_order, **kwargs):
        if do_flip_channel_order:
            images = [image.flip(0) for image in images]
        return super()._preprocess(images, **kwargs)


class MobileViTProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(MobileViTImageProcessor.load(src, **kwargs))

    def post_process_semantic_segmentation(self, outputs, target_sizes=None):
        return self.image_processor.post_process_semantic_segmentation(outputs, target_sizes)
