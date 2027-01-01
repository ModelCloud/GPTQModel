# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from copy import copy

from ..runtime.image_processing_backends import PilBackend
from ..videomae.processing import VideoBatchMixin, VideoMAEProcessor


class VivitImageProcessor(VideoBatchMixin, PilBackend):
    offset = True
    do_resize = True
    default_to_square = False
    do_center_crop = True
    crop_size = {"height": 224, "width": 224}
    do_convert_rgb = True
    do_rescale = True
    rescale_factor = 2 / 255
    do_normalize = True
    image_mean = [0.5] * 3
    image_std = [0.5] * 3

    def preprocess(self, images, *, offset=None, **kwargs):
        # PilBackend calls rescale without forwarding per-call options.
        processor = self
        if offset is not None and offset != self.offset:
            processor = copy(self)
            processor.offset = offset
        return super(VivitImageProcessor, processor).preprocess(images, **kwargs)

    def rescale(self, image, scale, *, offset=None, **kwargs):
        scaled = super().rescale(image, scale, **kwargs)
        use_offset = self.offset if offset is None else offset
        return scaled - 1 if use_offset else scaled


class VivitProcessor(VideoMAEProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(VivitImageProcessor.load(src, **kwargs))
