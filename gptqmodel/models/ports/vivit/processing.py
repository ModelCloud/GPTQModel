# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..runtime.image_processing_backends import PilBackend
from ..videomae.processing import VideoBatchMixin, VideoMAEProcessor


class VivitImageProcessor(VideoBatchMixin, PilBackend):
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

    def rescale(self, image, scale, **kwargs):
        return super().rescale(image, scale, **kwargs) - 1


class VivitProcessor(VideoMAEProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(VivitImageProcessor.load(src, **kwargs))
