# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..dinov2.processing import Dinov2Processor
from ..runtime.image_processing_backends import PilBackend
from ..runtime.image_utils import PILImageResampling


class ViTHybridImageProcessor(PilBackend):
    model_input_names = ["pixel_values"]
    do_resize = True
    size = {"shortest_edge": 384}
    default_to_square = False
    resample = PILImageResampling.BICUBIC
    do_center_crop = True
    crop_size = {"height": 384, "width": 384}
    do_convert_rgb = True
    do_rescale = True
    do_normalize = True
    image_mean = [0.5] * 3
    image_std = [0.5] * 3


class ViTHybridProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(ViTHybridImageProcessor.load(src, **kwargs))
