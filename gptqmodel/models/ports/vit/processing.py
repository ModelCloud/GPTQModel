# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..dinov2.processing import Dinov2Processor
from ..runtime import TorchvisionBackend
from ..runtime.image_utils import PILImageResampling


class ViTImageProcessor(TorchvisionBackend):
    model_input_names = ["pixel_values"]
    resample = PILImageResampling.BILINEAR
    image_mean = [0.5] * 3
    image_std = [0.5] * 3
    size = {"height": 224, "width": 224}
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True


class ViTProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(ViTImageProcessor.load(src, **kwargs))
