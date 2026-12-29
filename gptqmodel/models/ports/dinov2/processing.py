# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..runtime import ProcessorMixin, TorchvisionBackend
from ..runtime.image_utils import PILImageResampling


class Dinov2ImageProcessor(TorchvisionBackend):
    do_resize = True
    size = {"shortest_edge": 256}
    default_to_square = False
    resample = PILImageResampling.BICUBIC
    do_center_crop = True
    crop_size = {"height": 224, "width": 224}
    do_convert_rgb = True
    do_rescale = True
    do_normalize = True
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]


class Dinov2Processor(ProcessorMixin):
    model_input_names = ["pixel_values"]

    def __init__(self, image_processor):
        super().__init__(image_processor=image_processor)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(Dinov2ImageProcessor.load(src, **kwargs))

    def save(self, dst, **kwargs):
        return self.image_processor.save(dst, **kwargs)

    def __call__(self, images, *, return_tensors="pt", **kwargs):
        return self.image_processor(images, return_tensors=return_tensors, **kwargs)
