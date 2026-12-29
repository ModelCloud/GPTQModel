# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..runtime import ProcessorMixin, TorchvisionBackend
from ..runtime.image_utils import PILImageResampling


class SwinImageProcessor(TorchvisionBackend):
    model_input_names = ["pixel_values"]
    default_to_square = True
    resample = PILImageResampling.BICUBIC
    size = {"height": 224, "width": 224}
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_pad = False
    do_convert_rgb = True
    image_mean = (0.485, 0.456, 0.406)
    image_std = (0.229, 0.224, 0.225)


class SwinProcessor(ProcessorMixin):
    model_input_names = ["pixel_values"]

    def __init__(self, image_processor):
        super().__init__(image_processor=image_processor)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(SwinImageProcessor.load(src, **kwargs))

    def save(self, dst, **kwargs):
        return self.image_processor.save(dst, **kwargs)

    def __call__(self, images, *, return_tensors="pt", **kwargs):
        return self.image_processor(images, return_tensors=return_tensors, **kwargs)
