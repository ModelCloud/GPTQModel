# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare captioning images and optional Tokenicer text prefixes."""

from ..dinov2.processing import Dinov2Processor
from ..runtime import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, PILImageResampling, ProcessorMixin, TorchvisionBackend
from ..runtime.processing import ProcessingKwargs


class BlipImageProcessor(TorchvisionBackend):
    size = {"height": 384, "width": 384}
    default_to_square = True
    resample = PILImageResampling.BICUBIC
    image_mean = OPENAI_CLIP_MEAN
    image_std = OPENAI_CLIP_STD
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True


class BlipProcessingOptions(ProcessingKwargs, total=False):
    _defaults = {"text_kwargs": {"return_token_type_ids": False}}


class BlipProcessor(ProcessorMixin):
    valid_processor_kwargs = BlipProcessingOptions
    unused_input_names = ["token_type_ids"]

    def __init__(self, image_processor, tokenizer, **kwargs):
        super().__init__(image_processor, tokenizer, **kwargs)


class BlipVisionProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(BlipImageProcessor.load(src, **kwargs))
