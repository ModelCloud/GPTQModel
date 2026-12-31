# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare single-line OCR images and optional target text."""

from ...processing import save_tokenizer
from ..runtime import (
    IMAGENET_STANDARD_MEAN,
    IMAGENET_STANDARD_STD,
    PILImageResampling,
    ProcessorMixin,
    TorchvisionBackend,
)
from ..runtime.processing import ProcessingKwargs
from .configuration import TrOCRImageTextConfig


class TrOCRImageProcessor(TorchvisionBackend):
    size = {"height": 384, "width": 384}
    default_to_square = True
    resample = PILImageResampling.BILINEAR
    image_mean = IMAGENET_STANDARD_MEAN
    image_std = IMAGENET_STANDARD_STD
    do_resize = True
    do_rescale = True
    do_normalize = True


class TrOCRProcessingOptions(ProcessingKwargs, total=False):
    _defaults = {"text_kwargs": {"return_token_type_ids": False}}


class TrOCRProcessor(ProcessorMixin):
    valid_processor_kwargs = TrOCRProcessingOptions

    def __init__(self, image_processor, tokenizer):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        from ....utils.loading import load_tokenizer

        if tokenizer is None:
            if config is None:
                config = TrOCRImageTextConfig.load(src, **kwargs)
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        return cls(TrOCRImageProcessor.load(src, **kwargs), tokenizer)

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, images=None, text=None, **kwargs):
        if images is None and text is None:
            raise ValueError("Supply a TrOCR image or target text")
        options = self._merge_kwargs(self.valid_processor_kwargs, tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)
        pixels = None if images is None else self.image_processor(images, **options["images_kwargs"])
        if text is None:
            return pixels
        tokens = self.tokenizer(text, **options["text_kwargs"])
        if pixels is None:
            return tokens
        pixels["labels"] = tokens["input_ids"]
        return pixels

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)
