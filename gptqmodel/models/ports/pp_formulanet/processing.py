# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare formula images and delegate LaTeX decoding to Tokenicer."""

from ...processing import save_tokenizer
from ..nougat.processing import NougatImageProcessor
from ..runtime import ProcessorMixin
from .configuration import PPFormulaNetConfig


class PPFormulaNetImageProcessor(NougatImageProcessor):
    size = {"height": 768, "width": 768}
    image_mean = [0.7931, 0.7931, 0.7931]
    image_std = [0.1738, 0.1738, 0.1738]


class PPFormulaNetProcessor(ProcessorMixin):
    model_input_names = ["pixel_values"]

    def __init__(self, image_processor, tokenizer):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        from ....utils.loading import load_tokenizer

        if tokenizer is None:
            if config is None:
                config = PPFormulaNetConfig.load(src, **kwargs)
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        return cls(PPFormulaNetImageProcessor.load(src, **kwargs), tokenizer)

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, images, *, return_tensors="pt", **kwargs):
        return self.image_processor(images, return_tensors=return_tensors, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)
