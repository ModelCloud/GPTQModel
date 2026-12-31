# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from tokenicer.compat.tokenization.legacy_bert import BertTokenizer

from ...processing import save_tokenizer
from ..runtime import ProcessorMixin
from ..vit.processing import ViTImageProcessor


class ChineseCLIPProcessor(ProcessorMixin):
    model_input_names = ["pixel_values", "input_ids", "attention_mask", "token_type_ids"]

    def __init__(self, image_processor, tokenizer):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        from ....utils.loading import load_tokenizer
        from .configuration import ChineseCLIPConfig

        if tokenizer is None:
            config = config or ChineseCLIPConfig.load(src, **kwargs)
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        return cls(ViTImageProcessor.load(src, **kwargs), tokenizer)

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, images=None, text=None, *, return_tensors="pt", padding=True, **kwargs):
        if images is None:
            return self.tokenizer(text, padding=padding, return_tensors=return_tensors, **kwargs)
        inputs = self.image_processor(images, return_tensors=return_tensors)
        if text is not None:
            inputs.update(self.tokenizer(text, padding=padding, return_tensors=return_tensors, **kwargs))
        return inputs


__all__ = ["BertTokenizer", "ChineseCLIPProcessor"]
