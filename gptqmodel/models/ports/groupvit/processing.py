# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ...processing import save_tokenizer
from ..native.clip.image_processing_clip import CLIPImageProcessor
from ..runtime import ProcessorMixin
from .configuration import GroupViTConfig


class GroupViTProcessor(ProcessorMixin):
    image_processor_class = CLIPImageProcessor
    config_class = GroupViTConfig

    def __init__(self, image_processor, tokenizer):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        from ....utils.loading import load_tokenizer

        if tokenizer is None:
            config = cls.config_class.load(src, **kwargs) if config is None else config
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        return cls(cls.image_processor_class.load(src, **kwargs), tokenizer)

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, images, text=None, *, return_tensors="pt", **kwargs):
        pixels = self.image_processor(images, return_tensors=return_tensors, **kwargs)
        if text is not None:
            pixels.update(
                self.tokenizer(text, padding=True, return_token_type_ids=False, return_tensors=return_tensors)
            )
        return pixels
