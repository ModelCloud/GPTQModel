# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Combine native image batches with Tokenicer OPT prompts."""

from ..blip.processing import BlipImageProcessor, BlipProcessingOptions
from ..runtime import BatchFeature, ProcessorMixin
from .configuration import Blip2Config


class Blip2ImageProcessor(BlipImageProcessor):
    size = {"height": 224, "width": 224}


class Blip2Processor(ProcessorMixin):
    valid_processor_kwargs = BlipProcessingOptions
    config_class = Blip2Config

    def __init__(self, image_processor, tokenizer, num_query_tokens, image_token_id=None, **kwargs):
        super().__init__(image_processor, tokenizer, **kwargs)
        self.num_query_tokens = num_query_tokens
        self.image_token_id = image_token_id
        if image_token_id is not None and tokenizer.convert_tokens_to_ids("<image>") != image_token_id:
            raise ValueError("BLIP-2 tokenizer image token disagrees with the model configuration")

    @classmethod
    def load(cls, src, config=None, **kwargs):
        if config is None:
            config = cls.config_class.load(src, **cls._component_options(kwargs))
        kwargs["num_query_tokens"] = config.num_query_tokens
        kwargs["image_token_id"] = config.image_token_id
        return super().load(src, config=config, **kwargs)

    def __call__(self, images=None, text=None, **kwargs):
        if images is None and text is None:
            raise ValueError("Supply BLIP-2 images or text")
        options = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)
        text_options = options["text_kwargs"]
        return_tensors = text_options.pop("return_tensors", None)
        prefix_count = self.num_query_tokens if images is not None and self.image_token_id is not None else 0
        inputs = self._process_text(text, text_options, "<image>", prefix_count)
        if images is not None:
            inputs.update(self.image_processor(images, **options["images_kwargs"]))
        return BatchFeature(inputs, tensor_type=return_tensors)

    def _process_text(self, text, options, prefix_token, prefix_count):
        if text is None:
            return {}
        prompts = [text] if isinstance(text, str) else text
        options["return_token_type_ids"] = False
        inputs = self._query_tokens(prompts, options)
        if prefix_count and options.get("max_length") is not None:
            remaining = options["max_length"] - prefix_count
            if remaining <= 0:
                raise ValueError("BLIP maximum length must leave space for media slots and text")
            options["max_length"] = remaining
        inputs.update(self.tokenizer(prompts, **options))
        if prefix_count:
            slots = self.tokenizer(prefix_token * prefix_count, add_special_tokens=False, return_token_type_ids=False)
            for key in ("input_ids", "attention_mask"):
                if key in inputs:
                    inputs[key] = [slots[key] + row for row in inputs[key]]
        return inputs

    def _query_tokens(self, prompts, text_options):
        return {}
