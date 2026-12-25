# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Processor, image processor and tokenizer adapter for dots.ocr."""

from __future__ import annotations

from ..native.qwen2.tokenization_qwen2 import Qwen2Tokenizer as _VendoredQwen2Tokenizer
from ..native.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
    Qwen2VLImageProcessorKwargs,
)
from ..qwen.tokenization_qwen2 import (
    Qwen2Tokenizer as _OwnedQwen2Tokenizer,
)
from ..qwen.tokenization_qwen2 import (
    load_owned_qwen2_provider,
)
from ..runtime import ProcessorMixin


DEFAULT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "<|system|>{{ message['content'] }}<|endofsystem|>\n"
    "{% elif message['role'] == 'user' %}"
    "{% if message['content'] is string %}"
    "<|user|>{{ message['content'] }}<|endofuser|>"
    "{% else %} {% for item in message['content'] %}"
    "{% if item['type'] == 'image' %}<|img|><|imgpad|><|endofimg|>"
    "{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}"
    "{% endfor %}{% endif %}"
    "{% elif message['role'] == 'assistant' %}"
    "<|assistant|>{{ message['content'] }}"
    "{% if not loop.last %}<|endofassistant|>{% endif %}"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt and messages[-1]['role'] != 'assistant' %}<|assistant|>{% endif %}"
)


class DotsImageProcessor(Qwen2VLImageProcessor):
    """Release image processing: 28-pixel grid, RGB CLIP normalization, 2x2 merge."""

    size = {"shortest_edge": 3136, "longest_edge": 11289600}
    image_mean = [0.48145466, 0.4578275, 0.40821073]
    image_std = [0.26862954, 0.26130258, 0.27577711]
    patch_size = 14
    temporal_patch_size = 1
    merge_size = 2
    model_input_names = ["pixel_values", "image_grid_thw"]
    valid_kwargs = Qwen2VLImageProcessorKwargs


class DotsOCRTokenizer(_OwnedQwen2Tokenizer):
    """Load the package-owned Qwen2 tokenizer provider without checkpoint code."""

    @classmethod
    def from_pretrained(cls, model_id_or_path, **kwargs):
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        return load_owned_qwen2_provider(
            _VendoredQwen2Tokenizer, model_id_or_path, **kwargs
        )


class DotsVLProcessor(ProcessorMixin):
    """dots.ocr processor: expand image placeholders and render its chat format."""

    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, **kwargs):
        self.image_token = "<|imgpad|>"
        self.image_start_token = "<|img|>"
        self.image_end_token = "<|endofimg|>"
        self.image_token_id = getattr(tokenizer, "image_token_id", None)
        if self.image_token_id is None:
            self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        if chat_template is None:
            chat_template = getattr(tokenizer, "chat_template", None)
        if chat_template is None:
            chat_template = DEFAULT_CHAT_TEMPLATE
        super().__init__(
            image_processor=image_processor,
            tokenizer=tokenizer,
            chat_template=chat_template,
        )

    @classmethod
    def _resolve_subprocessors(cls, pretrained_model_name_or_path, processor_dict, **kwargs):
        kwargs.pop("config", None)
        supplied_image = kwargs.pop("image_processor", None)
        supplied_tokenizer = kwargs.pop("tokenizer", None)
        if supplied_image is None:
            try:
                supplied_image = DotsImageProcessor.from_pretrained(
                    pretrained_model_name_or_path, **kwargs
                )
            except OSError:
                supplied_image = DotsImageProcessor()
        if supplied_tokenizer is None:
            supplied_tokenizer = DotsOCRTokenizer.from_pretrained(
                pretrained_model_name_or_path, **kwargs
            )
        processor_dict["image_processor"] = supplied_image
        processor_dict["tokenizer"] = supplied_tokenizer
        if processor_dict.get("chat_template") is None:
            template = getattr(supplied_tokenizer, "chat_template", None)
            if template is not None:
                processor_dict["chat_template"] = template
        return processor_dict, kwargs

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        t, h, w = image_inputs["image_grid_thw"][image_idx].tolist()
        merge = self.image_processor.merge_size
        return self.image_token * (t * (h // merge) * (w // merge))


__all__ = [
    "DEFAULT_CHAT_TEMPLATE",
    "DotsImageProcessor",
    "DotsOCRTokenizer",
    "DotsVLProcessor",
]
