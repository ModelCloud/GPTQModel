# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pair Tokenicer's instruction and language tokenizers with BLIP image inputs."""

from pathlib import PurePosixPath

from ..blip2.processing import Blip2Processor
from ..native.auto import NativeTokenizer
from .configuration import InstructBlipConfig


class InstructBlipProcessor(Blip2Processor):
    config_class = InstructBlipConfig

    def __init__(self, image_processor, tokenizer, qformer_tokenizer, num_query_tokens, image_token_id, **kwargs):
        super().__init__(
            image_processor, tokenizer, num_query_tokens, image_token_id, qformer_tokenizer=qformer_tokenizer, **kwargs,
        )

    @classmethod
    def _load_tokenizer(cls, sub_processor_type, src, subfolder="", **kwargs):
        if sub_processor_type == "qformer_tokenizer":
            options = cls._component_options(kwargs)
            options.pop("config", None)
            options.pop("model_type", None)
            selected = str(PurePosixPath(subfolder or "") / sub_processor_type)
            return NativeTokenizer.load(src, subfolder=selected, **options)
        return super()._load_tokenizer(sub_processor_type, src, subfolder=subfolder, **kwargs)

    def _query_tokens(self, prompts, text_options):
        query = self.qformer_tokenizer(prompts, **{**text_options, "return_attention_mask": True})
        return {"qformer_input_ids": query.input_ids, "qformer_attention_mask": query.attention_mask}

    @property
    def model_input_names(self):
        names = [*self.tokenizer.model_input_names, *self.image_processor.model_input_names,
                 "qformer_input_ids", "qformer_attention_mask"]
        return list(dict.fromkeys(names))
