# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from tokenicer.compat.tokenization.legacy_bert import BertTokenizer

from ..chinese_clip.processing import ChineseCLIPProcessor
from .configuration import FlavaConfig


class FlavaProcessor(ChineseCLIPProcessor):
    model_input_names = ["pixel_values", "input_ids", "attention_mask", "token_type_ids"]

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        if config is None and tokenizer is None:
            config = FlavaConfig.load(src, **kwargs)
        return super().load(src, config=config, tokenizer=tokenizer, **kwargs)


__all__ = ["FlavaProcessor", "BertTokenizer"]
