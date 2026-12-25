# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer adapter for dots.ocr."""

from ..native.qwen2.tokenization_qwen2 import Qwen2Tokenizer as _VendoredQwen2Tokenizer
from ..qwen.tokenization_qwen2 import (
    Qwen2Tokenizer as _OwnedQwen2Tokenizer,
)
from ..qwen.tokenization_qwen2 import (
    load_owned_qwen2_provider,
)


class DotsOCRTokenizer(_OwnedQwen2Tokenizer):
    """Load the package-owned Qwen2 tokenizer provider without checkpoint code."""

    @classmethod
    def from_pretrained(cls, model_id_or_path, **kwargs):
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        return load_owned_qwen2_provider(
            _VendoredQwen2Tokenizer, model_id_or_path, **kwargs
        )


__all__ = ["DotsOCRTokenizer"]
