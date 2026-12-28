# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared Qwen2 tokenizer provider for Jet-Nemotron checkpoints."""

from ..native.qwen2.tokenization_qwen2 import Qwen2Tokenizer as _VendoredQwen2Tokenizer
from ..qwen.tokenization_qwen2 import Qwen2Tokenizer as _OwnedQwen2Tokenizer
from ..qwen.tokenization_qwen2 import load_owned_qwen2_provider


class Qwen2Tokenizer(_OwnedQwen2Tokenizer):
    @classmethod
    def from_pretrained(cls, model_id_or_path, **kwargs):
        tokenizer = load_owned_qwen2_provider(_VendoredQwen2Tokenizer, model_id_or_path, **kwargs)
        tokenizer.bos_token = None
        tokenizer.add_bos_token = False
        endoftext = tokenizer.eos_token or "<|endoftext|>"
        tokenizer.eos_token = endoftext
        tokenizer.pad_token = endoftext
        if type(tokenizer) is not cls:
            object.__setattr__(tokenizer, "__class__", cls)
        return tokenizer


__all__ = ["Qwen2Tokenizer"]
