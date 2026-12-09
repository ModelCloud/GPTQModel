# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Select the serialized tokenizer distributed with released Qwen4 checkpoints."""

from posixpath import join

from transformers.tokenization_utils_tokenizers import TokenizersBackend

from ..native.auto import get_tokenizer_config


class Qwen4Tokenizer:
    @classmethod
    def from_pretrained(cls, model_id_or_path, **kwargs):
        config = get_tokenizer_config(model_id_or_path, **kwargs)
        if config.get("tokenizer_class") == "Qwen4Tokenizer":
            # Qwen publishes the serialized equivalent beside the Python tokenizer.
            kwargs["subfolder"] = join(kwargs.get("subfolder") or "", "tokenizer-compat")
        return TokenizersBackend.from_pretrained(model_id_or_path, **kwargs)
