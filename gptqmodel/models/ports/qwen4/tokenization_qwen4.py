# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Select the serialized tokenizer distributed with released Qwen4 checkpoints."""

from posixpath import join

from transformers.tokenization_utils_tokenizers import TokenizersBackend as _RustTokenizersBackend

from gptqmodel_torch.tokenization.owned_bytelevel import (
    _EXPLICIT_PIPELINE,
    OwnedByteLevelDecode,
    _native_decoder_builder,
)

from ..native.auto import get_tokenizer_config


class TokenizersBackend(OwnedByteLevelDecode, _RustTokenizersBackend):
    pass


class Qwen4Tokenizer:
    @classmethod
    def from_pretrained(cls, model_id_or_path, **kwargs):
        config = get_tokenizer_config(model_id_or_path, **kwargs)
        if config.get("tokenizer_class") == "Qwen4Tokenizer":
            # Qwen publishes the serialized equivalent beside the Python tokenizer.
            kwargs["subfolder"] = join(kwargs.get("subfolder") or "", "tokenizer-compat")
            if not _EXPLICIT_PIPELINE.intersection(kwargs) and (builder := _native_decoder_builder()) is not None:
                tokenizer = TokenizersBackend.from_pretrained(model_id_or_path, **kwargs)
                tokenizer._enable_owned_decode(builder)
                return tokenizer
        return _RustTokenizersBackend.from_pretrained(model_id_or_path, **kwargs)
