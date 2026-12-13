# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Owned native reconstruction for bounded vendored Llama vocabularies."""

from gptqmodel_torch.tokenization.equivalence import register_transformers_equivalent
from gptqmodel_torch.tokenization.owned_byte_fallback import (
    _byte_fallback_descriptor,
    _native_decoder_builders,
    _OwnedByteFallbackDecode,
)
from gptqmodel_torch.tokenization.owned_bytelevel import _EXPLICIT_PIPELINE, OwnedByteLevelDecode

from .native.llama.tokenization_llama import LlamaTokenizer as _VendoredLlamaTokenizer


class LlamaTokenizer(OwnedByteLevelDecode, _VendoredLlamaTokenizer):
    __init__ = _VendoredLlamaTokenizer.__init__


register_transformers_equivalent(LlamaTokenizer)


def enable_owned_llama_decode(tokenizer, options):
    if (
        type(tokenizer) is not _VendoredLlamaTokenizer
        or _EXPLICIT_PIPELINE.intersection(options)
        or options.get("gguf_file") is not None
        or options.get("use_fast") is False
    ):
        return
    backend = tokenizer._tokenizer
    if _byte_fallback_descriptor(backend) is not None and (builders := _native_decoder_builders()) is not None:
        # The checkpoint provider and Tokenicer normalization are complete.
        object.__setattr__(tokenizer, "__class__", LlamaTokenizer)
        tokenizer._owned_decode = _OwnedByteFallbackDecode(backend, *builders)
