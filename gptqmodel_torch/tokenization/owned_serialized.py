# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Attach native decoding to a newly constructed, package-owned tokenizer."""

from tokenizers import models
from transformers.tokenization_utils_tokenizers import TokenizersBackend as _RustTokenizersBackend

from .owned_byte_fallback import _byte_fallback_descriptor, _native_decoder_builders, _OwnedByteFallbackDecode
from .owned_bytelevel import _EXPLICIT_PIPELINE, OwnedByteLevelDecode, _is_bytelevel_decoder, _native_decoder_builder
from .owned_delimiter_decode import owned_delimiter_decode


class TokenizersBackend(OwnedByteLevelDecode, _RustTokenizersBackend):
    # Keep the canonical class name in the tokenizer config written by Transformers.
    pass


def enable_owned_serialized_decode(tokenizer, provider, load_kwargs, *, model_type=None):
    if (
        provider is not _RustTokenizersBackend or type(tokenizer) is not provider
        or _EXPLICIT_PIPELINE.intersection(load_kwargs)
        or load_kwargs.get("gguf_file") is not None
        or load_kwargs.get("use_fast") is False
    ):
        return tokenizer
    backend = tokenizer._tokenizer
    if (
        (model_type == "persimmon" or type(backend.model) is models.BPE)
        and _byte_fallback_descriptor(backend) is not None
    ):
        if (builders := _native_decoder_builders()) is not None:
            object.__setattr__(tokenizer, "__class__", TokenizersBackend)
            tokenizer._owned_decode = _OwnedByteFallbackDecode(backend, *builders)
        return tokenizer
    if (state := owned_delimiter_decode(backend, model_type)) is not None:
        object.__setattr__(tokenizer, "__class__", TokenizersBackend)
        tokenizer._owned_decode = state
        return tokenizer
    builder = _native_decoder_builder()
    if builder is None:
        return tokenizer
    if type(backend.model) is models.BPE and _is_bytelevel_decoder(backend.decoder):
        # Construction and checkpoint selection are complete. Install the
        # mixin on this private instance, preserving the initialized Rust graph.
        object.__setattr__(tokenizer, "__class__", TokenizersBackend)
        tokenizer._enable_owned_decode(builder)
    return tokenizer
