# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Owned native ByteLevel decode for vendored tokenizer providers."""

from transformers.tokenization_utils_tokenizers import TokenizersBackend

from gptqmodel_torch.tokenization.equivalence import register_transformers_equivalent
from gptqmodel_torch.tokenization.owned_bytelevel import (
    _EXPLICIT_PIPELINE,
    OwnedByteLevelDecode,
    _native_decoder_builder,
)
from gptqmodel_torch.tokenization.saved_graph_encode import SavedGraphEncodeMixin, saved_graph_supported

from .native.codegen.tokenization_codegen import CodeGenTokenizer as _VendoredCodeGenTokenizer
from .native.gpt2.tokenization_gpt2 import GPT2Tokenizer as _VendoredGPT2Tokenizer
from .native.gpt_neox.tokenization_gpt_neox import GPTNeoXTokenizer as _VendoredGPTNeoXTokenizer
from .native.whisper.tokenization_whisper import WhisperTokenizer as _VendoredWhisperTokenizer


class CodeGenTokenizer(SavedGraphEncodeMixin, _VendoredCodeGenTokenizer, OwnedByteLevelDecode, TokenizersBackend):
    # The vendored public decode still applies truncate_before_pattern.
    __init__ = _VendoredCodeGenTokenizer.__init__


class GPT2Tokenizer(SavedGraphEncodeMixin, OwnedByteLevelDecode, _VendoredGPT2Tokenizer):
    # A class-local initializer preserves the framework's reconstruction policy.
    __init__ = _VendoredGPT2Tokenizer.__init__


class GPTNeoXTokenizer(SavedGraphEncodeMixin, OwnedByteLevelDecode, _VendoredGPTNeoXTokenizer):
    __init__ = _VendoredGPTNeoXTokenizer.__init__


class WhisperTokenizer(SavedGraphEncodeMixin, _VendoredWhisperTokenizer, OwnedByteLevelDecode, TokenizersBackend):
    # Whisper's decode and normalization run first. Their super() calls
    # enter the owned ByteLevel mixin before the framework decoder.
    __init__ = _VendoredWhisperTokenizer.__init__


register_transformers_equivalent(CodeGenTokenizer)
register_transformers_equivalent(GPT2Tokenizer)
register_transformers_equivalent(GPTNeoXTokenizer)
register_transformers_equivalent(WhisperTokenizer)


def select_owned_provider(provider, options):
    if provider is _VendoredCodeGenTokenizer:
        owned_provider = CodeGenTokenizer
    elif provider is _VendoredGPT2Tokenizer:
        owned_provider = GPT2Tokenizer
    elif provider is _VendoredGPTNeoXTokenizer:
        owned_provider = GPTNeoXTokenizer
    elif provider is _VendoredWhisperTokenizer:
        owned_provider = WhisperTokenizer
    else:
        return provider, None
    if not _EXPLICIT_PIPELINE.intersection(options):
        builder = _native_decoder_builder()
        # The saved-graph encoder does not depend on the native decoder, so the
        # owned class still wins on interpreters without one.
        if builder is not None or saved_graph_supported():
            return owned_provider, builder
    return provider, None
