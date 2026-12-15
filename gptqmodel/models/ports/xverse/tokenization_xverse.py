# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qualify the released XVERSE Metaspace and ByteFallback decoder."""

import json

from tokenizers import decoders, models
from transformers.tokenization_utils_tokenizers import TokenizersBackend as RustTokenizersBackend

from gptqmodel_torch.tokenization.owned_byte_fallback import _OwnedByteFallbackDecode
from gptqmodel_torch.tokenization.owned_bytelevel import _EXPLICIT_PIPELINE, _supports_compact_decode
from gptqmodel_torch.tokenization.owned_serialized import TokenizersBackend
from gptqmodel_torch.tokenization.saved_graph_encode import saved_graph_supported


_MAX_XVERSE_NATIVE_VOCAB_SIZE = 131_072


def _native_metaspace_builders():
    if not _supports_compact_decode():
        return None
    try:
        from tokenicer.engines._saved_graph import (
            _byte_fallback_decoder_strip,
            _decode_skip_bits,
            _native_byte_fallback_decoder,
        )
    except ImportError:
        return None
    return _byte_fallback_decoder_strip, _native_byte_fallback_decoder, _decode_skip_bits


def enable_xverse_decode(tokenizer, load_kwargs):
    if (
        type(tokenizer) is not RustTokenizersBackend
        or _EXPLICIT_PIPELINE.intersection(load_kwargs)
        or load_kwargs.get("gguf_file") is not None
        or load_kwargs.get("vocab_file") is not None
        or load_kwargs.get("merges_file") is not None
        or load_kwargs.get("use_fast") is False
    ):
        return tokenizer

    builders = _native_metaspace_builders()
    if builders is None:
        # The saved-graph encoder does not depend on the native decoder, so
        # the owned class still wins on interpreters without one.
        if saved_graph_supported():
            object.__setattr__(tokenizer, "__class__", TokenizersBackend)
        return tokenizer

    backend = tokenizer._tokenizer
    if type(backend.model) is not models.BPE or backend.get_vocab_size() > _MAX_XVERSE_NATIVE_VOCAB_SIZE:
        return tokenizer
    decoder = backend.decoder
    if type(decoder) is decoders.Sequence:
        descriptor = json.loads(decoder.__getstate__())
        decoder_strip, build_decoder, build_skip_bits = builders
        if len(descriptor["decoders"]) == 2 and decoder_strip(descriptor) is False:
            object.__setattr__(tokenizer, "__class__", TokenizersBackend)
            tokenizer._owned_decode = _OwnedByteFallbackDecode(
                backend, build_decoder, build_skip_bits, descriptor=descriptor,
            )
    return tokenizer
