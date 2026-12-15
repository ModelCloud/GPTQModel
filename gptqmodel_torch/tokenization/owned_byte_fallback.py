# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Transformers adapter for Tokenicer's ByteFallback decode state."""

from tokenicer.runtime import (
    _MAX_AMORTIZED_BPE_VOCAB_SIZE,
    _MAX_BPE_VOCAB_SIZE,
    _UNSET,
    _byte_fallback_descriptor,
    _OwnedByteFallbackDecode,
    _supports_compact_decode,
)
from tokenicer.runtime import owned_byte_fallback_decode as _tokenicer_owned_byte_fallback_decode


def _native_decoder_builders():
    if not _supports_compact_decode():
        return None
    try:
        from tokenicer.engines._saved_graph import (
            _decode_skip_bits,
            _native_byte_fallback_decoder,
        )
    except ImportError:
        from .owned_byte_fallback_legacy import _released_native_builders

        return _released_native_builders()
    return _native_byte_fallback_decoder, _decode_skip_bits


def owned_byte_fallback_decode(backend):
    return _tokenicer_owned_byte_fallback_decode(
        backend,
        builders=_native_decoder_builders(),
        max_bpe_vocab_size=_MAX_BPE_VOCAB_SIZE,
        max_amortized_bpe_vocab_size=_MAX_AMORTIZED_BPE_VOCAB_SIZE,
    )


__all__ = [
    "_MAX_AMORTIZED_BPE_VOCAB_SIZE",
    "_MAX_BPE_VOCAB_SIZE",
    "_UNSET",
    "_OwnedByteFallbackDecode",
    "_byte_fallback_descriptor",
    "_native_decoder_builders",
    "owned_byte_fallback_decode",
]
