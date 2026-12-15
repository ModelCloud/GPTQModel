# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Transformers adapter for Tokenicer's ByteFallback decode state."""

from tokenicer.runtime import (
    _MAX_AMORTIZED_BPE_VOCAB_SIZE,
    _MAX_BPE_VOCAB_SIZE,
    _UNSET,
    _byte_fallback_descriptor,
    _OwnedByteFallbackDecode,
)
from tokenicer.runtime import owned_byte_fallback_decode as _tokenicer_owned_byte_fallback_decode


def owned_byte_fallback_decode(backend):
    return _tokenicer_owned_byte_fallback_decode(
        backend,
        max_bpe_vocab_size=_MAX_BPE_VOCAB_SIZE,
        max_amortized_bpe_vocab_size=_MAX_AMORTIZED_BPE_VOCAB_SIZE,
    )


__all__ = [
    "_MAX_AMORTIZED_BPE_VOCAB_SIZE",
    "_MAX_BPE_VOCAB_SIZE",
    "_UNSET",
    "_OwnedByteFallbackDecode",
    "_byte_fallback_descriptor",
    "owned_byte_fallback_decode",
]
