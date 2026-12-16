# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The key/value cache classes the ports accept.

These are re-exports, not copies. ``GenerationMixin`` builds a cache and hands
it to ``forward``, and the ports reject foreign caches with ``isinstance``, so a
package copy would silently break every cached decode until generation itself
is package-owned. This module is the single seam where that future copy will
live; until then it re-exports the framework classes so no port imports
``transformers.cache_utils`` directly. ``ALL_COMPRESSED_CACHES`` is a pure
string set, but it is consumed alongside ``Cache`` by masking and moves with
the cache classes.
"""

from transformers.cache_utils import (
    ALL_COMPRESSED_CACHES,
    Cache,
    CacheLayerMixin,
    DummyLayer,
    DynamicCache,
    DynamicCompressedLayer,
    DynamicLayer,
    DynamicSlidingWindowLayer,
    EncoderDecoderCache,
    KVSharingDict,
    LinearAttentionAndFullAttentionLayer,
    LinearAttentionCacheLayerMixin,
    LinearAttentionLayer,
    QuantizedCache,
    StaticCache,
    StaticLayer,
    StaticSlidingWindowLayer,
)


__all__ = [
    "ALL_COMPRESSED_CACHES",
    "Cache",
    "CacheLayerMixin",
    "DummyLayer",
    "DynamicCache",
    "DynamicCompressedLayer",
    "DynamicLayer",
    "DynamicSlidingWindowLayer",
    "EncoderDecoderCache",
    "KVSharingDict",
    "LinearAttentionAndFullAttentionLayer",
    "LinearAttentionCacheLayerMixin",
    "LinearAttentionLayer",
    "QuantizedCache",
    "StaticCache",
    "StaticLayer",
    "StaticSlidingWindowLayer",
]
