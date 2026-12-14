# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Warm native decoding for owned BPE and Unigram graphs with ByteFallback."""

import json
import sys
from functools import partial
from itertools import islice

from tokenizers import decoders, models

from .owned_bytelevel import _UNSET, _DecodeVocabulary, _OwnedDecode, _supports_compact_decode


# Larger BPE tables can cost hundreds of milliseconds on the first long row.
_MAX_BPE_VOCAB_SIZE = 32_768
_MAX_AMORTIZED_BPE_VOCAB_SIZE = 262_144


def _native_decoder_builders():
    if not _supports_compact_decode():
        return None
    try:
        from tokenicer.engines._saved_graph import _decode_skip_bits, _native_byte_fallback_decoder
    except ImportError:
        from .owned_byte_fallback_legacy import _released_native_builders

        return _released_native_builders()
    return _native_byte_fallback_decoder, _decode_skip_bits


def _byte_fallback_descriptor(backend, *, max_bpe_vocab_size=_MAX_BPE_VOCAB_SIZE):
    decoder = backend.decoder
    if type(decoder) is not decoders.Sequence:
        return None
    model = type(backend.model)
    if model is not models.Unigram and (
        model is not models.BPE or backend.get_vocab_size() > max_bpe_vocab_size
    ):
        return None
    node = json.loads(decoder.__getstate__())
    stages = node.get("decoders", ())
    if stages[:3] == [
        {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
    ] and stages[3:] in ([], [{"type": "Strip", "content": " ", "start": 1, "stop": 0}]):
        return node
    return None


class _ByteFallbackVocabulary(_DecodeVocabulary):
    def __init__(self, backend):
        super().__init__(backend, False)
        self._skip_spellings = self._get_skip_spellings()
        self.skipped_ids = None if self._skip_spellings is None else set()

    def values(self):
        return (piece for _, piece in super().items())

    def items(self):
        if not self._skip_spellings:
            yield from super().items()
            return
        for token_id, piece in super().items():
            if piece in self._skip_spellings:
                self.skipped_ids.add(token_id)
            yield token_id, piece

    def _get_skip_spellings(self):
        added = self.backend.get_added_tokens_decoder()
        if not added:
            return set()
        # Strip can turn one ordinary metaspace into an empty string.
        # An ordinary non-byte prefix keeps that Strip away from the probe.
        for token_id, piece in islice(super().items(), 1024):
            if piece.startswith("<0x"):
                continue
            prefix = self.backend.decode([token_id], skip_special_tokens=True)
            if prefix:
                # Rust skips by spelling, including other IDs that have no
                # added-token descriptor of their own.
                return {
                    self.backend.id_to_token(added_id)
                    for added_id in added
                    if self.backend.decode([token_id, added_id], skip_special_tokens=True) == prefix
                }
        return None


def _decode_row(decode, strip, ids, *, skip_bits=None):
    try:
        decoded = decode(ids) if skip_bits is None else decode(ids, skip_bits, True)
    except UnicodeDecodeError:
        # Rust replaces a malformed byte run according to the saved decoder.
        return None
    return decoded.removeprefix(" ") if strip and decoded is not None else decoded


class _OwnedByteFallbackDecode(_OwnedDecode):
    def __init__(
        self, backend, build_decoder, build_skip_mask, build_limit=sys.maxsize, *, descriptor=None, build_after_ids=0,
    ):
        super().__init__(backend, build_decoder)
        self.build_limit = build_limit
        self._descriptor = descriptor
        self._remaining_build_ids = build_after_ids
        self._build_locks[True] = self._build_locks[False]
        self._build_skip_mask = build_skip_mask
        self._shared = _UNSET

    def _capture_decoder(self, skip_special_tokens):
        if self._shared is _UNSET:
            descriptor = self._descriptor if self._descriptor is not None else _byte_fallback_descriptor(self.backend)
            if descriptor is None:
                return None
            pieces = _ByteFallbackVocabulary(self.backend)
            return partial(self._build_shared, pieces, descriptor, skip_special_tokens)
        return partial(self._select_decoder, skip_special_tokens)

    def _build_shared(self, pieces, descriptor, skip_special_tokens):
        decoder, strip = self.build_decoder(pieces, descriptor)
        skipped = pieces.skipped_ids
        skip_bits = self._build_skip_mask(skipped, pieces.size) if skipped is not None else None
        self._shared = decoder, strip, skip_bits
        return self._select_decoder(skip_special_tokens)

    def _select_decoder(self, skip_special_tokens):
        decoder, strip, skip_bits = self._shared
        if skip_special_tokens and skip_bits is None:
            return None
        if skip_special_tokens and skip_bits:
            decode = getattr(decoder, "_try_decode_compact_filtered", None)
            if decode is not None:
                return partial(_decode_row, decode, strip, skip_bits=skip_bits)
        elif (decode := getattr(decoder, "_try_decode_compact_strict", None)) is not None:
            return partial(_decode_row, decode, strip)
        return None


def owned_serialized_byte_fallback_decode(backend):
    descriptor = _byte_fallback_descriptor(backend, max_bpe_vocab_size=_MAX_AMORTIZED_BPE_VOCAB_SIZE)
    if descriptor is None or (builders := _native_decoder_builders()) is None:
        return None
    size = backend.get_vocab_size() if type(backend.model) is models.BPE else 0
    # Avoid building a large table for a handful of requests. Wait until
    # measured decode volume can pay for the vocabulary pass.
    build_after_ids = 2 * size if size > _MAX_BPE_VOCAB_SIZE else 0
    return _OwnedByteFallbackDecode(backend, *builders, descriptor=descriptor, build_after_ids=build_after_ids)
