# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Fuse decoding for the package-owned OmniASR LLM tokenizer."""

from functools import partial

from tokenizers import decoders, models

from gptqmodel_torch.tokenization.owned_bytelevel import (
    _EXPLICIT_PIPELINE,
    _UNSET,
    OwnedByteLevelDecode,
    _DecodeVocabulary,
    _OwnedDecode,
    _supports_compact_decode,
)
from gptqmodel_torch.tokenization.saved_graph_encode import SavedGraphEncodeMixin, saved_graph_supported

from ..runtime import TokenizersBackend as _RustTokenizersBackend


def _native_decoder_builders():
    if not _supports_compact_decode():
        return None
    try:
        from tokenicer.engines._saved_graph import _decode_skip_bits, _native_piece_decoder
    except ImportError:
        return None
    return _native_piece_decoder, _decode_skip_bits


class _OwnedFuseDecode(_OwnedDecode):
    def __init__(self, backend, build_decoder, build_skip_mask):
        super().__init__(backend, build_decoder)
        self._build_locks[True] = self._build_locks[False]
        self._build_skip_mask = build_skip_mask
        self._shared = _UNSET

    def _capture_decoder(self, skip_special_tokens):
        if self._shared is not _UNSET:
            return partial(self._select_decoder, skip_special_tokens)
        if type(self.backend.decoder) is not decoders.Fuse or type(self.backend.model) is not models.Unigram:
            return None
        pieces = _DecodeVocabulary(self.backend, False)
        # Rust skips by spelling, including other model IDs with the same
        # spelling. Fuse makes an empty ordinary spelling harmless to mask too.
        skipped_spellings = {
            self.backend.id_to_token(token_id)
            for token_id in self.backend.get_added_tokens_decoder()
            if self.backend.decode([token_id], skip_special_tokens=True) == ""
        }
        return partial(self._build_shared, pieces, skipped_spellings, skip_special_tokens)

    def _build_shared(self, pieces, skipped_spellings, skip_special_tokens):
        skipped_ids = []

        def table_pieces():
            for token_id, piece in pieces.items():
                if piece in skipped_spellings:
                    skipped_ids.append(token_id)
                yield token_id, piece

        decoder = self.build_decoder(table_pieces(), str.encode)
        self._shared = decoder, self._build_skip_mask(skipped_ids, pieces.size)
        return self._select_decoder(skip_special_tokens)

    def _select_decoder(self, skip_special_tokens):
        decoder, skip_bits = self._shared
        if skip_special_tokens and skip_bits is None:
            return None
        if skip_special_tokens and skip_bits:
            decode = getattr(decoder, "_try_decode_compact_filtered", None)
            if decode is not None:
                return lambda ids: decode(ids, skip_bits)
            return None
        return getattr(decoder, "_try_decode_compact", None)


class TokenizersBackend(SavedGraphEncodeMixin, OwnedByteLevelDecode, _RustTokenizersBackend):
    def _enable_owned_decode(self, builders):
        self._owned_decode = _OwnedFuseDecode(self._tokenizer, *builders)


def select_owned_provider(provider, load_kwargs):
    if (
        provider is _RustTokenizersBackend
        and load_kwargs.get("use_fast") is not False
        and not _EXPLICIT_PIPELINE.intersection(load_kwargs)
    ):
        builders = _native_decoder_builders()
        # The saved-graph encoder does not depend on the native decoder, so the
        # owned class still wins on interpreters without one.
        if builders is not None or saved_graph_supported():
            return TokenizersBackend, builders
    return provider, None


def load_owned_provider(model_id_or_path, **kwargs):
    """Load the owned OmniASR backend and enable native Fuse decoding when available."""
    from gptqmodel_torch.tokenization import Tokenicer

    provider, builders = select_owned_provider(_RustTokenizersBackend, kwargs)
    tokenizer = Tokenicer.load_provider(provider, model_id_or_path, **kwargs)
    if builders is not None and type(tokenizer) is provider:
        tokenizer._enable_owned_decode(builders)
    return tokenizer
