# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Transformers adapter for Tokenicer's native ByteLevel decode state."""

import logging

from tokenicer.runtime import (
    _UNSET,
    _CompactDecode,
    _DecodeVocabulary,
    _is_bytelevel_decoder,
    _OwnedDecode,
    _released_bytelevel_decoder,
    _supports_compact_decode,
)
from tokenicer.runtime import _build_decode_table as _build_released_decode_table
from tokenicer.runtime import _native_decoder_builder as _tokenicer_native_decoder_builder
from tokenizers import models


logger = logging.getLogger(__name__)
_warned_bpe_cleanup = False


def _plain_getattribute(cls):
    getter = cls.__getattribute__
    return getter is object.__getattribute__ or getattr(getter, "_tokenizer_compat_only", False)


def _warn_bpe_cleanup_once(message):
    global _warned_bpe_cleanup
    if _warned_bpe_cleanup:
        return
    _warned_bpe_cleanup = True
    logger.warning(message)


__all__ = [
    "OwnedByteLevelDecode",
    "_CompactDecode",
    "_DecodeVocabulary",
    "_EXPLICIT_PIPELINE",
    "_MIN_IDS_TO_BUILD",
    "_OwnedDecode",
    "_UNSET",
    "_build_released_decode_table",
    "_is_bytelevel_decoder",
    "_native_decoder_builder",
    "_released_bytelevel_decoder",
    "_supports_compact_decode",
]


_EXPLICIT_PIPELINE = frozenset({
    "tokenizer_object", "tokenizer_file", "decoder", "normalizer", "pre_tokenizer", "post_processor", "vocab", "merges",
})
_MIN_IDS_TO_BUILD = 128


def _native_decoder_builder():
    return _tokenicer_native_decoder_builder()


def _batch_rows(sequences):
    """Return row sequences for the fast batch decode, or ``None`` to delegate.

    Plain lists of rows are decoded directly. A 2-D torch tensor (the result
    of ``generate``) is converted once with ``tolist`` so Transformers does not
    repeat its nested ``to_py_obj`` walk over every row.
    """

    if type(sequences) in (list, tuple):
        if sequences and type(sequences[0]) in (list, tuple):
            return sequences
        return None
    if type(sequences).__module__.partition(".")[0] == "torch" and getattr(sequences, "ndim", None) == 2:
        return sequences.tolist()
    return None


class OwnedByteLevelDecode:
    """Own a decode snapshot until the live Rust backend can be mutated."""

    _owned_decode = None

    def _enable_owned_decode(self, builder):
        self._owned_decode = _OwnedDecode(
            self._tokenizer,
            builder,
            vocabulary_factory=lambda backend, skip: _DecodeVocabulary(backend, skip),
        )

    def _release_decode_snapshot(self):
        state = self._owned_decode
        if state is not None:
            with state.publish_lock:
                state.released = True
                if self._owned_decode is state:
                    self._owned_decode = None

    @property
    def backend_tokenizer(self):
        self._release_decode_snapshot()
        return super().backend_tokenizer

    @property
    def decoder(self):
        self._release_decode_snapshot()
        return super().decoder

    def convert_tokens_to_string(self, tokens):
        # Keep read-only token conversion on the private Rust backend so it does
        # not trigger backend_tokenizer's escape invalidation.
        decoder = self._tokenizer.decoder
        return decoder.decode(tokens) if decoder is not None else " ".join(tokens)

    def decode(self, token_ids, skip_special_tokens=False, **kwargs):
        """Decode token IDs with the provider's usual input and cleanup options."""
        state = self._owned_decode
        if (
            state is not None
            and not state.released
            and self._tokenizer is state.backend
            and type(token_ids) in (list, tuple)
            and type(skip_special_tokens) is bool
            and (not kwargs or kwargs.keys() == {"clean_up_tokenization_spaces"})
            and _plain_getattribute(type(self))
            and type(self)._decode is OwnedByteLevelDecode._decode
            and "_decode" not in self.__dict__
        ):
            cleanup = kwargs.get("clean_up_tokenization_spaces")
            if cleanup is None:
                cleanup = self.clean_up_tokenization_spaces
            ignore_cleanup = cleanup is True and self._ignores_bpe_cleanup(state.is_bpe)
            if cleanup is False or ignore_cleanup:
                # The warm native decoder validates the exact container and each
                # ID itself. Declines retain Transformers' normalization and dispatch.
                decode = state.get_warm(skip_special_tokens)
                if decode is not _UNSET and decode is not None and (text := decode(token_ids)) is not None:
                    if ignore_cleanup:
                        self._warn_bpe_cleanup()
                    return text
        return super().decode(token_ids, skip_special_tokens=skip_special_tokens, **kwargs)

    def batch_decode(self, sequences, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        """Decode a list of sequences without Transformers' per-ID Python walk."""
        state = self._owned_decode
        if (
            state is not None
            and not state.released
            and self._tokenizer is state.backend
            and type(skip_special_tokens) is bool
            and not kwargs
            and _plain_getattribute(type(self))
            and type(self)._decode is OwnedByteLevelDecode._decode
            and "_decode" not in self.__dict__
        ):
            cleanup = (
                self.clean_up_tokenization_spaces
                if clean_up_tokenization_spaces is None
                else clean_up_tokenization_spaces
            )
            ignore_cleanup = cleanup is True and self._ignores_bpe_cleanup(state.is_bpe)
            if cleanup is False or ignore_cleanup:
                rows = _batch_rows(sequences)
                if rows is not None:
                    return [
                        self._decode(
                            row,
                            skip_special_tokens=skip_special_tokens,
                            clean_up_tokenization_spaces=cleanup,
                        )
                        for row in rows
                    ]
        return super().batch_decode(
            sequences,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )

    def _add_tokens(self, new_tokens, special_tokens=False):
        self._release_decode_snapshot()
        return super()._add_tokens(new_tokens, special_tokens=special_tokens)

    def __getstate__(self):
        # Shallow copies and direct state callers receive the same Rust object.
        self._release_decode_snapshot()
        state = super().__getstate__().copy()
        state.pop("_owned_decode", None)
        return state

    def _warn_bpe_cleanup(self):
        _warn_bpe_cleanup_once(
            "Ignoring clean_up_tokenization_spaces=True for BPE tokenizer"
            f" {self.__class__.__name__}. The clean_up_tokenization post-processing"
            " step is designed for WordPiece tokenizers and is destructive for BPE"
            " (it strips spaces before punctuation). Set"
            " clean_up_tokenization_spaces=False to suppress this warning, or set"
            " clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output=True to"
            " force cleanup anyway."
        )

    def _ignores_bpe_cleanup(self, is_bpe):
        return is_bpe and not self.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output

    def _decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        state = self._owned_decode
        cleanup = self.clean_up_tokenization_spaces if clean_up_tokenization_spaces is None else clean_up_tokenization_spaces
        owned_cleanup = cleanup is True and state is not None
        ignore_cleanup = owned_cleanup and self._ignores_bpe_cleanup(state.is_bpe)
        if state is not None and (cleanup is False or ignore_cleanup) and type(skip_special_tokens) is bool and not kwargs:
            ids = [token_ids] if type(token_ids) is int else token_ids
            if type(ids) in (list, tuple):
                if self._tokenizer is not state.backend:
                    self._release_decode_snapshot()
                else:
                    # Short rows reuse a warm table without paying construction cost,
                    # and neither warm lookups nor short cold fallbacks wait on table builds.
                    decode = state.get_or_build(
                        self,
                        skip_special_tokens,
                        row_size=len(ids),
                    )
                    if decode is not None and (text := decode(ids)) is not None:
                        if ignore_cleanup:
                            self._warn_bpe_cleanup()
                        return text
        text = super()._decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False if owned_cleanup else clean_up_tokenization_spaces,
            **kwargs,
        )
        if owned_cleanup:
            # Transformers checks the model via its public backend getter.
            # Apply the same policy without exporting the live Rust backend.
            if self._owned_decode is state and self._tokenizer is state.backend:
                is_bpe = state.is_bpe
            else:
                is_bpe = type(self._tokenizer.model).__name__ == "BPE"
            if self._ignores_bpe_cleanup(is_bpe):
                self._warn_bpe_cleanup()
            else:
                text = self.clean_up_tokenization(text)
        return text


def enable_owned_bytelevel_decode(tokenizer, options):
    """Attach the default native ByteLevel decoder to an owned provider instance.

    Definition-owned tokenizer classes construct themselves directly instead of
    passing through the model-type selectors. Attach the native decoder here
    once, only for plain BPE/ByteLevel graphs and only when the caller did not
    supply an explicit pipeline or disable the fast backend.
    """
    if not isinstance(tokenizer, OwnedByteLevelDecode):
        return tokenizer
    if getattr(tokenizer, "_owned_decode", None) is not None:
        return tokenizer
    if (
        _EXPLICIT_PIPELINE.intersection(options)
        or options.get("use_fast") is False
        or options.get("gguf_file") is not None
    ):
        return tokenizer
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or type(backend.model) is not models.BPE or not _is_bytelevel_decoder(backend.decoder):
        return tokenizer
    builder = _native_decoder_builder()
    if builder is not None:
        tokenizer._enable_owned_decode(builder)
    return tokenizer
