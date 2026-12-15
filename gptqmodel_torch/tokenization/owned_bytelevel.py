# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native ByteLevel decoding for package-owned Rust tokenizer providers."""

import json
import sys
from array import array
from codecs import charmap_encode
from functools import partial
from threading import Lock

from tokenizers import decoders, models


_EXPLICIT_PIPELINE = frozenset({
    "tokenizer_object", "tokenizer_file", "decoder", "normalizer", "pre_tokenizer", "post_processor", "vocab", "merges",
})
_MIN_IDS_TO_BUILD = 128
_UNSET = object()


def _is_bytelevel_decoder(decoder):
    if type(decoder) is decoders.ByteLevel:
        return True
    if type(decoder) is not decoders.Sequence:
        return False
    stages = json.loads(decoder.__getstate__())["decoders"]
    return len(stages) == 1 and stages[0]["type"] == "ByteLevel"


def _supports_compact_decode():
    return sys.implementation.name == "cpython" and sys.byteorder == "little" and sys.version_info[:2] in {(3, 13), (3, 14)}


def _native_decoder_builder():
    if sys.implementation.name != "cpython" or sys.byteorder != "little":
        return None
    if _supports_compact_decode():
        try:
            from tokenicer.engines._saved_graph import _native_bytelevel_decoder as build
        except ImportError:
            build = _released_bytelevel_decoder

        def build_compact(pieces):
            decoder = build(pieces)
            batch = getattr(decoder, "decode_small_batch", None)
            if batch is None:
                return decoder
            return _CompactDecode(getattr(decoder, "_try_decode_compact", None), batch)

        return build_compact
    if sys.version_info[:2] != (3, 12):
        return None
    try:
        from tokenicer.engines._saved_graph import _native_bytelevel_decoder as build
    except ImportError:
        return None

    def build_scalar(pieces):
        decoder = build(pieces)
        if decoder is None or hasattr(decoder, "_try_decode_compact"):
            return decoder
        decode = getattr(decoder, "decode_str", None)
        if decode is None:
            return None
        limit = getattr(pieces, "size", None)
        if limit is None:
            limit = max(pieces) + 1 if pieces else 0
        return _ScalarDecode(decode, limit)

    return build_scalar


class _ScalarDecode:
    """Adapt tokenicer's ``Encoder.decode_str`` to the compact decoder protocol.

    CPython 3.12 builds of tokenicer expose the UTF-8 decode entry point but
    not the inline compact/small-batch methods (those need the 3.13 vectorcall
    API). ``decode_str`` returns the same text for the IDs in the decode table
    and raises for an ID outside it, so the adapter validates the container and
    bounds first and reports an unknown ID as "not compact-decodable".
    """

    __slots__ = ("_decode", "_limit")

    def __init__(self, decode, limit):
        self._decode = decode
        self._limit = limit

    def _try_decode_compact(self, ids):
        if type(ids) not in (list, tuple):
            return None
        limit = self._limit
        for token_id in ids:
            if type(token_id) is not int or not 0 <= token_id < limit:
                return None
        try:
            return self._decode(ids)
        except (KeyError, OverflowError, TypeError, ValueError):
            return None


class _CompactDecode:
    def __init__(self, scalar, batch):
        self.scalar = scalar
        self.batch = batch

    def _try_decode_compact(self, ids):
        if self.scalar is not None and (text := self.scalar(ids)) is not None:
            return text
        decoded = self.batch((ids,))
        return None if decoded is None else decoded[0]


def _released_bytelevel_decoder(pieces):
    """Pack effective ByteLevel spellings for the released native encoder."""
    try:
        from transformers.convert_slow_tokenizer import bytes_to_unicode
    except ImportError:
        return None

    charmap = {ord(symbol): byte for byte, symbol in bytes_to_unicode().items()}

    def piece_bytes(piece):
        try:
            raw, _ = charmap_encode(piece, "strict", charmap)
            return raw
        except UnicodeEncodeError:
            # ByteLevel leaves the entire token literal when a character
            # falls outside the byte alphabet.
            return piece.encode("utf-8")

    return _build_released_decode_table(pieces, piece_bytes)


def _build_released_decode_table(pieces, piece_bytes):
    try:
        from tokenicer.engines import EngineConfig
        from tokenicer.engines._jit import native
    except ImportError:
        return None
    backend = native(EngineConfig())
    encoder = getattr(backend, "Encoder", None)
    if not hasattr(encoder, "decode_small_batch") or not pieces:
        return None

    blob = bytearray()
    offsets = array("I", [0])
    token_ids = array("I")
    try:
        for token_id, piece in pieces.items():
            blob.extend(piece_bytes(piece))
            offsets.append(len(blob))
            token_ids.append(token_id)
        return encoder(r"(?!)", blob, offsets, token_ids)
    except (OverflowError, UnicodeEncodeError, ValueError):
        return None


class _DecodeVocabulary:
    """Stream effective ID spellings without copying the Rust vocabulary."""

    def __init__(self, backend, skip_special_tokens):
        self.backend = backend
        self.size = backend.get_vocab_size()
        # Rust retains special spellings even after a descriptor's flag changes.
        self.skipped = (
            {
                backend.id_to_token(token_id)
                for token_id in backend.get_added_tokens_decoder()
                if backend.decode([token_id], skip_special_tokens=True) == ""
            }
            if skip_special_tokens else ()
        )

    def __bool__(self):
        return self.size != 0

    def items(self):
        for token_id in range(self.size):
            token = self.backend.id_to_token(token_id)
            if token is not None:
                yield token_id, "" if token in self.skipped else token


class _OwnedDecode:
    build_limit = sys.maxsize

    def __init__(self, backend, build_decoder):
        self.backend = backend
        self.build_decoder = build_decoder
        self.is_bpe = type(backend.model) is models.BPE
        self._decoder_keep = _UNSET
        self._decoder_skip = _UNSET
        self._build_locks = {False: Lock(), True: Lock()}
        self.publish_lock = Lock()
        self.released = False
        self._remaining_build_ids = 0

    def get_warm(self, skip_special_tokens):
        return self._decoder_skip if skip_special_tokens else self._decoder_keep

    def _set_warm(self, skip_special_tokens, decode):
        if skip_special_tokens:
            self._decoder_skip = decode
        else:
            self._decoder_keep = decode

    def _capture_decoder(self, skip_special_tokens):
        if type(self.backend.model) is models.BPE and _is_bytelevel_decoder(self.backend.decoder):
            pieces = _DecodeVocabulary(self.backend, skip_special_tokens)
            return partial(self._build_compact, pieces)
        return None

    def _build_compact(self, pieces):
        return getattr(self.build_decoder(pieces), "_try_decode_compact", None)

    def get_or_build(self, owner, skip_special_tokens, *, row_size):
        decode = self.get_warm(skip_special_tokens)
        if decode is not _UNSET:
            return decode
        if not _MIN_IDS_TO_BUILD <= row_size <= self.build_limit or self.released:
            return None

        with self._build_locks[skip_special_tokens]:
            decode = self.get_warm(skip_special_tokens)
            if decode is not _UNSET:
                return decode
            with self.publish_lock:
                if self.released or owner._owned_decode is not self or owner._tokenizer is not self.backend:
                    return None
                if self._remaining_build_ids:
                    self._remaining_build_ids = max(0, self._remaining_build_ids - row_size)
                    if self._remaining_build_ids:
                        return None
                # The skip metadata probes the live decoder. Keep it private
                # until these calls finish, then build the table outside the lock.
                build = self._capture_decoder(skip_special_tokens)

            built = build() if build is not None else None

            with self.publish_lock:
                if self.released or owner._owned_decode is not self or owner._tokenizer is not self.backend:
                    return None
                self._set_warm(skip_special_tokens, built)
                return built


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
        self._owned_decode = _OwnedDecode(self._tokenizer, builder)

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
            and type(self).__getattribute__ is object.__getattribute__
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
            and type(self).__getattribute__ is object.__getattribute__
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
        from transformers.tokenization_utils_tokenizers import logger

        logger.warning_once(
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
