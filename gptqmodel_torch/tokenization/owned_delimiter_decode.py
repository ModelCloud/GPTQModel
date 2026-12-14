# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native decoding for owned graphs with a boundary delimiter."""

import json
from functools import partial
from itertools import islice

from tokenizers import decoders, models

from .owned_bytelevel import (
    _build_released_decode_table,
    _CompactDecode,
    _DecodeVocabulary,
    _OwnedDecode,
    _supports_compact_decode,
)


_DELIMITER_MARKER = "\0"


class _MarkerVocabulary(_DecodeVocabulary):
    def __init__(self, backend):
        super().__init__(backend, False)
        self.skipped_spellings = ()

    def capture_skipped_spellings(self, strip_first):
        added = self.backend.get_added_tokens_decoder()
        if not added:
            return True
        for token_id, _ in islice(super().items(), 1024):
            probe = self.backend.decode([token_id], skip_special_tokens=True)
            if probe:
                # A delimiter-only spelling can decode to empty at its strip
                # boundary. Put the probe at that boundary instead.
                self.skipped_spellings = set()
                for added_id in added:
                    row = [token_id, added_id] if strip_first else [added_id, token_id]
                    if self.backend.decode(row, skip_special_tokens=True) == probe:
                        self.skipped_spellings.add(self.backend.id_to_token(added_id))
                return True
        return False

    def items(self):
        for token_id, piece in super().items():
            yield token_id, None if piece in self.skipped_spellings else piece


class _OwnedDelimiterDecode(_OwnedDecode):
    def __init__(self, backend, decoder_state, delimiter, *, strip_first=False):
        super().__init__(backend, _build_released_decode_table)
        self.decoder_state = decoder_state
        self.delimiter = delimiter
        self.strip_first = strip_first

    def _capture_decoder(self, skip_special_tokens):
        decoder = self.backend.decoder
        if decoder is None or decoder.__getstate__() != self.decoder_state:
            return None
        pieces = _MarkerVocabulary(self.backend)
        if skip_special_tokens and not pieces.capture_skipped_spellings(self.strip_first):
            return None
        return partial(self._build_marker_decoder, pieces)

    def _build_marker_decoder(self, pieces):
        delimiter = self.delimiter

        def piece_bytes(piece):
            if piece is None:
                return b""
            position = piece.find(delimiter)
            boundary = 0 if self.strip_first else len(piece) - len(delimiter)
            if (
                not piece or _DELIMITER_MARKER in piece
                or (position >= 0 and (position != boundary or delimiter in piece[position + len(delimiter):]))
            ):
                # Rust renders these spellings with token-position information
                # that a single boundary marker cannot reconstruct.
                raise ValueError("unsupported delimiter spelling")
            return piece.replace(delimiter, _DELIMITER_MARKER).encode()

        table = self.build_decoder(pieces, piece_bytes)
        batch = getattr(table, "decode_small_batch", None)
        if batch is None:
            return None
        compact = _CompactDecode(getattr(table, "_try_decode_compact", None), batch)

        def decode(ids):
            text = compact._try_decode_compact(ids)
            if text is None:
                return None
            if self.strip_first:
                text = text.removeprefix(_DELIMITER_MARKER)
            else:
                text = text.removesuffix(_DELIMITER_MARKER)
            return text.replace(_DELIMITER_MARKER, " ")

        return decode


def owned_delimiter_decode(backend, model_type):
    if not _supports_compact_decode():
        return None
    decoder = backend.decoder
    model = backend.model
    if type(model) is models.BPE and type(decoder) is decoders.BPEDecoder:
        state = decoder.__getstate__()
        suffix = json.loads(state)["suffix"]
        if suffix and _DELIMITER_MARKER not in suffix:
            return _OwnedDelimiterDecode(backend, state, suffix)
    if model_type == "xglm" and type(model) is models.Unigram and type(decoder) is decoders.Metaspace:
        state = decoder.__getstate__()
        options = json.loads(state)
        if options.get("replacement") == "▁" and options.get("prepend_scheme") == "always":
            return _OwnedDelimiterDecode(backend, state, "▁", strip_first=True)
    return None
