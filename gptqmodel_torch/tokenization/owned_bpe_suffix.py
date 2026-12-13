# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native decoding for owned end-of-word BPE graphs."""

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


_END_MARKER = "\0"


class _SuffixVocabulary(_DecodeVocabulary):
    def __init__(self, backend):
        super().__init__(backend, False)
        self.skipped_spellings = ()

    def capture_skipped_spellings(self):
        added = self.backend.get_added_tokens_decoder()
        if not added:
            return True
        for token_id, _ in islice(super().items(), 1024):
            probe = self.backend.decode([token_id], skip_special_tokens=True)
            if probe:
                # A suffix-only spelling can decode to empty in last position.
                # Keep the ordinary probe last when asking Rust about skips.
                self.skipped_spellings = {
                    self.backend.id_to_token(added_id)
                    for added_id in added
                    if self.backend.decode([added_id, token_id], skip_special_tokens=True) == probe
                }
                return True
        return False

    def items(self):
        for token_id, piece in super().items():
            yield token_id, None if piece in self.skipped_spellings else piece


class _OwnedBPESuffixDecode(_OwnedDecode):
    def _capture_decoder(self, skip_special_tokens):
        decoder = self.backend.decoder
        if type(decoder) is not decoders.BPEDecoder:
            return None
        suffix = json.loads(decoder.__getstate__())["suffix"]
        if not suffix or _END_MARKER in suffix:
            return None
        pieces = _SuffixVocabulary(self.backend)
        if skip_special_tokens and not pieces.capture_skipped_spellings():
            return None
        return partial(self._build_suffix_decoder, pieces, suffix)

    def _build_suffix_decoder(self, pieces, suffix):
        def piece_bytes(piece):
            if piece is None:
                return b""
            position = piece.find(suffix)
            if not piece or _END_MARKER in piece or (position >= 0 and position != len(piece) - len(suffix)):
                # Rust renders these spellings with token-position information
                # that the suffix-only table cannot reconstruct.
                raise ValueError("unsupported end-of-word BPE spelling")
            return piece.replace(suffix, _END_MARKER).encode()

        table = self.build_decoder(pieces, piece_bytes)
        batch = getattr(table, "decode_small_batch", None)
        if batch is None:
            return None
        compact = _CompactDecode(getattr(table, "_try_decode_compact", None), batch)

        def decode(ids):
            text = compact._try_decode_compact(ids)
            if text is not None:
                return text.removesuffix(_END_MARKER).replace(_END_MARKER, " ")
            return None

        return decode


def owned_bpe_suffix_decode(backend):
    if _supports_compact_decode() and type(backend.model) is models.BPE and type(backend.decoder) is decoders.BPEDecoder:
        return _OwnedBPESuffixDecode(backend, _build_released_decode_table)
    return None
