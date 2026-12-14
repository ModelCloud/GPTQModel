# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compatibility with the bounded decoder shipped in TokeNicer 0.1.6."""

from importlib.util import find_spec
from string import hexdigits

from .owned_bytelevel import _build_released_decode_table


# The released batch decoder has 16 KiB of output scratch. Keep this bridge
# on shorter rows so typical inputs fit without a duplicate Rust decode.
_MAX_IDS = 2048


class _ReleasedDecoder:
    def __init__(self, encoder):
        self._decode_batch = encoder.decode_small_batch

    def _decode(self, ids):
        rows = self._decode_batch((ids,))
        if rows is None or "\ufffd" in rows[0]:
            # The released entry point uses CPython replacement. Rust owns
            # malformed byte-run replacement, and also handles literal U+FFFD.
            return None
        return rows[0]

    def _try_decode_compact_strict(self, ids):
        return self._decode(ids) if len(ids) <= _MAX_IDS else None

    def _try_decode_compact_filtered(self, ids, skipped, _strict):
        if len(ids) > _MAX_IDS:
            return None
        # Freeze a bounded row before validating IDs or looking up membership.
        row = ids if type(ids) is tuple else ids[:_MAX_IDS + 1]
        if len(row) > _MAX_IDS:
            return None
        retained = []
        for token_id in row:
            if type(token_id) is not int:
                return None
            if token_id not in skipped:
                retained.append(token_id)
        return self._decode(retained)


def _build_released_decoder(pieces, descriptor):
    stages = descriptor.get("decoders", ())
    if stages[:3] != [
        {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
    ] or stages[3:] not in ([], [{"type": "Strip", "content": " ", "start": 1, "stop": 0}]):
        return None, False

    def piece_bytes(piece):
        if not piece:
            # An empty piece separates byte runs in the saved decoder.
            raise ValueError("empty piece needs the reference ByteFallback decoder")
        piece = piece.replace("▁", " ")
        if (
            len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">")
            and (piece[3] in hexdigits or piece[3] == "+") and piece[4] in hexdigits
        ):
            return bytes((int(piece[3:5], 16),))
        return piece.encode("utf-8")

    encoder = _build_released_decode_table(pieces, piece_bytes)
    return (_ReleasedDecoder(encoder) if encoder is not None else None), len(stages) == 4


def _make_skip_set(ids, _size):
    return frozenset(ids)


def _released_native_builders():
    if find_spec("tokenicer") is None:
        return None
    return _build_released_decoder, _make_skip_set, _MAX_IDS
