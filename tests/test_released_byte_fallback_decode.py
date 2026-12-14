# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.tokenization import owned_byte_fallback_legacy
from gptqmodel_torch.tokenization.owned_byte_fallback_legacy import (
    _MAX_IDS,
    _build_released_decoder,
    _ReleasedDecoder,
)


def test_released_byte_fallback_rejects_replacement_and_out_of_budget_rows():
    class Encoder:
        def __init__(self):
            self.calls = []

        def decode_small_batch(self, rows):
            self.calls.append(tuple(rows[0]))
            if all(type(i) is int and i in (0, 1, 2) for i in rows[0]):
                return ["".join(("a", "b", "\ufffd")[i] for i in rows[0])]
            return None

    encoder = Encoder()
    decoder = _ReleasedDecoder(encoder)
    assert decoder._try_decode_compact_strict([0, 1]) == "ab"
    assert decoder._try_decode_compact_filtered((0, 1), frozenset({1}), True) == "a"
    assert decoder._try_decode_compact_strict([2]) is None
    assert decoder._try_decode_compact_strict([99]) is None

    class CustomID:
        def __index__(self):
            raise AssertionError("the Rust fallback must receive this object")

    assert decoder._try_decode_compact_filtered([CustomID()], frozenset(), True) is None
    assert decoder._try_decode_compact_filtered([0] * (_MAX_IDS + 1), frozenset(), True) is None
    assert decoder._try_decode_compact_strict([0] * (_MAX_IDS + 1)) is None
    assert encoder.calls == [(0, 1), (0,), (2,), (99,)]


def test_released_byte_fallback_does_not_build_for_other_decoder_stages(monkeypatch):
    def unexpected_native(_pieces, _piece_bytes):
        raise AssertionError("unsupported graphs should keep their Rust decoder")

    monkeypatch.setattr(owned_byte_fallback_legacy, "_build_released_decode_table", unexpected_native)
    assert _build_released_decoder(None, {"type": "Sequence", "decoders": [{"type": "Fuse"}]}) == (None, False)
