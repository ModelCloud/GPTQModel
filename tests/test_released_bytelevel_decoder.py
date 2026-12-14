# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace

import pytest
from tokenizers import decoders

from gptqmodel_torch.tokenization.owned_bytelevel import _native_decoder_builder


def test_released_native_decoder_preserves_bytelevel_pieces(monkeypatch):
    from tokenicer.engines import EngineConfig, _jit, _saved_graph

    if (
        sys.implementation.name != "cpython"
        or sys.byteorder != "little"
        or sys.version_info[:2] not in {(3, 13), (3, 14)}
    ):
        pytest.skip("the compact native decoder requires CPython 3.13 or 3.14")
    backend = _jit.native(EngineConfig())
    if backend is None or not hasattr(backend.Encoder, "decode_small_batch"):
        pytest.skip("released native batch decoding is unavailable")

    class ReleasedEncoder:
        def __init__(self, *args):
            self.encoder = backend.Encoder(*args)

        def decode_small_batch(self, rows):
            return self.encoder.decode_small_batch(rows)

    # The published encoder exposes the bounded batch method without the
    # compact scalar method available in newer source builds.
    released_backend = SimpleNamespace(Encoder=ReleasedEncoder)
    monkeypatch.delattr(_saved_graph, "_native_bytelevel_decoder", raising=False)
    monkeypatch.setattr(_jit, "native", lambda _: released_backend)
    builder = _native_decoder_builder()
    assert builder is not None
    pieces = {0: "a", 1: "Ġ中", 2: "Ġ", 3: "", 4: "x" * 512, 5: "Ã", 6: "©"}
    decode = builder(pieces)._try_decode_compact
    reference = decoders.ByteLevel()
    for row in ([0], [1, 2, 3, 4, 5, 6], (0, 0, 4, 2), [5, 3, 6]):
        assert decode(row) == reference.decode([pieces[index] for index in row])
    assert decode([0] * 4096) == "a" * 4096
    for row in ([7], [-1], [True], ["1"], [0] * 4097):
        assert decode(row) is None
