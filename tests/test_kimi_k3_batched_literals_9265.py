# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 chat literals use one ordinary BPE batch without reordering."""

from gptqmodel.models.ports.kimi_k3.encoding_k3 import EncodeSegment
from gptqmodel.models.ports.kimi_k3.tokenization_kimi import TikTokenTokenizer


class _Model:
    def __init__(self):
        self.batch_calls = []
        self.single_calls = []

    def encode(self, text, **kwargs):
        assert kwargs.get("allowed_special") == "all" or kwargs.get("disallowed_special") == ()
        self.single_calls.append(text)
        return [ord(char) for char in text]

    def encode_ordinary_batch(self, texts):
        self.batch_calls.append(list(texts))
        return [[ord(char) for char in text] for text in texts]


class _Tokenizer:
    _encode_text_piece = TikTokenTokenizer._encode_text_piece
    _split_whitespaces_or_nonwhitespaces = staticmethod(
        TikTokenTokenizer._split_whitespaces_or_nonwhitespaces
    )

    def __init__(self):
        self.model = _Model()


def _reference(tokenizer, segments):
    token_ids = []
    for segment in segments:
        token_ids.extend(
            tokenizer._encode_text_piece(segment.text, allow_special_tokens=segment.allow_special)
        )
    return token_ids


def _encode(segments):
    tokenizer = _Tokenizer()
    return tokenizer, TikTokenTokenizer._encode_chat_segments(tokenizer, segments)


def test_literals_are_batched_and_restored_in_order():
    segments = [
        EncodeSegment("alpha"),
        EncodeSegment("<|im_start|>", allow_special=True),
        EncodeSegment("beta"),
        EncodeSegment(""),
        EncodeSegment("gamma"),
        EncodeSegment("a" * 25_001),
    ]
    tokenizer, token_ids = _encode(segments)

    assert tokenizer.model.batch_calls == [["alpha", "beta", "gamma"]]
    assert token_ids == _reference(tokenizer, segments)


def test_boundary_length_is_batched_and_longer_is_not():
    at_limit = EncodeSegment("a" * 25_000)
    over_limit = EncodeSegment("b" * 25_001)
    tokenizer, token_ids = _encode([at_limit, over_limit])

    assert tokenizer.model.batch_calls == [["a" * 25_000]]
    assert token_ids == _reference(tokenizer, [at_limit, over_limit])


def test_batch_failure_falls_back_to_per_segment_encoding():
    segments = [EncodeSegment("alpha"), EncodeSegment("beta")]

    class _BrokenModel(_Model):
        def encode_ordinary_batch(self, texts):
            raise TypeError("batch API unavailable")

    tokenizer = _Tokenizer()
    tokenizer.model = _BrokenModel()
    token_ids = TikTokenTokenizer._encode_chat_segments(tokenizer, segments)

    assert token_ids == _reference(tokenizer, segments)


def test_missing_batch_api_keeps_the_existing_path():
    segments = [EncodeSegment("alpha"), EncodeSegment("beta")]
    tokenizer = _Tokenizer()
    tokenizer.model = type("NoBatch", (), {
        "encode": lambda self, text, **kwargs: [ord(char) for char in text],
    })()

    assert TikTokenTokenizer._encode_chat_segments(tokenizer, segments) == _reference(tokenizer, segments)
