# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BlenderBot Small word merges use the compiled pair engine when available."""

import json

import pytest

from gptqmodel_torch.tokenization.legacy_bpe import BlenderbotSmallTokenizer, EndOfWordBPE


_MERGES = """h e
he l
hel l
hell o</w>
w o
wo r
wor l
worl d</w>
"""
_VOCAB = {
    "<unk>": 0,
    "h": 1,
    "e": 2,
    "he": 3,
    "l": 4,
    "hel": 5,
    "hell": 6,
    "hello": 7,
    "w": 8,
    "o": 9,
    "wo": 10,
    "r": 11,
    "wor": 12,
    "worl": 13,
    "d": 14,
    "world": 15,
    "__unk__": 16,
}


def _assets(tmp_path):
    (tmp_path / "merges.txt").write_text(_MERGES, encoding="utf-8")
    (tmp_path / "vocab.json").write_text(json.dumps(_VOCAB), encoding="utf-8")
    return str(tmp_path / "vocab.json"), str(tmp_path / "merges.txt")


def _python_only(path):
    bpe = EndOfWordBPE(path)
    bpe._native_encoder = None
    bpe._native_checked = True
    return bpe


def _preload_native_engine():
    """Load the compiled native BPE engine the way another tokenizer would.

    ``EndOfWordBPE`` deliberately never builds the extension itself, so these
    tests must arrange for an already-loaded native backend.
    """

    from tokenicer.engines import _jit

    try:
        backend = _jit.native(_jit.EngineConfig())
    except (ImportError, OSError, RuntimeError) as exc:  # pragma: no cover - toolchain
        pytest.skip(f"native tokenizer engine unavailable: {exc}")
    encoder_cls = getattr(backend, "Encoder", None)
    if encoder_cls is None:
        pytest.skip("native tokenizer engine unavailable")
    return encoder_cls


def test_native_word_merges_match_the_python_splitter(tmp_path):
    _preload_native_engine()
    _, merges = _assets(tmp_path)
    native = EndOfWordBPE(merges)
    reference = _python_only(merges)

    assert native._native_kernel() is not None
    for word in ("hello", "world", "helloworld", "hello!", "x", "h", "", "hello" * 5, "helloworld" * 8):
        assert native.split(word) == reference.split(word)


def test_non_ascii_words_fall_back_to_python(tmp_path):
    _preload_native_engine()
    _, merges = _assets(tmp_path)
    native = EndOfWordBPE(merges)
    reference = _python_only(merges)

    assert native._native_kernel() is not None
    for word in ("héllo", "世界", "helloé"):
        assert native.split(word) == reference.split(word)


def test_blenderbot_tokens_are_identical_with_and_without_the_engine(tmp_path):
    _preload_native_engine()
    vocab, merges = _assets(tmp_path)
    native = BlenderbotSmallTokenizer(vocab_file=vocab, merges_file=merges)
    reference = BlenderbotSmallTokenizer(vocab_file=vocab, merges_file=merges)
    reference.bpe._native_encoder = None
    reference.bpe._native_checked = True

    assert native.bpe._native_kernel() is not None
    for text in ("hello world!", "hello", "world", "helloworld", "héllo"):
        assert native.tokenize(text) == reference.tokenize(text)
        assert native.encode(text, add_special_tokens=False) == reference.encode(
            text, add_special_tokens=False
        )


def test_unreachable_merge_matches_python_splitter():
    _preload_native_engine()
    ranks = {("b", "c</w>"): 0, ("ab", "c</w>"): 1}
    native = EndOfWordBPE(None, ranks=ranks)
    reference = EndOfWordBPE(None, ranks=ranks)
    reference._native_encoder = None
    reference._native_checked = True

    assert native._native_kernel() is not None
    assert native.split("abc") == reference.split("abc") == ("a", "bc")


def test_missing_native_engine_keeps_the_python_path(tmp_path, monkeypatch):
    _, merges = _assets(tmp_path)
    bpe = EndOfWordBPE(merges)

    from tokenicer.engines import _jit

    def no_build(*_args, **_kwargs):  # pragma: no cover - the point of the test
        raise AssertionError("EndOfWordBPE must not build the JIT extension")

    monkeypatch.setattr(_jit, "_native_backend", None)
    monkeypatch.setattr(_jit, "native", no_build)
    monkeypatch.setattr(_jit, "_build_native", no_build)
    assert bpe._native_kernel() is None
    assert bpe.split("hello") == ("hello",)


def test_pure_python_backend_is_not_mistaken_for_the_engine(tmp_path, monkeypatch):
    _, merges = _assets(tmp_path)
    bpe = EndOfWordBPE(merges)

    from tokenicer.engines import _jit

    monkeypatch.setattr(_jit, "_native_backend", _jit._kernels)
    assert bpe._native_kernel() is None
    assert bpe.split("hello") == ("hello",)
