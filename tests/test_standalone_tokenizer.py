# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel_torch import load_tokenizer, tokenization


@pytest.mark.parametrize("filename, asset_format, factory, options", [
    ("tokenizer.json", None, "load_serialized", {}),
    ("spiece.model", "sentencepiece", "load_sentencepiece", {"add_bos": True}),
    ("tokenizer.model", "tiktoken", "load_tiktoken", {"pattern": r"\p{L}+", "special_tokens": {"<eos>": 32}}),
    ("vocab.json", "qwen_bpe", "load_qwen_bpe", {
        "merges_file": "merges.txt", "tokenizer_config_file": "tokenizer_config.json",
    }),
])
def test_explicit_tokenizer_asset_uses_matching_factory(tmp_path, monkeypatch, filename, asset_format, factory, options):
    asset = tmp_path / filename
    loaded = object()

    def load(path, **kwargs):
        assert path == asset
        assert kwargs == options
        return loaded

    monkeypatch.setattr(tokenization, factory, load)
    keywords = {} if asset_format is None else {"asset_format": asset_format}
    assert load_tokenizer(asset, **keywords, **options) is loaded


def test_unknown_tokenizer_asset_format_is_rejected():
    with pytest.raises(ValueError, match="Unsupported tokenizer asset format"):
        load_tokenizer("tokenizer.model", asset_format="unknown")


def test_serialized_tokenizer_delegates_to_native_loader(tmp_path, monkeypatch):
    from tokenicer import local_asset
    from tokenizers import Tokenizer, models

    path = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"hello": 0})).save(str(path))
    called = []

    class NativeGraph:
        def encode(self, text, *, special_tokens):
            assert text == "hello"
            return [int(special_tokens)]

        def decode(self, ids, *, skip_special_tokens):
            return "removed" if skip_special_tokens else str(ids[0])

    def native_loader(filename, *, require_native_bpe=False):
        assert filename == path
        assert require_native_bpe is True
        called.append(filename)
        return NativeGraph()

    monkeypatch.setattr(local_asset, "load_serialized", native_loader)
    tokenizer = load_tokenizer(path)
    assert tokenizer.encode("hello", add_special_tokens=False) == [0]
    assert tokenizer.encode("hello") == [1]
    assert tokenizer.decode([0]) == "0"
    assert tokenizer.decode([0], skip_special_tokens=True) == "removed"
    assert called == [path]


@pytest.mark.parametrize("has_capability", [False, True], ids=["older-tokenicer", "unsupported-graph"])
def test_serialized_tokenizer_keeps_rust_graph_coverage(tmp_path, monkeypatch, has_capability):
    from tokenicer import local_asset
    from tokenizers import Tokenizer, models

    path = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"hello": 0})).save(str(path))

    def older_loader(filename):
        pytest.fail("native eligibility is unavailable in older TokeNicer versions")

    def unsupported_loader(filename, *, require_native_bpe=False):
        assert require_native_bpe is True
        raise NotImplementedError

    monkeypatch.setattr(local_asset, "load_serialized", unsupported_loader if has_capability else older_loader)
    tokenizer = load_tokenizer(path)
    assert tokenizer.encode("hello", add_special_tokens=False) == [0]
    assert tokenizer.decode([0]) == "hello"
