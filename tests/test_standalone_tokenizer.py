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
