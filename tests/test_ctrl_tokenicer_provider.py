# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from gptqmodel.models.ports.ctrl import CTRLConfig
from gptqmodel.utils.hf import load_hf_tokenizer


def _checkpoint(path):
    vocab = {"<unk>": 0, "a": 1, "b": 2, "a@@": 3, "ab": 4, "\n": 5}
    (path / "config.json").write_text(
        json.dumps({"model_type": "ctrl", "architectures": ["CTRLLMHeadModel"]}),
        encoding="utf-8",
    )
    (path / "tokenizer_config.json").write_text('{"model_max_length":256}', encoding="utf-8")
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "merges.txt").write_text("#version: 0.2\na b</w>\n", encoding="utf-8")


def _load(path):
    return load_hf_tokenizer(str(path), model_config=CTRLConfig())


def test_ctrl_normal_provider_uses_toke_nicer_for_ids(tmp_path, monkeypatch):
    _checkpoint(tmp_path)
    tokenicer = pytest.importorskip("tokenicer")
    load = getattr(tokenicer, "load", None)
    if load is None:
        pytest.skip("TokeNicer build does not expose the standalone loader")
    try:
        standalone = load(tmp_path)
    except ValueError:
        pytest.skip("TokeNicer build does not support CTRL yet")
    if getattr(standalone._backend, "_native", None) is None:
        pytest.skip("native CTRL engine unavailable")
    provider = _load(tmp_path)
    assert provider("   ").input_ids == []
    assert provider("a<unk>b", split_special_tokens=True).input_ids == [3, 0, 0, 0, 0, 0, 2]
    saved = tmp_path / "saved"
    provider.save_pretrained(saved)
    provider = _load(saved)

    def reference_called(*_args, **_kwargs):
        pytest.fail("Reference tokenizer served a native CTRL request")

    monkeypatch.setattr(provider, "_tokenize", reference_called)
    monkeypatch.setattr(provider, "convert_tokens_to_string", reference_called)
    assert provider(["ab", "a<unk>b"], truncation=True, max_length=2).input_ids == [[4], [1, 0]]
    assert provider("a", "b").input_ids == [1, 2]
    assert provider.decode([4, 0, 2], skip_special_tokens=True) == "ab b"
    assert provider.decode([3]) == "a@@"


def test_ctrl_legacy_token_pieces_and_mutable_vocab_are_preserved(tmp_path):
    _checkpoint(tmp_path)
    provider = _load(tmp_path)
    (tmp_path / "merges.txt").unlink()
    assert provider.tokenize("🦊") == ["🦊"]
    assert provider.bpe.ranks[("a", "b</w>")] == 0
    provider.encoder["a"] = 42
    provider.decoder[42] = "a"
    assert provider("a").input_ids == [42]
    assert provider.decode([42]) == "a"
