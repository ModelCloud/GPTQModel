# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from gptqmodel_torch.tokenization import saved_graph_encode


def _write_serialized(path, config=None):
    if config is not None:
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TokenizersBackend", "unk_token": "<unk>"}),
        encoding="utf-8",
    )
    vocab = {"<unk>": 0, "a": 1, "b": 2, "ab": 3, "Ġ": 4, "Ġa": 5}
    backend = Tokenizer(models.BPE(vocab, [("a", "b"), ("Ġ", "a")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(path / "tokenizer.json"))


def _assert_saved_graph(tokenizer, monkeypatch):
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 0.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 0.0)
    text = "ab a" * 300
    expected = list(tokenizer._tokenizer.encode(text, add_special_tokens=False).ids)
    assert tokenizer.encode(text, add_special_tokens=False) == expected
    assert saved_graph_encode._cache[tokenizer].graph is not None


def test_telechat_serialized_factory_uses_the_owned_saved_graph(tmp_path, monkeypatch):
    from gptqmodel.models.ports.telechat2.tokenization_telechat2 import TelechatTokenizerFactory

    _write_serialized(tmp_path)
    tokenizer = TelechatTokenizerFactory.from_pretrained(tmp_path)

    assert type(tokenizer).__module__.startswith("gptqmodel_torch.tokenization")
    _assert_saved_graph(tokenizer, monkeypatch)


def test_deepseek_serialized_factory_uses_the_owned_saved_graph(tmp_path, monkeypatch):
    from gptqmodel.models.ports.deepseek_v3.tokenization_deepseek_v3 import DeepseekV3Tokenizer

    _write_serialized(tmp_path, {
        "model_type": "deepseek_v3",
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
    })
    tokenizer = DeepseekV3Tokenizer.from_pretrained(tmp_path)

    assert type(tokenizer).__module__.startswith("gptqmodel_torch.tokenization")
    _assert_saved_graph(tokenizer, monkeypatch)
