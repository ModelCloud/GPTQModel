# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from gptqmodel.models.ports.minicpmv.configuration_minicpm import MiniCPMVConfig
from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization import saved_graph_encode


def _checkpoint(path):
    config = MiniCPMVConfig(
        version=2.5,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=16,
    )
    config.save_pretrained(path)
    (path / "tokenizer_config.json").write_text(
        json.dumps({
            "tokenizer_class": "MiniCPMVTokenizerFast",
            "unk_token": "<unk>",
            "eos_token": "<unk>",
            "pad_token": "<unk>",
        }),
        encoding="utf-8",
    )
    vocab = {"<unk>": 0, "a": 1, "b": 2, "ab": 3, "Ġ": 4, "Ġa": 5}
    backend = Tokenizer(models.BPE(vocab, [("a", "b"), ("Ġ", "a")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(path / "tokenizer.json"))
    return config


def test_minicpmv_uses_the_owned_saved_graph_encoder(tmp_path, monkeypatch):
    config = _checkpoint(tmp_path)
    tokenizer = load_hf_tokenizer(tmp_path, model_config=config)

    assert type(tokenizer).__module__.startswith("gptqmodel_torch.tokenization")
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 0.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 0.0)

    text = "ab a" * 300
    expected = list(tokenizer._tokenizer.encode(text, add_special_tokens=False).ids)
    assert tokenizer.encode(text, add_special_tokens=False) == expected
    assert saved_graph_encode._cache[tokenizer].graph is not None
