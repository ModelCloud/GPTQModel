# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from gptqmodel.models.ports.owned_serialized_providers import OWNED_PROVIDERS
from gptqmodel_torch.tokenization import Tokenicer, saved_graph_encode
from gptqmodel_torch.tokenization.saved_graph_encode import SavedGraphEncodeMixin


def _write_tokenizer(path):
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TokenizersBackend", "unk_token": "<unk>"}),
        encoding="utf-8",
    )
    vocab = {"<unk>": 0, "a": 1, "b": 2, "ab": 3, "Ġ": 4, "Ġa": 5}
    backend = Tokenizer(models.BPE(vocab, [("a", "b"), ("Ġ", "a")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(path / "tokenizer.json"))


@pytest.mark.parametrize("vendored, owned", list(OWNED_PROVIDERS.items()))
def test_vendored_provider_adopts_the_owned_saved_graph(tmp_path, monkeypatch, vendored, owned):
    assert issubclass(owned, SavedGraphEncodeMixin)

    _write_tokenizer(tmp_path)
    tokenizer = Tokenicer.load_provider(vendored, tmp_path)

    # Loading the vendored class yields the owned subclass, not the vendored one.
    assert type(tokenizer) is owned

    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 0.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 0.0)

    text = "ab a" * 300
    expected = list(tokenizer._tokenizer.encode(text, add_special_tokens=False).ids)
    assert tokenizer.encode(text, add_special_tokens=False) == expected
    assert saved_graph_encode._cache[tokenizer].graph is not None


def test_checkpoint_load_selects_the_owned_provider(tmp_path):
    from gptqmodel.models.ports.owned_serialized_providers import RobertaTokenizer
    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config

    _write_tokenizer(tmp_path)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "roberta",
                "vocab_size": 16,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "pad_token_id": 0,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "RobertaTokenizer", "unk_token": "<unk>"}),
        encoding="utf-8",
    )

    tokenizer = load_hf_tokenizer(str(tmp_path), model_config=load_model_config(str(tmp_path)))

    assert type(tokenizer) is RobertaTokenizer
