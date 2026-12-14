# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import importlib
import json

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from gptqmodel_torch.tokenization import Tokenicer, saved_graph_encode
from gptqmodel_torch.tokenization.saved_graph_encode import SavedGraphEncodeMixin


ALIASES = (
    ("gptqmodel.models.ports.dory", "DoryTokenizer"),
    ("gptqmodel.models.ports.ricursive.tokenization_ricursive", "RicursiveTokenizer"),
    ("gptqmodel.models.ports.unlimited_ocr", "UnlimitedOcrTokenizer"),
    ("gptqmodel.models.ports.zdtaichu5.tokenization", "ZDTaichu5Tokenizer"),
    ("gptqmodel.models.ports.nemotron_omni.processing", "NemotronOmniTokenizer"),
)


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


@pytest.mark.parametrize("module_name, class_name", ALIASES)
def test_serialized_alias_uses_the_owned_saved_graph(tmp_path, monkeypatch, module_name, class_name):
    try:
        tokenizer_class = getattr(importlib.import_module(module_name), class_name)
    except ImportError as exc:
        pytest.skip(f"{module_name} dependency is unavailable: {exc}")

    assert issubclass(tokenizer_class, SavedGraphEncodeMixin)
    _write_tokenizer(tmp_path)
    tokenizer = Tokenicer.load_provider(tokenizer_class, tmp_path)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 0.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 0.0)

    text = "ab a" * 300
    expected = list(tokenizer._tokenizer.encode(text, add_special_tokens=False).ids)
    assert tokenizer.encode(text, add_special_tokens=False) == expected
    assert saved_graph_encode._cache[tokenizer].graph is not None
