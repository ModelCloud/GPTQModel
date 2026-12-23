# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy
import json

import pytest

from gptqmodel.models.ports.biogpt import BioGptConfig
from gptqmodel.models.ports.xlm_causal import XLMConfig
from gptqmodel.utils.hf import load_hf_tokenizer


@pytest.fixture(params=[BioGptConfig(), XLMConfig(causal=True)], ids=["biogpt", "xlm"])
def provider(tmp_path, request):
    pytest.importorskip("sacremoses")
    config = copy.deepcopy(request.param)
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "</": 5, "w": 6, ">": 7, "b</w>": 8}
    vocab.update({f"<special{i}>": 9 + i for i in range(10)})
    config.vocab_size = len(vocab)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": config.model_type}), encoding="utf-8")
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    return load_hf_tokenizer(str(tmp_path), model_config=config)


def test_moses_native_decode_preserves_markers_across_token_boundaries(provider, monkeypatch):
    module = pytest.importorskip("tokenicer.engines._jit", exc_type=ImportError)
    from tokenicer import EngineConfig

    native = getattr(module, "native", None)
    if native is None or getattr(native(EngineConfig()), "Encoder", None) is None:
        pytest.skip("TokeNicer native encoder is unavailable")
    if type(provider).__name__ == "BioGptTokenizer":
        pytest.importorskip("sacremoses")

    def reference_called(_ids, **_kwargs):
        pytest.fail("The Python ID lookup ran for an eligible decode")

    monkeypatch.setattr(provider, "convert_ids_to_tokens", reference_called)
    row = [4, 5, 6, 7, 8] * 3
    assert provider.decode(row) == "a b a b a b"
    assert provider.decode([3, *row, 2], skip_special_tokens=True) == "a b a b a b"


def test_moses_decode_preserves_added_and_unknown_pieces(provider):
    if type(provider).__name__ == "BioGptTokenizer":
        pytest.importorskip("sacremoses")
    row = [4, 5, 6, 7, 8] * 3
    assert provider.decode(row[:1]) == "a"
    assert provider.decode([2, *row, 2], skip_special_tokens=True) == "a b a b a b"
    assert "<unk>" in provider.decode([*row, 2**40])
    provider.add_tokens(["extra</w>"])
    extra = provider.convert_tokens_to_ids("extra</w>")
    assert provider.decode([*row, extra]) == "a b a b a b extra"


def test_moses_decode_observes_mutable_vocabulary(provider):
    if type(provider).__name__ == "BioGptTokenizer":
        pytest.importorskip("sacremoses")
    row = [4, 5, 6, 7, 8] * 3
    assert provider.decode(row) == "a b a b a b"
    provider.decoder[4] = "z"
    assert provider.decode(row) == "z b z b z b"
