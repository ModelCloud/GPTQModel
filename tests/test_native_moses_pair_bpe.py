# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from gptqmodel.models.ports.biogpt import BioGptConfig
from gptqmodel.models.ports.xlm_causal import XLMConfig
from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization.legacy_bpe import EndOfWordBPE


@pytest.fixture(params=[BioGptConfig(), XLMConfig(causal=True)], ids=["biogpt", "xlm"])
def make_provider(tmp_path, request):
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "bc</w>": 5, "abc</w>": 6, "a</w>": 7}
    vocab.update({f"<special{i}>": 8 + i for i in range(10)})
    (tmp_path / "config.json").write_text(json.dumps({"model_type": request.param.model_type}), encoding="utf-8")
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\nb c</w>\na bc</w>\n", encoding="utf-8")
    return lambda: load_hf_tokenizer(str(tmp_path), model_config=request.param)


def test_normal_word_pair_bpe_uses_native_engine_when_available(make_provider, monkeypatch):
    module = pytest.importorskip("tokenicer.engines._jit", exc_type=ImportError)
    from tokenicer import EngineConfig

    native = getattr(module, "native", None)
    if native is None or getattr(native(EngineConfig()), "PairBPE", None) is None:
        pytest.skip("TokeNicer native pair engine is unavailable")

    fallback = EndOfWordBPE._split
    armed = False

    def reference_called(self, word):
        if armed:
            pytest.fail("Reference word segmentation served a native request")
        return fallback(self, word)

    monkeypatch.setattr(EndOfWordBPE, "_split", reference_called)
    provider = make_provider()
    provider._bpe.split.cache_clear()
    armed = True
    assert provider.tokenize("abc a", bypass_tokenizer=True) == ["abc</w>", "a</w>"]
    assert provider("abc a", bypass_tokenizer=True, add_special_tokens=False).input_ids == [6, 7]
    assert provider(["abc", "a"], bypass_tokenizer=True, add_special_tokens=False).input_ids == [[6], [7]]


def test_moses_preserves_unknown_pieces_and_whitespace(make_provider):
    provider = make_provider()
    assert provider.tokenize("abc  🦊 a", bypass_tokenizer=True) == ["abc</w>", "🦊</w>", "a</w>"]
    assert provider("abc 🦊 a", bypass_tokenizer=True, add_special_tokens=False).input_ids == [6, 3, 7]
    assert provider._pieces(["abc\x00a"]) == ["a", "b", "c", "\x00", "a</w>"]
