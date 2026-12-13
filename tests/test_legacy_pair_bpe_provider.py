# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy

import pytest

from gptqmodel.models.ports.seq_decoders import BlenderbotSmallConfig
from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization.legacy_bpe import EndOfWordBPE


def _checkpoint(path):
    vocab = {
        "__null__": 0,
        "__start__": 1,
        "__end__": 2,
        "__unk__": 3,
        "ab": 4,
        "a@@": 5,
        "b": 6,
        "!": 7,
        "__newln__": 8,
    }
    (path / "config.json").write_text(
        json.dumps({"model_type": "blenderbot-small", "architectures": ["BlenderbotSmallForCausalLM"]}),
        encoding="utf-8",
    )
    (path / "tokenizer_config.json").write_text('{"model_max_length":256}', encoding="utf-8")
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "merges.txt").write_text("#version: 0.2\na b</w>\n", encoding="utf-8")


def _load(path):
    return load_hf_tokenizer(str(path), model_config=BlenderbotSmallConfig(), return_tokenicer=True)


def test_blenderbot_normal_provider_uses_native_pair_bpe(tmp_path, monkeypatch):
    from tokenicer import EngineConfig
    from tokenicer.engines._jit import native

    if getattr(native(EngineConfig()), "PairBPE", None) is None:
        pytest.skip("TokeNicer pair engine unavailable")
    _checkpoint(tmp_path)
    original = EndOfWordBPE._split

    def reference_called(self, word):
        if word in {"ab", "!"}:
            pytest.fail("Python word segmentation served a representable BlenderBot Small word")
        return original(self, word)

    monkeypatch.setattr(EndOfWordBPE, "_split", reference_called)
    wrapper = _load(tmp_path)
    assert wrapper.tokenizer("AB!", add_special_tokens=False).input_ids == [4, 7]
    assert wrapper.tokenizer.tokenize("🦊") == ["🦊"]
    assert wrapper.tokenizer.tokenize("AB!") == ["ab", "!"]


def test_blenderbot_merge_ranks_remain_mutable(tmp_path):
    _checkpoint(tmp_path)
    provider = _load(tmp_path).tokenizer
    provider.bpe.ranks.clear()

    assert provider("AB!", add_special_tokens=False).input_ids == [5, 6, 7]


def test_blenderbot_deepcopy_preserves_independent_merge_ranks(tmp_path):
    _checkpoint(tmp_path)
    provider = _load(tmp_path).tokenizer
    cloned = deepcopy(provider)
    cloned.bpe.ranks.clear()

    assert cloned("AB!", add_special_tokens=False).input_ids == [5, 6, 7]
    assert provider("AB!", add_special_tokens=False).input_ids == [4, 7]


def test_blenderbot_unavailable_pair_engine_uses_original_word_merges(tmp_path, monkeypatch):
    from tokenicer.engines import _jit

    _checkpoint(tmp_path)
    monkeypatch.setattr(_jit, "native", lambda _config: None)
    provider = _load(tmp_path).tokenizer

    assert provider("AB!", add_special_tokens=False).input_ids == [4, 7]
    assert provider.tokenize("🦊") == ["🦊"]
