# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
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
    monkeypatch.setattr(_jit, "native", lambda _config: pytest.fail("must not build the native engine"))
    monkeypatch.setattr(_jit, "_native_backend", None, raising=False)
    monkeypatch.setattr(_jit, "_backend", None, raising=False)
    provider = _load(tmp_path).tokenizer

    assert provider("AB!", add_special_tokens=False).input_ids == [4, 7]
    assert provider.tokenize("🦊") == ["🦊"]


def test_blenderbot_native_decode_preserves_continuations_and_special_filtering(tmp_path, monkeypatch):
    from tokenicer import EngineConfig
    from tokenicer.engines._jit import native
    from transformers.tokenization_python import PythonBackend

    if getattr(native(EngineConfig()), "Encoder", None) is None:
        pytest.skip("TokeNicer decode engine unavailable")
    _checkpoint(tmp_path)
    provider = _load(tmp_path).tokenizer
    assert provider.decode([5, 6]) == "ab"
    assert getattr(provider, "_joined_decoder", None) is None
    saved = tmp_path / "saved"
    provider.save_pretrained(saved)
    provider = _load(saved).tokenizer

    def reference_called(*_args, **_kwargs):
        pytest.fail("Python token reconstruction served an eligible BlenderBot Small row")

    monkeypatch.setattr(PythonBackend, "convert_ids_to_tokens", reference_called)
    row = [5, 6, 7, 2] * 8
    with ThreadPoolExecutor(4) as workers:
        decoded = list(workers.map(lambda _: provider.decode(row, skip_special_tokens=True), range(8)))
    assert decoded == [" ".join(["ab !"] * 8)] * 8
    assert provider.decode(row, clean_up_tokenization_spaces=False) == " ".join(["ab ! __end__"] * 8)
    assert provider.decode(row, clean_up_tokenization_spaces=True) == " ".join(["ab! __end__"] * 8)
    assert provider.decode(row[:-4] + [7, 7, 5], clean_up_tokenization_spaces=False).endswith("a@@")


def test_blenderbot_native_decode_respects_added_and_exposed_spellings(tmp_path):
    _checkpoint(tmp_path)
    provider = _load(tmp_path).tokenizer
    row = [4] * 32
    assert provider.decode(row) == " ".join(["ab"] * 32)
    cloned = deepcopy(provider)
    assert cloned._joined_decoder is None
    cloned.convert_tokens_to_string = "|".join
    assert cloned.decode(row) == "|".join(["ab"] * 32)
    provider.add_tokens(["<new>"])
    added = provider.convert_tokens_to_ids("<new>")
    assert provider.decode([*row, added, -1]) == " ".join(["ab"] * 32 + ["<new>", "__unk__"])
    provider.decoder[4] = "changed"
    assert provider.decode(row) == " ".join(["changed"] * 32)


def test_blenderbot_native_decode_falls_back_without_encoder(tmp_path, monkeypatch):
    from gptqmodel_torch.tokenization import legacy_bpe

    _checkpoint(tmp_path)
    monkeypatch.setattr(legacy_bpe, "_native_bpe_decoder", lambda *_args, **_kwargs: None)
    provider = _load(tmp_path).tokenizer
    assert provider.decode([5, 6] * 16) == " ".join(["ab"] * 16)
