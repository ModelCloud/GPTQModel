# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Owned Qwen2/Qwen3.5 providers are selected for definition and native aliases."""

import pytest

from gptqmodel.models.ports.native.auto import NativeTokenizer
from gptqmodel.models.ports.native.qwen2.tokenization_qwen2 import (
    Qwen2Tokenizer as VendoredQwen2Tokenizer,
)
from gptqmodel.models.ports.native.qwen3_5.tokenization_qwen3_5 import (
    Qwen3_5Tokenizer as VendoredQwen3_5Tokenizer,
)
from gptqmodel.models.ports.qwen import tokenization_qwen2
from gptqmodel.models.ports.qwen3_5_tokenizer import Qwen3_5Tokenizer, select_owned_provider
from gptqmodel.models.ports.runtime import PreTrainedConfig
from gptqmodel.utils.hf import _load_package_tokenizer
from tests.test_package_tokenizer_selection import _write_qwen_bpe


def _config(model_type):
    config = PreTrainedConfig()
    config.model_type = model_type
    return config


@pytest.mark.parametrize(
    ("model_type", "tokenizer_class", "expected"),
    [
        ("dots3_note", "Qwen2Tokenizer", tokenization_qwen2.Qwen2Tokenizer),
        ("dots3_note_text", "Qwen2Tokenizer", tokenization_qwen2.Qwen2Tokenizer),
        ("llava_qwen2", "Qwen2Tokenizer", tokenization_qwen2.Qwen2Tokenizer),
        ("qwen3_5", "Qwen3_5Tokenizer", Qwen3_5Tokenizer),
        ("qwen3_5_text", "Qwen3_5Tokenizer", Qwen3_5Tokenizer),
        ("qwen3_5_moe_text", "Qwen3_5Tokenizer", Qwen3_5Tokenizer),
        ("qwen4_exp_text", "Qwen3_5Tokenizer", Qwen3_5Tokenizer),
    ],
)
def test_definition_alias_loads_owned_provider(tmp_path, model_type, tokenizer_class, expected):
    path = _write_qwen_bpe(tmp_path / "ckpt", model_type, tokenizer_class)
    tokenizer = _load_package_tokenizer(path, _config(model_type))
    assert type(tokenizer) is expected
    vendored = VendoredQwen2Tokenizer if expected is tokenization_qwen2.Qwen2Tokenizer else VendoredQwen3_5Tokenizer
    assert tokenizer.encode("ab a") == vendored.from_pretrained(path).encode("ab a")


@pytest.mark.parametrize(
    ("model_type", "tokenizer_class", "expected"),
    [
        ("hunyuan_vl", "Qwen2Tokenizer", tokenization_qwen2.Qwen2Tokenizer),
        ("llava_qwen2", "Qwen2Tokenizer", tokenization_qwen2.Qwen2Tokenizer),
        ("ovis2", "Qwen2Tokenizer", tokenization_qwen2.Qwen2Tokenizer),
        ("qwen4_exp", "Qwen3_5Tokenizer", Qwen3_5Tokenizer),
    ],
)
def test_native_alias_loads_owned_provider(tmp_path, model_type, tokenizer_class, expected):
    path = _write_qwen_bpe(tmp_path / "ckpt", model_type, tokenizer_class)
    tokenizer = NativeTokenizer.from_pretrained(path, config=_config(model_type))
    assert type(tokenizer) is expected


def test_qwen3_5_selector_falls_back_without_capabilities(monkeypatch):
    monkeypatch.setattr("gptqmodel.models.ports.qwen3_5_tokenizer.owned_bytelevel._native_decoder_builder", lambda: None)
    monkeypatch.setattr("gptqmodel.models.ports.qwen3_5_tokenizer.saved_graph_supported", lambda: False)
    provider, builder = select_owned_provider(VendoredQwen3_5Tokenizer, {})
    assert provider is VendoredQwen3_5Tokenizer
    assert builder is None


def test_qwen3_5_selector_uses_owned_with_saved_graph_only(monkeypatch):
    monkeypatch.setattr("gptqmodel.models.ports.qwen3_5_tokenizer.owned_bytelevel._native_decoder_builder", lambda: None)
    monkeypatch.setattr("gptqmodel.models.ports.qwen3_5_tokenizer.saved_graph_supported", lambda: True)
    provider, builder = select_owned_provider(VendoredQwen3_5Tokenizer, {})
    assert provider is Qwen3_5Tokenizer
    assert builder is None


def test_qwen2_alias_falls_back_without_capabilities(tmp_path, monkeypatch):
    path = _write_qwen_bpe(tmp_path / "ckpt", "dots3_note", "Qwen2Tokenizer")
    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: None)
    monkeypatch.setattr(tokenization_qwen2, "saved_graph_supported", lambda: False)
    tokenizer = _load_package_tokenizer(path, _config("dots3_note"))
    assert type(tokenizer) is VendoredQwen2Tokenizer


def test_sensenova_loop_loader_uses_owned_qwen2_provider(tmp_path):
    from gptqmodel.models.definitions.sensenova_loop import SenseNovaLoopQModel

    path = _write_qwen_bpe(tmp_path / "ckpt", "sensenova_loop", "Qwen2Tokenizer")
    tokenizer = SenseNovaLoopQModel.loader.load_tokenizer(path)
    assert type(tokenizer) is tokenization_qwen2.Qwen2Tokenizer
    assert tokenizer.encode("ab a") == VendoredQwen2Tokenizer.from_pretrained(path).encode("ab a")
