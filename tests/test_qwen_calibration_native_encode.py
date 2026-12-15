# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import shutil
from pathlib import Path

import pytest
import torch
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers
from transformers.convert_slow_tokenizer import bytes_to_unicode

from gptqmodel.models.ports.qwen import tokenization_qwen2
from gptqmodel.models.ports.qwen4 import tokenization_qwen4
from gptqmodel.utils.calibration import tokenize_calibration_text
from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
from gptqmodel_torch.tokenization import owned_bytelevel, qwen_calibration, saved_graph_encode
from tests.test_package_tokenizer_selection import _write_qwen_bpe


def test_saved_qwen_graph_uses_the_native_c_bpe(tmp_path):
    vocab = {"<|endoftext|>": 0}
    vocab.update({piece: token_id for token_id, piece in enumerate(bytes_to_unicode().values(), 1)})
    vocab.update({"ab": len(vocab), "Ġa": len(vocab) + 1})
    reference = Tokenizer(models.BPE(vocab, [("a", "b"), ("Ġ", "a")]))
    reference.normalizer = normalizers.NFC()
    reference.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(
            Regex(
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
                r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|"
                r"\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|"
                r"\s*[\r\n]+|\s+(?!\S)|\s+"
            ),
            behavior="isolated",
            invert=False,
        ),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    snapshot = (tmp_path / "tokenizer.json").read_text(encoding="utf-8")
    prepared = qwen_calibration._build_calibration_encoder(lambda: snapshot)
    if prepared is None:
        pytest.skip("TokeNicer's native C BPE engine is unavailable")

    encode, markers = prepared
    text = "ab a" * 300
    assert encode(text) == reference.encode(text, add_special_tokens=False).ids
    assert markers == ()


@pytest.mark.parametrize("model_type, tokenizer_class, provider, builder_module", [
    ("qwen2", "Qwen2Tokenizer", tokenization_qwen2, tokenization_qwen2),
    ("qwen3_5", "Qwen3_5Tokenizer", qwen_calibration, owned_bytelevel),
    ("qwen4_moe", "Qwen4Tokenizer", tokenization_qwen4, tokenization_qwen4),
])
def test_qwen_calibration_uses_owned_encoder_and_observes_mutation(
    tmp_path, monkeypatch, model_type, tokenizer_class, provider, builder_module,
):
    path = _write_qwen_bpe(tmp_path / "checkpoint", model_type, tokenizer_class)
    text = "ab a" * 300
    if provider is tokenization_qwen4:
        checkpoint = Path(path)
        compat = checkpoint / "tokenizer-compat"
        compat.mkdir()
        shutil.copyfile(checkpoint / "tokenizer.json", compat / "tokenizer.json")
        settings = (checkpoint / "tokenizer_config.json").read_text(encoding="utf-8")
        (compat / "tokenizer_config.json").write_text(
            settings.replace("Qwen4Tokenizer", "TokenizersBackend"), encoding="utf-8",
        )
        monkeypatch.setattr(provider.TokenizersBackend, "_calibration_build_after_bytes", 2 * len(text))
    else:
        monkeypatch.setattr(qwen_calibration, "_BUILD_AFTER_BYTES", 2 * len(text))
    monkeypatch.setattr(builder_module, "_native_decoder_builder", lambda: object())
    config = load_model_config(path)
    owner = load_hf_tokenizer(path, model_config=config, return_tokenicer=True)
    reference = load_hf_tokenizer(path, model_config=config, return_tokenicer=True)
    _ = reference.backend_tokenizer
    calls = []

    def build(snapshot):
        assert snapshot()
        calls.append("build")

        def encode(value):
            calls.append(value)
            return reference(value, add_special_tokens=False)["input_ids"]

        return encode, ("<|endoftext|>",)

    monkeypatch.setattr(qwen_calibration, "_build_calibration_encoder", build)

    def compare(value, add_special_tokens=True):
        expected = reference(value, return_tensors="pt", add_special_tokens=add_special_tokens)
        actual = tokenize_calibration_text(owner, value, add_special_tokens=add_special_tokens)
        assert torch.equal(actual["input_ids"], expected["input_ids"])
        assert torch.equal(actual["attention_mask"], expected["attention_mask"])

    compare(text)
    assert calls == []
    compare(text, add_special_tokens=False)
    assert calls == ["build", text]
    compare(text + "<|endoftext|>")
    compare(text + " café")
    compare([text])
    assert calls == ["build", text]

    owner.add_tokens(["ab a"])
    reference.add_tokens(["ab a"])
    compare(text)
    assert calls == ["build", text]


@pytest.mark.parametrize("model_type, tokenizer_class", [
    ("qwen2", "Qwen2Tokenizer"),
    ("qwen3_5", "Qwen3_5Tokenizer"),
    ("qwen4_moe", "Qwen4Tokenizer"),
])
def test_qwen_plain_encode_uses_the_saved_graph(tmp_path, monkeypatch, model_type, tokenizer_class):
    path = _write_qwen_bpe(tmp_path / "checkpoint", model_type, tokenizer_class)
    if model_type == "qwen4_moe":
        checkpoint = Path(path)
        compat = checkpoint / "tokenizer-compat"
        compat.mkdir()
        shutil.copyfile(checkpoint / "tokenizer.json", compat / "tokenizer.json")
        settings = (checkpoint / "tokenizer_config.json").read_text(encoding="utf-8")
        (compat / "tokenizer_config.json").write_text(
            settings.replace("Qwen4Tokenizer", "TokenizersBackend"), encoding="utf-8",
        )
    config = load_model_config(path)
    tokenizer = load_hf_tokenizer(path, model_config=config)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 0.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 0.0)

    text = "ab a" * 300
    expected = list(tokenizer._tokenizer.encode(text, add_special_tokens=False).ids)
    assert tokenizer.encode(text, add_special_tokens=False) == expected
    assert saved_graph_encode._cache[tokenizer].graph is not None
    assert tokenizer.encode(text) == list(
        tokenizer._tokenizer.encode(text, add_special_tokens=True).ids
    )


@pytest.mark.parametrize("model_type, tokenizer_class, builder_owner", [
    ("qwen2", "Qwen2Tokenizer", tokenization_qwen2),
    ("qwen3_5", "Qwen3_5Tokenizer", owned_bytelevel),
    ("qwen4_moe", "Qwen4Tokenizer", tokenization_qwen4),
])
def test_qwen_saved_graph_is_selected_without_the_native_decoder(
    tmp_path, monkeypatch, model_type, tokenizer_class, builder_owner,
):
    path = _write_qwen_bpe(tmp_path / "checkpoint", model_type, tokenizer_class)
    if model_type == "qwen4_moe":
        checkpoint = Path(path)
        compat = checkpoint / "tokenizer-compat"
        compat.mkdir()
        shutil.copyfile(checkpoint / "tokenizer.json", compat / "tokenizer.json")
        settings = (checkpoint / "tokenizer_config.json").read_text(encoding="utf-8")
        (compat / "tokenizer_config.json").write_text(
            settings.replace("Qwen4Tokenizer", "TokenizersBackend"), encoding="utf-8",
        )
    # Interpreters without TokeNicer's compact decoder still get the owned
    # class, so plain encode can use the saved graph.
    monkeypatch.setattr(builder_owner, "_native_decoder_builder", lambda: None)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 0.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 0.0)

    config = load_model_config(path)
    tokenizer = load_hf_tokenizer(path, model_config=config)

    assert tokenizer._owned_decode is None
    text = "ab a" * 300
    expected = list(tokenizer._tokenizer.encode(text, add_special_tokens=False).ids)
    assert tokenizer.encode(text, add_special_tokens=False) == expected
    assert saved_graph_encode._cache[tokenizer].graph is not None
