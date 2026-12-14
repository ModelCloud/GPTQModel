# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel.models.ports.qwen import tokenization_qwen2
from gptqmodel.utils.calibration import tokenize_calibration_text
from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
from gptqmodel_torch.tokenization import qwen_calibration
from tests.test_package_tokenizer_selection import _write_qwen_bpe


def test_qwen_calibration_uses_owned_encoder_and_observes_mutation(tmp_path, monkeypatch):
    path = _write_qwen_bpe(tmp_path / "checkpoint", "qwen2", "Qwen2Tokenizer")
    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: object())
    config = load_model_config(path)
    owner = load_hf_tokenizer(path, model_config=config, return_tokenicer=True)
    reference = load_hf_tokenizer(path, model_config=config, return_tokenicer=True)
    _ = reference.backend_tokenizer
    calls = []
    text = "ab a" * 300

    def build(snapshot):
        assert snapshot()
        calls.append("build")

        def encode(value):
            calls.append(value)
            return reference(value, add_special_tokens=False)["input_ids"]

        return encode, ("<|endoftext|>",)

    monkeypatch.setattr(qwen_calibration, "_BUILD_AFTER_BYTES", 2 * len(text))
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
