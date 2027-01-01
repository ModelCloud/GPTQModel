# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from test_checkpoint_quantization import _tiny_native, assert_identical_tensors

from gptqmodel import BACKEND, CalibrationConfig, CheckpointConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.adapter.adapter import Lora
from gptqmodel.looper.checkpoint import CheckpointExtension, CheckpointStopped
from gptqmodel.looper.stage_inputs_capture import StageInputsCapture
from gptqmodel.models.base import BaseQModel, _calibration_tokens_per_row
from gptqmodel.utils.load_policy import PlacementConfig


def test_text_auto_batch_measures_tokens_instead_of_character_order():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from gptqmodel.models.ports.runtime import TokenizersBackend

    native = Tokenizer(WordLevel({"[UNK]": 0, "w": 1}, unk_token="[UNK]"))
    native.pre_tokenizer = Whitespace()
    tokenizer = TokenizersBackend(tokenizer_object=native, unk_token="[UNK]")
    model = SimpleNamespace(tokenizer=tokenizer)
    texts = ["x" * (400 + i) for i in range(4)] + ["w " * (16 + i) for i in range(4)]
    config = CalibrationConfig(dataset=texts, batch_size="auto", min_length=0)

    assert _calibration_tokens_per_row(model, config) == 19


def test_text_auto_batch_tokenizes_once_and_packs_identically(tmp_path, monkeypatch):
    native, _ = _tiny_native(tmp_path, "llama")
    qcfg = QuantizeConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu"))
    model = GPTQModel.load(str(native), quantization=qcfg, backend=BACKEND.TORCH)
    texts = ["x" * (400 + i) for i in range(4)] + ["toy " * (16 + i) for i in range(4)]
    config = CalibrationConfig(dataset=texts, batch_size="auto", min_length=0)
    expected_width = max(len(model.tokenizer(text)["input_ids"]) for text in texts)
    assert _calibration_tokens_per_row(model, config) == expected_width

    from gptqmodel.models import base
    from gptqmodel.utils import calibration

    calls = Counter()
    tokenize = calibration.tokenize_calibration_text

    def record(tokenizer, text, **kwargs):
        calls[text] += 1
        return tokenize(tokenizer, text, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(base, "tokenize_calibration_text", record)
        patch.setattr(calibration, "tokenize_calibration_text", record)
        model.quantize(config, backend=BACKEND.TORCH)
    assert model.quantized
    assert calls == Counter(texts)

    other = GPTQModel.load(str(native), quantization=QuantizeConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu")),
                           backend=BACKEND.TORCH)
    other.quantize(replace(config, batch_size=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "auto-text")
    other.save(tmp_path / "single-row-text")
    assert_identical_tensors(
        load_file(tmp_path / "auto-text" / "model.safetensors"),
        load_file(tmp_path / "single-row-text" / "model.safetensors"),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_checkpoint_keeps_independent_automatic_eora_batch_size(tmp_path, monkeypatch):
    native, _ = _tiny_native(tmp_path, "llama")

    def rows(width):
        return [{"input_ids": [4 + (17 * token + 11 * row) % 101 for token in range(width)]} for row in range(8)]

    calibration = CalibrationConfig(dataset=rows(16), adapter_dataset=rows(256), batch_size="auto", min_length=1)
    stage_capture = StageInputsCapture.cache_inputs
    estimator = BaseQModel._auto_calibration_batch_size
    estimates = []
    captures = {}

    def run(label, checkpoint, free):
        def estimate(owner, config):
            with monkeypatch.context() as patch:
                patch.setattr(torch.cuda, "mem_get_info", lambda *args: (free, 24 * 2**30))
                batch_size = estimator(owner, config)
            estimates.append((label, len(config.dataset[0]["input_ids"]), batch_size))
            return batch_size

        def capture(owner, layers, calibration_data, *args, **kwargs):
            captures.setdefault(label, []).append([tuple(batch["input_ids"].shape) for batch in calibration_data])
            return stage_capture(owner, layers, calibration_data, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(BaseQModel, "_auto_calibration_batch_size", estimate)
            patch.setattr(StageInputsCapture, "cache_inputs", capture)
            qcfg = QuantizeConfig(
                bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cuda:0"), offload=OffloadConfig(enabled=True, path=str(tmp_path / f'offload-{label}')),
            )
            model = GPTQModel.load(str(native), quantization=qcfg, backend=BACKEND.TORCH)
            adapter = Lora(rank=4, path=f"{checkpoint.path}-adapter")
            model.quantize_config.adapter = adapter
            model.quantize(calibration, backend=BACKEND.TORCH, checkpoint=checkpoint)
            model.save(tmp_path / label)
        return (
            load_file(tmp_path / label / "model.safetensors"),
            load_file(Path(adapter.path) / "adapter_model.safetensors"),
        )

    expected_batches = [[(8, 16)], [(1, 256)] * 8]
    expected = run("uninterrupted", CheckpointConfig(tmp_path / "uninterrupted-store"), 2**20)
    assert captures["uninterrupted"] == expected_batches
    interrupted = CheckpointConfig(tmp_path / "interrupted-store")
    on_boundary = CheckpointExtension.on_boundary

    def stop(extension, boundary):
        if boundary.step.index == 0:
            extension.request_stop()
        return on_boundary(extension, boundary)

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExtension, "on_boundary", stop)
        with pytest.raises(CheckpointStopped):
            run("interrupted", interrupted, 2**20)
    actual = run("resumed", interrupted, 2**30)

    assert captures["interrupted"] == captures["resumed"] == expected_batches
    assert estimates == [
        ("uninterrupted", 16, 8), ("uninterrupted", 256, 1),
        ("interrupted", 16, 8), ("interrupted", 256, 1),
    ]
    for before, after in zip(expected, actual):
        assert_identical_tensors(before, after)
