# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint selection and serialization belong to the public load/save pair."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel import GPTQModel
from gptqmodel.models import auto
from gptqmodel.models.base import BaseQModel


@pytest.mark.parametrize("packed", [True, False])
def test_load_classifies_once_and_uses_the_selected_definition(tmp_path, monkeypatch, packed):
    config = SimpleNamespace(model_type="llama")
    calls = []
    result = SimpleNamespace(log_budget=lambda: None)

    def read(path, **kwargs):
        calls.append(path)
        return config

    def dispatch(**kwargs):
        assert kwargs["device"] == "cpu"
        assert kwargs["dtype"] == torch.float32
        return result

    definition = SimpleNamespace(**{"_load_quantized" if packed else "_load_source": dispatch})
    monkeypatch.setattr(auto, "load_model_config", read)
    monkeypatch.setattr(auto, "native_floatx_source_format", lambda *args, **kwargs: None)
    monkeypatch.setattr(auto, "_is_supported_quantization_config", lambda cfg: packed)
    monkeypatch.setattr(auto, "select_model_definition", lambda name, cfg: definition)
    assert GPTQModel.load(str(tmp_path), device="cpu", dtype=torch.float32) is result
    assert calls == [str(tmp_path)]


def test_wrapper_exposes_only_its_own_checkpoint_interface():
    wrapper = object.__new__(BaseQModel)
    torch.nn.Module.__init__(wrapper)
    names = ("from_pretrained", "from_quantized", "from_config", "save_pretrained",
             "save_quantized", "save_quantized_embeddings")
    wrapper.model = SimpleNamespace(**dict.fromkeys(names, object()), custom_attribute=42)
    assert wrapper.custom_attribute == 42
    assert callable(wrapper.save)
    for name in names:
        assert not hasattr(GPTQModel, name)
        assert not hasattr(wrapper, name)
