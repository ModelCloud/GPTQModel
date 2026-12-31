# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The KV-cache calibration driver must release each row's cache before the next forward."""

import gc
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from scripts import calibrate_kv_cache as calibrate


def _devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


class _ModelRecorder:
    def __init__(self, model, cache_refs, live_during_forward):
        self._model = model
        self.config = model.config
        self._cache_refs = cache_refs
        self._live_during_forward = live_during_forward

    def __call__(self, *args, cache=None, use_cache=False, **kwargs):
        if cache is not None:
            self._live_during_forward.append([ref() is not None for ref in self._cache_refs])
        return self._model(*args, cache=cache, use_cache=use_cache, **kwargs)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("policy_name", ["dense", "turbo_k4v4"])
def test_measure_model_releases_previous_cache_before_next_forward(monkeypatch, device, policy_name):
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=1024,
    )
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = LlamaForCausalLM(config).to(device=device, dtype=dtype).eval()
    cache_refs = []
    live_during_forward = []
    model_recorder = _ModelRecorder(model, cache_refs, live_during_forward)
    budget = SimpleNamespace(kv_cache=None, weights_bytes=0, max_context_tokens=lambda: None)
    stub = SimpleNamespace(model=model_recorder, budget=lambda: budget, kv_config=None)
    monkeypatch.setattr(calibrate, "GPTQModel", SimpleNamespace(load=lambda *args, **kwargs: stub))

    real_make_cache = calibrate.make_kv_quant_cache

    def recording_make_cache(*args, **kwargs):
        cache = real_make_cache(*args, **kwargs)
        cache_refs.append(weakref.ref(cache))
        return cache

    monkeypatch.setattr(calibrate, "make_kv_quant_cache", recording_make_cache)

    rows = calibrate._measure_model(
        Path("tiny"),
        policy_name,
        [16, 8],
        device=device,
        dtype=dtype,
    )

    assert len(rows) == 2
    assert len(cache_refs) == 2
    assert live_during_forward == [[True], [False, True]]
    gc.collect()
    assert [ref() for ref in cache_refs] == [None, None]
