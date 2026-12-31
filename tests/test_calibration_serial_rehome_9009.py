# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

import pytest
import torch
from test_checkpoint_quantization import _tiny_native

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.looper import forward_executor
from gptqmodel.utils.load_policy import PlacementConfig


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_serial_replay_places_each_layer_once_per_pass(tmp_path, monkeypatch, device):
    native, rows = _tiny_native(tmp_path, "llama")
    rehomes = Counter()
    original = forward_executor.rehome_module_to_device

    def record_rehome(module, target_device, **kwargs):
        rehomes[id(module)] += 1
        return original(module, target_device, **kwargs)

    monkeypatch.setattr(forward_executor, "rehome_module_to_device", record_rehome)
    config = QuantizeConfig(
        bits=4, group_size=32, placement=PlacementConfig(device=device), offload=OffloadConfig(enabled=False), auto_forward_data_parallel=False,
    )
    model = GPTQModel.load(str(native), quantization=config, backend=BACKEND.TORCH)
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    assert model.quantized
    # Each of the two layers runs four subset passes. Layer 0 also replays
    # its processed activations for layer 1.
    assert sorted(rehomes.values()) == [4, 5]
