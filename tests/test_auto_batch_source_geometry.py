# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from test_moequant_end_to_end import _build_tiny_fixture

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.looper.stage_inputs_capture import StageInputsCapture
from gptqmodel.models.base import BaseQModel
from gptqmodel.quantization.config import EBSSConfig, MoEQuantConfig
from gptqmodel.utils.calibration import prepare_calibration_dataset
from gptqmodel.utils.load_policy import PlacementConfig


def estimator_owner(compute_device_filter=None):
    return SimpleNamespace(
        model=SimpleNamespace(
            config=SimpleNamespace(hidden_size=4096, num_hidden_layers=32, max_position_embeddings=4096),
            parameters=lambda: iter([torch.empty(1, dtype=torch.bfloat16)]),
        ),
        quantize_config=SimpleNamespace(placement=PlacementConfig(device=torch.device("cuda"), compute_device_filter=compute_device_filter)),
    )


def test_auto_batch_counts_all_rows_of_a_pretokenized_item(monkeypatch):
    free_bytes = 46 * 2**30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (free_bytes, free_bytes))
    model = estimator_owner()
    ids = torch.arange(16 * 128).reshape(16, 128).remainder(127) + 4

    for dataset in ([{"input_ids": ids}], {"input_ids": ids}, [{"input_ids": row} for row in ids]):
        config = CalibrationConfig(dataset=dataset, batch_size="auto")
        batch_size = BaseQModel._auto_calibration_batch_size(model, config)
        batches = prepare_calibration_dataset(model, dataset, batch_size=batch_size)
        assert len(batches) == 1
        assert torch.equal(batches[0]["input_ids"], ids)
        assert bool(batches[0]["attention_mask"].all())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_auto_batch_reads_only_the_eligible_cuda_device(monkeypatch):
    model = estimator_owner(compute_device_filter=lambda devices: [dev for dev in devices if dev.index == 1])
    free_bytes = {0: 46 * 2**30, 1: 29 * 2**30}
    queried = []

    def read_memory(device=None):
        if device is None:
            device = torch.cuda.current_device()
        elif isinstance(device, torch.device):
            device = device.index
        queried.append(device)
        return free_bytes[device], free_bytes[device]

    monkeypatch.setattr(torch.cuda, "mem_get_info", read_memory)
    dataset = [{"input_ids": list(range(3072))} for _ in range(32)]
    with torch.cuda.device(0):
        batch_size = BaseQModel._auto_calibration_batch_size(model, CalibrationConfig(dataset=dataset, batch_size="auto"))
    assert queried == [1]
    assert batch_size == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ebss_uses_generated_geometry_for_automatic_batching(tmp_path, monkeypatch):
    native = tmp_path / "qwen3-moe"
    _build_tiny_fixture(native)
    qcfg = QuantizeConfig(
        bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cuda:0"), offload=OffloadConfig(enabled=False),
        moequant=MoEQuantConfig(agq=False, ebss=EBSSConfig(num_sentences=8, seq_len=12, width=2, seed=11)),
    )
    model = GPTQModel.load(str(native), quantization=qcfg, backend=BACKEND.TORCH)
    shapes = []
    capture = StageInputsCapture.cache_inputs

    def record_capture(owner, layers, calibration_data, *args, **kwargs):
        shapes.extend(tuple(batch["input_ids"].shape) for batch in calibration_data)
        return capture(owner, layers, calibration_data, *args, **kwargs)

    monkeypatch.setattr(StageInputsCapture, "cache_inputs", record_capture)
    model.quantize(CalibrationConfig(batch_size="auto", min_length=1), backend=BACKEND.TORCH)
    assert model.quantized
    assert shapes == [(8, 12)]
