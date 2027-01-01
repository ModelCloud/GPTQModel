# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import gc

import pytest
import torch
from test_checkpoint_quantization import _tiny_native

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.utils.load_policy import PlacementConfig


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_aborted_capture_cleans_scratch_spills_while_exception_is_held(tmp_path, device):
    native, rows = _tiny_native(tmp_path, "llama")
    model = GPTQModel.load(
        str(native), quantization=QuantizeConfig(bits=4, group_size=32, placement=PlacementConfig(device=device), offload=OffloadConfig(enabled=False)),
        backend=BACKEND.TORCH,
    )
    scratch = tmp_path / "calibration-scratch"
    calibration = CalibrationConfig(dataset=rows, batch_size=1, min_length=1, spill_path=scratch)
    calls = 0

    def interrupt(module, args):
        nonlocal calls
        calls += 1
        if calls == 2:
            assert len(list(scratch.rglob("*.safetensors"))) == 1
            raise RuntimeError("abort after spilling one calibration batch")

    handle = model.model.register_forward_pre_hook(interrupt)
    try:
        with pytest.raises(RuntimeError, match="abort after spilling one calibration batch") as failure:
            model.quantize(calibration, backend=BACKEND.TORCH)
    finally:
        handle.remove()
    gc.collect()

    assert failure.value.__traceback__ is not None
    assert list(scratch.iterdir()) == []
    model.quantize(calibration, backend=BACKEND.TORCH)
    assert model.quantized
