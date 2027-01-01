# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from test_checkpoint_quantization import _tiny_native

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.looper import stage_layer
from gptqmodel.nn_modules.hooked_linear import StopForward
from gptqmodel.utils.load_policy import PlacementConfig


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_spill_keeps_empty_replay_batch_aligned(tmp_path, monkeypatch, device):
    native, rows = _tiny_native(tmp_path, "llama")
    replay_outputs = stage_layer._replay_layer_outputs

    def skip_one_batch(looper, **kwargs):
        if kwargs["layer_index"] != 0:
            return replay_outputs(looper, **kwargs)
        calls = 0

        def stop(_module, _args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise StopForward("One calibration batch ends before producing an activation")

        handle = kwargs["module"].register_forward_pre_hook(stop)
        try:
            output = replay_outputs(looper, **kwargs)
            assert len(output) == len(rows)
            assert not output[1]
            assert all(output[index][0].shape[0] == 1 for index in (0, 2, 3, 4, 5))
            return output
        finally:
            handle.remove()

    monkeypatch.setattr(stage_layer, "_replay_layer_outputs", skip_one_batch)

    def quantize(spill_path):
        config = QuantizeConfig(
            bits=4, group_size=32, placement=PlacementConfig(device=device), offload=OffloadConfig(enabled=False), auto_forward_data_parallel=False,
        )
        model = GPTQModel.load(str(native), quantization=config, backend=BACKEND.TORCH)
        calibration = CalibrationConfig(dataset=rows, batch_size=1, min_length=1, spill_path=spill_path)
        model.quantize(calibration, backend=BACKEND.TORCH)
        assert model.quantized
        return {
            name: tensor.cpu().clone()
            for name, tensor in model.model.state_dict().items()
            if name.endswith(("qweight", "qzeros", "scales", "g_idx"))
        }

    in_memory = quantize(None)
    spilled = quantize(tmp_path / "scratch")
    assert len(in_memory) == 56
    torch.testing.assert_close(spilled, in_memory, rtol=0, atol=0)
