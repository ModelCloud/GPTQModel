# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

import pytest
import torch
from test_checkpoint_quantization import _tiny_native

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.looper import forward_executor
from gptqmodel.looper.input_cache import DiskBackedLayerOutputWriter
from gptqmodel.utils.load_policy import PlacementConfig


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two NVIDIA GPUs")
def test_spilled_replay_preserves_cache_ordinal_without_peer_copies(tmp_path, monkeypatch):
    native, rows = _tiny_native(tmp_path, "llama")
    peer_bytes = Counter()
    spool_devices = []
    original_move = forward_executor.move_to
    original_put = DiskBackedLayerOutputWriter.put

    def record_move(tensor, device, **kwargs):
        if isinstance(tensor, torch.Tensor) and tensor.device != device:
            peer_bytes[(str(tensor.device), str(device))] += tensor.nbytes
        return original_move(tensor, device, **kwargs)

    def record_spool(writer, index, value, **kwargs):
        result = original_put(writer, index, value, **kwargs)
        if value and len(spool_devices) < 2 * len(rows):
            spool_devices.append((value[0].device, writer._devices[index]))
        return result

    monkeypatch.setattr(forward_executor, "move_to", record_move)
    monkeypatch.setattr(DiskBackedLayerOutputWriter, "put", record_spool)

    def quantize(spill_path):
        config = QuantizeConfig(
            bits=4, group_size=32, placement=PlacementConfig(device="cuda:0", compute_device_filter=lambda devices: [device for device in devices if device.index == 1]), offload=OffloadConfig(enabled=False),
            auto_forward_data_parallel=False,
        )
        model = GPTQModel.load(str(native), quantization=config, backend=BACKEND.TORCH)
        calibration = CalibrationConfig(device="cuda:0", dataset=rows, batch_size=1, min_length=1, spill_path=spill_path)
        model.quantize(calibration, backend=BACKEND.TORCH)
        assert model.quantized
        return {
            name: tensor.cpu().clone()
            for name, tensor in model.model.state_dict().items()
            if name.endswith(("qweight", "qzeros", "scales", "g_idx"))
        }

    in_memory = quantize(None)
    assert peer_bytes[("cuda:1", "cuda:0")] > 0
    peer_bytes.clear()
    spilled = quantize(tmp_path / "scratch")
    assert peer_bytes[("cuda:1", "cuda:0")] == 0
    loader_device = torch.device("cuda:0")
    replay_device = torch.device("cuda:1")
    assert spool_devices == (
        [(loader_device, loader_device)] * len(rows)
        + [(replay_device, loader_device)] * len(rows)
    )
    assert len(in_memory) == 56
    torch.testing.assert_close(in_memory, spilled, rtol=0, atol=0)
