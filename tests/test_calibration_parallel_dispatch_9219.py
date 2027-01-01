# SPDX-License-Identifier: Apache-2.0
"""Native multi-GPU scheduling must preserve packed tensors under skew."""

import time
from collections import defaultdict

import pytest
import torch
from test_checkpoint_quantization import _tiny_native

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.looper.forward_executor import ForwardExecutor
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.looper_helpers import forward_batch_worker


@pytest.mark.skipif(
    torch.version.hip is not None or torch.cuda.device_count() < 2,
    reason="requires two NVIDIA CUDA devices for the stream skew probe",
)
def test_cuda_parallel_replay_does_not_make_fast_worker_wait_for_slow_peer(tmp_path, monkeypatch):
    native, rows = _tiny_native(tmp_path, "llama")
    config = QuantizeConfig(bits=4, group_size=32, placement=PlacementConfig(device="cuda:0"), offload=OffloadConfig(enabled=False))
    actual_run = ForwardExecutor.run_parallel
    timeline = defaultdict(list)
    did_probe = False
    skew_replica = False

    def timed_worker(*args, **kwargs):
        device = torch.cuda.current_device()
        line = timeline[device]
        begun = time.perf_counter()
        if skew_replica and device == 0 and not line:
            # Add independent work on the first replica's stream to expose scheduling.
            torch.cuda._sleep(100_000_000)
        result = forward_batch_worker(*args, **kwargs)
        line.append((begun, time.perf_counter()))
        return result

    def instrument(executor, **kwargs):
        nonlocal did_probe
        if not did_probe and kwargs["need_outputs"] and kwargs["layer_index"] == 0:
            did_probe = True
            kwargs["forward_batch_worker_fn"] = timed_worker
        return actual_run(executor, **kwargs)

    monkeypatch.setattr(ForwardExecutor, "run_parallel", instrument)
    packed = {}
    for skew_replica in (False, True):
        timeline.clear()
        did_probe = False
        model = GPTQModel.load(str(native), quantization=config, backend=BACKEND.TORCH)
        model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
        assert model.quantized
        assert did_probe and len(timeline[0]) == len(timeline[1]) == 3
        packed[skew_replica] = {
            key: tensor.detach().cpu()
            for key, tensor in model.model.state_dict().items()
            if key.rsplit(".", 1)[-1] in {"qweight", "qzeros", "scales", "g_idx"}
        }

    slow_first_finish = timeline[0][0][1]
    fast_first_finish = timeline[1][0][1]
    fast_next_start = timeline[1][1][0]
    assert fast_first_finish < slow_first_finish
    assert fast_next_start < slow_first_finish
    assert len(packed[False]) == 56
    assert packed[False].keys() == packed[True].keys()
    for key, expected in packed[False].items():
        assert torch.equal(packed[True][key], expected), key
