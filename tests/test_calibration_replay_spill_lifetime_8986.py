# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import gc

import pytest
import torch
from test_checkpoint_quantization import _tiny_native

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.looper import stage_layer
from gptqmodel.looper.forward_executor import ForwardExecutor
from gptqmodel.utils.load_policy import PlacementConfig


@pytest.mark.parametrize(("device", "data_parallel"), [
    pytest.param("cpu", False, id="cpu"),
    pytest.param("cuda:0", False, id="cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param(
        "cuda:0", True, id="two-cuda",
        marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices"),
    ),
])
def test_aborted_layer_replay_cleans_its_spill_with_live_traceback(tmp_path, monkeypatch, device, data_parallel):
    native, rows = _tiny_native(tmp_path, "llama")
    config = QuantizeConfig(
        bits=4, group_size=32, placement=PlacementConfig(device=device), offload=OffloadConfig(enabled=False), auto_forward_data_parallel=data_parallel,
    )
    model = GPTQModel.load(str(native), quantization=config, backend=BACKEND.TORCH)
    scratch = tmp_path / "scratch"
    calibration = CalibrationConfig(dataset=rows, batch_size=1, min_length=1, spill_path=scratch)
    replay_outputs = stage_layer._replay_layer_outputs
    replay_roots = set()

    def interrupt_layer_replay(looper, **kwargs):
        if kwargs["layer_index"] != 0:
            return replay_outputs(looper, **kwargs)
        capture_roots = set(scratch.iterdir())

        def interrupt(_module, _args):
            for root in set(scratch.iterdir()) - capture_roots:
                if any(root.rglob("*.safetensors")):
                    replay_roots.add(root)
                    raise RuntimeError("abort decoder replay after its first shard")

        handle = kwargs["module"].register_forward_pre_hook(interrupt)
        try:
            return replay_outputs(looper, **kwargs)
        finally:
            handle.remove()

    parallel_calls = []
    run_parallel = ForwardExecutor.run_parallel

    def observe_parallel(executor, **kwargs):
        if kwargs["need_outputs"]:
            parallel_calls.append(len(kwargs["devices"]))
        return run_parallel(executor, **kwargs)

    monkeypatch.setattr(ForwardExecutor, "run_parallel", observe_parallel)
    monkeypatch.setattr(stage_layer, "_replay_layer_outputs", interrupt_layer_replay)
    with pytest.raises(RuntimeError, match="abort decoder replay after its first shard") as failure:
        model.quantize(calibration, backend=BACKEND.TORCH)
    gc.collect()
    assert failure.value.__traceback__ is not None
    assert bool(parallel_calls) == data_parallel
    assert len(replay_roots) == 1
    replay_root = next(iter(replay_roots))
    assert not replay_root.exists()
