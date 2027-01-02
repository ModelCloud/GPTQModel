# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.distributed.optimization import configure_stage
from gptqmodel.models.execution import OptimizationConfig
from gptqmodel.models.ports.native.dense_mlp import ActivatedGatedMLP


def _stage(device):
    context = SimpleNamespace(device=torch.device(device))
    mlp = ActivatedGatedMLP(32, 64, "silu", bias=True).to(device).eval()
    decoder = SimpleNamespace(layers=[None, SimpleNamespace(mlp=mlp)])
    return SimpleNamespace(model=decoder, decoder=decoder, layer_range=range(1, 2)), context, mlp


@pytest.mark.parametrize("prefill,decode", [(False, False), (True, False), (False, True), (True, True)])
@torch.inference_mode()
def test_compile_only_requested_phase(prefill, decode):
    stage, context, mlp = _stage("cpu")
    original = mlp.forward
    calls = []
    mlp.down.register_forward_hook(lambda *_: calls.append(True))
    config = OptimizationConfig(compile_prefill=prefill, compile_decode=decode, backend="eager", fullgraph=True)
    configure_stage(stage, config, context)
    for width in (3, 1, 4, 1):
        tokens = torch.randn(2, width, 32)
        torch.testing.assert_close(mlp(tokens), original(tokens))
    assert len(calls) == 8
    if not (prefill or decode):
        assert mlp.forward == original
    else:
        assert ("prefill" in mlp.forward.routes) == prefill
        assert ("decode" in mlp.forward.routes) == decode


def test_unsupported_options_do_not_partially_install():
    stage, context, mlp = _stage("cpu")
    original = mlp.forward
    for config in (OptimizationConfig(fusion=True, trace_fusion=True), OptimizationConfig(compile_decode=True),
                   OptimizationConfig(compile_decode=True, backend="cudagraphs")):
        with pytest.raises(ValueError):
            configure_stage(stage, config, context)
    stage.layer_range = [1, 0]
    stage.decoder.layers[0] = SimpleNamespace(mlp=torch.nn.Identity())
    with pytest.raises(ValueError, match="gated projection tail"):
        configure_stage(stage, OptimizationConfig(compile_decode=True, backend="eager"), context)
    assert mlp.forward == original


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture")
@torch.inference_mode()
def test_gpu_graphs_replay_local_work_and_keep_reduction_eager():
    stage, context, mlp = _stage(torch.device("cuda", torch.cuda.current_device()))
    original = mlp.forward
    calls = []
    mlp.down.register_forward_hook(lambda *_: calls.append(True))
    configure_stage(stage, OptimizationConfig(compile_prefill=True, compile_decode=True, backend="cudagraphs"), context)
    for width in (5, 1, 3, 5, 1):
        tokens = torch.randn(2, width, 32, device=context.device)
        torch.testing.assert_close(mlp(tokens), original(tokens))
    assert len(calls) == 10
    for phase in ("decode", "prefill"):
        workspace = mlp.forward.routes[phase].workspace
        assert (workspace.captures, workspace.replays) == (1, 2)
    mlp.gate.weight = torch.nn.Parameter(mlp.gate.weight.clone())
    with pytest.raises(RuntimeError, match="storage changed"):
        mlp(tokens)
