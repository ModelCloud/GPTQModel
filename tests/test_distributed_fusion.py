# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.distributed.fusion import fuse_stage
from gptqmodel.models.ports.native.dense_mlp import ActivatedGatedMLP


def _stage(device="cpu", bias=True):
    decoder = nn.Module()
    decoder.layers = nn.ModuleList([nn.Module(), nn.Module()])
    for layer in decoder.layers:
        layer.mlp = ActivatedGatedMLP(128, 256, "silu", bias=bias)
    decoder.to(device).eval()
    return SimpleNamespace(decoder=decoder, model=decoder, layer_range=range(2))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
@pytest.mark.parametrize("bias", [False, True])
@torch.inference_mode()
def test_projection_fusion_shares_storage_and_retains_reduction(device, bias):
    stage = _stage(device, bias)
    mlp = stage.decoder.layers[0].mlp
    state = {k: v.clone() for k, v in stage.model.state_dict().items()}
    mlp.down.register_forward_hook(lambda module, args, output: output + 1)
    inputs = [torch.randn(2, length, 128, device=device) for length in (1, 128)]
    outputs = [mlp(x) for x in inputs]
    fuse_stage(stage)
    pair = mlp.forward.pair
    torch.testing.assert_close(state, stage.model.state_dict())
    assert mlp.gate.weight.data_ptr() == pair.projection.weight.data_ptr()
    assert mlp.up.weight.data_ptr() == pair.projection.weight[256:].data_ptr()
    assert mlp.up.weight.untyped_storage().nbytes() == 2 * mlp.up.weight.nbytes
    for x, expected in zip(inputs, outputs, strict=True):
        torch.testing.assert_close(mlp(x), expected)
    mlp.gate.weight = nn.Parameter(mlp.gate.weight.clone(), requires_grad=False)
    with pytest.raises(RuntimeError, match="storage changed"):
        mlp(inputs[0])


@pytest.mark.parametrize("kind", ["hook", "tie", "bias"])
def test_invalid_second_pair_is_rejected_before_mutation(kind):
    stage = _stage()
    first, second = (layer.mlp for layer in stage.decoder.layers)
    original = first.gate.weight
    if kind == "hook":
        second.up.register_forward_hook(lambda *args: None)
    elif kind == "tie":
        second.gate.weight = first.up.weight
    else:
        second.up.bias = None
    with pytest.raises(ValueError):
        fuse_stage(stage)
    assert first.gate.weight is original
