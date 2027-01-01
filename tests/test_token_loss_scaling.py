# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
from gptqmodel.quantization import Qronos, ResComp
from gptqmodel.quantization.config import GPTQConfig, QronosConfig, ResCompConfig
from gptqmodel.quantization.gptq import GPTQ


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")),
]


@pytest.mark.parametrize("solver", [ResComp, Qronos])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("blocksize", [128, 63])
def test_token_loss_scaling(solver, device, blocksize):
    rng = torch.Generator().manual_seed(37)
    weight = (torch.randn(64, 128, generator=rng) * 0.03).bfloat16() * 1e6
    inputs = torch.randn(256, 128, generator=rng).bfloat16()
    native = inputs + torch.randn(inputs.shape, dtype=inputs.dtype, generator=rng) * 0.02

    def solve(factor):
        options = {"rescomp": ResCompConfig(alpha=1.0, beta=0.5)} if solver is ResComp else {"qronos": QronosConfig()}
        config = GPTQConfig(
            bits=4, group_size=-1, sym=True, desc_act=True, act_group_aware=False, offload=OffloadConfig(enabled=False), **options
        )
        layer = torch.nn.Linear(128, 64, bias=False, device=device, dtype=weight.dtype)
        layer.weight.detach().copy_(weight)
        module = NamedModule(layer, name="proj", full_name="model.layers.0.proj", layer_index=0)
        module.state[NATIVE_INPUTS_STATE_KEY] = [(0, native.to(device) * factor)]
        task = solver(module, config)
        task.quantizer.configure(perchannel=True)
        task.add_batch(inputs.to(device) * factor, None, batch_index=0)
        reconstructed, _, _, _, _, loss, *_ = task.quantize(blocksize=blocksize)
        return reconstructed, loss

    baseline, loss = solve(1.0)
    # The unnormalized sum exceeds FP32 range while the token average fits.
    scaled, scaled_loss = solve(2.0**43)
    assert torch.equal(scaled, baseline)
    assert 0 < loss < math.inf
    assert scaled_loss == pytest.approx(loss * 2.0**86, rel=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize("width", [128, 96])
def test_loss_reduction_avoids_widening_the_block(width):
    scratch = torch.full((16_384, 128), torch.finfo(torch.float32).max, device="cuda", dtype=torch.float32)
    losses = scratch[:, :width]
    loss_total = GPTQ._loss_accumulator(losses.device)
    expected = float(scratch[0, 0].item()) * losses.numel() / 2

    torch.cuda.reset_peak_memory_stats(losses.device)
    start = torch.cuda.memory_allocated(losses.device)
    GPTQ._accumulate_block_loss(loss_total, losses)
    peak_extra = torch.cuda.max_memory_allocated(losses.device) - start

    assert loss_total.item() == pytest.approx(expected, rel=1e-6)
    assert peak_extra < losses.numel() * losses.element_size()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value", [0.25, 2.0**-140, math.inf, math.nan])
def test_loss_reduction_preserves_small_and_nonfinite_values(device, value):
    scratch = torch.full((33, 17), value, device=device, dtype=torch.float32)
    loss_total = GPTQ._loss_accumulator(scratch.device)

    GPTQ._accumulate_block_loss(loss_total, scratch)

    if math.isnan(value):
        assert math.isnan(loss_total.item())
    else:
        assert loss_total.item() == value * scratch.numel() / 2
