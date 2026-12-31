# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Device parity for TSGO's solver and packed inference path."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import TSGOConfig
from gptqmodel.quantization.tsgo import (
    TSGO,
    assign_codes_gptq,
    fit_stage1_grid,
    refine_scales,
)


def _require_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("requires MPS")


def _solve(device):
    generator = torch.Generator(device="cpu").manual_seed(71)
    weight = torch.randn(4, 8, generator=generator) * 0.4
    x = torch.randn(12, 8, generator=generator)
    drift = torch.randn(12, 8, generator=generator) * 0.05
    layer = nn.Linear(8, 4, bias=False, device=device, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(weight.to(device))
    named = NamedModule(layer, "proj", "model.layers.0.proj", 0)
    named.state["native_inp"] = [drift.to(device)]
    config = TSGOConfig(
        bits=2,
        group_size=4,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
        sym=False,
        beta_steps=11,
        sweeps=1,
        use_drift=True,
        drift_device="cpu",
    )
    task = TSGO(named, config)
    task.quantizer.configure(perchannel=True)
    task.add_batch(x.to(device), None)
    return task.quantize(blocksize=4)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_tsgo_solver_device_parity(device):
    _require_device(device)
    cpu_result = _solve("cpu")
    device_result = _solve(device)
    for cpu_tensor, device_tensor in zip(cpu_result[:4], device_result[:4]):
        assert torch.isfinite(device_tensor).all()
        torch.testing.assert_close(device_tensor.cpu(), cpu_tensor.cpu(), rtol=2e-3, atol=2e-4)
    assert torch.isfinite(torch.tensor(float(device_result[5]))).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("literal", [False, True], ids=["affine", "literal"])
def test_tsgo_packed_forward_on_device(device, literal):
    _require_device(device)
    generator = torch.Generator(device="cpu").manual_seed(83)
    if literal:
        positive = torch.tensor([10.0, 15.0]).repeat(8)
        negative = -positive
        rows = (torch.cat((positive, negative)), torch.cat((negative, positive)))
        weight = torch.stack(rows).repeat(4, 1)
        x = torch.eye(32)
    else:
        weight = torch.randn(8, 32, generator=generator) * 0.5
        x = torch.randn(12, 32, generator=generator)
    layer = nn.Linear(32, 8, bias=False, device=device)
    with torch.no_grad():
        layer.weight.copy_(weight)
    named = NamedModule(layer, "proj", "model.layers.0.proj", 0)
    config = TSGOConfig(
        bits=2,
        group_size=16,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
        sym=False,
        literal=literal,
        beta_steps=7,
        use_drift=False,
    )
    task = TSGO(named, config)
    task.quantizer.configure(perchannel=True)
    task.add_batch(x.to(device), None)
    quantized, scales, zeros, g_idx, *_ = task.quantize(blocksize=4)
    if literal:
        # At scale 5 the positive group uses codes 2 and 3 with zero point 0.
        # The negative group uses codes 1 and 0 with zero point 3.
        expected_zeros = torch.tensor([[0.0, 3.0], [3.0, 0.0]]).repeat(4, 1)
        torch.testing.assert_close(zeros.cpu(), expected_zeros, rtol=0, atol=0)
        torch.testing.assert_close(scales.cpu(), torch.full((8, 2), 5.0), rtol=0, atol=0)

    packed = TorchLinear(
        bits=2,
        group_size=16,
        desc_act=False,
        sym=False,
        in_features=32,
        out_features=8,
        bias=False,
    )
    layer.cpu()
    with torch.no_grad():
        layer.weight.copy_(quantized.cpu())
    packed.pack_original(layer, scales.cpu(), zeros.cpu(), g_idx.cpu())
    packed.post_init()
    packed = packed.to(device)
    packed.eval()
    inputs = torch.randn(5, 32, generator=generator).to(device)
    with torch.inference_mode():
        actual = packed(inputs)
        expected_weight = weight.to(device) if literal else quantized
        expected = inputs @ expected_weight.T
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tsgo_helpers_device_parity(device):
    _require_device(device)
    generator = torch.Generator(device="cpu").manual_seed(97)
    weight = torch.randn(4, 8, generator=generator)
    x = torch.randn(24, 8, generator=generator)
    drift = torch.randn(24, 8, generator=generator) * 0.1
    hessian = (x.T @ x) / 12.0
    drift_matrix = ((x - drift).T @ x) / 12.0
    ranges = [(0, 4), (4, 8)]
    group_of_column = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

    cpu_grid = fit_stage1_grid(
        weight, hessian, ranges, bits=2, sym=False, literal=False, beta_steps=7
    )
    device_grid = fit_stage1_grid(
        weight.to(device),
        hessian.to(device),
        ranges,
        bits=2,
        sym=False,
        literal=False,
        beta_steps=7,
    )
    torch.testing.assert_close(device_grid.scales.cpu(), cpu_grid.scales, rtol=0, atol=0)
    torch.testing.assert_close(device_grid.zeros.cpu(), cpu_grid.zeros, rtol=0, atol=0)

    cpu_codes, cpu_recon, cpu_diag = assign_codes_gptq(
        weight,
        hessian,
        cpu_grid.scales,
        cpu_grid.zeros,
        group_of_column,
        bits=2,
        damp_percent=0.01,
        blocksize=4,
    )
    dev_codes, dev_recon, dev_diag = assign_codes_gptq(
        weight.to(device),
        hessian.to(device),
        device_grid.scales,
        device_grid.zeros,
        group_of_column.to(device),
        bits=2,
        damp_percent=0.01,
        blocksize=4,
    )
    assert cpu_diag["status"] == dev_diag["status"] == "ok"
    torch.testing.assert_close(dev_codes.cpu(), cpu_codes, rtol=0, atol=0)
    torch.testing.assert_close(dev_recon.cpu(), cpu_recon, rtol=0, atol=0)

    cpu_refined, cpu_q, _ = refine_scales(
        weight,
        hessian,
        drift_matrix,
        cpu_grid.scales,
        cpu_grid.zeros,
        cpu_codes,
        ranges,
        group_of_column,
        sweeps=1,
    )
    dev_refined, dev_q, _ = refine_scales(
        weight.to(device),
        hessian.to(device),
        drift_matrix.to(device),
        device_grid.scales,
        device_grid.zeros,
        dev_codes,
        ranges,
        group_of_column.to(device),
        sweeps=1,
    )
    torch.testing.assert_close(dev_refined.cpu(), cpu_refined, rtol=2e-3, atol=2e-4)
    torch.testing.assert_close(dev_q.cpu(), cpu_q, rtol=2e-3, atol=2e-4)



def test_tsgo_captures_hessian_and_drift_on_worker_streams():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA or ROCm devices")

    layer = nn.Linear(4, 2, bias=False, device="cuda:0")
    named = NamedModule(layer, "proj", "model.layers.0.proj", 0)
    features = torch.arange(32, dtype=torch.float32).reshape(4, 2, 4) / 16
    native = features.roll(1, dims=-1)
    named.state["native_inp"] = list(enumerate(native))
    task = TSGO(named, TSGOConfig(bits=2, group_size=2, offload=OffloadConfig(enabled=False)))

    def capture(index):
        device = torch.device("cuda", index % 2)
        with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
            task.add_batch(features[index].to(device), None, batch_index=index)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(capture, range(len(features))))

    hessian, drift = task._finalize_tsgo_moments(layer.weight.device)
    x = features.flatten(0, 1).double()
    f = native.flatten(0, 1).double()
    torch.testing.assert_close(hessian.cpu().double(), (x.T @ x) * (2 / len(x)))
    torch.testing.assert_close(drift.cpu().double(), ((x - f).T @ x) * (2 / len(x)))
    assert task.nsamples == len(x)
    assert torch.isfinite(task.quantize()[0]).all()
