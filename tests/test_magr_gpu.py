# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Accelerator coverage for the MagR preprocessor.

Runs on both NVIDIA CUDA and AMD ROCm Torch builds; skips when no accelerator
is present.  The expected values are produced independently on CPU.
"""

import pytest
import torch
from torch import nn

from gptqmodel.quantization.config import GPTQConfig, MagRConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.magr import magr_preprocess, prox_l_infinity
from gptqmodel.utils.p2p import safe_move_to


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires an accelerator Torch build",
)


def test_prox_l_infinity_gpu_matches_cpu():
    generator = torch.Generator().manual_seed(61)
    cpu = torch.randn((6, 9), generator=generator, dtype=torch.float64)
    gpu = cpu.cuda()
    for radius in (0.0, 0.25, 1.0, 4.0):
        expected = prox_l_infinity(cpu, radius)
        got = prox_l_infinity(gpu, radius).cpu()
        assert torch.allclose(got, expected, atol=1e-10, rtol=0.0)


@pytest.mark.parametrize("work_dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
def test_magr_gpu_matches_cpu_oracle(work_dtype):
    generator = torch.Generator().manual_seed(67)
    weight_cpu = torch.randn((4, 7), generator=generator, dtype=torch.float64)
    factor = torch.randn((7, 7), generator=generator, dtype=torch.float64)
    hessian_cpu = factor.T @ factor
    weight_gpu = weight_cpu.cuda()
    hessian_gpu = hessian_cpu.cuda()

    expected = magr_preprocess(
        weight_cpu,
        hessian_cpu,
        alpha=0.37,
        iterations=4,
        group_size=3,
        hessian_scale=1.0,
        work_dtype=torch.float64,
        device="cpu",
    )
    got = magr_preprocess(
        weight_gpu,
        hessian_gpu,
        alpha=0.37,
        iterations=4,
        group_size=3,
        hessian_scale=1.0,
        work_dtype=work_dtype,
        device="cuda",
    )
    assert got.device == weight_gpu.device
    tolerance = 1e-10 if work_dtype is torch.float64 else 1e-5
    assert torch.allclose(got.cpu(), expected, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two devices for peer placement")
def test_magr_explicit_solver_device_under_autocast_returns_to_weight_device():
    weight = torch.tensor([[3.125, -1.25, 0.75]])
    hessian = torch.tensor([[2.0, 0.5, -0.2], [0.5, 1.5, 0.3], [-0.2, 0.3, 1.0]])
    expected = magr_preprocess(weight, hessian, alpha=0.37, iterations=5, group_size=2, work_dtype=torch.float64)
    source = torch.device("cuda:0")
    target = torch.device("cuda:1")
    weight_on_source = weight.to(source)
    hessian_on_source = hessian.to(source)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = magr_preprocess(
            weight_on_source, hessian_on_source, alpha=0.37, iterations=5, group_size=2, device=target,
        )

    assert actual.device == source
    torch.testing.assert_close(safe_move_to(actual, "cpu"), expected, atol=1e-6, rtol=1e-6)


def test_magr_gpu_repeats_are_bitwise_deterministic():
    generator = torch.Generator().manual_seed(71)
    weight = torch.randn((3, 6), generator=generator, dtype=torch.float32).cuda()
    factor = torch.randn((6, 6), generator=generator, dtype=torch.float32).cuda()
    hessian = factor.T @ factor

    first = magr_preprocess(
        weight, hessian, alpha=0.5, iterations=5, group_size=2,
        work_dtype=torch.float32, device="cuda",
    )
    second = magr_preprocess(
        weight, hessian, alpha=0.5, iterations=5, group_size=2,
        work_dtype=torch.float32, device="cuda",
    )
    assert torch.equal(first, second)


def test_gptq_magr_gpu_quantize_releases_hessian_and_preserves_codes_layout():
    torch.manual_seed(73)
    device = torch.device("cuda:0")
    layer = nn.Linear(8, 4, bias=False).to(device)
    rows = torch.randn((12, 8), device=device)
    qcfg = GPTQConfig(
        bits=4,
        group_size=4,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        magr=MagRConfig(alpha=0.5, iterations=3, dtype="float32"),
        fallback=None,
        offload_to_disk=False,
        mse=0,
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(rows, None)
    result = task.quantize()

    quantized, scales, zeros, g_idx = result[:4]
    assert quantized.device.type == "cuda"
    assert torch.isfinite(quantized).all()
    assert torch.isfinite(scales).all()
    assert torch.isfinite(zeros).all()
    assert g_idx.shape == (8,)
    assert task.H is None
    assert task._device_hessian_partials == {}
