# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Accelerator coverage for the Astro preprocessor.

Runs on both NVIDIA CUDA and AMD ROCm Torch builds; skips when no accelerator
is present.  The expected values are produced independently on CPU.
"""

import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.quantization.astro import astro_preprocess, prox_l_infinity_groups
from gptqmodel.quantization.config import AstroConfig, GPTQConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.utils.p2p import safe_move_to


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires an accelerator Torch build",
)


def test_prox_l_infinity_groups_gpu_matches_cpu():
    generator = torch.Generator().manual_seed(61)
    cpu = torch.randn((6, 9), generator=generator, dtype=torch.float64)
    gpu = cpu.cuda()
    for radius in (0.0, 0.25, 1.0, 4.0):
        expected = prox_l_infinity_groups(cpu, radius)
        got = prox_l_infinity_groups(gpu, radius).cpu()
        assert torch.allclose(got, expected, atol=1e-10, rtol=0.0)

    per_row = torch.tensor([0.0, 0.25, 1.0, 2.0, 4.0, 8.0], dtype=torch.float64).unsqueeze(-1)
    expected = prox_l_infinity_groups(cpu, per_row)
    got = prox_l_infinity_groups(gpu, per_row.cuda()).cpu()
    assert torch.allclose(got, expected, atol=1e-10, rtol=0.0)

    grouped = torch.randn((6, 4, 9), generator=generator, dtype=torch.float64)
    group_radii = torch.tensor([0.1, 0.3, 0.7, 1.5], dtype=torch.float64).reshape(1, 4, 1)
    expected = prox_l_infinity_groups(grouped, group_radii)
    got = prox_l_infinity_groups(grouped.cuda(), group_radii.cuda()).cpu()
    assert torch.allclose(got, expected, atol=1e-10, rtol=0.0)


@pytest.mark.parametrize("work_dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
def test_astro_gpu_matches_cpu_oracle(work_dtype):
    generator = torch.Generator().manual_seed(67)
    weight_cpu = torch.randn((4, 7), generator=generator, dtype=torch.float64)
    factor = torch.randn((7, 7), generator=generator, dtype=torch.float64)
    hessian_cpu = factor.T @ factor
    weight_gpu = weight_cpu.cuda()
    hessian_gpu = hessian_cpu.cuda()

    expected = astro_preprocess(
        weight_cpu,
        hessian_cpu,
        beta=0.37,
        iterations=4,
        group_size=3,
        hessian_scale=1.0,
        work_dtype=torch.float64,
        device="cpu",
    )
    got = astro_preprocess(
        weight_gpu,
        hessian_gpu,
        beta=0.37,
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
def test_astro_explicit_solver_device_under_autocast_returns_to_weight_device():
    weight = torch.tensor([[3.125, -1.25, 0.75]])
    hessian = torch.tensor([[2.0, 0.5, -0.2], [0.5, 1.5, 0.3], [-0.2, 0.3, 1.0]])
    expected = astro_preprocess(
        weight,
        hessian,
        beta=0.37,
        iterations=5,
        group_size=2,
        work_dtype=torch.float64,
    )
    source = torch.device("cuda:0")
    target = torch.device("cuda:1")
    weight_on_source = weight.to(source)
    hessian_on_source = hessian.to(source)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = astro_preprocess(
            weight_on_source,
            hessian_on_source,
            beta=0.37,
            iterations=5,
            group_size=2,
            work_dtype=torch.float64,
            device=target,
        )

    assert actual.device == source
    torch.testing.assert_close(safe_move_to(actual, "cpu"), expected, atol=1e-6, rtol=1e-6)


def test_astro_gpu_repeats_are_bitwise_deterministic():
    generator = torch.Generator().manual_seed(71)
    weight = torch.randn((3, 6), generator=generator, dtype=torch.float32).cuda()
    factor = torch.randn((6, 6), generator=generator, dtype=torch.float32).cuda()
    hessian = factor.T @ factor

    first = astro_preprocess(
        weight,
        hessian,
        beta=0.5,
        iterations=5,
        group_size=2,
        work_dtype=torch.float32,
        device="cuda",
    )
    second = astro_preprocess(
        weight,
        hessian,
        beta=0.5,
        iterations=5,
        group_size=2,
        work_dtype=torch.float32,
        device="cuda",
    )
    assert torch.equal(first, second)


def _quantize_gpu_layer(weight, rows, *, astro_cfg=None, solver="gptq"):
    device = weight.device
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device=device)
    layer.weight.data.copy_(weight)
    original = layer.weight.detach().clone()
    qcfg = GPTQConfig(
        bits=4,
        group_size=4,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        astro=astro_cfg,
        fallback=None,
        offload=OffloadConfig(enabled=False),
        mse=0,
    )
    task = GPTQ(layer, qcfg=qcfg)
    if astro_cfg is not None and astro_cfg.solver == "rtn":

        def fail_inverse(hessian):
            raise AssertionError("Astro+RTN must not invert the Hessian")

        task.hessian_inverse = fail_inverse
    task.quantizer.configure(perchannel=True)
    task.add_batch(rows, None)
    result = task.quantize()
    return task, original, result


@pytest.mark.parametrize("solver", ["gptq", "rtn"])
def test_gptq_astro_gpu_quantize_releases_hessian_and_preserves_layout(solver):
    torch.manual_seed(73)
    device = torch.device("cuda:0")
    weight = torch.randn((4, 8), device=device) * 0.2
    rows = torch.randn((12, 8), device=device)
    astro_cfg = AstroConfig(beta=0.5, iterations=3, solver=solver, dtype="float32")

    task, original, result = _quantize_gpu_layer(
        weight, rows, astro_cfg=astro_cfg, solver=solver
    )
    quantized, scales, zeros, g_idx = result[:4]

    assert quantized.device.type == "cuda"
    assert torch.isfinite(quantized).all()
    assert torch.isfinite(scales).all()
    assert torch.isfinite(zeros).all()
    assert g_idx.shape == (8,)
    assert torch.equal(task.module.weight.detach(), original)
    assert task.H is None
    assert task._device_hessian_partials == {}


@pytest.mark.parametrize("solver", ["gptq", "rtn"])
def test_astro_changes_packed_codes_but_keeps_layout(solver):
    torch.manual_seed(79)
    device = torch.device("cuda:0")
    weight = torch.randn((4, 8), device=device) * 0.2
    rows = torch.randn((12, 8), device=device)

    baseline_cfg = (
        None
        if solver == "gptq"
        else AstroConfig(beta=0.0, iterations=1, solver="rtn", dtype="float32")
    )
    plain_task, _, plain = _quantize_gpu_layer(
        weight, rows, astro_cfg=baseline_cfg, solver=solver
    )
    astro_cfg = AstroConfig(beta=1e4, iterations=2, solver=solver, dtype="float32")
    astro_task, _, processed = _quantize_gpu_layer(
        weight, rows, astro_cfg=astro_cfg, solver=solver
    )

    assert plain_task.H is None
    assert astro_task.H is None
    for left, right in zip(plain[:4], processed[:4], strict=True):
        assert left.shape == right.shape
        assert left.dtype == right.dtype
    assert any(
        not torch.equal(left, right) for left, right in zip(plain[:4], processed[:4], strict=True)
    )
