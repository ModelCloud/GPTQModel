# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Accelerator coverage for OSAQ preprocessing.

Runs on CUDA and ROCm Torch builds; skips when no accelerator is available.
Expected values are produced independently on CPU.
"""

import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import GPTQConfig, OSAQConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.osaq import osaq_preprocess
from gptqmodel.utils.p2p import safe_move_to


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires an accelerator Torch build",
)


@pytest.mark.parametrize("work_dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
def test_osaq_gpu_matches_cpu_oracle(work_dtype):
    generator = torch.Generator().manual_seed(67)
    weight_cpu = torch.randn((4, 7), generator=generator, dtype=torch.float64)
    factor = torch.randn((7, 7), generator=generator, dtype=torch.float64)
    hessian_cpu = factor.T @ factor
    weight_gpu = weight_cpu.cuda()
    hessian_gpu = hessian_cpu.cuda()

    expected = osaq_preprocess(
        weight_cpu,
        hessian_cpu,
        gamma=0.2,
        temperature=0.1,
        mu1=1e-3,
        mu2=1e-3,
        work_dtype=work_dtype,
        device="cpu",
    )
    got = osaq_preprocess(
        weight_gpu,
        hessian_gpu,
        gamma=0.2,
        temperature=0.1,
        mu1=1e-3,
        mu2=1e-3,
        work_dtype=work_dtype,
        device="cuda",
    )
    assert got.weight.device == weight_gpu.device
    assert got.weight.dtype == weight_gpu.dtype
    # FP32 row solves with the default 1e-3 ridge can differ by ~1e-4 across
    # CPU and accelerator Cholesky implementations; keep FP64 strict.
    tolerance = 1e-10 if work_dtype is torch.float64 else 5e-4
    assert torch.allclose(got.weight.cpu(), expected.weight, atol=tolerance, rtol=tolerance)
    assert got.k == expected.k


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two devices for peer placement")
def test_osaq_explicit_solver_device_under_autocast_returns_to_weight_device():
    weight = torch.tensor([[3.125, -1.25, 0.75]])
    hessian = torch.tensor([[2.0, 0.5, -0.2], [0.5, 1.5, 0.3], [-0.2, 0.3, 1.0]])
    expected = osaq_preprocess(weight, hessian, gamma=0.1, temperature=0.1)
    source = torch.device("cuda:0")
    target = torch.device("cuda:1")
    weight_on_source = weight.to(source)
    hessian_on_source = hessian.to(source)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = osaq_preprocess(
            weight_on_source,
            hessian_on_source,
            gamma=0.1,
            temperature=0.1,
            device=target,
        )

    assert actual.weight.device == source
    torch.testing.assert_close(
        safe_move_to(actual.weight, "cpu"), expected.weight, atol=1e-6, rtol=1e-6
    )


def test_osaq_gpu_repeats_are_bitwise_deterministic():
    generator = torch.Generator().manual_seed(71)
    weight = torch.randn((3, 6), generator=generator, dtype=torch.float32).cuda()
    factor = torch.randn((6, 6), generator=generator, dtype=torch.float32).cuda()
    hessian = factor.T @ factor

    first = osaq_preprocess(weight, hessian, gamma=0.2, work_dtype=torch.float32)
    second = osaq_preprocess(weight, hessian, gamma=0.2, work_dtype=torch.float32)
    assert torch.equal(first.weight, second.weight)
    assert first.k == second.k


def test_osaq_gpu_scalar_extractions_do_not_scale_with_output_rows():
    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        def __init__(self):
            self.count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if (
                func == torch.ops.aten._local_scalar_dense.default
                and args[0].is_cuda
            ):
                self.count += 1
            return func(*args, **(kwargs or {}))

    columns = 128
    device = torch.device("cuda", torch.cuda.current_device())
    hessian = torch.eye(columns, device=device, dtype=torch.float64)
    hessian[:8, :8] *= 1e-6
    generator = torch.Generator().manual_seed(11890)
    base = torch.randn((256, columns), generator=generator, dtype=torch.float64).to(
        device
    )

    def run(rows):
        weight = base[:rows]
        with Count() as counter:
            result = osaq_preprocess(weight, hessian, device=device)
        return counter.count, result

    small_count, small = run(16)
    large_count, large = run(256)

    assert small.k == large.k == columns
    assert large_count <= small_count + 32
    assert large_count < 96
    torch.testing.assert_close(large.weight[:16], small.weight, atol=1e-10, rtol=1e-10)
    assert large.max_residual <= 1e-8


def test_gptq_osaq_gpu_quantize_releases_hessian_and_preserves_codes_layout():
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
        osaq=OSAQConfig(gamma=0.2, dtype="float32"),
        fallback=None,
        offload=OffloadConfig(enabled=False),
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
