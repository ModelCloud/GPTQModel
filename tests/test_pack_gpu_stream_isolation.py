# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""``pack_gpu`` must not drain unrelated streams on the same device."""

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.torch import TorchLinear


def _make_module() -> TorchLinear:
    module = TorchLinear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=256,
        out_features=256,
        bias=False,
        register_buffers=True,
    )
    module.qzero_format(format=2)
    return module


def _inputs():
    generator = torch.Generator().manual_seed(0)
    weight = torch.randint(-8, 8, (256, 256), generator=generator).to(torch.float16) * 0.5
    linear = nn.Linear(256, 256, bias=False).to(torch.float16)
    with torch.no_grad():
        linear.weight.copy_(weight)
    scales = (torch.rand(256, 2, generator=generator) * 0.02 + 0.005).to(torch.float16)
    zeros = torch.full((256, 2), 8, dtype=torch.int32)
    g_idx = torch.arange(256, dtype=torch.int32) // 128
    return linear, scales, zeros, g_idx


def _pack_gpu(linear, scales, zeros, g_idx) -> TorchLinear:
    module = _make_module()
    module.pack_gpu(
        linear=linear,
        scales=scales.clone(),
        zeros=zeros.clone(),
        g_idx=g_idx.clone(),
        device="cuda",
    )
    return module


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm device required for pack_gpu")
def test_pack_gpu_does_not_drain_unrelated_stream():
    torch.cuda.set_device(0)
    linear_cpu, scales_cpu, zeros_cpu, g_idx_cpu = _inputs()

    cpu_module = _make_module()
    cpu_module.pack_block(
        linear=linear_cpu,
        scales=scales_cpu.clone(),
        zeros=zeros_cpu.clone(),
        g_idx=g_idx_cpu.clone(),
        block_in=128,
        workers=1,
    )

    linear = linear_cpu.to("cuda")
    scales = scales_cpu.to("cuda")
    zeros = zeros_cpu.to("cuda")
    g_idx = g_idx_cpu.to("cuda")

    # Warm kernel loading and the allocator before measuring stream isolation.
    _pack_gpu(linear, scales, zeros, g_idx)
    torch.cuda.synchronize()

    side = torch.cuda.Stream()
    side_done = torch.cuda.Event()
    with torch.cuda.stream(side):
        torch.cuda._sleep(3_000_000_000)
        side_done.record(side)

    try:
        module = _pack_gpu(linear, scales, zeros, g_idx)
        drained_unrelated_stream = side_done.query()

        assert not drained_unrelated_stream, (
            "pack_gpu waited for work on an unrelated stream"
        )
        assert module.qweight.device.type == "cpu"
        assert module.qzeros.device.type == "cpu"
        assert torch.equal(module.qweight, cpu_module.qweight)
        assert torch.equal(module.qzeros, cpu_module.qzeros)
    finally:
        side.synchronize()
