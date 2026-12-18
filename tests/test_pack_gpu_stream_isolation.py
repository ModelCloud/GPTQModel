# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPU packing returns ready host buffers without a device-wide barrier."""

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel_torch import host as host_impl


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm device required for pack_gpu")
@pytest.mark.parametrize("force_pinned", [False, True], ids=["default-copy", "pinned-staging"])
def test_pack_gpu_uses_current_stream_without_device_sync(monkeypatch, force_pinned):
    device = torch.device("cuda", torch.cuda.current_device())
    linear, scales, zeros, g_idx = _inputs()

    cpu_module = _make_module()
    cpu_module.pack_block(
        linear=linear,
        scales=scales.clone(),
        zeros=zeros.clone(),
        g_idx=g_idx.clone(),
        block_in=128,
        workers=1,
    )

    def reject_device_sync(*args, **kwargs):
        pytest.fail("pack_gpu called torch.cuda.synchronize")

    # Catch the device-wide barrier directly. A timed side stream can finish
    # on its own while the host thread is descheduled.
    monkeypatch.setattr(torch.cuda, "synchronize", reject_device_sync)
    staged = []
    if force_pinned:
        monkeypatch.setattr(host_impl, "requires_pinned_d2h", lambda device: device.type == "cuda")
        original_staged = host_impl.to_cpu_pinned_staged

        def spy(tensor, **kwargs):
            staged.append(tensor.device.type)
            return original_staged(tensor, **kwargs)

        monkeypatch.setattr(host_impl, "to_cpu_pinned_staged", spy)

    module = _make_module()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        module.pack_gpu(
            linear=linear.to(device),
            scales=scales.to(device),
            zeros=zeros.to(device),
            g_idx=g_idx.to(device),
            device=device,
        )

    assert module.qweight.device.type == "cpu"
    assert module.qzeros.device.type == "cpu"
    assert torch.equal(module.qweight, cpu_module.qweight)
    assert torch.equal(module.qzeros, cpu_module.qzeros)
    if force_pinned:
        assert staged
