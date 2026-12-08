# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""``pack_gpu`` must never issue a pageable CUDA device-to-host copy.

A pageable D2H copy can spin inside the driver on GB10 while holding the
driver's context lock; every other CUDA call in the process then blocks
behind it. ``pack_gpu`` runs on the finalize pool, so one stalled copy wedges
the whole quantize (observed: a plain GPTQ quantize of Qwen1.5-MoE-A2.7B
deadlocked at layer 4 with eight packer threads queued on the driver rwlock
and the main thread stuck in an unrelated CUDA call).

Both host copies therefore go through the shared pinned staging helper, and
that helper stages every CUDA source regardless of size. These tests pin the
behaviour: the staged path is taken for sub-threshold tensors, ``pack_gpu``
routes both buffers through it, and the copied bytes stay identical.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.torch import TorchLinear


def _make_module(out_features: int, in_features: int, bits: int = 4, group_size: int = 128) -> TorchLinear:
    module = TorchLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=True,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    )
    module.qzero_format(format=2)
    return module


def _inputs(out_features: int, in_features: int, bits: int = 4, group_size: int = 128):
    generator = torch.Generator().manual_seed(0)
    weight = (
        torch.randint(-8, 8, (out_features, in_features), generator=generator).to(torch.float16) * 0.5
    )
    linear = nn.Linear(in_features, out_features, bias=False).to(torch.float16)
    with torch.no_grad():
        linear.weight.copy_(weight)
    groups = in_features // group_size
    scales = (torch.rand(out_features, groups, generator=generator) * 0.02 + 0.005).to(torch.float16)
    zeros = torch.full((out_features, groups), 1 << (bits - 1), dtype=torch.int32)
    g_idx = torch.arange(in_features, dtype=torch.int32) // group_size
    return linear, scales, zeros, g_idx


def test_host_tensor_copy_is_not_staged():
    """Host tensors take the plain copy and never allocate a pinned buffer."""

    from gptqmodel.utils.model import to_cpu_pinned_staged

    tensor = torch.randn(1024)
    staging: dict = {}

    staged = to_cpu_pinned_staged(tensor, staging=staging)

    assert staging == {}
    assert torch.equal(staged, tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the pinned staging path")
def test_small_cuda_tensor_takes_the_staged_path():
    """A 4 KiB CUDA tensor is staged: pageable D2H is unsafe at any size."""

    from gptqmodel.utils.model import to_cpu_pinned_staged

    tensor = torch.arange(1024, device="cuda", dtype=torch.float32)
    staging: dict = {}

    staged = to_cpu_pinned_staged(tensor, staging=staging)

    assert staging, "a sub-8 MiB CUDA tensor must still be staged through pinned memory"
    assert torch.equal(staged, tensor.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the pinned staging path")
@pytest.mark.parametrize("numel", [16, 1024, 1 << 20, 4 << 20])
def test_staged_cuda_copy_is_bitwise_equal(numel: int):
    from gptqmodel.utils.model import to_cpu_pinned_staged

    generator = torch.Generator(device="cuda").manual_seed(7)
    tensor = torch.randn(numel, generator=generator, device="cuda", dtype=torch.bfloat16)

    staged = to_cpu_pinned_staged(tensor, chunk_bytes=1024 * 1024)

    assert torch.equal(staged, tensor.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for pack_gpu")
def test_pack_gpu_host_copies_use_pinned_staging(monkeypatch):
    from gptqmodel.utils import host as host_utils

    monkeypatch.setattr(host_utils, "requires_pinned_d2h", lambda device: device.type == "cuda")
    calls = []
    original = host_utils.to_cpu_pinned_staged

    def spy(tensor, **kwargs):
        calls.append((tensor.device.type, tuple(tensor.shape)))
        return original(tensor, **kwargs)

    monkeypatch.setattr(host_utils, "to_cpu_pinned_staged", spy)

    linear, scales, zeros, g_idx = _inputs(256, 256)
    module = _make_module(256, 256)

    module.pack_gpu(
        linear=linear.to("cuda"),
        scales=scales.to("cuda").clone(),
        zeros=zeros.to("cuda").clone(),
        g_idx=g_idx.to("cuda").clone(),
        device="cuda",
    )

    assert calls[-2:] == [("cuda", tuple(module.qweight.shape)), ("cuda", tuple(module.qzeros.shape))]
    assert module.qweight.device.type == "cpu"
    assert module.qzeros.device.type == "cpu"
