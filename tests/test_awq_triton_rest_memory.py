# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded scratch for the AWQ Triton remainder and activation scaling.

The AWQ Triton GEMV kernel reads the packed ``FORMAT.GEMV`` buffers and
allocates only its output; the Triton scheduler holds dispatch metadata only.
The activation-folding wrapper ``ScaledActivation`` used to materialize the
activation output and then a second full-size division result. These tests pin
the single-plane bound and bitwise parity with the out-of-place formula.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

from gptqmodel.quantization.awq.modules.act import ScaledActivation


MIB = 1024 * 1024


def _cpu_peak_bytes(fn):
    """Return peak live CPU bytes recorded for one call and its output."""

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        out = fn()
    live = 0
    peak = 0
    for event in prof.events():
        live += getattr(event, "self_cpu_memory_usage", 0) or 0
        if live > peak:
            peak = live
    return peak, out


def _activation_case(shape, dtype, device="cpu"):
    torch.manual_seed(1234)
    x = torch.randn(shape, dtype=dtype, device=device)
    scales = torch.rand(shape[-1], dtype=dtype, device=device) + 0.5
    module = ScaledActivation(nn.GELU(), scales).to(device)
    return module, x


@pytest.mark.cpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(2, 7, 32), (1, 3, 64), (4, 16, 128)])
def test_scaled_activation_matches_out_of_place(dtype, shape):
    module, x = _activation_case(shape, dtype)
    expected = nn.functional.gelu(x) / module.scales.view(1, 1, -1)
    with torch.inference_mode():
        actual = module(x)
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)


@pytest.mark.cpu
def test_scaled_activation_keeps_promotion_and_two_dimensional_shape():
    torch.manual_seed(7)
    # fp16 activation with fp32 scales must still promote to fp32.
    x = torch.randn(2, 3, 8, dtype=torch.float16)
    scales = torch.rand(8, dtype=torch.float32) + 0.5
    module = ScaledActivation(nn.GELU(), scales)
    expected = nn.functional.gelu(x) / module.scales.view(1, 1, -1)
    with torch.inference_mode():
        actual = module(x)
    assert actual.dtype is torch.float32
    assert torch.equal(actual, expected)

    # The historical two-dimensional broadcast yields shape [1, 4, 8].
    x2 = torch.randn(4, 8, dtype=torch.float16)
    scales2 = torch.rand(8, dtype=torch.float16) + 0.5
    module2 = ScaledActivation(nn.GELU(), scales2)
    expected2 = nn.functional.gelu(x2) / module2.scales.view(1, 1, -1)
    with torch.inference_mode():
        actual2 = module2(x2)
    assert actual2.shape == expected2.shape == (1, 4, 8)
    assert torch.equal(actual2, expected2)


@pytest.mark.cpu
def test_scaled_activation_cpu_peak_is_one_plane():
    shape = (2, 512, 2048)
    module, x = _activation_case(shape, torch.float16)
    plane = x.numel() * x.element_size()
    with torch.inference_mode():
        peak, actual = _cpu_peak_bytes(lambda: module(x))
    expected = nn.functional.gelu(x) / module.scales.view(1, 1, -1)
    assert torch.equal(actual, expected)
    assert peak <= plane + 64 * 1024, f"ScaledActivation allocated {peak} bytes for a {plane}-byte plane"


@pytest.mark.cpu
@pytest.mark.parametrize("alias", ["identity", "view"])
def test_scaled_activation_never_mutates_an_aliased_input(alias):
    class _AliasActivation(nn.Module):
        def forward(self, x):
            if alias == "identity":
                return x
            return x.view_as(x)

    torch.manual_seed(17)
    x = torch.randn(2, 3, 16, dtype=torch.float32)
    original = x.clone()
    module = ScaledActivation(_AliasActivation(), torch.rand(16) + 0.5)
    with torch.inference_mode():
        actual = module(x)
    expected = x / module.scales.view(1, 1, -1)
    assert torch.equal(actual, expected)
    assert torch.equal(x, original)


@pytest.mark.cpu
def test_scaled_activation_preserves_gradients():
    torch.manual_seed(13)
    x0 = torch.randn(2, 3, 8, dtype=torch.float32)
    s0 = torch.rand(8, dtype=torch.float32) + 0.5

    module = ScaledActivation(nn.GELU(), s0.clone())
    x = x0.clone().requires_grad_(True)
    y = module(x)
    y.square().sum().backward()

    x_ref = x0.clone().requires_grad_(True)
    s_ref = s0.clone().requires_grad_(True)
    y_ref = nn.functional.gelu(x_ref) / s_ref.view(1, 1, -1)
    y_ref.square().sum().backward()

    assert torch.equal(y, y_ref)
    assert torch.equal(x.grad, x_ref.grad)
    assert torch.equal(module.scales.grad, s_ref.grad)

    # x does not require grad while the scale does: the in-place path must
    # still propagate the exact scale gradient.
    module2 = ScaledActivation(nn.GELU(), s0.clone())
    y2 = module2(x0.clone())
    y2.square().sum().backward()
    assert torch.equal(y2, y_ref.detach())
    assert torch.equal(module2.scales.grad, s_ref.grad)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")


@requires_cuda
@pytest.mark.cuda
def test_scaled_activation_cuda_peak_is_one_plane():
    shape = (2, 1024, 4096)
    device = torch.device("cuda")
    module, x = _activation_case(shape, torch.float16, device=device)
    with torch.inference_mode():
        warm = x[:1, :1].contiguous()
        module(warm)
        del warm
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        actual = module(x)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
    expected = nn.functional.gelu(x) / module.scales.view(1, 1, -1)
    assert torch.equal(actual, expected)
    plane = x.numel() * x.element_size()
    assert peak <= plane + MIB, f"ScaledActivation peaked at {peak / MIB:.2f} MiB for a {plane / MIB:.2f} MiB plane"


@requires_cuda
@pytest.mark.cuda
def test_awq_gemv_triton_allocates_only_its_output():
    pytest.importorskip("triton")
    from gptqmodel.quantization.awq.modules.triton.gemv import awq_gemv_triton

    device = torch.device("cuda")
    rows, in_features, out_features, group_size = 4, 1024, 1024, 128
    torch.manual_seed(19)
    x = torch.randn(rows, in_features, dtype=torch.float16, device=device)
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (out_features, in_features // 8),
        device=device,
        dtype=torch.int32,
    )
    groups = in_features // group_size
    qzeros = torch.randint(
        -(2**31),
        2**31 - 1,
        (out_features, (groups + 7) // 8),
        device=device,
        dtype=torch.int32,
    )
    scales = torch.rand((out_features, groups), device=device, dtype=torch.float16).mul_(0.02).add_(0.01)

    with torch.inference_mode():
        warm = awq_gemv_triton(x, qweight, scales, qzeros, group_size)
        torch.cuda.synchronize(device)
        del warm
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        out = awq_gemv_triton(x, qweight, scales, qzeros, group_size)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline

    assert out.shape == (rows, out_features)
    assert out.dtype is x.dtype
    plane = out.numel() * out.element_size()
    assert peak <= plane + 256 * 1024, f"AWQ GEMV Triton allocated {peak} bytes for a {plane}-byte output"
