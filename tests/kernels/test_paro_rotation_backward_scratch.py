# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded Paro fused-rotation backward scratch and parity regressions.

The rotation backward used to keep an inverse-rotated activation plane the
caller never consumes and materialize full out-of-place input and channel-scale
gradient planes.  These tests pin the native skip flag, the bounded Python
paths, bitwise parity against the legacy formula and the independent FP64
oracle, and CPU/CUDA peak bounds.
"""

from __future__ import annotations

import pytest
import torch

import gptqmodel.utils.paro as paro_utils
from gptqmodel.utils.paro import (
    _apply_fused_rotation,
    apply_paro_rotation_autograd,
    apply_paro_rotation_reference,
    build_identity_rotation_buffers,
    prewarm_paro_rotation_extension,
)


MIB = 1024 * 1024
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm accelerator required")


def _pairs_and_params(device, hidden=256, krot=8, dtype=torch.float32):
    pairs, _, _ = build_identity_rotation_buffers(
        in_features=hidden,
        group_size=128,
        krot=krot,
        dtype=torch.float32,
        device=device,
    )
    generator = torch.Generator(device="cpu").manual_seed(31)
    theta = (torch.rand(krot, hidden // 2, generator=generator) * 0.5 - 0.25).to(device=device, dtype=dtype)
    scales = (torch.rand(1, hidden, generator=generator) * 0.5 + 0.5).to(device=device, dtype=dtype)
    return pairs, theta, scales


def _peak(fn, *, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    torch.cuda.empty_cache()
    return peak


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("rows", [1, 4, 17, 1001])
def test_paro_rotate_pair_grad_skips_unused_activation_output(dtype, rows):
    torch.manual_seed(11)
    device = torch.device("cuda", torch.cuda.current_device())
    pairs, theta, _ = _pairs_and_params(device, hidden=256, dtype=dtype)
    assert prewarm_paro_rotation_extension(
        fused_rotation=True, group_size=128, krot=8, device=device
    )
    pair_grad = paro_utils._paro_rotation_op("rotate_pair_grad")
    x = torch.randn(rows, 256, device=device, dtype=dtype)
    grad = torch.randn(rows, 256, device=device, dtype=dtype)
    for cta_m, row_pad in ((4, 0), (8, 2), (16, 2)):
        legacy = pair_grad(x, grad, pairs, theta, 128, cta_m, row_pad)
        skipped = pair_grad(x, grad, pairs, theta, 128, cta_m, row_pad, False)
        assert skipped[0].numel() == 0
        assert torch.equal(legacy[1], skipped[1])
        assert torch.equal(legacy[2], skipped[2])


@requires_cuda
@pytest.mark.cuda
def test_paro_rotate_pair_grad_skip_omits_activation_plane_peak():
    torch.manual_seed(13)
    device = torch.device("cuda", torch.cuda.current_device())
    pairs, theta, _ = _pairs_and_params(device, hidden=4096, dtype=torch.float32)
    assert prewarm_paro_rotation_extension(
        fused_rotation=True, group_size=128, krot=8, device=device
    )
    pair_grad = paro_utils._paro_rotation_op("rotate_pair_grad")
    rows = 2048
    x = torch.randn(rows, 4096, device=device)
    grad = torch.randn(rows, 4096, device=device)
    with_plane = _peak(lambda: pair_grad(x, grad, pairs, theta, 128, 8, 2))
    without_plane = _peak(lambda: pair_grad(x, grad, pairs, theta, 128, 8, 2, False))
    plane_bytes = rows * 4096 * 4
    assert with_plane - without_plane >= plane_bytes - 4 * MIB, (
        f"activation-plane peak delta {(with_plane - without_plane) / MIB:.1f} MiB "
        f"below one {plane_bytes / MIB:.1f} MiB plane"
    )


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_paro_rotate_pair_grad_skip_handles_empty_batch(dtype):
    device = torch.device("cuda", torch.cuda.current_device())
    pairs, theta, _ = _pairs_and_params(device, hidden=256, dtype=dtype)
    pair_grad = paro_utils._paro_rotation_op("rotate_pair_grad")
    x = torch.empty(0, 256, device=device, dtype=dtype)
    grad = torch.empty(0, 256, device=device, dtype=dtype)
    out_x, out_g, grad_theta = pair_grad(x, grad, pairs, theta, 128, 8, 2, False)
    assert out_x.numel() == 0
    assert out_g.shape == (0, 256) and out_g.dtype is dtype
    assert grad_theta.shape == (8, 128) and grad_theta.dtype is torch.float32
    assert torch.count_nonzero(grad_theta) == 0


def test_paro_rotate_pair_grad_meta_honours_write_x():
    from torch._subclasses.fake_tensor import FakeTensorMode

    pairs, theta, _ = _pairs_and_params(torch.device("cpu"), hidden=256, dtype=torch.float32)
    with FakeTensorMode():
        x = torch.empty(4, 256, device="cuda", dtype=torch.float32)
        grad = torch.empty(4, 256, device="cuda", dtype=torch.float32)
        fake_pairs = torch.empty(pairs.shape, device="cuda", dtype=pairs.dtype)
        fake_theta = torch.empty(theta.shape, device="cuda", dtype=theta.dtype)
        out_x, out_g, grad_theta = torch.ops.gptqmodel_paro.rotate_pair_grad(
            x, grad, fake_pairs, fake_theta, 128, 8, 2, False
        )
        assert out_x.shape == (0,)
        assert out_g.shape == (4, 256)
        assert grad_theta.shape == (8, 128)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    "flags,limit_mib",
    [
        ((False, True, True), 190),  # rotation stage: theta + channel scales
        ((True, True, True), 220),  # every rotation operand trains
        ((False, True, False), 120),  # angle gradient only
        ((False, False, True), 176),  # channel-scale gradient only
    ],
)
def test_paro_rotation_backward_peak_bounded(flags, limit_mib):
    torch.manual_seed(17)
    device = torch.device("cuda", torch.cuda.current_device())
    rows, hidden = 2048, 4096
    pairs, theta0, scales0 = _pairs_and_params(device, hidden=hidden, dtype=torch.float32)
    assert prewarm_paro_rotation_extension(
        fused_rotation=True, group_size=128, krot=8, device=device
    )
    nx, nt, ns = flags
    x = torch.randn(rows, hidden, device=device)
    grad_out = torch.randn(rows, hidden, device=device)

    def _step():
        x_leaf = x.clone().requires_grad_(nx)
        theta = theta0.clone().requires_grad_(nt)
        scales = scales0.clone().requires_grad_(ns)
        out = apply_paro_rotation_autograd(x_leaf, pairs, theta, scales=scales, group_size=128)
        leaves = [t for t in (x_leaf, theta, scales) if t.requires_grad]
        torch.autograd.grad(out, leaves, grad_outputs=grad_out)

    peak = _peak(_step)
    assert peak < limit_mib * MIB, f"rotation backward peak {peak / MIB:.1f} MiB exceeded {limit_mib} MiB"


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale_dtype", ["same", torch.float32])
@pytest.mark.parametrize("needs_x", [False, True])
def test_paro_rotation_backward_scale_reuse_matches_out_of_place(dtype, scale_dtype, needs_x):
    """Guard the in-place scale product and gradient against the out-of-place formula."""
    torch.manual_seed(19)
    device = torch.device("cuda", torch.cuda.current_device())
    rows, hidden = 17, 256
    pairs, theta, _ = _pairs_and_params(device, hidden=hidden, dtype=dtype)
    assert prewarm_paro_rotation_extension(
        fused_rotation=True, group_size=128, krot=8, device=device
    )
    sdt = dtype if scale_dtype == "same" else scale_dtype
    generator = torch.Generator(device="cpu").manual_seed(23)
    scales = (torch.rand(1, hidden, generator=generator) * 0.5 + 0.5).to(device=device, dtype=sdt)
    x = torch.randn(rows, hidden, generator=generator).to(device=device, dtype=dtype)
    grad_out = torch.randn(rows, hidden, generator=generator).to(device=device, dtype=dtype)

    x_leaf = x.clone().requires_grad_(needs_x)
    scales_leaf = scales.clone().requires_grad_(True)
    out = apply_paro_rotation_autograd(x_leaf, pairs, theta, scales=scales_leaf, group_size=128)
    leaves = [t for t in (x_leaf, scales_leaf) if t.requires_grad]
    grads = torch.autograd.grad(out, leaves, grad_outputs=grad_out)
    actual = {"scale": grads[-1]}
    if needs_x:
        actual["x"] = grads[0]

    grad_input = _apply_fused_rotation(grad_out, pairs, theta, None, 128, reverse=True)
    expected_scale = (x.float() * grad_input.float()).sum(0).to(dtype=sdt).reshape_as(scales)
    assert torch.equal(actual["scale"], expected_scale)
    if needs_x:
        expected_x = (grad_input * scales.reshape(-1)).to(dtype=dtype)
        assert torch.equal(actual["x"], expected_x)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-4, 1e-4), (torch.float16, 2e-2, 2e-2)])
def test_paro_rotation_backward_gradients_match_fp64_oracle(dtype, atol, rtol):
    torch.manual_seed(29)
    device = torch.device("cuda", torch.cuda.current_device())
    rows, hidden = 32, 256
    pairs, theta, _ = _pairs_and_params(device, hidden=hidden, dtype=dtype)
    assert prewarm_paro_rotation_extension(
        fused_rotation=True, group_size=128, krot=8, device=device
    )
    generator = torch.Generator(device="cpu").manual_seed(37)
    scales = (torch.rand(1, hidden, generator=generator) * 0.5 + 0.5).to(device=device, dtype=torch.float32)
    x = torch.randn(rows, hidden, generator=generator).to(device=device, dtype=dtype)
    grad_out = torch.randn(rows, hidden, generator=generator).to(device=device, dtype=dtype)

    x_leaf = x.clone().requires_grad_(True)
    theta_leaf = theta.clone().requires_grad_(True)
    scales_leaf = scales.clone().requires_grad_(True)
    out = apply_paro_rotation_autograd(x_leaf, pairs, theta_leaf, scales=scales_leaf, group_size=128)
    grads = torch.autograd.grad(out, (x_leaf, theta_leaf, scales_leaf), grad_outputs=grad_out)

    x64 = x.double().clone().requires_grad_(True)
    theta64 = theta.double().clone().requires_grad_(True)
    scales64 = scales.double().clone().requires_grad_(True)
    out64 = apply_paro_rotation_reference(x64, pairs, theta64, scales=scales64, group_size=128)
    ref_grads = torch.autograd.grad(out64, (x64, theta64, scales64), grad_outputs=grad_out.double())

    for name, actual, expected in zip(("x", "theta", "scale"), grads, ref_grads):
        torch.testing.assert_close(
            actual.double(), expected, atol=atol, rtol=rtol, msg=f"{name} gradient drift"
        )
