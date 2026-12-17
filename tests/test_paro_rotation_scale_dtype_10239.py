# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Paro fused rotation must preserve FP32 channel scales (#10239)."""

import pytest
import torch

from gptqmodel.utils import paro as paro_module
from gptqmodel.utils.paro import (
    _load_rotation_extension,
    _paro_rotation_op,
    _rotation_kernel_ready,
    apply_paro_rotation,
    apply_paro_rotation_autograd,
    apply_paro_rotation_reference,
    build_identity_rotation_buffers,
)


def _fused_ready():
    return (
        torch.cuda.is_available()
        and _load_rotation_extension()
        and _rotation_kernel_ready(
            torch.empty(0, dtype=torch.float16, device="cuda"),
            torch.empty(0, dtype=torch.int16, device="cuda"),
            torch.empty((1, 0), dtype=torch.float16, device="cuda"),
            None,
            128,
        )
    )


def _identity_case(dtype, x_value, scale_value):
    device = torch.device("cuda", torch.cuda.current_device())
    pairs, theta, _ = build_identity_rotation_buffers(
        in_features=128, group_size=128, krot=1, device=device, dtype=dtype
    )
    x = torch.full((1, 128), x_value, dtype=dtype, device=device)
    scales = torch.full((1, 128), scale_value, dtype=torch.float32, device=device)
    return x, pairs, theta, scales


def _no_reference_fallback(*args, **kwargs):
    raise AssertionError("apply_paro_rotation fell back to the reference path")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Paro fused rotation requires CUDA or ROCm")
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("x_value", "scale_value"),
    [(0.125, 131072.0), (32768.0, 2.0**-25)],
)
def test_fused_fp16_rotation_preserves_fp32_scale_range(
    monkeypatch, x_value, scale_value
):
    if not _fused_ready():
        pytest.skip("fused Paro rotation extension unavailable")
    x, pairs, theta, scales = _identity_case(torch.float16, x_value, scale_value)
    expected = apply_paro_rotation_reference(
        x, pairs, theta, scales=scales, group_size=128
    )

    monkeypatch.setattr(paro_module, "apply_paro_rotation_reference", _no_reference_fallback)
    actual = apply_paro_rotation(x, pairs, theta, scales=scales, group_size=128)

    assert actual.dtype is torch.float16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Paro fused rotation requires CUDA or ROCm")
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("x_value", "scale_value"),
    [(0.125, 131072.0), (32768.0, 2.0**-25)],
)
def test_fused_fp16_rotation_autograd_preserves_fp32_scale_range(
    monkeypatch, x_value, scale_value
):
    if not _fused_ready():
        pytest.skip("fused Paro rotation extension unavailable")
    x, pairs, theta, scales = _identity_case(torch.float16, x_value, scale_value)
    grad_out = torch.ones_like(x)
    reference_scales = scales.clone().requires_grad_(True)
    expected = apply_paro_rotation_reference(
        x, pairs, theta, scales=reference_scales, group_size=128
    )
    expected.backward(grad_out)

    runtime_scales = scales.clone().requires_grad_(True)
    monkeypatch.setattr(paro_module, "apply_paro_rotation_reference", _no_reference_fallback)
    actual = apply_paro_rotation_autograd(
        x, pairs, theta, scales=runtime_scales, group_size=128
    )
    actual.backward(grad_out)

    assert actual.dtype is torch.float16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(runtime_scales.grad, reference_scales.grad, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Paro fused rotation requires CUDA or ROCm")
@pytest.mark.cuda
def test_fused_bf16_rotation_preserves_fp32_scale_precision(monkeypatch):
    if not _fused_ready():
        pytest.skip("fused Paro rotation extension unavailable")
    x, pairs, theta, scales = _identity_case(torch.bfloat16, 1.390625, 1.0028228759765625)
    expected = apply_paro_rotation_reference(
        x, pairs, theta, scales=scales, group_size=128
    )

    monkeypatch.setattr(paro_module, "apply_paro_rotation_reference", _no_reference_fallback)
    actual = apply_paro_rotation(x, pairs, theta, scales=scales, group_size=128)

    assert actual.dtype is torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Paro fused rotation requires CUDA or ROCm")
@pytest.mark.cuda
@pytest.mark.parametrize("krot", [1, 8])
@pytest.mark.parametrize("cta_m", [4, 8, 16])
@pytest.mark.parametrize("row_pad", [0, 2])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("x_value", "scale_value"),
    [(0.125, 131072.0), (32768.0, 2.0**-25)],
)
def test_fused_fp16_rotation_fp32_scale_all_launch_layouts(
    krot, cta_m, row_pad, reverse, x_value, scale_value
):
    if not _fused_ready():
        pytest.skip("fused Paro rotation extension unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    pairs, _, _ = build_identity_rotation_buffers(
        in_features=128,
        group_size=128,
        krot=krot,
        device=device,
        dtype=torch.float16,
    )
    theta = torch.full((krot, 64), 0.05, dtype=torch.float16, device=device)
    x = torch.full((4, 128), x_value, dtype=torch.float16, device=device)
    scales = torch.full((1, 128), scale_value, dtype=torch.float32, device=device)
    rotate = _paro_rotation_op("rotate")

    actual = rotate(x, pairs, theta, scales, 128, cta_m, row_pad, int(reverse))
    reference_pairs = pairs.flip(0) if reverse else pairs
    reference_theta = -theta.flip(0) if reverse else theta
    expected = apply_paro_rotation_reference(
        x,
        reference_pairs,
        reference_theta,
        scales=scales,
        group_size=128,
    )

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=1e-6)
