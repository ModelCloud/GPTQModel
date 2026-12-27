# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The Paro custom backward must widen FP16 scale-gradient products first."""

import pytest
import torch

from gptqmodel.utils import paro as paro_module
from gptqmodel.utils.paro import (
    apply_paro_rotation_autograd,
    apply_paro_rotation_reference,
    build_identity_rotation_buffers,
)


@pytest.mark.parametrize(
    "activation,grad_value,expected_grad",
    [
        (512.0, 256.0, 131072.0),
        (2.0, 3.0, 6.0),
    ],
)
def test_fused_autograd_scale_gradient_widens_fp16_product(
    monkeypatch, activation, grad_value, expected_grad
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the fused Paro rotation")

    device = torch.device("cuda", torch.cuda.current_device())
    pairs, theta, _ = build_identity_rotation_buffers(
        in_features=128,
        group_size=128,
        krot=1,
        device=device,
    )
    x = torch.full((1, 128), activation, device=device, dtype=torch.float16)
    scales = torch.full((1, 128), 1.0, device=device, dtype=torch.float32, requires_grad=True)

    if not paro_module._load_rotation_extension():
        pytest.skip("the fused Paro rotation extension is unavailable on this device")
    assert paro_module._rotation_kernel_ready(x, pairs, theta, scales, 128)

    reference_scales = scales.detach().clone().requires_grad_(True)
    reference = apply_paro_rotation_reference(
        x,
        pairs,
        theta,
        scales=reference_scales,
        group_size=128,
    )
    reference.backward(torch.full_like(reference, grad_value))
    torch.testing.assert_close(
        reference_scales.grad,
        torch.full_like(reference_scales, expected_grad),
        rtol=0,
        atol=0,
    )

    def _no_reference_fallback(*args, **kwargs):
        raise AssertionError("apply_paro_rotation_autograd fell back to the reference path")

    monkeypatch.setattr(paro_module, "apply_paro_rotation_reference", _no_reference_fallback)
    actual = apply_paro_rotation_autograd(
        x,
        pairs,
        theta,
        scales=scales,
        group_size=128,
    )
    actual.backward(torch.full_like(actual, grad_value))

    assert torch.isfinite(scales.grad).all()
    torch.testing.assert_close(scales.grad, reference_scales.grad, rtol=0, atol=0)
