# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer RMSNorm must apply the gain before rounding to the activation dtype."""

import torch

from gptqmodel.models.ports.native.muse_glimmer.modeling_muse_glimmer import MuseGlimmerRMSNorm
from gptqmodel_torch.nn import rms_norm


def _fixture():
    torch.manual_seed(0)
    hidden = (torch.randn(2, 4, 64) * 3).to(torch.bfloat16)
    weight = (1.0 + 0.5 * torch.randn(64)).to(torch.bfloat16)
    return hidden, weight


def _reference(hidden, weight, eps):
    values = hidden.double()
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    return (normalized * weight.double()).to(hidden.dtype)


def test_gain_is_applied_before_rounding_to_activation_dtype():
    hidden, weight = _fixture()
    norm = MuseGlimmerRMSNorm(hidden.size(-1), 1e-6, True).to(hidden.dtype)
    with torch.no_grad():
        norm.weight.copy_(weight)

    expected = _reference(hidden, weight, 1e-6)
    actual = norm(hidden)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # The pre-fix path rounds the normalized value back to BF16 before the
    # gain. Keep the regression tied to that difference so it cannot pass if
    # the cast order is restored.
    rounded_first = rms_norm(hidden, 1e-6) * weight
    assert not torch.equal(rounded_first, expected)
    assert (rounded_first.float() - expected.float()).abs().max() > 1e-3


def test_weightless_path_is_unchanged():
    hidden, _ = _fixture()
    norm = MuseGlimmerRMSNorm(hidden.size(-1), 1e-6)

    torch.testing.assert_close(norm(hidden), rms_norm(hidden, 1e-6), rtol=0, atol=0)
