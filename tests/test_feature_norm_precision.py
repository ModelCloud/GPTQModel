# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.feature_norm import delta_rms_norm, masked_group_norm


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("activation", ["silu", "sigmoid", None])
@pytest.mark.parametrize("offset", [False, True])
def test_delta_norm_rounds_after_gain_and_gate(dtype, activation, offset):
    x = torch.tensor([[451.5, -3.15, 92.3, 0.27]], dtype=dtype)
    gain = torch.tensor([1.322, 0.76, 0.37, -0.25], dtype=dtype)
    gate = torch.tensor([[1.1, 0.3, -0.42, -1.7]], dtype=dtype) if activation else None
    values = x.float()
    expected = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + 1e-6)
    expected = expected * (1.0 + gain.float() if offset else gain.float())
    if gate is not None:
        expected *= torch.sigmoid(gate.float()) if activation == "sigmoid" else torch.nn.functional.silu(gate.float())
    actual = delta_rms_norm(x, gate, gain, 1e-6, zero_centered=offset, activation=activation)
    torch.testing.assert_close(actual, expected.to(dtype), rtol=0, atol=0)


def test_masked_group_norm_ignores_padding_and_rounds_before_gain():
    x = torch.tensor([[[1., 4., float("nan")], [-3., 5., 500.]]], dtype=torch.bfloat16).expand(2, -1, -1)
    mask = torch.tensor([[[True, True, False]], [[False, False, False]]])
    weight, bias = torch.tensor([0.33, 0.91]), torch.tensor([1., -3.])
    expected = torch.zeros_like(x, dtype=torch.float32)
    valid = x[0, :, :2].float()
    normalized = (valid - valid.mean()) / (valid.var(correction=0) + 1e-5).sqrt()
    expected[0, :, :2] = normalized.to(x.dtype) * weight[:, None] + bias[:, None]
    torch.testing.assert_close(masked_group_norm(x, mask, weight, bias), expected, rtol=0, atol=0)
