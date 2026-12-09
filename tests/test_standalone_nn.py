# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Numerical contract for shared inference and training tensor operations."""

import pytest
import torch

from gptqmodel_torch.nn import apply_rotary, rms_norm, rotary_cos_sin


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_rms_gradient_and_rotary_on_strided_inputs(device, dtype):
    from transformers.models.llama.modeling_llama import LlamaRMSNorm, apply_rotary_pos_emb

    generator = torch.Generator(device=device).manual_seed(391)
    data = torch.randn(2, 3, 16, 5, dtype=dtype, device=device, generator=generator).transpose(-1, -2)
    ref_input = data.detach().requires_grad_()
    local_input = data.detach().requires_grad_()
    oracle = LlamaRMSNorm(16, eps=2e-5).to(device=device, dtype=dtype)
    weight = torch.randn(16, dtype=dtype, device=device, generator=generator)
    with torch.no_grad():
        oracle.weight.copy_(weight)
    expected = oracle(ref_input)
    actual = weight * rms_norm(local_input, 2e-5)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    upstream = torch.randn(data.shape, dtype=dtype, device=device, generator=generator)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(local_input.grad, ref_input.grad, atol=0, rtol=0)

    positions = torch.arange(5, device=device)[None, :] + torch.tensor([[1], [29]], device=device)
    frequencies = torch.linspace(0.01, 1.0, 8, device=device)
    angles = (positions[..., None] * frequencies).repeat(1, 1, 2)
    for scale in (1.0, 1.3):
        cos, sin = rotary_cos_sin(positions, frequencies, dtype, scale)
        ref_cos, ref_sin = (angles.cos() * scale).to(dtype), (angles.sin() * scale).to(dtype)
        query, key = data, data[:, :1]
        ref_q, ref_k = apply_rotary_pos_emb(query, key, ref_cos, ref_sin)
        for states, rotated in ((query, ref_q), (key, ref_k)):
            torch.testing.assert_close(apply_rotary(states, cos[:, None], sin[:, None]), rotated, atol=0, rtol=0)
