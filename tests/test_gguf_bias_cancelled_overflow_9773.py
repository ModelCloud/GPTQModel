# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GGUF BF16/Torch fallback must keep finite bias-cancelled dot products."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear, _dequantize_gguf_tensor_numpy


def _source(bits: str):
    k, n = 256, 4
    linear = torch.nn.Linear(k, n, bias=True, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(1)
        linear.bias.zero_()
    source = GGUFTorchLinear(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=k,
        out_features=n,
        bias=True,
        register_buffers=False,
    )
    source.pack_original(linear, scales=None, zeros=None)
    source.post_init()
    return source


@pytest.mark.parametrize("bits", ["q4_k", "q5_k", "q1_0"])
def test_bf16_finite_bias_cancels_fp32_overflow(bits):
    source = _source(bits)
    dense = torch.from_numpy(
        _dequantize_gguf_tensor_numpy(
            source.qweight.cpu().numpy(), source.gguf_tensor_qtype
        )
    ).to(dtype=torch.float64)
    x = torch.full((1, 256), 2.0**120, dtype=torch.bfloat16)
    dot = x.double() @ dense.T
    assert dot[0, 0].item() > torch.finfo(torch.float32).max
    target = 2.0**120
    source.bias.fill_(-(dot[0, 0].item() - target))
    expected = (dot + source.bias.double()).to(torch.bfloat16)

    with torch.inference_mode():
        out = source(x)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=0.0)


def test_nonfinite_input_keeps_the_nonfinite_result():
    source = _source("q4_k")
    x = torch.full((1, 256), float("inf"), dtype=torch.bfloat16)
    with torch.inference_mode():
        out = source(x)
    assert not torch.isfinite(out).any()


def test_finite_input_is_unchanged():
    source = _source("q4_k")
    x = torch.ones((1, 256), dtype=torch.bfloat16)
    expected_dense = torch.from_numpy(
        _dequantize_gguf_tensor_numpy(
            source.qweight.cpu().numpy(), source.gguf_tensor_qtype
        )
    ).to(dtype=torch.float64)
    expected = (x.double() @ expected_dense.T).to(torch.bfloat16)
    with torch.inference_mode():
        out = source(x)
    assert torch.equal(out, expected)
