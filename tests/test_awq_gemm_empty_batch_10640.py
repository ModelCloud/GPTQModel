# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10640: AwqGEMMLinear skips weight decode for zero-row inputs."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

import gptqmodel.nn_modules.qlinear.gemm_awq as gemm_awq
from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear


IN_FEATURES = 64
OUT_FEATURES = 64


@pytest.fixture
def layer(monkeypatch) -> AwqGEMMLinear:
    # The wide fallback and empty path use only Torch operations.
    monkeypatch.setattr(
        AwqGEMMLinear, "cached_validate_once", classmethod(lambda cls: (True, None))
    )
    module = AwqGEMMLinear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=True,
        register_buffers=True,
    ).eval()
    module.qweight.fill_(0x11111111)
    module.qzeros.zero_()
    # Every code decodes to 1 + 2**-12. FP16 would lose the fractional part.
    module.scales = torch.full_like(module.scales, 1 + 2**-12, dtype=torch.float32)
    module.bias = torch.full_like(module.bias, -IN_FEATURES, dtype=torch.float32)
    module.post_init()
    return module


@pytest.fixture
def forbid_compute(monkeypatch):
    def unexpected_compute(*args, **kwargs):
        pytest.fail("entered AWQ compute for an empty or invalid input")

    monkeypatch.setattr(gemm_awq, "dequantize_gemm", unexpected_compute)
    monkeypatch.setattr(gemm_awq, "linear_wide_bias", unexpected_compute)
    monkeypatch.setattr(gemm_awq.AwqGemmFn, "apply", unexpected_compute)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape", [(0, IN_FEATURES), (2, 0, IN_FEATURES), (0, 3, IN_FEATURES)]
)
def test_zero_rows_skip_wide_scale_decode(layer, forbid_compute, shape, dtype):
    x = torch.empty(shape, dtype=dtype)

    out = layer(x)

    assert out.shape == (*shape[:-1], OUT_FEATURES)
    assert out.dtype == x.dtype
    assert out.device == x.device
    assert out.is_inference()


@pytest.mark.parametrize("x_requires_grad", [False, True])
@pytest.mark.parametrize("operand", ["bias", "scales"])
def test_zero_rows_keep_trainable_operand_gradient(
    layer, forbid_compute, operand, x_requires_grad
):
    layer.train()
    weight_operand = getattr(layer, operand).requires_grad_(True)
    x = torch.empty((2, 0, IN_FEATURES), dtype=torch.float16, requires_grad=x_requires_grad)

    out = layer(x)

    assert out.shape == (2, 0, OUT_FEATURES)
    assert out.requires_grad
    out.sum().backward()

    torch.testing.assert_close(weight_operand.grad, torch.zeros_like(weight_operand))
    if x_requires_grad:
        torch.testing.assert_close(x.grad, torch.zeros_like(x))
    else:
        assert x.grad is None


def test_native_empty_rows_preserve_input_and_bias_gradients(layer, forbid_compute):
    layer.scales = layer.scales.to(torch.float16).requires_grad_(True)
    layer.bias.requires_grad_(True)
    x = torch.empty((2, 0, IN_FEATURES), dtype=torch.float16, requires_grad=True)

    layer(x).sum().backward()

    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    torch.testing.assert_close(layer.bias.grad, torch.zeros_like(layer.bias))
    assert layer.scales.grad is None


def test_zero_rows_apply_trainable_adapter_once(layer, forbid_compute):
    a = torch.ones((IN_FEATURES, 1), dtype=torch.float16, requires_grad=True)
    b = torch.ones((1, OUT_FEATURES), dtype=torch.float16, requires_grad=True)
    layer.adapter = Lora(rank=1, lora_A=a, lora_B=b)
    x = torch.empty((2, 0, IN_FEATURES), dtype=torch.float16)

    with mock.patch.object(layer.adapter, "apply", wraps=layer.adapter.apply) as apply:
        out = layer(x)

    apply.assert_called_once()
    assert apply.call_args.kwargs["x"].shape == (0, IN_FEATURES)
    assert apply.call_args.kwargs["out"].shape == (0, OUT_FEATURES)
    assert out.shape == (2, 0, OUT_FEATURES)
    out.sum().backward()
    torch.testing.assert_close(a.grad, torch.zeros_like(a))
    torch.testing.assert_close(b.grad, torch.zeros_like(b))


@pytest.mark.parametrize(
    "shape", [(0, IN_FEATURES + 1), (2, 0), (0, 0), (2, 0, IN_FEATURES + 1)]
)
def test_zero_rows_wrong_width_raise_before_decode(layer, forbid_compute, shape):
    with pytest.raises(RuntimeError, match="expected input width"):
        layer(torch.empty(shape, dtype=torch.float16))


@pytest.mark.parametrize("buffer", ["qweight", "qzeros", "scales"])
def test_zero_rows_reject_mismatched_packed_tensor_devices(layer, forbid_compute, buffer):
    setattr(layer, buffer, getattr(layer, buffer).to("meta"))
    x = torch.empty((0, IN_FEATURES), dtype=torch.float16)

    with pytest.raises(RuntimeError, match=rf"{buffer} must be on the same device"):
        layer(x)


def test_one_row_control_still_takes_wide_scale_dispatch(layer):
    x = torch.ones((1, IN_FEATURES), dtype=torch.float16)
    expected = torch.full((1, OUT_FEATURES), IN_FEATURES * 2**-12, dtype=x.dtype)

    with mock.patch.object(gemm_awq, "dequantize_gemm", wraps=gemm_awq.dequantize_gemm) as decode:
        out = layer(x)

    decode.assert_called_once()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
