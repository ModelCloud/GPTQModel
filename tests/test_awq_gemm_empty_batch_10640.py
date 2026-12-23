# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10640: AwqGEMMLinear skips weight decode for zero-row inputs."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

import gptqmodel.nn_modules.qlinear.gemm_awq as gemm_awq
from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear
from gptqmodel.utils.kernel import KernelConfig


IN_FEATURES = 64
OUT_FEATURES = 64


def _make_layer() -> AwqGEMMLinear:
    layer = object.__new__(AwqGEMMLinear)
    layer.in_features = IN_FEATURES
    layer.out_features = OUT_FEATURES
    layer.bits = 4
    layer.group_size = 32
    layer.fp32_accum = True
    layer.adapter = None
    layer.training = False
    layer.kernel = KernelConfig()
    layer.qweight = torch.empty((IN_FEATURES, OUT_FEATURES // 8), dtype=torch.int32)
    layer.qzeros = torch.empty((IN_FEATURES // 32, OUT_FEATURES // 8), dtype=torch.int32)
    # FP32 scales plus an FP32 bias select the wide-scale dequantize branch.
    layer.scales = torch.empty((IN_FEATURES // 32, OUT_FEATURES), dtype=torch.float32)
    layer.bias = torch.zeros(OUT_FEATURES, dtype=torch.float32)
    return layer


def _forbid_decode():
    return (
        mock.patch.object(
            gemm_awq,
            "dequantize_gemm",
            side_effect=AssertionError("decoded a zero-row input weight"),
        ),
        mock.patch.object(
            gemm_awq,
            "linear_wide_bias",
            side_effect=AssertionError("ran a wide matmul for zero rows"),
        ),
    )


@pytest.mark.parametrize(
    "shape",
    [
        (0, IN_FEATURES),
        (2, 0, IN_FEATURES),
        (0, 3, IN_FEATURES),
    ],
)
def test_zero_rows_skip_wide_scale_decode(shape):
    layer = _make_layer()
    x = torch.empty(shape, dtype=torch.float16)

    patches = _forbid_decode()
    with patches[0], patches[1]:
        out = layer.forward(x)

    assert out.shape == (*shape[:-1], OUT_FEATURES)
    assert out.dtype == x.dtype
    assert out.device == x.device


class _CountingAdapter:
    def __init__(self):
        self.calls = []

    def apply(self, *, x, out):
        self.calls.append((tuple(x.shape), tuple(out.shape)))
        return out


@pytest.mark.parametrize("x_requires_grad", [False, True])
def test_zero_rows_apply_adapter_once_and_keep_bias_gradient(x_requires_grad):
    layer = _make_layer()
    layer.adapter = _CountingAdapter()
    layer.bias.requires_grad_(True)
    x = torch.empty(
        (2, 0, IN_FEATURES),
        dtype=torch.float16,
        requires_grad=x_requires_grad,
    )

    patches = _forbid_decode()
    with patches[0], patches[1]:
        out = layer.forward(x)

    assert layer.adapter.calls == [((0, IN_FEATURES), (0, OUT_FEATURES))]
    assert out.shape == (2, 0, OUT_FEATURES)
    assert out.requires_grad
    out.sum().backward()

    assert layer.bias.grad is not None
    assert layer.bias.grad.shape == layer.bias.shape
    assert torch.count_nonzero(layer.bias.grad) == 0
    if x_requires_grad:
        assert x.grad is not None
        assert torch.count_nonzero(x.grad) == 0
    else:
        assert x.grad is None


@pytest.mark.parametrize(
    "shape",
    [
        (0, IN_FEATURES + 1),
        (2, 0),
        (0, 0),
        (2, 0, IN_FEATURES + 1),
    ],
)
def test_zero_rows_wrong_width_raise_before_decode(shape):
    layer = _make_layer()
    x = torch.empty(shape, dtype=torch.float16)

    patches = _forbid_decode()
    with patches[0], patches[1]:
        with pytest.raises(RuntimeError, match="expected input width"):
            layer.forward(x)


def test_one_row_control_still_takes_wide_scale_dispatch():
    layer = _make_layer()
    x = torch.ones((1, IN_FEATURES), dtype=torch.float16)

    with (
        mock.patch.object(
            gemm_awq,
            "dequantize_gemm",
            return_value=torch.zeros((IN_FEATURES, OUT_FEATURES)),
        ) as decode,
        mock.patch.object(
            gemm_awq,
            "linear_wide_bias",
            return_value=torch.zeros((1, OUT_FEATURES), dtype=torch.float16),
        ) as wide,
    ):
        out = layer.forward(x)

    assert decode.call_count == 1
    assert wide.call_count == 1
    assert out.shape == (1, OUT_FEATURES)
